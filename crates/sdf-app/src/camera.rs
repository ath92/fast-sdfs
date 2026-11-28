//! Orbit + fly camera for the interactive viewer.
//!
//! The camera is a turntable around `target`: the eye direction is derived from
//! `yaw`/`pitch` and the eye sits `distance` away from the target. WASD movement
//! translates the target, so the orbit pivot follows the camera instead of being
//! left behind. First-person mode instead holds the eye still and swings the
//! pivot around it ([`OrbitCamera::look`]), so mouse motion turns the view in
//! place like a first-person game rather than orbiting the scene.

use sdf_core::animation_workload::CameraSample;
use sdf_core::{Aabb, Camera, Vec3};

/// Default radians of yaw/pitch per mouse point in first-person look. Slightly
/// slower than the orbit drag: the eye is fixed, so the whole view moves with
/// the gesture. `SDF_LOOK_SENSITIVITY` overrides it.
pub const DEFAULT_LOOK_SENSITIVITY: f64 = 0.0032;

#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f64,
    pub pitch: f64,
    pub distance: f64,
    pub fov_y: f64,
    /// Radians of first-person yaw/pitch per mouse point.
    pub look_sensitivity: f64,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.62,
            pitch: 0.32,
            distance: 4.6,
            fov_y: 45.0_f64.to_radians(),
            look_sensitivity: DEFAULT_LOOK_SENSITIVITY,
        }
    }
}

impl OrbitCamera {
    pub fn eye(&self) -> Vec3 {
        let pitch = self.pitch;
        let yaw = self.yaw;
        self.target
            + Vec3::new(
                self.distance * pitch.cos() * yaw.sin(),
                self.distance * pitch.sin(),
                self.distance * pitch.cos() * yaw.cos(),
            )
    }

    /// Apply the scenario lens as well as its eye and target.
    pub fn apply_scripted_sample(&mut self, sample: CameraSample) -> bool {
        let moved = (self.eye() - sample.eye).length() > 1e-9
            || (self.target - sample.target).length() > 1e-9;
        let changed = moved || self.fov_y != sample.fov_y;
        if moved {
            self.look_from(sample.eye, sample.target);
        }
        self.fov_y = sample.fov_y;
        changed
    }

    pub fn to_camera(self) -> Camera {
        Camera::new(self.eye(), self.target, Vec3::Y, self.fov_y)
    }

    /// Unit vector from the eye toward the target.
    pub fn forward(&self) -> Vec3 {
        (self.target - self.eye()).normalize()
    }

    /// Camera right/up basis vectors in world space.
    pub fn basis(&self) -> (Vec3, Vec3) {
        let forward = self.forward();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        (right, up)
    }

    /// Drag orbit: `dx`/`dy` are pixel deltas.
    pub fn orbit(&mut self, dx: f64, dy: f64) {
        let sensitivity = 0.006;
        // "Grab the scene": dragging right rotates the scene right (the camera
        // orbits left); dragging down tips the scene down.
        self.yaw = (self.yaw - dx * sensitivity).rem_euclid(std::f64::consts::TAU);
        self.pitch = (self.pitch + dy * sensitivity).clamp(-1.5533, 1.5533); // ~±89°
    }

    /// First-person look: `dx`/`dy` are mouse deltas in points.
    ///
    /// Unlike [`Self::orbit`], the eye does not move. The pivot swings around
    /// the fixed eye so mouse motion turns the view in place; that is the
    /// difference between "the camera is behind the pivot" and a first-person
    /// camera.
    pub fn look(&mut self, dx: f64, dy: f64) {
        let eye = self.eye();
        let sensitivity = self.look_sensitivity;
        self.yaw = (self.yaw - dx * sensitivity).rem_euclid(std::f64::consts::TAU);
        self.pitch = (self.pitch + dy * sensitivity).clamp(-1.5533, 1.5533);
        // Move the pivot with the eye so the eye ends up exactly where it was.
        self.target += eye - self.eye();
    }

    /// Drag pan: `dx`/`dy` are pixel deltas within `viewport_height` pixels.
    ///
    /// The target moves in the camera plane so the scene tracks the cursor.
    pub fn pan(&mut self, dx: f64, dy: f64, viewport_height: f64) {
        if viewport_height <= 0.0 {
            return;
        }
        let (right, up) = self.basis();
        let world_per_pixel = 2.0 * self.distance * (self.fov_y * 0.5).tan() / viewport_height;
        self.target += -right * (dx * world_per_pixel) + up * (dy * world_per_pixel);
    }

    /// Wheel zoom (positive scroll = closer).
    pub fn zoom(&mut self, scroll: f64) {
        self.distance = (self.distance * (-scroll * 0.0015).exp()).clamp(0.02, 2000.0);
    }

    /// Fly in camera-local direction; amounts are in world units.
    ///
    /// Q/E deliberately move along world Y rather than camera up, so the horizon
    /// stays level while flying.
    pub fn translate(&mut self, forward: f64, right: f64, up: f64) {
        let (right_axis, _) = self.basis();
        self.target += self.forward() * forward + right_axis * right + Vec3::Y * up;
    }

    /// Frame an AABB: center the target and back off until it fits.
    pub fn frame(&mut self, bounds: Aabb) {
        if bounds.is_empty() || !bounds.is_finite() {
            return;
        }
        let center = bounds.center();
        let radius = (bounds.size().length() * 0.5).max(1e-3);
        self.target = center;
        self.distance = (radius / (self.fov_y * 0.5).sin() * 1.1).clamp(0.02, 2000.0);
    }

    /// Place the eye at `eye`, looking at `target`.
    ///
    /// Used when a scene comes with its own camera (the large-world benchmark
    /// ships committed poses so captures are comparable).
    pub fn look_from(&mut self, eye: Vec3, target: Vec3) {
        self.target = target;
        let offset = eye - target;
        self.distance = offset.length().max(0.02);
        let direction = offset / self.distance;
        self.pitch = direction.y.clamp(-1.0, 1.0).asin();
        self.yaw = direction.x.atan2(direction.z);
    }

    pub fn reset(&mut self) {
        // R resets the pose, not the user's mouse-look preference.
        let look_sensitivity = self.look_sensitivity;
        *self = Self::default();
        self.look_sensitivity = look_sensitivity;
    }
}

pub enum Movement {
    Fly { dt: f64, speed: Option<f64> },
    Walk,
}

/// Apply orbit / first-person look / pan / zoom / WASD flight from the viewport
/// image response.
///
/// First person is driven by `look_delta`, the raw mouse motion accumulated
/// since the previous frame (pointer-locked look needs no button held). A
/// primary drag is only a fallback when the platform could not lock the pointer
/// (`look_delta` stays zero), so a drag cannot count the same motion twice.
/// Editing reserves primary drags when the pointer is free. Walking handles
/// translation separately. Returns true when the camera changed, so the viewer knows
/// it must re-render even when live rendering is paused.
pub fn apply_input(
    camera: &mut OrbitCamera,
    response: &egui::Response,
    movement: Movement,
    first_person: bool,
    look_delta: (f64, f64),
    editing: bool,
) -> bool {
    let ctx = &response.ctx;
    let mut moved = false;
    let drag = response.drag_delta();
    let shift = ctx.input(|i| i.modifiers.shift);
    let viewport_height = response.rect.height() as f64;

    let primary_drag = response.dragged_by(egui::PointerButton::Primary);
    let other_drag = response.dragged_by(egui::PointerButton::Secondary)
        || response.dragged_by(egui::PointerButton::Middle);
    // A pan gesture owns the frame: do not also turn the view.
    let walking = matches!(movement, Movement::Walk);
    let panning = !walking && ((first_person && primary_drag && shift) || other_drag);

    let raw_look = first_person && !panning && (look_delta.0 != 0.0 || look_delta.1 != 0.0);
    if raw_look {
        camera.look(look_delta.0, look_delta.1);
        moved = true;
    }

    if primary_drag && (!editing || (!walking && shift) || first_person) {
        if shift && !walking {
            camera.pan(drag.x as f64, drag.y as f64, viewport_height);
            moved = true;
        } else if !first_person && !walking {
            camera.orbit(drag.x as f64, drag.y as f64);
            moved = true;
        } else if !raw_look {
            // Drag looks in place when the pointer is free.
            camera.look(drag.x as f64, drag.y as f64);
            moved = true;
        }
    } else if other_drag && !walking {
        camera.pan(drag.x as f64, drag.y as f64, viewport_height);
        moved = true;
    }

    // A locked pointer keeps the window-level wheel events; do not require
    // egui's hover test to have caught up with the freshly centred pointer.
    if !walking && (response.hovered() || first_person) {
        let (scroll, zoom) = ctx.input(|i| (i.smooth_scroll_delta.y as f64, i.zoom_delta() as f64));
        if scroll != 0.0 {
            camera.zoom(scroll);
            moved = true;
        }
        if (zoom - 1.0).abs() > 1e-4 {
            camera.zoom(zoom.ln() / 0.0015);
            moved = true;
        }
    }

    let Movement::Fly { dt, speed } = movement else {
        return moved;
    };
    let (w, s, a, d, q, e, fast, slow) = ctx.input(|i| {
        (
            i.key_down(egui::Key::W),
            i.key_down(egui::Key::S),
            i.key_down(egui::Key::A),
            i.key_down(egui::Key::D),
            i.key_down(egui::Key::Q),
            i.key_down(egui::Key::E),
            i.modifiers.shift,
            i.modifiers.ctrl || i.modifiers.command,
        )
    });
    if w || s || a || d || q || e {
        // Compact scenes scale flight with the orbit distance; the 2 km world
        // uses an explicit metres-per-second speed so the streaming update can
        // keep up (SDF_FLY_SPEED overrides it).
        let mut speed = speed.unwrap_or(camera.distance * 1.5);
        if fast {
            speed *= 4.0;
        } else if slow {
            speed *= 0.25;
        }
        let step = speed * dt;
        camera.translate(
            (f64::from(w) - f64::from(s)) * step,
            (f64::from(d) - f64::from(a)) * step,
            (f64::from(e) - f64::from(q)) * step,
        );
        moved = true;
    }

    moved
}

#[cfg(test)]
mod tests {
    use super::{Movement, OrbitCamera, apply_input};
    use sdf_core::{Aabb, Vec3};

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn eye_sits_at_orbit_distance() {
        let camera = OrbitCamera {
            target: Vec3::new(1.0, -2.0, 0.5),
            distance: 3.0,
            yaw: 1.1,
            pitch: -0.4,
            ..OrbitCamera::default()
        };
        let eye = camera.eye();
        assert!(approx((eye - camera.target).length(), 3.0, 1e-12));
        // Looking at the target means forward is the normalized eye offset.
        let forward = camera.forward();
        assert!(approx(forward.length(), 1.0, 1e-12));
        assert!(approx(
            forward.dot((camera.target - eye).normalize()),
            1.0,
            1e-12
        ));
    }

    #[test]
    fn orbit_clamps_pitch_and_drags_the_scene() {
        let mut camera = OrbitCamera::default();
        camera.orbit(0.0, -1.0e6);
        assert!(camera.pitch <= -1.5533 + 1e-9);
        camera.orbit(0.0, 1.0e6);
        assert!(camera.pitch >= 1.5533 - 1e-9);

        // Dragging right turns the scene right: the eye moves left of the object.
        let mut camera = OrbitCamera {
            yaw: 0.0,
            pitch: 0.0,
            ..OrbitCamera::default()
        };
        camera.orbit(100.0, 0.0);
        assert!(camera.eye().x < 0.0);
    }

    #[test]
    fn pan_moves_target_in_view_plane_and_keeps_distance() {
        let mut camera = OrbitCamera::default();
        let before = camera.target;
        camera.pan(40.0, -25.0, 720.0);
        assert!((camera.target - before).length() > 0.0);
        // Panning must not change where the eye is relative to the target.
        assert!(approx(
            (camera.eye() - camera.target).length(),
            camera.distance,
            1e-12
        ));
    }

    #[test]
    fn zoom_is_monotonic_and_clamped() {
        let mut camera = OrbitCamera::default();
        let start = camera.distance;
        camera.zoom(100.0);
        assert!(camera.distance < start);
        camera.zoom(-100.0);
        assert!(approx(camera.distance, start, 1e-9));
        camera.zoom(1.0e9);
        assert!(camera.distance >= 0.02);
        camera.zoom(-1.0e9);
        assert!(camera.distance <= 2000.0);
    }

    #[test]
    fn reset_keeps_the_look_sensitivity_preference() {
        let mut camera = OrbitCamera {
            look_sensitivity: 0.01,
            ..OrbitCamera::default()
        };
        camera.reset();
        assert_eq!(camera.look_sensitivity, 0.01);
        assert_eq!(camera.distance, OrbitCamera::default().distance);
    }

    /// Drive a real egui frame through `apply_input` so the widget wiring (not
    /// just the math) is covered.
    fn run_frame(
        ctx: &egui::Context,
        camera: &mut OrbitCamera,
        screen: egui::Rect,
        events: Vec<egui::Event>,
        first_person: bool,
        look_delta: (f64, f64),
    ) -> bool {
        let raw = egui::RawInput {
            screen_rect: Some(screen),
            events,
            ..Default::default()
        };
        let mut changed = false;
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
                changed = apply_input(
                    camera,
                    &response,
                    Movement::Fly {
                        dt: 1.0 / 60.0,
                        speed: None,
                    },
                    first_person,
                    look_delta,
                    false,
                );
            });
        });
        changed
    }

    #[test]
    fn first_person_look_keeps_the_eye_fixed() {
        let mut camera = OrbitCamera {
            yaw: 0.2,
            pitch: 0.1,
            distance: 5.0,
            ..OrbitCamera::default()
        };
        let eye = camera.eye();
        let forward = camera.forward();

        camera.look(150.0, 40.0);

        assert!(
            approx((camera.eye() - eye).length(), 0.0, 1e-9),
            "looking must not translate the eye"
        );
        let turned = camera.forward();
        assert!(
            turned.dot(forward) < 0.99,
            "the view direction must change when looking"
        );
        // Moving right turns the view right; moving down turns it down.
        let right = forward.cross(Vec3::Y).normalize();
        assert!(turned.dot(right) > 0.0, "moving right should look right");
        assert!(turned.y < forward.y, "moving down should look down");
    }

    #[test]
    fn orbit_drag_still_moves_the_eye() {
        let mut camera = OrbitCamera {
            yaw: 0.0,
            pitch: 0.0,
            ..OrbitCamera::default()
        };
        let eye = camera.eye();
        camera.orbit(100.0, 0.0);
        assert!((camera.eye() - eye).length() > 0.1);
    }

    #[test]
    fn primary_drag_orbits_via_egui() {
        use egui::{Event, PointerButton, Pos2, Rect, Vec2};

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let mut camera = OrbitCamera::default();

        let start = Pos2::new(400.0, 300.0);
        // The widget rect is only known to the hit test after one pass, so the
        // press happens on the second frame, exactly as it would in the app.
        run_frame(
            &ctx,
            &mut camera,
            screen,
            vec![Event::PointerMoved(start)],
            false,
            (0.0, 0.0),
        );
        let moved_on_press = run_frame(
            &ctx,
            &mut camera,
            screen,
            vec![Event::PointerButton {
                pos: start,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Default::default(),
            }],
            false,
            (0.0, 0.0),
        );
        assert!(!moved_on_press, "a press alone must not move the camera");

        let before = camera.yaw;
        let moved = run_frame(
            &ctx,
            &mut camera,
            screen,
            vec![Event::PointerMoved(Pos2::new(520.0, 300.0))],
            false,
            (0.0, 0.0),
        );
        assert!(moved, "dragging must report a camera change");
        assert!(
            (camera.yaw - before).abs() > 0.1,
            "dragging 120 px should orbit noticeably (yaw {before} -> {})",
            camera.yaw
        );
    }

    #[test]
    fn first_person_mouse_look_needs_no_drag() {
        use egui::{Pos2, Rect, Vec2};

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let mut camera = OrbitCamera {
            yaw: 0.0,
            pitch: 0.0,
            ..OrbitCamera::default()
        };
        let eye = camera.eye();
        let forward = camera.forward();

        // No pointer events at all: raw mouse motion must turn the view.
        let moved = run_frame(&ctx, &mut camera, screen, Vec::new(), true, (120.0, 40.0));

        assert!(moved, "mouse motion must report a camera change");
        assert!(
            (camera.eye() - eye).length() < 1e-9,
            "mouse look must not orbit the eye"
        );
        let turned = camera.forward();
        let right = forward.cross(Vec3::Y).normalize();
        assert!(turned.dot(right) > 0.0, "moving right should look right");
        assert!(turned.y < forward.y, "moving down should look down");
    }

    #[test]
    fn first_person_drag_looks_when_pointer_lock_is_unavailable() {
        use egui::{Event, PointerButton, Pos2, Rect, Vec2};

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let mut camera = OrbitCamera::default();
        let start = Pos2::new(400.0, 300.0);

        run_frame(
            &ctx,
            &mut camera,
            screen,
            vec![Event::PointerMoved(start)],
            true,
            (0.0, 0.0),
        );
        run_frame(
            &ctx,
            &mut camera,
            screen,
            vec![Event::PointerButton {
                pos: start,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Default::default(),
            }],
            true,
            (0.0, 0.0),
        );

        let eye = camera.eye();
        let before = camera.yaw;
        let moved = run_frame(
            &ctx,
            &mut camera,
            screen,
            vec![Event::PointerMoved(Pos2::new(520.0, 300.0))],
            true,
            (0.0, 0.0),
        );
        assert!(moved, "dragging must report a camera change");
        assert!(
            (camera.yaw - before).abs() > 0.05,
            "dragging 120 px should turn the view"
        );
        assert!(
            (camera.eye() - eye).length() < 1e-9,
            "first-person drag must not orbit the eye"
        );
    }

    #[test]
    fn wasd_key_flys_the_camera() {
        use egui::{Event, Key, Pos2, Rect, Vec2};

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let mut camera = OrbitCamera::default();
        run_frame(
            &ctx,
            &mut camera,
            screen,
            vec![Event::PointerMoved(Pos2::new(20.0, 20.0))],
            false,
            (0.0, 0.0),
        );

        let before = camera.target;
        let moved = run_frame(
            &ctx,
            &mut camera,
            screen,
            vec![Event::Key {
                key: Key::W,
                physical_key: Some(Key::W),
                pressed: true,
                repeat: false,
                modifiers: Default::default(),
            }],
            false,
            (0.0, 0.0),
        );
        assert!(moved, "holding W must move the camera");
        // Fly forward along the view direction: the target moves toward the eye ray.
        let delta = camera.target - before;
        assert!(delta.length() > 0.0);
        assert!(
            delta.normalize().dot(camera.forward()) > 0.9,
            "W should move the target along the view direction"
        );
    }

    #[test]
    fn frame_centers_and_fits() {
        let mut camera = OrbitCamera::default();
        let bounds = Aabb::new(Vec3::new(-2.0, -1.0, -1.0), Vec3::new(2.0, 1.0, 1.0));
        camera.frame(bounds);
        assert!(approx(camera.target.x, 0.0, 1e-12));
        // The bounding sphere must fit inside the vertical FOV.
        let radius = bounds.size().length() * 0.5;
        assert!(camera.distance >= radius / (camera.fov_y * 0.5).sin());
    }
}
