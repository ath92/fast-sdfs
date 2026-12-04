//! Grounded camera movement shared by the interactive viewers.

use crate::{Camera, Node, Quat, Vec3};

const EYE_HEIGHT: f64 = 1.6;
const JUMP_SPEED: f64 = 4.5;
const GRAVITY: f64 = 9.81;
const TERMINAL_SPEED: f64 = 24.0;
const STEP_HEIGHT: f64 = 0.25;
const GROUND_REACH: f64 = 0.012;
const MAX_SAMPLE_GAP: f64 = 0.02;

/// A subtractive capsule attached to the current camera pose.
#[derive(Clone, Copy, Debug)]
pub struct CutPipe {
    pub center: Vec3,
    pub axis: Vec3,
}

impl CutPipe {
    pub const RADIUS: f64 = 1.15;
    pub const HALF_SPINE: f64 = (8.0 - Self::RADIUS) * 0.5;

    pub fn from_camera(camera: &Camera, walking: bool) -> Self {
        Self::from_camera_with_up(camera, walking, Vec3::Y)
    }

    pub fn from_camera_with_up(camera: &Camera, walking: bool, up: Vec3) -> Self {
        let axis = (camera.target - camera.eye).normalize();
        // Keep the rear hemisphere around the player's feet even when the
        // front of the capsule pitches steeply upward.
        let rear = if walking {
            camera.eye + up * (Self::RADIUS - EYE_HEIGHT - 0.08)
        } else {
            camera.eye
        };
        Self {
            center: rear + axis * Self::HALF_SPINE,
            axis,
        }
    }

    pub fn distance(self, point: Vec3) -> f64 {
        let offset = point - self.center;
        let along = offset
            .dot(self.axis)
            .clamp(-Self::HALF_SPINE, Self::HALF_SPINE);
        (offset - self.axis * along).length() - Self::RADIUS
    }
}

pub struct PlayerPhysics {
    vertical_speed: f64,
    orientation: Quat,
}

impl Default for PlayerPhysics {
    fn default() -> Self {
        Self::with_orientation(Quat::IDENTITY)
    }
}

impl PlayerPhysics {
    pub const EYE_HEIGHT: f64 = EYE_HEIGHT;
    pub const WALK_SPEED: f64 = 3.5;

    /// Rotate the local walking frame, including gravity, into world space.
    pub fn with_orientation(orientation: Quat) -> Self {
        Self {
            vertical_speed: 0.0,
            orientation,
        }
    }

    /// Advance the feet and return the translation to apply to the camera.
    /// Yaw drives the horizontal movement so looking up or down has no effect.
    pub fn advance(
        &mut self,
        eye: Vec3,
        yaw: f64,
        axes: [f64; 2],
        jump: bool,
        dt: f64,
        scene: &Node,
    ) -> Vec3 {
        self.advance_with_pipe(eye, yaw, axes, jump, dt, scene, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_pipe(
        &mut self,
        eye: Vec3,
        yaw: f64,
        axes: [f64; 2],
        jump: bool,
        dt: f64,
        scene: &Node,
        pipe: Option<CutPipe>,
    ) -> Vec3 {
        let orientation = self.orientation;
        let sample_scene = |p| scene.eval(orientation * p);
        let field = |p| {
            let d = sample_scene(p);
            let p = orientation * p;
            pipe.map_or(d, |pipe| d.max(-pipe.distance(p)))
        };
        let eye = orientation.conjugate() * eye;
        let [forward, right] = axes;
        let (sin, cos) = yaw.sin_cos();
        let velocity = (Vec3::new(-sin, 0.0, -cos) * forward + Vec3::new(cos, 0.0, -sin) * right)
            * (Self::WALK_SPEED / forward.hypot(right).max(1.0));
        let start = eye - Vec3::Y * EYE_HEIGHT;
        let mut feet = start;
        let ground = |from: Vec3, reach| {
            let y = ground_below(&field, from, reach);
            // Preserve footing over a shallow cut so its moving bottom
            // doesn't lower the player every frame. A cut deeper than a
            // walkable step uses the actual carved field for support.
            if from.y >= start.y
                && from.y - reach <= start.y
                && y.is_none_or(|y| y < start.y)
                && pipe.is_some_and(|pipe| {
                    pipe.distance(orientation * Vec3::new(from.x, start.y - STEP_HEIGHT, from.z))
                        >= 0.0
                })
                && sample_scene(Vec3::new(from.x, start.y - GROUND_REACH, from.z)) <= 0.0
            {
                Some(start.y)
            } else {
                y
            }
        };
        // Switching from flight can put the feet below the surface even when
        // the eye is above it. Find that surface before starting to walk.
        if field(feet) <= 0.0 {
            let Some(y) = ground(eye, EYE_HEIGHT) else {
                self.vertical_speed = 0.0;
                return Vec3::ZERO;
            };
            feet.y = y;
            self.vertical_speed = 0.0;
        }
        if jump && self.vertical_speed <= 0.0 && ground(feet, GROUND_REACH).is_some() {
            self.vertical_speed = JUMP_SPEED;
        }

        let dt = dt.clamp(0.0, 0.1);
        let steps = (dt * 60.0).ceil().max(1.0) as usize;
        let step_dt = dt / steps as f64;
        for _ in 0..steps {
            if velocity != Vec3::ZERO {
                let next = feet + velocity * step_dt;
                if field(next) > 0.0 {
                    feet = next;
                } else if self.vertical_speed == 0.0 {
                    // A short step handles uneven terrain. A taller obstruction
                    // blocks the feet at this position.
                    let raised = next + Vec3::Y * STEP_HEIGHT;
                    if let Some(y) = ground(raised, STEP_HEIGHT) {
                        feet = Vec3::new(next.x, y, next.z);
                    }
                }
            }

            self.vertical_speed = (self.vertical_speed - GRAVITY * step_dt).max(-TERMINAL_SPEED);
            let dy = self.vertical_speed * step_dt;
            if dy <= 0.0 {
                if let Some(y) = ground(feet, GROUND_REACH - dy) {
                    feet.y = y;
                    self.vertical_speed = 0.0;
                    continue;
                }
            }
            feet.y += dy;
        }
        orientation * (feet - start)
    }
}

/// Search the swept segment for a solid sample, then refine the contact while
/// keeping the feet on the free side of the surface. A nearby wall with a
/// positive distance throughout the segment supplies no support.
fn ground_below(field: &impl Fn(Vec3) -> f64, from: Vec3, reach: f64) -> Option<f64> {
    if field(from) <= 0.0 {
        return None;
    }
    let mut clear = from.y;
    let samples = (reach / MAX_SAMPLE_GAP).ceil().max(1.0) as usize;
    for i in 1..=samples {
        let y = from.y - reach * i as f64 / samples as f64;
        if field(Vec3::new(from.x, y, from.z)) <= 0.0 {
            let mut solid = y;
            while clear - solid > 0.001 {
                let mid = (clear + solid) * 0.5;
                if field(Vec3::new(from.x, mid, from.z)) > 0.0 {
                    clear = mid;
                } else {
                    solid = mid;
                }
            }
            return Some(clear);
        }
        clear = y;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floor() -> Node {
        Node::translate(
            Vec3::new(0.0, -0.015, 0.0),
            Node::cuboid(Vec3::new(0.25, 0.015, 0.5)),
        )
    }

    #[test]
    fn lands_and_jumps_once_from_the_surface() {
        let scene = floor();
        let mut player = PlayerPhysics::default();
        let mut eye = Vec3::Y * 5.0;
        for _ in 0..20 {
            eye += player.advance(eye, 0.0, [0.0, 0.0], false, 0.1, &scene);
        }
        assert!((eye.y - EYE_HEIGHT).abs() < 0.001);
        assert_eq!(player.vertical_speed, 0.0);

        let jump = player.advance(eye, 0.0, [0.0, 0.0], true, 0.1, &scene);
        assert!(jump.y > 0.3);
        eye += jump;
        let midair = player.advance(eye, 0.0, [0.0, 0.0], true, 0.1, &scene);
        assert!(midair.y > 0.0 && midair.y < jump.y);
    }

    #[test]
    fn walks_off_the_edge_and_falls_even_beside_a_wall() {
        let scene = floor();
        let mut player = PlayerPhysics::default();
        let eye = Vec3::Y * (EYE_HEIGHT + 0.0005);
        let walk = player.advance(eye, 0.0, [0.0, 1.0], false, 0.1, &scene);
        assert!((walk.x - PlayerPhysics::WALK_SPEED * 0.1).abs() < 1e-9);
        assert!(walk.y < 0.0);

        let eye_next_to_wall = Vec3::new(0.0, EYE_HEIGHT, 0.0);
        let wall = Node::translate(Vec3::new(0.0, 0.0, -1.001), Node::sphere(1.0));
        let mut player = PlayerPhysics::default();
        let fall = player.advance(eye_next_to_wall, 0.0, [0.0, 0.0], false, 0.1, &wall);
        assert!(fall.y < -0.04);
    }

    #[test]
    fn walks_through_solid_with_a_pipe_that_follows_each_frame() {
        let floor = Node::translate(-Vec3::Y, Node::cuboid(Vec3::new(5.0, 1.0, 30.0)));
        let wall = Node::translate(
            Vec3::new(0.0, 2.0, -7.0),
            Node::cuboid(Vec3::new(4.0, 2.0, 6.0)),
        );
        let scene = Node::union([floor, wall]);
        let start = Vec3::Y * (EYE_HEIGHT + 0.001);
        let walk = |cut: bool, pitch: f64| {
            let mut eye = start;
            let mut player = PlayerPhysics::default();
            for _ in 0..45 {
                let camera = Camera::new(eye, eye + pitch * Vec3::Y - Vec3::Z, Vec3::Y, 1.0);
                let pipe = cut.then(|| CutPipe::from_camera(&camera, true));
                eye += player.advance_with_pipe(eye, 0.0, [1.0, 0.0], false, 0.1, &scene, pipe);
            }
            eye
        };
        assert!(walk(false, 0.0).z > -1.0);
        for pitch in [-0.25, 0.0, 10.0] {
            let exit = walk(true, pitch);
            assert!(exit.z < -15.0);
            assert!((exit.y - start.y).abs() < 0.001);
        }
        assert!(scene.eval(Vec3::new(0.0, EYE_HEIGHT, -2.0)) < 0.0);
    }

    #[test]
    fn falls_into_a_deep_cut_and_regains_footing_when_aiming_level() {
        let scene = Node::translate(-Vec3::Y * 6.0, Node::cuboid(Vec3::new(5.0, 6.0, 5.0)));
        let start = Vec3::Y * (EYE_HEIGHT + 0.001);
        let mut eye = start;
        let mut player = PlayerPhysics::default();
        for _ in 0..5 {
            let camera = Camera::new(eye, eye - Vec3::Y * 10.0 - Vec3::Z, Vec3::Y, 1.0);
            let pipe = CutPipe::from_camera(&camera, true);
            eye += player.advance_with_pipe(eye, 0.0, [0.0, 0.0], false, 0.1, &scene, Some(pipe));
        }
        assert!(eye.y < start.y - 1.0);
        assert!(scene.eval(eye - Vec3::Y * EYE_HEIGHT) < 0.0);

        let camera = Camera::new(eye, eye - Vec3::Z, Vec3::Y, 1.0);
        let pipe = CutPipe::from_camera(&camera, true);
        let step = player.advance_with_pipe(eye, 0.0, [1.0, 0.0], false, 0.1, &scene, Some(pipe));
        assert!(step.z < -0.3);
        assert_eq!(step.y, 0.0);
    }

    #[test]
    fn flying_pipe_follows_translation_and_pitch() {
        let eye = Vec3::new(1.0, 2.0, 3.0);
        let forward = Vec3::new(1.0, -1.0, -1.0).normalize();
        let camera = Camera::new(eye, eye + forward, Vec3::Y, 1.0);
        let pipe = CutPipe::from_camera(&camera, false);
        assert!(pipe.distance(eye) < 0.0);
        assert!(pipe.distance(eye + forward * 7.9) < 0.0);
        assert!(pipe.distance(eye + forward * 8.1) > 0.0);
        assert!(pipe.distance(eye - forward * 1.2) > 0.0);
        let side = forward.cross(Vec3::Y).normalize();
        assert!(pipe.distance(eye + forward * 7.9 + side * 0.8) > 0.0);
        assert!(pipe.distance(eye + forward * 0.5 + side * 0.8) < 0.0);
        let walking = CutPipe::from_camera(&camera, true);
        assert!((walking.axis - forward).length() < 1e-12);
        assert!(walking.distance(eye - Vec3::Y * EYE_HEIGHT) < 0.0);
        let next = Camera::new(
            eye + Vec3::Y * 5.0,
            eye + Vec3::Y * 5.0 + forward,
            Vec3::Y,
            1.0,
        );
        assert!(CutPipe::from_camera(&next, false).distance(eye) > 0.0);
    }
}
