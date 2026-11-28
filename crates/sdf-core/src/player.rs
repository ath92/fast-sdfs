//! Grounded camera movement shared by the interactive viewers.

use crate::{Node, Vec3};

const EYE_HEIGHT: f64 = 1.6;
const WALK_SPEED: f64 = 3.5;
const JUMP_SPEED: f64 = 4.5;
const GRAVITY: f64 = 9.81;
const TERMINAL_SPEED: f64 = 24.0;
const STEP_HEIGHT: f64 = 0.25;
const GROUND_REACH: f64 = 0.012;
const MAX_SAMPLE_GAP: f64 = 0.02;

#[derive(Default)]
pub struct PlayerPhysics {
    vertical_speed: f64,
}

impl PlayerPhysics {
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
        let [forward, right] = axes;
        let (sin, cos) = yaw.sin_cos();
        let velocity = (Vec3::new(-sin, 0.0, -cos) * forward + Vec3::new(cos, 0.0, -sin) * right)
            * (WALK_SPEED / forward.hypot(right).max(1.0));
        let start = eye - Vec3::Y * EYE_HEIGHT;
        let mut feet = start;
        // Switching from flight can put the feet below the surface even when
        // the eye is above it. Find that surface before starting to walk.
        if scene.eval(feet) <= 0.0 {
            let Some(y) = ground_below(scene, eye, EYE_HEIGHT) else {
                self.vertical_speed = 0.0;
                return Vec3::ZERO;
            };
            feet.y = y;
            self.vertical_speed = 0.0;
        }
        if jump && self.vertical_speed <= 0.0 && ground_below(scene, feet, GROUND_REACH).is_some() {
            self.vertical_speed = JUMP_SPEED;
        }

        let dt = dt.clamp(0.0, 0.1);
        let steps = (dt * 60.0).ceil().max(1.0) as usize;
        let step_dt = dt / steps as f64;
        for _ in 0..steps {
            if velocity != Vec3::ZERO {
                let next = feet + velocity * step_dt;
                if scene.eval(next) > 0.0 {
                    feet = next;
                } else if self.vertical_speed == 0.0 {
                    // A short step handles uneven terrain. A taller obstruction
                    // blocks the feet at this position.
                    let raised = next + Vec3::Y * STEP_HEIGHT;
                    if let Some(y) = ground_below(scene, raised, STEP_HEIGHT) {
                        feet = Vec3::new(next.x, y, next.z);
                    }
                }
            }

            self.vertical_speed = (self.vertical_speed - GRAVITY * step_dt).max(-TERMINAL_SPEED);
            let dy = self.vertical_speed * step_dt;
            if dy <= 0.0 {
                if let Some(y) = ground_below(scene, feet, GROUND_REACH - dy) {
                    feet.y = y;
                    self.vertical_speed = 0.0;
                    continue;
                }
            }
            feet.y += dy;
        }
        feet - start
    }
}

/// Search the swept segment for a solid sample, then refine the contact while
/// keeping the feet on the free side of the surface. A nearby wall with a
/// positive distance throughout the segment supplies no support.
fn ground_below(scene: &Node, from: Vec3, reach: f64) -> Option<f64> {
    if scene.eval(from) <= 0.0 {
        return None;
    }
    let mut clear = from.y;
    let samples = (reach / MAX_SAMPLE_GAP).ceil().max(1.0) as usize;
    for i in 1..=samples {
        let y = from.y - reach * i as f64 / samples as f64;
        if scene.eval(Vec3::new(from.x, y, from.z)) <= 0.0 {
            let mut solid = y;
            while clear - solid > 0.001 {
                let mid = (clear + solid) * 0.5;
                if scene.eval(Vec3::new(from.x, mid, from.z)) > 0.0 {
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
        assert!((walk.x - WALK_SPEED * 0.1).abs() < 1e-9);
        assert!(walk.y < 0.0);

        let eye_next_to_wall = Vec3::new(0.0, EYE_HEIGHT, 0.0);
        let wall = Node::translate(Vec3::new(0.0, 0.0, -1.001), Node::sphere(1.0));
        let mut player = PlayerPhysics::default();
        let fall = player.advance(eye_next_to_wall, 0.0, [0.0, 0.0], false, 0.1, &wall);
        assert!(fall.y < -0.04);
    }
}
