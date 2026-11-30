//! PROTOTYPE: ball shooter.
//!
//! Fires physics-driven sphere actors on **B**. The balls render through the
//! per-frame actor path (so they smooth-union into the sampled field) and
//! collide against the published authored scene, which includes every baked
//! brush edit. Nothing here creates revisions or bakes.
//!
//! Removal recipe:
//! 1. Delete this file.
//! 2. Remove `mod shooter;`, the `shooter` field/initializer, the `KeyB`
//!    fire call, the physics call, the render branch, the cursor and
//!    pick-guard lines, and the scene-change clear from `lib.rs`.
//! 3. Remove `shoot`, the `KeyB` arm, and the `cursor` plumbing from
//!    `input.rs`, plus the `B` hint in `web/index.html`.
//!
//! No shader, GPU, core, or save-data changes are involved.

use sdf_core::{Node, Ray, Vec3};
use sdf_gpu::SphereActor;

const BALL_RADIUS: f64 = 0.25;
const MUZZLE_SPEED: f64 = 22.0;
const GRAVITY: f64 = -9.81;
const RESTITUTION: f64 = 0.45;
const FRICTION: f64 = 0.2;
const MAX_BALLS: usize = 12;
const MAX_SUBSTEPS: usize = 6;
const SLEEP_SPEED: f64 = 0.15;
const SLEEP_TIME: f64 = 0.5;
const MAX_AGE: f64 = 45.0;
const SPAWN_REACH: f64 = 2.0;
const SPAWN_STEP: f64 = 0.1;

#[derive(Debug)]
struct Ball {
    position: Vec3,
    velocity: Vec3,
    radius: f64,
    age: f64,
    sleep: f64,
}

pub(crate) struct Shooter {
    balls: Vec<Ball>,
    spheres: Vec<SphereActor>,
    revision: u64,
}

impl Default for Shooter {
    fn default() -> Self {
        Self::new()
    }
}

impl Shooter {
    pub fn new() -> Self {
        Self {
            balls: Vec::new(),
            spheres: Vec::new(),
            revision: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.balls.len()
    }

    pub fn is_empty(&self) -> bool {
        self.balls.is_empty()
    }

    pub fn clear(&mut self) {
        self.balls.clear();
        self.spheres.clear();
    }

    pub fn spheres(&self) -> &[SphereActor] {
        &self.spheres
    }

    pub fn nearest(&self, ray: &Ray) -> Option<f64> {
        self.spheres
            .iter()
            .filter_map(|sphere| sphere.intersect(ray))
            .min_by(f64::total_cmp)
    }

    /// Fire one ball along `ray`. Returns false when the muzzle is buried.
    pub fn fire(&mut self, ray: &Ray, scene: &Node) -> bool {
        let Some(position) = clear_spawn(ray, scene) else {
            return false;
        };
        if self.balls.len() == MAX_BALLS {
            self.balls.remove(0);
        }
        self.balls.push(Ball {
            position,
            velocity: ray.dir * MUZZLE_SPEED,
            radius: BALL_RADIUS,
            age: 0.0,
            sleep: 0.0,
        });
        self.refresh();
        true
    }

    /// Advance every ball against the authored scene field.
    pub fn step(&mut self, dt: f64, scene: &Node, revision: u64) {
        let dt = dt.clamp(0.0, 0.1);
        if revision != self.revision {
            // A published edit can remove the floor under a sleeping ball.
            // Wake everything and let the field decide whether it still has
            // support.
            self.revision = revision;
            for ball in &mut self.balls {
                ball.sleep = 0.0;
            }
        }
        if dt == 0.0 {
            return;
        }
        for ball in &mut self.balls {
            ball.age += dt;
            if ball.sleep >= SLEEP_TIME {
                continue;
            }
            let speed = ball.velocity.length();
            let steps = ((speed * dt / (ball.radius * 0.5)).ceil() as usize).clamp(1, MAX_SUBSTEPS);
            let h = dt / steps as f64;
            for _ in 0..steps {
                ball.velocity += Vec3::Y * (GRAVITY * h);
                ball.position += ball.velocity * h;
                resolve(ball, scene);
            }
            if ball.velocity.length() < SLEEP_SPEED {
                let distance = scene.eval(ball.position);
                if distance.is_finite() && distance < ball.radius + 0.02 {
                    ball.sleep += dt;
                    if ball.sleep >= SLEEP_TIME {
                        ball.velocity = Vec3::ZERO;
                    }
                } else {
                    ball.sleep = 0.0;
                }
            } else {
                ball.sleep = 0.0;
            }
        }
        self.balls.retain(|ball| ball.age <= MAX_AGE);
        self.refresh();
    }

    fn refresh(&mut self) {
        self.spheres.clear();
        self.spheres
            .extend(self.balls.iter().map(|ball| SphereActor {
                center: ball.position,
                radius: ball.radius,
            }));
    }
}

fn clear_spawn(ray: &Ray, scene: &Node) -> Option<Vec3> {
    let mut t = 0.4 + BALL_RADIUS;
    while t <= SPAWN_REACH {
        let point = ray.at(t);
        let distance = scene.eval(point);
        if distance.is_finite() && distance > BALL_RADIUS + 0.02 {
            return Some(point);
        }
        t += SPAWN_STEP;
    }
    None
}

fn resolve(ball: &mut Ball, scene: &Node) {
    for _ in 0..2 {
        let distance = scene.eval(ball.position);
        if !distance.is_finite() || distance >= ball.radius {
            return;
        }
        // Smooth operators make the field conservative: its value is a lower
        // bound on the distance to the surface, so a centre-only test bounces
        // the ball before it visually touches (up to k/4 for smooth blends).
        // Probe the ball's leading point along the field gradient instead and
        // require the surface to be inside that point.
        let normal = field_normal(scene, ball.position, (ball.radius * 0.05).max(1e-3));
        let lead = ball.position - normal * ball.radius;
        if scene.eval(lead) > 0.0 {
            return;
        }
        for _ in 0..3 {
            let lead = ball.position - normal * ball.radius;
            let depth = scene.eval(lead);
            if depth >= 0.0 {
                break;
            }
            ball.position += normal * (-depth + 1e-4);
        }
        let normal = field_normal(scene, ball.position, (ball.radius * 0.05).max(1e-3));
        let normal_speed = ball.velocity.dot(normal);
        if normal_speed >= 0.0 {
            continue;
        }
        if -normal_speed < 0.6 {
            // Resting contact: cancel the tiny incoming normal speed but keep
            // rolling motion instead of applying impact friction every step.
            ball.velocity -= normal * normal_speed;
            ball.velocity *= 0.99;
            continue;
        }
        ball.velocity -= normal * ((1.0 + RESTITUTION) * normal_speed);
        let reflected_normal = ball.velocity.dot(normal);
        let tangent = ball.velocity - normal * reflected_normal;
        ball.velocity = tangent * (1.0 - FRICTION) + normal * reflected_normal;
    }
}

fn field_normal(scene: &Node, point: Vec3, epsilon: f64) -> Vec3 {
    let dx = scene.eval(point + Vec3::X * epsilon) - scene.eval(point - Vec3::X * epsilon);
    let dy = scene.eval(point + Vec3::Y * epsilon) - scene.eval(point - Vec3::Y * epsilon);
    let dz = scene.eval(point + Vec3::Z * epsilon) - scene.eval(point - Vec3::Z * epsilon);
    let normal = Vec3::new(dx, dy, dz);
    let length = normal.length();
    if length.is_finite() && length > 1e-9 {
        normal / length
    } else {
        Vec3::Y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floor() -> Node {
        Node::plane(Vec3::Y, 0.0)
    }

    fn add(shooter: &mut Shooter, position: Vec3, velocity: Vec3) {
        shooter.balls.push(Ball {
            position,
            velocity,
            radius: BALL_RADIUS,
            age: 0.0,
            sleep: 0.0,
        });
        shooter.refresh();
    }

    fn advance_with(shooter: &mut Shooter, seconds: f64, scene: &Node) {
        let dt = 1.0 / 60.0;
        for _ in 0..(seconds / dt).round() as usize {
            shooter.step(dt, scene, 0);
        }
    }

    fn advance(shooter: &mut Shooter, seconds: f64) {
        advance_with(shooter, seconds, &floor());
    }

    #[test]
    fn dropped_ball_settles_without_penetration() {
        let mut shooter = Shooter::new();
        add(&mut shooter, Vec3::new(0.0, 2.0, 0.0), Vec3::ZERO);
        advance(&mut shooter, 3.0);
        let ball = &shooter.balls[0];
        assert!((ball.position.y - BALL_RADIUS).abs() < 0.05, "{ball:?}");
        assert!(ball.velocity.length() < 0.2, "{ball:?}");
        assert!(floor().eval(ball.position) > BALL_RADIUS - 0.02);
    }

    #[test]
    fn sleeping_ball_wakes_when_the_scene_revision_changes() {
        let mut shooter = Shooter::new();
        add(&mut shooter, Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO);
        advance_with(&mut shooter, 3.0, &floor());
        assert!(
            shooter.balls[0].sleep >= SLEEP_TIME,
            "ball did not settle: {:?}",
            shooter.balls[0]
        );
        // The floor is gone in the new revision; the sleeping ball must wake
        // and fall instead of hovering.
        let gone = Node::plane(Vec3::Y, -100.0);
        for _ in 0..60 {
            shooter.step(1.0 / 60.0, &gone, 1);
        }
        assert!(
            shooter.balls[0].position.y < 0.0,
            "sleeping ball ignored the cut: {:?}",
            shooter.balls[0]
        );
    }

    #[test]
    fn downward_ball_bounces() {
        let mut shooter = Shooter::new();
        add(
            &mut shooter,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -5.0, 0.0),
        );
        advance(&mut shooter, 0.15);
        let ball = &shooter.balls[0];
        assert!(ball.velocity.y > 0.0, "{ball:?}");
        assert!(ball.velocity.y < 5.0, "{ball:?}");
    }

    #[test]
    fn fast_ball_does_not_tunnel() {
        let mut shooter = Shooter::new();
        add(
            &mut shooter,
            Vec3::new(0.0, 3.0, 0.0),
            Vec3::new(0.0, -60.0, 0.0),
        );
        advance(&mut shooter, 0.2);
        let ball = &shooter.balls[0];
        assert!(ball.position.y >= BALL_RADIUS - 0.02, "{ball:?}");
        assert!(ball.position.is_finite());
    }

    #[test]
    fn balls_pass_through_each_other() {
        let mut shooter = Shooter::new();
        add(
            &mut shooter,
            Vec3::new(-1.0, BALL_RADIUS, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
        );
        add(
            &mut shooter,
            Vec3::new(1.0, BALL_RADIUS, 0.0),
            Vec3::new(-2.0, 0.0, 0.0),
        );
        advance(&mut shooter, 0.7);
        assert!(shooter.balls[0].position.x > shooter.balls[1].position.x);
    }

    #[test]
    fn fire_recycles_oldest_and_refuses_buried_muzzle() {
        let mut shooter = Shooter::new();
        let scene = floor();
        let sky = Ray::new(Vec3::new(0.0, 2.0, 0.0), -Vec3::Y);
        for _ in 0..MAX_BALLS + 3 {
            assert!(shooter.fire(&sky, &scene));
        }
        assert_eq!(shooter.len(), MAX_BALLS);

        let solid = Node::sphere(100.0);
        let buried = Ray::new(Vec3::ZERO, Vec3::Y);
        assert!(!shooter.fire(&buried, &solid));
    }

    #[test]
    fn smooth_cut_does_not_bounce_before_contact() {
        use sdf_core::{EditList, EditOp};

        let base = Node::translate(
            Vec3::new(0.0, -1.0, 0.0),
            Node::cuboid(Vec3::new(6.0, 1.0, 6.0)),
        );
        let mut list = EditList::from_node(&base).unwrap();
        list.push(
            EditOp::SmoothSubtract { k: 0.8 },
            Node::translate(Vec3::new(0.0, 0.2, 0.0), Node::sphere(1.0)),
        );
        let scene = list.to_node();

        // The conservative field says "inside the collision radius", but the
        // ball's leading point is still outside the surface. It must not bounce
        // until that point reaches the zero set.
        let start = Vec3::new(-1.0, 0.1, -0.1);
        let normal = field_normal(&scene, start, 0.0125);
        let lead = start - normal * BALL_RADIUS;
        assert!(scene.eval(start) < BALL_RADIUS);
        assert!(scene.eval(lead) > 0.0);
        let mut ball = Ball {
            position: start,
            velocity: Vec3::new(0.0, -1.0, 0.0),
            radius: BALL_RADIUS,
            age: 0.0,
            sleep: 0.0,
        };
        let velocity = ball.velocity;
        resolve(&mut ball, &scene);
        assert_eq!(ball.velocity, velocity);
    }

    #[test]
    fn fired_ball_uses_the_scene_field() {
        let mut shooter = Shooter::new();
        let scene = Node::sphere(1.0);
        let ray = Ray::new(Vec3::new(0.0, 3.0, 0.0), -Vec3::Y);
        assert!(shooter.fire(&ray, &scene));
        advance_with(&mut shooter, 2.0, &scene);
        // The ball falls onto the sphere rather than through it.
        assert!(scene.eval(shooter.balls[0].position) > BALL_RADIUS - 0.05);
    }
}
