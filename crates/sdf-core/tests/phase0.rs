use sdf_core::{Camera, Node, RenderSettings, Vec3, compile, golden_scenes, render, trace_ray};

/// Deterministic PRNG so failures are reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }

    fn point(&mut self, radius: f64) -> Vec3 {
        Vec3::new(
            self.range(-radius, radius),
            self.range(-radius, radius),
            self.range(-radius, radius),
        )
    }
}

fn assert_close(a: f64, b: f64, tol: f64, what: &str) {
    if !a.is_finite() || !b.is_finite() {
        panic!("{what}: non-finite comparison a={a} b={b}");
    }
    let diff = (a - b).abs();
    assert!(diff <= tol, "{what}: a={a} b={b} diff={diff} tol={tol}");
}

/// Check `|grad f| <= scene.lipschitz()` with central differences.
fn assert_gradient_within_bound(name: &str, scene: &Node, rng: &mut Rng, samples: usize) {
    let h = 1e-5;
    let bound = scene.lipschitz();
    assert!(
        bound.is_finite() && bound > 0.0,
        "{name}: invalid Lipschitz bound {bound}"
    );
    for i in 0..samples {
        let p = rng.point(2.5);
        let dx = (scene.eval(p + Vec3::X * h) - scene.eval(p - Vec3::X * h)) / (2.0 * h);
        let dy = (scene.eval(p + Vec3::Y * h) - scene.eval(p - Vec3::Y * h)) / (2.0 * h);
        let dz = (scene.eval(p + Vec3::Z * h) - scene.eval(p - Vec3::Z * h)) / (2.0 * h);
        let grad = Vec3::new(dx, dy, dz).length();
        assert!(
            grad <= bound + 1e-3,
            "{name} sample {i}: |grad|={grad} exceeds bound {bound} at {p:?}"
        );
    }
}

fn sample_scenes() -> Vec<(&'static str, Node)> {
    vec![
        ("sphere", Node::sphere(1.0)),
        ("box", Node::rounded_box(Vec3::new(0.9, 0.6, 0.4), 0.08)),
        ("cylinder", Node::cylinder(0.6, 0.9)),
        ("torus", Node::rotate_x(0.7, Node::torus(0.9, 0.25))),
        (
            "csg",
            Node::difference(
                Node::union(vec![
                    Node::sphere(0.9),
                    Node::translate(
                        Vec3::new(1.0, 0.0, 0.0),
                        Node::rounded_box(Vec3::new(0.6, 0.5, 0.5), 0.1),
                    ),
                ]),
                Node::translate(
                    Vec3::new(0.4, 0.0, 0.0),
                    Node::rotate_z(0.5, Node::cylinder(0.3, 2.0)),
                ),
            ),
        ),
        (
            "smooth",
            Node::smooth_union(
                Node::smooth_union(
                    Node::translate(Vec3::new(-0.6, 0.0, 0.0), Node::sphere(0.6)),
                    Node::sphere(0.7),
                    0.3,
                ),
                Node::translate(Vec3::new(0.8, 0.1, 0.0), Node::sphere(0.5)),
                0.3,
            ),
        ),
        (
            "shell_offset",
            Node::shell(Node::offset(Node::sphere(0.9), 0.05), 0.08),
        ),
        (
            "nonuniform",
            Node::scale(
                Vec3::new(1.6, 0.7, 1.1),
                Node::rotate_y(0.4, Node::torus(0.8, 0.2)),
            ),
        ),
        (
            "nested",
            Node::translate(
                Vec3::new(0.2, -0.1, 0.0),
                Node::rotate_x(
                    0.3,
                    Node::scale(Vec3::new(1.2, 0.9, 1.0), Node::sphere(0.8)),
                ),
            ),
        ),
    ]
}

#[test]
fn primitive_known_values() {
    let sphere = Node::sphere(1.0);
    assert_close(sphere.eval(Vec3::ZERO), -1.0, 1e-12, "sphere center");
    assert_close(sphere.eval(Vec3::X), 0.0, 1e-12, "sphere surface");
    assert_close(
        sphere.eval(Vec3::new(2.0, 0.0, 0.0)),
        1.0,
        1e-12,
        "sphere outside",
    );

    let cuboid = Node::cuboid(Vec3::ONE);
    assert_close(cuboid.eval(Vec3::ZERO), -1.0, 1e-12, "box center");
    assert_close(
        cuboid.eval(Vec3::new(1.0, 0.0, 0.0)),
        0.0,
        1e-12,
        "box surface",
    );
    assert_close(
        cuboid.eval(Vec3::new(1.5, 0.0, 0.0)),
        0.5,
        1e-12,
        "box outside",
    );

    let cylinder = Node::cylinder(1.0, 1.0);
    assert_close(cylinder.eval(Vec3::ZERO), -1.0, 1e-12, "cylinder center");
    assert_close(cylinder.eval(Vec3::X), 0.0, 1e-12, "cylinder side");
    assert_close(
        cylinder.eval(Vec3::new(0.0, 2.0, 0.0)),
        1.0,
        1e-12,
        "cylinder cap",
    );

    let torus = Node::torus(1.0, 0.25);
    assert_close(torus.eval(Vec3::X), -0.25, 1e-12, "torus tube");
    assert_close(torus.eval(Vec3::ZERO), 0.75, 1e-12, "torus hole");

    let plane = Node::plane(Vec3::Y, 0.0);
    assert_close(plane.eval(Vec3::new(0.0, 1.0, 0.0)), 1.0, 1e-12, "plane");
}

#[test]
fn tape_matches_tree_for_sample_scenes() {
    let mut rng = Rng::new(0xC0FFEE);
    for (name, scene) in sample_scenes() {
        let tape = compile(&scene).expect("scene compiles");
        tape.validate().expect("tape validates");
        for i in 0..2000 {
            let p = rng.point(3.0);
            assert_close(
                tape.eval(p),
                scene.eval(p),
                1e-9,
                &format!("{name} point {i}"),
            );
        }
    }
}

#[test]
fn tape_register_reuse_is_reasonable() {
    let scene = Node::difference(
        Node::union(vec![
            Node::sphere(0.9),
            Node::translate(Vec3::X, Node::cuboid(Vec3::splat(0.5))),
        ]),
        Node::cylinder(0.3, 2.0),
    );
    let tape = compile(&scene).expect("compiles");
    assert!(
        tape.register_count() <= 96,
        "register reuse regressed: {} registers for {} instructions",
        tape.register_count(),
        tape.instruction_count()
    );
    assert!(tape.instruction_count() > tape.register_count() as usize);
}

#[test]
fn transform_matches_matrix_inverse() {
    let mut rng = Rng::new(7);
    let transform = sdf_core::Transform::from_trs(
        Vec3::new(0.3, -0.2, 0.5),
        sdf_core::Quat::from_rotation_z(0.7),
        Vec3::new(1.4, 0.8, 1.1),
    );
    let scene = Node::transform(transform, Node::torus(0.8, 0.2));
    let tape = compile(&scene).expect("compiles");
    let inv = transform.to_mat4().inverse();

    for _ in 0..500 {
        let p = rng.point(2.0);
        let local_matrix = inv.transform_point3(p);
        let local_manual = transform.world_to_local_point(p);
        assert_close(local_matrix.x, local_manual.x, 1e-12, "local x");
        assert_close(local_matrix.y, local_manual.y, 1e-12, "local y");
        assert_close(local_matrix.z, local_manual.z, 1e-12, "local z");
        assert_close(tape.eval(p), scene.eval(p), 1e-9, "transformed tape");
    }
}

#[test]
fn aabb_contains_traced_hits() {
    let camera = Camera::default();
    let settings = RenderSettings {
        width: 96,
        height: 72,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 50.0,
    };

    for (name, scene) in sample_scenes() {
        let tape = compile(&scene).expect("compiles");
        // Hits are reported when |d| < epsilon, so allow that much slack.
        let aabb = scene.aabb().expand(settings.epsilon * 4.0);
        let step_scale = 1.0 / scene.lipschitz().max(1.0);
        let aspect = settings.width as f64 / settings.height as f64;
        let mut hits = 0;
        for y in 0..settings.height {
            for x in 0..settings.width {
                let u = (x as f64 + 0.5) / settings.width as f64;
                let v = (y as f64 + 0.5) / settings.height as f64;
                let ray = camera.ray(u, v, aspect);
                if let Some(hit) = trace_ray(&tape, ray, &settings, step_scale) {
                    hits += 1;
                    assert!(
                        aabb.contains(hit.point),
                        "{name}: hit {:?} outside AABB {:?}",
                        hit.point,
                        aabb
                    );
                }
            }
        }
        assert!(hits > 0, "{name}: expected at least one hit");
    }
}

#[test]
fn render_sphere_produces_image_and_ppm() {
    let scene = Node::sphere(1.0);
    let camera = Camera::default();
    let settings = RenderSettings {
        width: 64,
        height: 48,
        max_steps: 128,
        epsilon: 1e-4,
        max_distance: 50.0,
    };

    let result = render(&scene, &camera, &settings).expect("render succeeds");
    assert_eq!(result.image.width, 64);
    assert_eq!(result.image.height, 48);
    assert_eq!(result.image.pixels.len(), 64 * 48 * 3);
    assert!(result.stats.hits > 0);
    assert!(result.stats.rays == 64 * 48);

    // The center pixel should be on the sphere, not background.
    let center = result.image.pixel(32, 24);
    assert_ne!(center, [0, 0, 0]);

    let ppm = result.image.to_ppm();
    assert!(ppm.starts_with(b"P6\n64 48\n255\n"));
    assert_eq!(ppm.len(), "P6\n64 48\n255\n".len() + 64 * 48 * 3);
}

#[test]
fn trace_sphere_hit_and_normal() {
    let scene = Node::sphere(1.0);
    let tape = compile(&scene).expect("compiles");
    let settings = RenderSettings::default();
    let ray = sdf_core::Ray::new(Vec3::new(0.0, 0.0, 3.0), -Vec3::Z);
    let hit = trace_ray(&tape, ray, &settings, 1.0).expect("ray hits sphere");
    assert!((hit.t - 2.0).abs() < 1e-3, "hit t = {}", hit.t);
    assert!(hit.normal.dot(Vec3::Z) > 0.99, "normal = {:?}", hit.normal);
}

#[test]
fn invalid_scenes_are_rejected() {
    assert!(Node::sphere(-1.0).validate().is_err());
    assert!(Node::sphere(f64::NAN).validate().is_err());
    assert!(Node::cuboid(Vec3::new(1.0, 0.0, 1.0)).validate().is_err());
    assert!(Node::union(Vec::<Node>::new()).validate().is_err());
    assert!(
        Node::smooth_union(Node::sphere(1.0), Node::sphere(1.0), 0.0)
            .validate()
            .is_err()
    );
    assert!(
        Node::scale(Vec3::new(1.0, 0.0, 1.0), Node::sphere(1.0))
            .validate()
            .is_err()
    );
    assert!(compile(&Node::sphere(-1.0)).is_err());
}

#[test]
fn lipschitz_bound_holds_for_hard_csg() {
    let mut rng = Rng::new(0xABCDEF);
    let scenes = [
        Node::difference(Node::sphere(1.0), Node::cuboid(Vec3::splat(0.8))),
        Node::intersection(vec![Node::sphere(1.0), Node::cuboid(Vec3::splat(0.8))]),
        Node::union(vec![
            Node::sphere(0.8),
            Node::translate(Vec3::X, Node::torus(0.6, 0.2)),
        ]),
        Node::scale(Vec3::new(1.5, 0.8, 1.2), Node::sphere(0.7)),
    ];

    for (i, scene) in scenes.iter().enumerate() {
        assert_gradient_within_bound(&format!("hard_csg_{i}"), scene, &mut rng, 2000);
    }
}

#[test]
fn lipschitz_bound_holds_for_scaled_scenes() {
    // The transform evaluates the child at `p / s`, so scaling *down* divides
    // local coordinates and raises the world-space gradient. The bound must use
    // `1 / min(|s|)`, not `max(|s|)`.
    let uniform_down = Node::scale(Vec3::splat(0.5), Node::sphere(1.0));
    let uniform_up = Node::scale(Vec3::splat(2.0), Node::sphere(1.0));
    let mixed = Node::scale(Vec3::new(1.9, 0.5, 1.0), Node::sphere(1.0));
    let nested = Node::scale(
        Vec3::splat(0.5),
        Node::scale(Vec3::splat(0.5), Node::sphere(1.0)),
    );

    assert_close(uniform_down.lipschitz(), 2.0, 1e-12, "uniform downscale");
    assert_close(uniform_up.lipschitz(), 0.5, 1e-12, "uniform upscale");
    assert_close(mixed.lipschitz(), 2.0, 1e-12, "mixed scale");
    assert_close(nested.lipschitz(), 4.0, 1e-12, "nested downscale");

    let scaled_rings = golden_scenes()
        .into_iter()
        .find_map(|(name, scene)| (name == "scaled_rings").then_some(scene))
        .expect("scaled_rings golden scene");
    // The flat ring is scaled to 0.5 on one axis, so its true bound is 2.0.
    assert_close(scaled_rings.lipschitz(), 2.0, 1e-12, "scaled_rings");

    let mut rng = Rng::new(0x5CA1ED);
    for (name, scene) in [
        ("uniform_down", &uniform_down),
        ("uniform_up", &uniform_up),
        ("mixed", &mixed),
        ("nested", &nested),
        ("scaled_rings", &scaled_rings),
    ] {
        assert_gradient_within_bound(name, scene, &mut rng, 5000);
    }
}

#[test]
fn downscaled_sphere_is_not_skipped() {
    let scene = Node::scale(Vec3::splat(0.5), Node::sphere(1.0));
    let tape = compile(&scene).expect("compiles");
    let settings = RenderSettings {
        width: 1,
        height: 1,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 50.0,
    };
    let step_scale = 1.0 / scene.lipschitz().max(1.0);
    let ray = sdf_core::Ray::new(Vec3::new(0.0, 0.0, 2.0), -Vec3::Z);
    let hit = trace_ray(&tape, ray, &settings, step_scale).expect("downscaled sphere must be hit");
    assert!((hit.t - 1.5).abs() < 1e-3, "hit t = {}", hit.t);
    assert!(
        (hit.point.z - 0.5).abs() < 1e-3,
        "hit point = {:?}",
        hit.point
    );
}

fn random_scene(rng: &mut Rng, depth: usize) -> Node {
    if depth == 0 {
        return match rng.next_u64() % 5 {
            0 => Node::sphere(rng.range(0.3, 1.0)),
            1 => Node::rounded_box(
                Vec3::new(
                    rng.range(0.2, 0.9),
                    rng.range(0.2, 0.9),
                    rng.range(0.2, 0.9),
                ),
                rng.range(0.0, 0.15),
            ),
            2 => Node::cylinder(rng.range(0.2, 0.8), rng.range(0.3, 1.0)),
            3 => Node::torus(rng.range(0.5, 1.0), rng.range(0.1, 0.3)),
            _ => Node::cuboid(Vec3::new(
                rng.range(0.2, 0.8),
                rng.range(0.2, 0.8),
                rng.range(0.2, 0.8),
            )),
        };
    }

    let a = random_scene(rng, depth - 1);
    let b = random_scene(rng, depth - 1);
    match rng.next_u64() % 5 {
        0 => Node::union(vec![a, b]),
        1 => Node::difference(a, b),
        2 => Node::smooth_union(a, b, rng.range(0.05, 0.4)),
        3 => Node::translate(
            Vec3::new(
                rng.range(-0.8, 0.8),
                rng.range(-0.8, 0.8),
                rng.range(-0.8, 0.8),
            ),
            a,
        ),
        _ => Node::rotate_z(rng.range(-1.0, 1.0), a),
    }
}

#[test]
fn fuzz_random_csg_trees_match_tape() {
    let mut rng = Rng::new(0x5EED);
    for scene_index in 0..80 {
        let scene = random_scene(&mut rng, 3);
        if scene.validate().is_err() {
            continue;
        }
        let tape = compile(&scene).expect("random scene compiles");
        for point_index in 0..120 {
            let p = rng.point(3.0);
            assert_close(
                tape.eval(p),
                scene.eval(p),
                1e-8,
                &format!("fuzz scene {scene_index} point {point_index}"),
            );
        }
    }
}
