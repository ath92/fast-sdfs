//! `RepeatMod`, `Slab`, and `ScaleExact`: the pieces the Menger example uses.

use sdf_core::{Node, SceneError, Vec3, compile};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn point_in(&mut self, half: f64) -> Vec3 {
        Vec3::new(
            self.next_f64() * 2.0 * half - half,
            self.next_f64() * 2.0 * half - half,
            self.next_f64() * 2.0 * half - half,
        )
    }
}

fn assert_tree_matches_tape(scene: &Node, seed: u64) {
    let tape = compile(scene).expect("compile scene");
    let mut rng = Rng::new(seed);
    for i in 0..500 {
        let p = rng.point_in(2.0);
        let tree = scene.eval(p);
        let baked = tape.eval(p);
        assert!(
            (tree - baked).abs() < 1e-10,
            "point {i}: tree={tree} tape={baked}"
        );
    }
}

#[test]
fn repeat_mod_tiles_periodically() {
    let cell = Vec3::new(0.8, 0.6, 0.5);
    let child = Node::union(vec![
        Node::sphere(0.2),
        Node::translate(Vec3::new(0.15, 0.1, 0.0), Node::sphere(0.1)),
    ]);
    let scene = Node::repeat_mod(cell, child);
    scene.validate().expect("valid periodic repeat");

    let mut rng = Rng::new(7);
    for _ in 0..200 {
        let p = rng.point_in(1.2);
        let base = scene.eval(p);
        for (i, j, k) in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-2, 1, 3), (4, -3, 2)] {
            let shifted = p + cell * Vec3::new(i as f64, j as f64, k as f64);
            let other = scene.eval(shifted);
            assert!(
                (base - other).abs() < 1e-12,
                "tiling broke at {p:?} + ({i},{j},{k}): {base} vs {other}"
            );
        }
    }
}

#[test]
fn repeat_mod_matches_finite_repeat_inside_its_domain() {
    let cell = Vec3::splat(0.7);
    let child = Node::sphere(0.28);
    let periodic = Node::repeat_mod(cell, child.clone());
    let finite = Node::repeat(cell, [3, 3, 3], child);

    let mut rng = Rng::new(11);
    let half_domain = 1.5 * 0.7; // three cells centered on the origin
    for i in 0..500 {
        let p = rng.point_in(half_domain * 0.999);
        let a = periodic.eval(p);
        let b = finite.eval(p);
        assert!((a - b).abs() < 1e-12, "point {i}: periodic={a} finite={b}");
    }
}

#[test]
fn repeat_mod_is_tree_tape_identical_and_infinite() {
    let nested = Node::translate(
        Vec3::new(0.1, -0.2, 0.3),
        Node::rotate_y(
            0.5,
            Node::repeat_mod(
                Vec3::splat(0.5),
                Node::scale_exact(0.5, Node::cuboid(Vec3::splat(0.2))),
            ),
        ),
    );
    assert_tree_matches_tape(&nested, 3);

    assert!(!nested.aabb().is_finite(), "a bare tiling is unbounded");

    let clipped = Node::intersection(vec![Node::cuboid(Vec3::splat(0.9)), nested.clone()]);
    let bounds = clipped.aabb();
    assert!(bounds.is_finite());
    assert!((bounds.max - Vec3::splat(0.9)).length() < 1e-12);
}

#[test]
fn repeat_mod_rejects_bad_cells_and_oversized_children() {
    let child = Node::sphere(0.2);

    assert!(matches!(
        Node::repeat_mod(Vec3::ZERO, child.clone()).validate(),
        Err(SceneError::RepeatCell(_))
    ));
    assert!(matches!(
        Node::repeat_mod(Vec3::new(0.5, -0.5, 0.5), child.clone()).validate(),
        Err(SceneError::RepeatCell(_))
    ));
    // Sphere radius 0.3 does not fit inside ±0.2.
    assert!(matches!(
        Node::repeat_mod(Vec3::splat(0.4), Node::sphere(0.3)).validate(),
        Err(SceneError::RepeatBounds(_))
    ));
}

#[test]
fn slab_is_an_axis_aligned_plane_pair() {
    let slab = Node::slab(1, 0.25);
    slab.validate().expect("valid slab");

    let mut rng = Rng::new(5);
    for _ in 0..200 {
        let p = rng.point_in(3.0);
        assert!((slab.eval(p) - (p.y.abs() - 0.25)).abs() < 1e-15);
    }
    assert_eq!(slab.lipschitz(), 1.0);
    assert_eq!(slab.primitive_count(), 1);

    // Unbounded on the other axes, tight on its own.
    let bounds = slab.aabb();
    assert!(!bounds.is_finite());
    assert!((bounds.max.y - 0.25).abs() < 1e-12);
    assert!((bounds.min.y + 0.25).abs() < 1e-12);

    assert!(matches!(
        Node::slab(3, 0.25).validate(),
        Err(SceneError::SlabAxis(3))
    ));
    assert!(matches!(
        Node::slab(0, 0.0).validate(),
        Err(SceneError::SlabWidth(_))
    ));

    assert_tree_matches_tape(&slab, 9);
    assert_tree_matches_tape(
        &Node::intersection(vec![Node::slab(0, 0.3), Node::slab(2, 0.15)]),
        10,
    );
}

#[test]
fn scale_exact_keeps_world_distances() {
    let child = Node::sphere(0.5);
    let scene = Node::scale_exact(0.25, child.clone());
    scene.validate().expect("valid scale");

    let mut rng = Rng::new(13);
    for _ in 0..200 {
        let p = rng.point_in(2.0);
        let expected = child.eval(p / 0.25) * 0.25;
        assert!((scene.eval(p) - expected).abs() < 1e-15);
    }

    // A 0.5-scale of a 1-Lipschitz child is still 1-Lipschitz in world space,
    // unlike `Node::scale`, which reports 1/|s|.
    assert_eq!(scene.lipschitz(), 1.0);
    assert_eq!(Node::scale(Vec3::splat(0.25), child).lipschitz(), 4.0);

    let bounds = scene.aabb();
    assert!((bounds.max - Vec3::splat(0.125)).length() < 1e-12);

    assert!(matches!(
        Node::scale_exact(0.0, Node::sphere(1.0)).validate(),
        Err(SceneError::ScaleExact(_))
    ));

    assert_tree_matches_tape(&scene, 17);
    assert_tree_matches_tape(
        &Node::translate(
            Vec3::new(0.1, 0.2, -0.3),
            Node::scale_exact(0.5, Node::torus(0.4, 0.1)),
        ),
        19,
    );
}
