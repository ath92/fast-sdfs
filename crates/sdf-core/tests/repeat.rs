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

    fn point(&mut self) -> Vec3 {
        Vec3::new(
            self.next_f64() * 5.0 - 2.5,
            self.next_f64() * 5.0 - 2.5,
            self.next_f64() * 5.0 - 2.5,
        )
    }
}

fn unrolled(cell: Vec3, count: [u32; 3], child: &Node) -> Node {
    let mut copies = Vec::with_capacity((count[0] * count[1] * count[2]) as usize);
    for x in 0..count[0] {
        for y in 0..count[1] {
            for z in 0..count[2] {
                let offset = Vec3::new(
                    (x as f64 - (count[0] as f64 - 1.0) * 0.5) * cell.x,
                    (y as f64 - (count[1] as f64 - 1.0) * 0.5) * cell.y,
                    (z as f64 - (count[2] as f64 - 1.0) * 0.5) * cell.z,
                );
                copies.push(Node::translate(offset, child.clone()));
            }
        }
    }
    Node::union(copies)
}

fn assert_tree_matches_tape(scene: &Node, seed: u64) {
    let tape = compile(scene).expect("compile repeat scene");
    let mut rng = Rng::new(seed);
    for i in 0..1000 {
        let p = rng.point();
        let tree = scene.eval(p);
        let baked = tape.eval(p);
        assert!(
            (tree - baked).abs() < 1e-10,
            "point {i}: tree={tree} tape={baked}"
        );
    }
}

#[test]
fn repeat_matches_unrolled_grid() {
    let cell = Vec3::splat(0.6);
    let count = [3, 3, 3];
    let child = Node::sphere(0.25);
    let repeated = Node::repeat(cell, count, child.clone());
    let manual = unrolled(cell, count, &child);

    assert_eq!(repeated.primitive_count(), 27);
    assert_eq!(repeated.node_count(), 2);
    assert_eq!(repeated.lipschitz(), 1.0);

    let a = repeated.aabb();
    let b = manual.aabb();
    assert!((a.min - b.min).length() < 1e-12, "min: {a:?} vs {b:?}");
    assert!((a.max - b.max).length() < 1e-12, "max: {a:?} vs {b:?}");

    let mut rng = Rng::new(0x5eed);
    for i in 0..1000 {
        let p = rng.point();
        let expect = manual.eval(p);
        let actual = repeated.eval(p);
        assert!(
            (expect - actual).abs() < 1e-12,
            "point {i}: manual={expect} repeat={actual}"
        );
    }
}

#[test]
fn repeat_survives_transforms_unions_and_nesting() {
    let transformed = Node::translate(
        Vec3::new(0.2, -0.1, 0.3),
        Node::rotate_y(
            0.4,
            Node::repeat(Vec3::splat(0.7), [3, 3, 3], Node::sphere(0.3)),
        ),
    );
    assert_tree_matches_tape(&transformed, 1);

    let union_child = Node::union(vec![
        Node::sphere(0.1),
        Node::translate(Vec3::new(0.2, 0.0, 0.0), Node::sphere(0.1)),
    ]);
    let repeated_union = Node::repeat(Vec3::splat(0.8), [3, 3, 1], union_child);
    assert_tree_matches_tape(&repeated_union, 2);

    let inner = Node::repeat(Vec3::splat(0.35), [2, 1, 1], Node::sphere(0.1));
    let nested = Node::repeat(Vec3::splat(0.7), [3, 3, 1], inner);
    assert_tree_matches_tape(&nested, 3);
}

#[test]
fn invalid_repeats_are_rejected() {
    let child = Node::sphere(0.2);

    assert!(matches!(
        Node::repeat(Vec3::ZERO, [2, 2, 2], child.clone()).validate(),
        Err(SceneError::RepeatCell(_))
    ));
    assert!(matches!(
        Node::repeat(Vec3::splat(0.6), [0, 2, 2], child.clone()).validate(),
        Err(SceneError::RepeatCount(_))
    ));
    assert!(matches!(
        Node::repeat(Vec3::splat(0.4), [2, 2, 2], Node::sphere(0.3)).validate(),
        Err(SceneError::RepeatBounds(_))
    ));
}
