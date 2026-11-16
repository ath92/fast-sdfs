//! Flattening an authoring graph into an ordered edit list must not change the
//! field.
//!
//! Two independent properties are checked:
//!
//! 1. `EditList::from_node(scene).eval(p) == scene.eval(p)` at a deterministic
//!    stratified sample, for every golden scene that flattens; and
//! 2. `EditList::to_node` (the inverse direction) reproduces the list's field,
//!    so the folded graph can be handed to the tape compiler or the planner.
//!
//! Scenes that cannot be an ordered list — unbounded periodic geometry unioned
//! into the world — must be rejected, not silently clipped. The rejected set is
//! pinned in `UNBOUNDED_GOLDENS` so a new scene cannot join it by accident.

use sdf_core::edit::{EditError, EditList, EditOp};
use sdf_core::golden_scenes;
use sdf_core::{Aabb, Node, Vec3};

/// Golden scenes whose flattened form has no finite bounds, because unbounded
/// periodic geometry is unioned into the scene rather than intersected. All 24
/// goldens are currently bounded — their repeats are finite `Node::Repeat`
/// grids or are clipped by an intersection — so this is empty. A new scene that
/// only works with an infinite box must be listed here with a reason.
const UNBOUNDED_GOLDENS: &[&str] = &[];

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
}

/// 16³ stratified points with jitter across `bounds`, grown by 10% so the
/// sample covers just-outside space too.
fn sample_points(bounds: Aabb, seed: u64) -> Vec<Vec3> {
    let mut state = seed | 1;
    let grown = bounds.expand(bounds.size().max_element() * 0.1);
    let mut points = Vec::with_capacity(4096);
    for z in 0..16 {
        for y in 0..16 {
            for x in 0..16 {
                let jitter = |state: &mut u64| unit(state) - 0.5;
                let fx = (x as f64 + 0.5 + jitter(&mut state)) / 16.0;
                let fy = (y as f64 + 0.5 + jitter(&mut state)) / 16.0;
                let fz = (z as f64 + 0.5 + jitter(&mut state)) / 16.0;
                points.push(grown.min + grown.size() * Vec3::new(fx, fy, fz));
            }
        }
    }
    points
}

fn tolerance(expected: f64) -> f64 {
    1e-9 * (1.0 + expected.abs())
}

#[test]
fn flattening_preserves_the_field() {
    let scenes = golden_scenes();
    let mut unbounded = Vec::new();
    let mut checked = 0;

    for (name, scene) in &scenes {
        let list = match EditList::from_node(scene) {
            Ok(list) => list,
            Err(EditError::UnboundedEdit { .. }) => {
                unbounded.push(*name);
                continue;
            }
            Err(error) => panic!("'{name}' failed to flatten: {error}"),
        };
        checked += 1;

        let bounds = scene.aabb();
        assert!(bounds.is_finite(), "'{name}' has finite bounds but did not");
        let points = sample_points(bounds, 0x5EED_1234);

        for p in points {
            let expected = scene.eval(p);
            let actual = list.eval(p);
            assert!(
                (actual - expected).abs() <= tolerance(expected),
                "'{name}' at {p:?}: list eval {actual} != tree eval {expected}"
            );
        }
    }

    assert!(checked > 0, "no golden scene flattened");
    assert_eq!(
        unbounded, UNBOUNDED_GOLDENS,
        "the set of scenes that cannot be an ordered edit list changed; either bound the new \
         scene with a finite box or add it to UNBOUNDED_GOLDENS with a reason"
    );
}

#[test]
fn folding_the_list_back_reproduces_the_field() {
    for (name, scene) in &golden_scenes() {
        let Ok(list) = EditList::from_node(scene) else {
            continue;
        };
        let folded = list.to_node();
        let bounds = scene.aabb();
        let points = sample_points(bounds, 0xF01D_5678);

        for p in points {
            let expected = list.eval(p);
            let actual = folded.eval(p);
            assert!(
                (actual - expected).abs() <= tolerance(expected),
                "'{name}' at {p:?}: folded eval {actual} != list eval {expected}"
            );
        }
    }
}

#[test]
fn a_nested_difference_stays_one_edit() {
    // `union(a, b - c)` must not decompose: `min(a, max(b, -c))` is not a
    // sequence of folds over `a`, `b` and `c`.
    let a = Node::sphere(1.0);
    let b = Node::cuboid(Vec3::splat(0.8));
    let c = Node::sphere(0.4);
    let scene = Node::union(vec![a, Node::difference(b, c.clone())]);

    let list = EditList::from_node(&scene).expect("flatten");
    assert_eq!(list.len(), 2);
    assert_eq!(list.edits()[0].op, EditOp::Union);
    assert_eq!(list.edits()[1].op, EditOp::Union);

    // The difference is inside the second edit, not split across the list.
    let points = sample_points(scene.aabb(), 7);
    for p in points {
        let expected = scene.eval(p);
        assert!((list.eval(p) - expected).abs() <= tolerance(expected));
    }
}

#[test]
fn a_difference_spine_decomposes() {
    // `(a - b) - c` is a genuine sequence and must flatten to three edits.
    let scene = Node::difference(
        Node::difference(Node::cuboid(Vec3::splat(1.0)), Node::sphere(0.6)),
        Node::translate(Vec3::new(0.7, 0.7, 0.7), Node::sphere(0.35)),
    );
    let list = EditList::from_node(&scene).expect("flatten");

    assert_eq!(list.len(), 3);
    assert_eq!(list.edits()[0].op, EditOp::Union);
    assert_eq!(list.edits()[1].op, EditOp::Subtract);
    assert_eq!(list.edits()[2].op, EditOp::Subtract);

    let points = sample_points(scene.aabb(), 11);
    for p in points {
        let expected = scene.eval(p);
        assert!((list.eval(p) - expected).abs() <= tolerance(expected));
    }
}

#[test]
fn a_subtracted_union_decomposes_by_distributivity() {
    // `a - (b ∪ c)` == `(a - b) - c`, so the union spreads over the subtracts.
    let scene = Node::difference(
        Node::cuboid(Vec3::splat(1.0)),
        Node::union(vec![
            Node::sphere(0.5),
            Node::translate(Vec3::new(0.6, 0.0, 0.0), Node::sphere(0.4)),
        ]),
    );
    let list = EditList::from_node(&scene).expect("flatten");

    assert_eq!(list.len(), 3);
    assert!(
        list.edits()[1..]
            .iter()
            .all(|edit| edit.op == EditOp::Subtract)
    );

    let points = sample_points(scene.aabb(), 13);
    for p in points {
        let expected = scene.eval(p);
        assert!((list.eval(p) - expected).abs() <= tolerance(expected));
    }
}

#[test]
fn a_top_level_intersection_decomposes() {
    let scene = Node::intersection(vec![
        Node::sphere(1.0),
        Node::cuboid(Vec3::splat(0.7)),
        Node::translate(Vec3::new(0.0, 0.0, 0.2), Node::sphere(1.2)),
    ]);
    let list = EditList::from_node(&scene).expect("flatten");

    assert_eq!(list.len(), 3);
    assert_eq!(list.edits()[1].op, EditOp::Intersect);
    assert_eq!(list.edits()[2].op, EditOp::Intersect);

    let points = sample_points(scene.aabb(), 17);
    for p in points {
        let expected = scene.eval(p);
        assert!((list.eval(p) - expected).abs() <= tolerance(expected));
    }
}

#[test]
fn smooth_edits_keep_their_blend_radius_and_bounds() {
    let scene = Node::smooth_union(Node::sphere(0.5), Node::sphere(0.5), 0.3);
    let list = EditList::from_node(&scene).expect("flatten");

    assert_eq!(list.len(), 2);
    assert_eq!(list.edits()[1].op, EditOp::SmoothUnion { k: 0.3 });
    assert_eq!(list.edits()[1].op.blend(), 0.3);

    // A blend radius expands the edit's influence beyond the raw primitive.
    let raw = Node::sphere(0.5).aabb();
    let blended = list.edits()[1].aabb;
    assert!(blended.size().x > raw.size().x);
    assert!(blended.max.x <= raw.max.x + 0.31);
}

#[test]
fn unbounded_geometry_is_rejected() {
    let tiled = Node::repeat_mod(Vec3::splat(1.0), Node::sphere(0.4));
    let error = EditList::from_node(&tiled).expect_err("unbounded repeat must be rejected");
    assert!(matches!(error, EditError::UnboundedEdit { .. }));

    // Intersected with a finite box, the same geometry is usable: the edit's
    // influence cannot leave the box.
    let bounded = Node::intersection(vec![Node::cuboid(Vec3::splat(2.0)), tiled]);
    let list = EditList::from_node(&bounded).expect("bounded repeat flattens");
    assert!(list.aabb().is_finite());
    assert!(list.edits().iter().all(|edit| edit.aabb.is_finite()));
}

#[test]
fn fingerprint_tracks_structure_not_whitespace() {
    let scene = || {
        Node::difference(
            Node::cuboid(Vec3::splat(1.0)),
            Node::translate(Vec3::new(0.3, 0.2, 0.1), Node::sphere(0.4)),
        )
    };
    let first = EditList::from_node(&scene()).unwrap().fingerprint();
    let second = EditList::from_node(&scene()).unwrap().fingerprint();
    assert_eq!(first, second, "identical scenes must fingerprint equally");

    let moved = Node::difference(
        Node::cuboid(Vec3::splat(1.0)),
        Node::translate(Vec3::new(0.4, 0.2, 0.1), Node::sphere(0.4)),
    );
    assert_ne!(
        first,
        EditList::from_node(&moved).unwrap().fingerprint(),
        "moving an edit must change the fingerprint"
    );
}
