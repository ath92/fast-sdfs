//! The edit index must answer "which edits can touch this box?" exactly: every
//! overlapping edit present, nothing missed, ascending id order.
//!
//! A missed edit is a hole in the baked surface, so the central test is a
//! brute-force comparison over the generated world: for many query boxes, the
//! tree's answer must equal a linear scan of every edit's box.

use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{Aabb, EditIndex, Vec3};

fn world() -> LargeWorld {
    LargeWorld::generate(LargeWorldParams::default())
}

fn brute_force(world: &LargeWorld, query: &Aabb) -> Vec<u32> {
    world
        .edits
        .edits()
        .iter()
        .filter(|edit| edit.aabb.intersects(query))
        .map(|edit| edit.id)
        .collect()
}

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

#[test]
fn queries_match_a_linear_scan() {
    let world = world();
    let index = EditIndex::build(&world.edits);
    let mut state = 0xC0FF_EE12u64;

    for _ in 0..400 {
        // Boxes from 1 m to 500 m across, scattered over the world.
        let size = 1.0 + unit(&mut state).powi(3) * 500.0;
        let centre = Vec3::new(
            (unit(&mut state) - 0.5) * 2200.0,
            (unit(&mut state) - 0.5) * 160.0,
            (unit(&mut state) - 0.5) * 2200.0,
        );
        let query = Aabb::from_center_half(centre, Vec3::splat(size * 0.5));

        let expected = brute_force(&world, &query);
        let actual = index.candidates(&query);
        assert_eq!(
            actual,
            expected,
            "query {query:?} disagreed: {} from the tree, {} from a scan",
            actual.len(),
            expected.len()
        );
    }
}

#[test]
fn results_are_ascending_without_sorting() {
    let world = world();
    let index = EditIndex::build(&world.edits);
    let mut state = 7u64;

    for _ in 0..200 {
        let centre = Vec3::new(
            (unit(&mut state) - 0.5) * 2000.0,
            unit(&mut state) * 100.0 - 40.0,
            (unit(&mut state) - 0.5) * 2000.0,
        );
        let query = Aabb::from_center_half(centre, Vec3::splat(20.0 + unit(&mut state) * 200.0));
        let ids = index.candidates(&query);
        assert!(
            ids.windows(2).all(|pair| pair[0] < pair[1]),
            "candidates must be strictly ascending: {ids:?}"
        );
    }
}

#[test]
fn a_box_around_the_whole_world_selects_every_edit() {
    let world = world();
    let index = EditIndex::build(&world.edits);
    assert_eq!(index.candidates(&world.aabb()).len(), world.edits.len());
    assert_eq!(
        index.candidates(&world.aabb()),
        (0..world.edits.len() as u32).collect::<Vec<_>>()
    );
}

#[test]
fn an_empty_query_selects_nothing() {
    let world = world();
    let index = EditIndex::build(&world.edits);
    let far = Aabb::from_center_half(Vec3::splat(100_000.0), Vec3::splat(5.0));
    assert!(index.candidates(&far).is_empty());
    // An empty box never intersects anything.
    assert!(index.candidates(&Aabb::empty()).is_empty());
}

#[test]
fn a_brick_sized_query_stays_short() {
    // The active-list promise: a 4 m brick in the hero region should see a small
    // handful of edits, not a thousand.
    let world = world();
    let index = EditIndex::build(&world.edits);
    let mut widest = 0;

    for i in -25..25 {
        for j in -25..25 {
            let centre = Vec3::new(i as f64 * 4.0, 2.0, j as f64 * 4.0);
            let query = Aabb::from_center_half(centre, Vec3::splat(2.5));
            let ids = index.candidates(&query);
            widest = widest.max(ids.len());
            assert!(
                ids.len() <= 40,
                "a 5 m box near the hero region saw {} edits",
                ids.len()
            );
        }
    }
    assert!(widest > 0, "the hero region should contain geometry");
}

#[test]
fn tree_shape_is_sane() {
    let world = world();
    assert!(world.edits.len() > 1000);
    let index = EditIndex::build(&world.edits);
    let stats = index.stats();

    assert!(stats.leaf_max <= 4, "leaves hold at most 4 edits");
    assert!(stats.leaves * 4 >= world.edits.len());
    assert!(
        stats.depth <= 16,
        "1500 edits with 4-edit leaves should need ~9 levels, got {}",
        stats.depth
    );
    assert_eq!(stats.nodes, 2 * stats.leaves - 1);
}

#[test]
fn an_empty_list_builds_an_empty_index() {
    let list = sdf_core::EditList::default();
    let index = EditIndex::build(&list);
    assert!(index.is_empty());
    assert!(
        index
            .candidates(&Aabb::from_center_half(Vec3::ZERO, Vec3::splat(1.0)))
            .is_empty()
    );
}

#[test]
fn a_single_edit_is_answerable() {
    let list = sdf_core::EditList::new(sdf_core::Node::sphere(1.0));
    let index = EditIndex::build(&list);
    assert_eq!(index.stats().leaves, 1);
    assert_eq!(
        index.candidates(&Aabb::from_center_half(Vec3::ZERO, Vec3::splat(2.0))),
        vec![0]
    );
    assert!(
        index
            .candidates(&Aabb::from_center_half(Vec3::splat(50.0), Vec3::splat(1.0)))
            .is_empty()
    );
}
