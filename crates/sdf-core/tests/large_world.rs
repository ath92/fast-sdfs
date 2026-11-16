//! The generated `large_world_2km` world must be deterministic, bounded, and
//! close to the content the scene spec promises.

use sdf_core::Vec3;
use sdf_core::edit::EditOp;
use sdf_core::large_world::{BandCounts, LargeWorld, LargeWorldParams, default_poses};

fn world(seed: u64, density: f64) -> LargeWorld {
    LargeWorld::generate(LargeWorldParams {
        seed,
        density,
        ..LargeWorldParams::default()
    })
}

#[test]
fn generation_is_deterministic() {
    let first = world(0, 1.0);
    let second = world(0, 1.0);
    assert_eq!(first.counts, second.counts);
    assert_eq!(first.edits.fingerprint(), second.edits.fingerprint());

    let other = world(1, 1.0);
    assert_ne!(
        first.edits.fingerprint(),
        other.edits.fingerprint(),
        "a different seed must produce a different world"
    );
}

#[test]
fn counts_match_the_scene_spec() {
    let world = world(0, 1.0);
    let counts: BandCounts = world.counts;

    assert_eq!(counts.ground, 1);
    assert_eq!(counts.total(), world.edits.len());
    assert!(counts.hills >= 24, "hills: {}", counts.hills);
    assert!(counts.caves >= 20, "caves: {}", counts.caves);
    assert!(
        counts.structures >= 300,
        "structures: {}",
        counts.structures
    );
    assert!(counts.thin >= 100, "thin: {}", counts.thin);
    assert!(counts.rocks >= 700, "rocks: {}", counts.rocks);

    // The spec targets ~1500 edits; density 1.0 should not drift far.
    let total = counts.total();
    assert!(
        (1_300..=1_750).contains(&total),
        "expected ~1500 edits, got {total}"
    );
}

#[test]
fn every_edit_is_bounded_and_inside_the_world() {
    let world = world(0, 1.0);
    let world_box = world.aabb();
    assert!(world_box.is_finite());

    for edit in world.edits.edits() {
        assert!(
            edit.aabb.is_finite(),
            "edit {} ({:?}) is unbounded",
            edit.id,
            edit.op
        );
        assert!(
            edit.aabb.max.x <= world_box.max.x + 1.0
                && edit.aabb.min.x >= world_box.min.x - 1.0
                && edit.aabb.max.y <= world_box.max.y + 1.0
                && edit.aabb.min.y >= world_box.min.y - 1.0
                && edit.aabb.max.z <= world_box.max.z + 1.0
                && edit.aabb.min.z >= world_box.min.z - 1.0,
            "edit {} escapes the world bounds",
            edit.id
        );
    }
}

#[test]
fn the_ordered_list_matches_its_folded_form() {
    // The oracle is `EditList::eval`; the folded node is what the current
    // planner and tape compiler consume, so the two must agree even for a
    // thousand-edit world.
    let world = world(0, 0.2);
    let folded = world.edits.to_node();

    let points = [
        Vec3::new(0.0, 100.0, 0.0),
        Vec3::new(0.0, -10.0, 0.0),
        Vec3::new(12.0, 3.0, -25.0),
        Vec3::new(-400.0, 2.0, 300.0),
        Vec3::new(900.0, 60.0, -900.0),
        Vec3::new(60.0, -22.0, -80.0), // inside cavern 0
    ];
    for p in points {
        let list = world.edits.eval(p);
        let tree = folded.eval(p);
        assert!(
            (list - tree).abs() <= 1e-9 * (1.0 + list.abs()),
            "at {p:?}: list {list} vs folded {tree}"
        );
    }
}

#[test]
fn terrain_is_solid_and_sky_is_empty() {
    let world = world(0, 1.0);

    // Deep inside the ground slab.
    assert!(world.edits.eval(Vec3::new(0.0, -20.0, 0.0)) < 0.0);
    assert!(world.edits.eval(Vec3::new(800.0, -40.0, -700.0)) < 0.0);

    // Well above everything: the distance is roughly the height.
    let above = world.edits.eval(Vec3::new(0.0, 200.0, 0.0));
    assert!(above > 50.0, "expected empty sky, got {above}");
}

#[test]
fn committed_poses_are_in_open_air() {
    // Regression: early versions scattered hill domes without keeping the hero
    // region clear, and a dome buried the hero pose. Every ray then started
    // inside rock and hit at t = 0, so the world rendered as a flat wall.
    let world = world(0, 1.0);
    for pose in &world.poses {
        let distance = world.edits.eval(pose.eye);
        assert!(
            distance > 1.0,
            "pose '{}' eye {:?} is inside geometry (distance {distance})",
            pose.name,
            pose.eye
        );
    }
}

#[test]
fn caves_are_hollow() {
    let world = world(0, 1.0);
    // Cavern 0 is a 15 m sphere at its anchor: its centre must be empty.
    let inside = world.edits.eval(world.cavern);
    assert!(
        inside > 5.0,
        "cavern centre should be air, got distance {inside}"
    );
}

#[test]
fn density_scales_scatter_but_not_anchors() {
    let sparse = world(0, 0.25);
    let dense = world(0, 1.0);

    assert!(sparse.counts.rocks < dense.counts.rocks);
    assert!(sparse.counts.structures < dense.counts.structures);
    assert_eq!(sparse.counts.hills, dense.counts.hills);
    assert_eq!(sparse.counts.caves, dense.counts.caves);
    assert_eq!(
        sparse.counts.thin, dense.counts.thin,
        "the thin band is pinned, not density scaled"
    );

    // Poses are world-independent anchors: they must not move.
    assert_eq!(default_poses(), dense.poses);
    assert_eq!(sparse.poses, dense.poses);
}

#[test]
fn ops_used_by_the_world_are_the_documented_ones() {
    let world = world(0, 1.0);
    let mut unions = 0;
    let mut subtracts = 0;
    let mut smooth = 0;
    for edit in world.edits.edits() {
        match edit.op {
            EditOp::Union => unions += 1,
            EditOp::Subtract => subtracts += 1,
            EditOp::SmoothUnion { .. } | EditOp::SmoothSubtract { .. } => smooth += 1,
            other => panic!("world should not use {other:?}"),
        }
    }
    assert!(unions > 0 && subtracts > 0 && smooth > 0);
    assert_eq!(unions + subtracts + smooth, world.edits.len());

    // A smooth op with a zero radius is a hard op that the tape compiler
    // rejects; the generator must never emit one.
    for edit in world.edits.edits() {
        match edit.op {
            EditOp::SmoothUnion { k } | EditOp::SmoothSubtract { k } => {
                assert!(k > 0.0, "edit {} has a zero blend radius", edit.id)
            }
            _ => {}
        }
    }
}

#[test]
fn summary_reports_the_scene_identity() {
    let world = world(0, 1.0);
    let summary = world.summary();
    assert!(summary.starts_with("large_world_2km seed=0 density=1.00"));
    assert!(summary.contains("fingerprint=0x"));
}
