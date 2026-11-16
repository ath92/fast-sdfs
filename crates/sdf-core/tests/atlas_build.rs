//! Building a brickmap into an explicit atlas pool.
//!
//! The pool is the capacity gate PLAN §5.2 asks for: a build either fits and
//! claims its slots, or fails with a diagnostic and claims nothing. These tests
//! pin both halves, plus the churn case that matters for dynamic edits — reclaim
//! a slot through the retire list, then build again into the same pool.

use sdf_core::brickmap::{
    BRICK_GRID, BrickmapDomain, BrickmapError, build_brickmap_in_atlas, build_brickmap_in_domain,
    plan_bricks_in_atlas,
};
use sdf_core::{Node, SlotAllocator, slots_for_atlas_side};

fn small_domain() -> BrickmapDomain {
    // 64 bricks of 0.25 m: a 16 m box around a 1 m sphere.
    BrickmapDomain::new(
        sdf_core::Vec3::splat(-8.0),
        BRICK_GRID,
        16.0 / f64::from(BRICK_GRID),
    )
    .expect("domain")
}

fn sphere() -> Node {
    Node::sphere(1.0)
}

#[test]
fn a_build_claims_exactly_the_slots_it_uses() {
    let mut atlas = SlotAllocator::for_atlas_side(512);
    assert_eq!(atlas.capacity(), slots_for_atlas_side(512));

    let build = build_brickmap_in_atlas(&sphere(), small_domain(), &mut atlas).expect("build");
    let bricks = build.plan.slots();
    assert!(bricks > 0);

    assert_eq!(atlas.in_use(), bricks);
    assert_eq!(atlas.retired(), 0);
    assert!(!atlas.is_pristine());
    let stats = atlas.stats();
    assert_eq!(stats.occupancy(), bricks as f64 / 262_144.0);
    assert_eq!(stats.used_bytes(), bricks as u64 * 512);
}

#[test]
fn a_full_atlas_fails_without_claiming_anything() {
    // A pool smaller than the brick count forces the failure path.
    let probe = build_brickmap_in_domain(&sphere(), small_domain()).expect("probe build");
    let needed = probe.plan.slots();
    let mut atlas = SlotAllocator::new(needed - 1);

    let error = build_brickmap_in_atlas(&sphere(), small_domain(), &mut atlas)
        .expect_err("atlas too small");
    match error {
        BrickmapError::AtlasFull { bricks, capacity } => {
            assert_eq!(bricks, needed);
            assert_eq!(capacity, needed - 1);
        }
        other => panic!("expected AtlasFull, got {other}"),
    }

    assert_eq!(atlas.in_use(), 0, "a failed build must not claim slots");
    assert!(atlas.is_pristine());
    assert_eq!(atlas.available(), needed - 1);
}

#[test]
fn a_reused_pool_is_rejected_rather_than_mis_placed() {
    let mut atlas = SlotAllocator::for_atlas_side(512);
    build_brickmap_in_atlas(&sphere(), small_domain(), &mut atlas).expect("first build");

    // The pool still holds the first build's bricks: slots would not be dense
    // from zero, and the GPU buffers are sized from the slot count.
    let error = build_brickmap_in_atlas(&sphere(), small_domain(), &mut atlas)
        .expect_err("a non-pristine pool must be rejected");
    assert_eq!(error, BrickmapError::AtlasNotFresh);

    let plan_error = plan_bricks_in_atlas(&sphere(), small_domain(), &mut atlas)
        .expect_err("planning has the same requirement");
    assert_eq!(plan_error, BrickmapError::AtlasNotFresh);
}

#[test]
fn slots_can_be_reclaimed_and_the_pool_rebuilt() {
    let mut atlas = SlotAllocator::for_atlas_side(512).with_retire_delay(2);
    let build = build_brickmap_in_atlas(&sphere(), small_domain(), &mut atlas).expect("build");
    let bricks = build.plan.slots();

    // Tear the level down the way an update path would: retire every brick.
    for slot in 0..bricks as u32 {
        atlas.retire(slot).expect("retire a live slot");
    }
    assert_eq!(atlas.in_use(), 0);
    assert_eq!(atlas.retired(), bricks);
    assert_eq!(atlas.available(), 262_144 - bricks);

    // Retired slots are not reusable yet...
    let error = plan_bricks_in_atlas(&sphere(), small_domain(), &mut atlas)
        .expect_err("retired slots are still in flight");
    assert_eq!(error, BrickmapError::AtlasNotFresh);

    // ...until the delay elapses.
    assert_eq!(atlas.advance_epoch(), 0);
    assert_eq!(atlas.advance_epoch(), bricks);
    assert_eq!(atlas.retired(), 0);
    assert_eq!(atlas.available(), 262_144);

    let rebuilt = build_brickmap_in_atlas(&sphere(), small_domain(), &mut atlas).expect("rebuild");
    assert_eq!(rebuilt.plan.slots(), bricks);
    assert_eq!(atlas.stats().reuses as usize, bricks);
}

#[test]
fn capacity_and_domain_errors_stay_distinct() {
    let atlas = SlotAllocator::for_atlas_side(512);
    // Domain validation failures must not touch the pool.
    let bad = BrickmapDomain::new(sdf_core::Vec3::ZERO, 32, 1.0);
    assert!(bad.is_err());

    let empty = BrickmapDomain::from_bounds(&sdf_core::Aabb::empty(), BRICK_GRID).unwrap_err();
    assert!(matches!(empty, BrickmapError::EmptySceneBounds));
    assert!(atlas.is_pristine());
}
