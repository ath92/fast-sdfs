//! Domain-level behaviour of the brickmap planner.
//!
//! Phase 5 step 1 replaced the planner's loose `grid` / `grid_min` / `side`
//! fields with [`BrickmapDomain`]. These tests pin three things:
//!
//! 1. the legacy scene-AABB fit still produces byte-identical plans
//!    (`legacy_plans_are_unchanged`), so no existing baseline moved;
//! 2. an explicit domain really does place bricks where it says it does, at
//!    arbitrary origins and extents; and
//! 3. invalid domains are rejected instead of silently clamped.

use sdf_core::brickmap::{
    BRICK_GRID, BrickmapDomain, EMPTY_SLOT, build_brickmap, build_brickmap_in_domain,
    plan_bricks_in_domain,
};
use sdf_core::golden_scenes;
use sdf_core::{Aabb, Vec3};

/// FNV-1a over the parts of a plan/tree that a caller can observe.
///
/// Each field is hashed with FNV-1a and then folded, so the frame is stable
/// across field boundaries. These are the exact constants the pre-refactor
/// probe printed; reproduce them field-for-field or the constants are void.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn fingerprint(build: &sdf_core::BrickmapBuild) -> u64 {
    fn mix(hash: &mut u64, bytes: &[u8]) {
        *hash ^= fnv1a(bytes);
        *hash = hash.wrapping_mul(0x100000001b3);
    }
    let plan = &build.plan;
    let mut hash = 0xcbf29ce484222325u64;
    mix(&mut hash, &plan.slots().to_le_bytes());
    mix(&mut hash, &plan.candidate_count.to_le_bytes());
    for (cell, slot) in plan.cells.iter().enumerate() {
        mix(&mut hash, &(cell as u32).to_le_bytes());
        mix(&mut hash, &slot.to_le_bytes());
    }
    for cell in &plan.brick_cells {
        mix(&mut hash, &cell.to_le_bytes());
    }
    for node in &build.tree.nodes {
        for value in [
            node.aabb.min.x,
            node.aabb.min.y,
            node.aabb.min.z,
            node.aabb.max.x,
            node.aabb.max.y,
            node.aabb.max.z,
        ] {
            mix(&mut hash, &value.to_bits().to_le_bytes());
        }
        mix(&mut hash, &node.first_child.to_le_bytes());
        mix(&mut hash, &node.flags.to_le_bytes());
        mix(&mut hash, &node.cell_mask.to_le_bytes());
    }
    mix(&mut hash, &build.tapes.unique_tapes().to_le_bytes());
    mix(&mut hash, &build.tapes.total_instructions.to_le_bytes());
    hash
}

/// Hashes recorded from the planner before the domain refactor. Any change
/// here means the single-cascade path moved: goldens, perf baselines, and the
/// committed brickmap captures would all need to be re-verified.
///
/// Nine curved scenes (`torus`, `smooth_blob`, `smooth_cut`, `smooth_intersect`,
/// `sculpted_block`, `lattice_smooth`, `smooth_ring`, `trefoil_knot`,
/// `orb_cluster`) were re-pinned on 2026-11-16 for the planner zero-margin fix:
/// their surfaces run along brick faces, so the solid-side brick is now kept.
/// The 160×120 golden image baseline is unchanged by the extra bricks.
const LEGACY_FINGERPRINTS: &[(&str, u64)] = &[
    ("sphere", 0x7fa23985ff804053),
    ("box", 0x7c34772d68898c4f),
    ("torus", 0x89bed46da96af1dd),
    ("csg", 0x317bedd9185b8768),
    ("smooth_blob", 0x90b9c2d420743d7f),
    ("smooth_cut", 0xce264d719b690f79),
    ("smooth_intersect", 0x8e9b0658bbb17184),
    ("smooth_gear", 0x98b7c4c7ae57e205),
    ("sculpted_block", 0x53a09c8754be69b0),
    ("drilled", 0xd24a2826d11d61b9),
    ("menger", 0xb1839988d1497d61),
    ("menger2", 0xed1ffd038944f6f9),
    ("menger_cut", 0xca9a743b0a7913f4),
    ("thin_shell", 0x7e3d28da2747e923),
    ("lattice_smooth", 0xb9ba73b1432ad9b6),
    ("repeat_lattice", 0x3846ef1b6e7d32ac),
    ("smooth_ring", 0x6f1653ea459d27b9),
    ("nonuniform", 0x7394a65edc07c973),
    ("trefoil_knot", 0xb8be7900913a01b6),
    ("smooth_maze", 0x7a48314c7448e468),
    ("orb_cluster", 0x9a9bfdd52b6f2a61),
    ("shell_cage", 0x357de85b068f4b8d),
    ("scaled_rings", 0x6be4e9c2f09895d0),
    ("helix_tower", 0x55619818481f111d),
];

#[test]
fn legacy_plans_are_unchanged() {
    let scenes = golden_scenes();
    assert_eq!(scenes.len(), LEGACY_FINGERPRINTS.len());

    for ((name, scene), (expected_name, expected)) in scenes.iter().zip(LEGACY_FINGERPRINTS) {
        assert_eq!(name, expected_name, "golden scene order changed");
        let build = build_brickmap(scene, BRICK_GRID).expect("build");
        assert_eq!(
            fingerprint(&build),
            *expected,
            "plan/tree fingerprint for '{name}' changed; re-pin only for an intentional \
             planner change (see the comment above)"
        );
    }
}

#[test]
fn from_bounds_reproduces_the_legacy_fit() {
    let bounds = Aabb::new(Vec3::new(-2.0, -1.0, -0.5), Vec3::new(4.0, 3.0, 2.5));
    let domain = BrickmapDomain::from_bounds(&bounds, BRICK_GRID).unwrap();

    let side = bounds.size().max_element() * 1.05;
    assert_eq!(domain.side(), side);
    assert_eq!(domain.brick_size(), side / f64::from(BRICK_GRID));
    assert_eq!(domain.origin(), bounds.center() - Vec3::splat(side * 0.5));
    assert_eq!(domain.cells(), BRICK_GRID);
    assert_eq!(domain.capacity(), 64usize.pow(3));
    assert!((domain.h() * 7.0 - domain.brick_size()).abs() < 1e-12);

    // The domain is a cube containing the source bounds.
    let aabb = domain.aabb();
    assert!(aabb.min.x <= bounds.min.x && aabb.min.y <= bounds.min.y);
    assert!(aabb.min.z <= bounds.min.z);
    assert!(aabb.max.x >= bounds.max.x && aabb.max.y >= bounds.max.y);
    assert!(aabb.max.z >= bounds.max.z);
}

#[test]
fn explicit_domain_places_bricks_where_it_says() {
    // A brick grid pinned away from the origin at a coarse 40 m brick size: the
    // case a clipmap level needs and the scene-AABB fit can never produce.
    let domain = BrickmapDomain::new(Vec3::new(1000.0, -200.0, 500.0), BRICK_GRID, 40.0).unwrap();
    let scene = sdf_core::Node::translate(
        Vec3::new(1320.0, 120.0, 820.0), // the domain's centre
        sdf_core::Node::sphere(3.0),
    );
    let build = build_brickmap_in_domain(&scene, domain).expect("build");
    let plan = &build.plan;

    assert_eq!(plan.domain, domain);
    assert_eq!(plan.slots(), plan.brick_cells.len());
    assert!(plan.slots() > 0, "a sphere inside the domain needs bricks");

    let scene_aabb = scene.aabb();
    for &cell in &plan.brick_cells {
        let brick = plan.brick_aabb(cell);
        assert_eq!(brick.min, domain.brick_origin(cell));
        assert!((brick.max.x - brick.min.x - 40.0).abs() < 1e-9);
        // Every allocated brick must touch the scene AABB, or the interval test
        // let an empty cell through.
        assert!(
            brick.min.x <= scene_aabb.max.x
                && brick.max.x >= scene_aabb.min.x
                && brick.min.y <= scene_aabb.max.y
                && brick.max.y >= scene_aabb.min.y
                && brick.min.z <= scene_aabb.max.z
                && brick.max.z >= scene_aabb.min.z,
            "brick {cell} at {brick:?} does not touch the scene"
        );
    }

    // Bricks are registered under the index the domain computes.
    for (slot, &cell) in plan.brick_cells.iter().enumerate() {
        let (x, y, z) = domain.coords(cell);
        assert_eq!(domain.index(x, y, z), cell);
        assert_eq!(plan.cells[cell as usize], slot as u32);
    }
}

#[test]
fn domain_away_from_the_scene_allocates_nothing() {
    let scene = sdf_core::Node::sphere(1.0);
    let domain = BrickmapDomain::new(Vec3::splat(10_000.0), BRICK_GRID, 2.0).unwrap();
    let build = build_brickmap_in_domain(&scene, domain).expect("build");

    assert_eq!(build.plan.slots(), 0);
    assert_eq!(build.plan.candidate_count, 0);
    assert!(build.plan.cells.iter().all(|slot| *slot == EMPTY_SLOT));
    assert!(build.tree.nodes.iter().all(|node| node.cell_mask == 0));
}

#[test]
fn coarse_level_domain_covers_a_2km_world() {
    // One level with 64 bricks of 128 m: a 8.2 km domain. Cheap to plan because
    // whole cells are pruned by interval, and it shows the plan stays bounded
    // when the domain is orders of magnitude larger than the geometry.
    let scene = sdf_core::Node::sphere(1.0);
    let domain = BrickmapDomain::new(Vec3::splat(-4096.0), BRICK_GRID, 128.0).unwrap();
    assert!((domain.side() - 8192.0).abs() < 1e-9);

    let (plan, _tree, _unique) = plan_bricks_in_domain(&scene, domain).expect("plan");
    // The 2 m sphere lives entirely inside the single brick at the origin side of
    // the domain corner, so only that one column can be non-empty.
    assert!(plan.slots() >= 1);
    assert!(
        plan.slots() <= 8,
        "a 2 m sphere in an 8.2 km domain should occupy a handful of bricks, got {}",
        plan.slots()
    );

    for &cell in &plan.brick_cells {
        let brick = plan.brick_aabb(cell);
        assert!(brick.min.x <= 1.0 && brick.max.x >= -1.0);
        assert!(brick.min.y <= 1.0 && brick.max.y >= -1.0);
        assert!(brick.min.z <= 1.0 && brick.max.z >= -1.0);
    }
}

#[test]
fn snap_origin_moves_in_whole_bricks() {
    let domain = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, 4.0).unwrap();
    let focus = Vec3::new(37.0, -11.0, 2.5);
    let snapped = domain.snap_origin(focus);

    for axis in 0..3 {
        let along = snapped[axis] / domain.brick_size();
        assert!(
            (along - along.round()).abs() < 1e-9,
            "axis {axis} did not land on a brick boundary"
        );
        let moved = (snapped[axis] - (focus[axis] - domain.side() * 0.5)).abs();
        assert!(
            moved <= domain.brick_size() * 0.5 + 1e-9,
            "axis {axis} snapped further than half a brick"
        );
    }
    // Snapping is idempotent: a level already aligned must not move.
    assert_eq!(
        domain.snap_origin(snapped + Vec3::splat(domain.side() * 0.5)),
        snapped
    );
}

#[test]
fn invalid_domains_are_rejected() {
    assert!(BrickmapDomain::new(Vec3::ZERO, 32, 1.0).is_err());
    assert!(BrickmapDomain::new(Vec3::ZERO, 128, 1.0).is_err());
    assert!(BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, 0.0).is_err());
    assert!(BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, f64::NAN).is_err());
    assert!(BrickmapDomain::new(Vec3::splat(f64::INFINITY), BRICK_GRID, 1.0).is_err());

    let empty = Aabb::new(Vec3::ZERO, Vec3::ZERO);
    assert!(BrickmapDomain::from_bounds(&empty, BRICK_GRID).is_err());
}

#[test]
fn contains_point_matches_the_domain_box() {
    let domain = BrickmapDomain::new(Vec3::new(-10.0, -10.0, -10.0), BRICK_GRID, 1.0).unwrap();
    assert!(domain.contains_point(Vec3::ZERO));
    assert!(domain.contains_point(Vec3::splat(-10.0)));
    assert!(!domain.contains_point(Vec3::splat(-10.0001)));
    assert!(!domain.contains_point(Vec3::splat(54.0001)));
    assert!(domain.contains_point(Vec3::splat(53.9)));
}
