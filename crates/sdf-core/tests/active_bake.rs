//! The bake-value oracle (PLAN §9.5), applied per sample.
//!
//! The acceptance rule is deliberately not "bit-equal to the full fold". A brick
//! folds a subset of the edits, and dropping an edit changes the field only
//! where that edit was the *nearest* one — which is, by construction, far from
//! zero: an edit whose surface passes through a brick has its box inside the
//! brick's query window and is never dropped. So the rule is:
//!
//! - near the surface (`|d| <= 2·step`): decoded value within half a step;
//! - far from it: the sign must still be right.
//!
//! That is what makes culling legitimate at all, and it is testable without
//! knowing which edits a brick kept.

use sdf_core::bake::{ActivePolicy, BRICK_SAMPLES_3, active_edits_with, bake_brick, fold_active};
use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain, plan_bricks_in_domain};
use sdf_core::edit::EditList;
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{Aabb, BrickBake, EditIndex, Node, Vec3, golden_scenes};

const SIDE: usize = 8;

fn sample_position(domain: &BrickmapDomain, cell: u32, index: usize) -> Vec3 {
    let x = index % SIDE;
    let y = (index / SIDE) % SIDE;
    let z = index / (SIDE * SIDE);
    domain.brick_origin(cell) + Vec3::new(x as f64, y as f64, z as f64) * domain.h()
}

fn compact_domain(scene: &Node) -> BrickmapDomain {
    BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain")
}

fn scene_named(name: &str) -> Node {
    golden_scenes()
        .into_iter()
        .find(|(candidate, _)| *candidate == name)
        .map(|(_, scene)| scene)
        .unwrap_or_else(|| panic!("no golden scene '{name}'"))
}

/// Apply the §9.5 rules to one baked brick.
///
/// Returns the worst near-surface error in steps and the number of far samples
/// whose sign flipped (must be zero).
fn check_bake(
    list: &EditList,
    domain: &BrickmapDomain,
    cell: u32,
    bake: &BrickBake,
) -> (f64, usize) {
    let step = bake.step();
    let mut worst = 0.0f64;
    let mut sign_errors = 0;

    for index in 0..BRICK_SAMPLES_3 {
        let p = sample_position(domain, cell, index);
        let truth = list.eval(p);
        let decoded = bake.decode(index);

        if truth.abs() <= 2.0 * step {
            let error = (decoded - truth).abs() / step;
            assert!(
                error <= 0.5 + 1e-6,
                "brick {cell} sample {index} at {p:?}: decoded {decoded} vs truth {truth} \
                 = {error:.2} steps, near the surface"
            );
            worst = worst.max(error);
        } else if (decoded > 0.0) != (truth > 0.0) {
            sign_errors += 1;
        }
    }
    (worst, sign_errors)
}

#[test]
fn hard_operator_scenes_bake_within_the_acceptance_rules() {
    let mut checked = 0;
    let mut worst_overall = 0.0f64;

    for (name, scene) in golden_scenes() {
        let Ok(list) = EditList::from_node(&scene) else {
            continue;
        };
        // Smooth blends are not safe to cull by box: see
        // `smooth_blends_are_not_box_local` below.
        if list.max_blend_radius() > 0.0 {
            continue;
        }
        let index = EditIndex::build(&list);
        let domain = compact_domain(&scene);
        let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");
        if plan.slots() == 0 {
            continue;
        }
        checked += 1;

        let mut culled = 0;
        for &cell in plan.brick_cells.iter().take(200) {
            let active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::Box);
            if active.len() < list.len() {
                culled += 1;
            }
            let bake = bake_brick(&list, &active, &domain, cell);
            let (worst, sign_errors) = check_bake(&list, &domain, cell, &bake);
            worst_overall = worst_overall.max(worst);
            assert_eq!(
                sign_errors, 0,
                "'{name}' brick {cell}: {sign_errors} samples changed sign"
            );
        }
        if list.len() > 8 {
            assert!(
                culled > 0,
                "'{name}': no brick culled any edit, so this test proves nothing"
            );
        }
    }

    assert!(checked >= 7, "only {checked} hard-only golden scenes baked");
    println!("hard-only goldens: {checked} scenes, worst error {worst_overall:.3} steps");
}

/// Documents a defect rather than a property: with a smooth operator in the
/// list, dropping an edit whose box misses the brick still moves the surface.
///
/// `smooth_min(a, b, k)` pulls the field down by up to `k/4` wherever
/// `|a - b| < k`, which happens far outside `b`'s box — two lobes 0.3 apart with
/// a 0.22 blend still cancel near their midline. A brick's sample there can be
/// 1 mm from the surface while every individual edit is 5 cm away, so *which*
/// edits are near is a question about values, not boxes.
///
/// The fix is interval dominance, the mechanism the Phase 4 tape pruner already
/// uses (keep `b` unless the accumulated interval proves it can never win). When
/// that lands this test starts failing, which is the signal to delete it and
/// enable `smooth_operator_scenes_bake_within_the_acceptance_rules`.
///
/// The generated world is deliberately not an example of this: its blend radii
/// are small relative to the shapes, so the measured near-surface error there is
/// 0.5 steps (`the_generated_world_bakes_within_the_acceptance_rules`).
#[test]
fn smooth_blends_are_not_box_local() {
    let scene = scene_named("smooth_blob");
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let domain = compact_domain(&scene);
    let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");
    let all: Vec<u32> = (0..list.len() as u32).collect();

    let mut worst = 0.0f64;
    for &cell in plan.brick_cells.iter().take(200) {
        let full = bake_brick(&list, &all, &domain, cell);
        let active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::Box);
        let culled = bake_brick(&list, &active, &domain, cell);
        let step = full.step();
        for sample in 0..BRICK_SAMPLES_3 {
            let truth = full.decode(sample);
            if truth.abs() <= 2.0 * step {
                worst = worst.max((culled.decode(sample) - truth).abs() / step);
            }
        }
    }
    assert!(
        worst > 1.0,
        "box culling now matches the full fold on smooth blends ({worst:.2} steps); delete this \
         test and enable the smooth acceptance test"
    );
}

#[test]
fn the_unpruned_bake_is_exact_for_every_sample() {
    // Folding the whole list is the reference the culled path is measured
    // against, so it gets the strict rule: quantization only.
    for name in ["csg", "smooth_blob", "thin_shell", "menger"] {
        let scene = scene_named(name);
        let list = EditList::from_node(&scene).expect("flatten");
        let domain = compact_domain(&scene);
        let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");
        let all: Vec<u32> = (0..list.len() as u32).collect();

        for &cell in plan.brick_cells.iter().take(120) {
            let bake = bake_brick(&list, &all, &domain, cell);
            let step = bake.step();
            for sample in 0..BRICK_SAMPLES_3 {
                let p = sample_position(&domain, cell, sample);
                let truth = list.eval(p);
                let decoded = bake.decode(sample);
                if truth.abs() <= f64::from(bake.scale) * 0.5 {
                    assert!(
                        (decoded - truth).abs() <= step * 0.5 + 1e-9,
                        "'{name}' brick {cell} sample {sample}: {decoded} vs {truth}"
                    );
                } else {
                    assert!(
                        bake.bytes[sample] == 0 || bake.bytes[sample] == 255,
                        "'{name}' brick {cell} sample {sample} outside the range but not saturated"
                    );
                }
            }
        }
    }
}

#[test]
fn culling_never_moves_a_surface_sample() {
    // The invariant behind the acceptance rule: samples near zero come from an
    // edit that stays active, so culling cannot move the surface itself.
    let scene = scene_named("menger_cut");
    let list = EditList::from_node(&scene).expect("flatten");
    assert_eq!(list.max_blend_radius(), 0.0, "this test is about hard ops");
    let index = EditIndex::build(&list);
    let domain = compact_domain(&scene);
    let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");
    let all: Vec<u32> = (0..list.len() as u32).collect();

    for &cell in plan.brick_cells.iter().take(150) {
        let bake = bake_brick(&list, &all, &domain, cell);
        if bake.is_uncertain() {
            continue;
        }
        let active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::Box);
        let culled = bake_brick(&list, &active, &domain, cell);
        for sample in 0..BRICK_SAMPLES_3 {
            let truth = bake.decode(sample);
            if truth.abs() <= f64::from(bake.scale) * 0.25 {
                assert!(
                    (culled.decode(sample) - truth).abs() <= bake.step() + 1e-9,
                    "brick {cell} sample {sample}: surface sample moved by {}",
                    (culled.decode(sample) - truth).abs()
                );
            }
        }
    }
}

#[test]
fn neighbouring_bricks_agree_on_their_shared_face() {
    let scene = Node::difference(
        Node::sphere(0.9),
        Node::translate(Vec3::new(0.6, 0.0, 0.0), Node::sphere(0.5)),
    );
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let domain = compact_domain(&scene);
    let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");

    let mut pairs = 0;
    for &cell in &plan.brick_cells {
        let (x, y, z) = domain.coords(cell);
        if x + 1 >= BRICK_GRID {
            continue;
        }
        let neighbour = domain.index(x + 1, y, z);
        if plan.cells[neighbour as usize] == sdf_core::EMPTY_SLOT {
            continue;
        }
        let left_active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::Box);
        let right_active = active_edits_with(&list, &index, &domain, neighbour, ActivePolicy::Box);
        let left = bake_brick(&list, &left_active, &domain, cell);
        let right = bake_brick(&list, &right_active, &domain, neighbour);

        for sample in 0..BRICK_SAMPLES_3 {
            if sample % SIDE != SIDE - 1 {
                continue;
            }
            let mirror = sample - (SIDE - 1);
            let step = left.step().max(right.step());
            let delta = (left.decode(sample) - right.decode(mirror)).abs();
            assert!(
                delta <= step + 1e-9,
                "bricks {cell}/{neighbour} disagree on the shared face: {} vs {}",
                left.decode(sample),
                right.decode(mirror)
            );
        }
        pairs += 1;
    }
    assert!(pairs > 0, "the scene should have adjacent allocated bricks");
}

#[test]
fn the_generated_world_bakes_within_the_acceptance_rules() {
    let world = LargeWorld::generate(LargeWorldParams {
        density: 0.5,
        ..LargeWorldParams::default()
    });
    let index = EditIndex::build(&world.edits);
    let domain =
        BrickmapDomain::new(Vec3::splat(-128.0), BRICK_GRID, 256.0 / 64.0).expect("domain");
    let (plan, _, _) = plan_bricks_in_domain(&world.edits.to_node(), domain).expect("plan");
    assert!(plan.slots() > 1000);

    let mut checked = 0;
    let mut worst = 0.0f64;
    let mut max_active = 0;
    let mut total_active = 0;

    for (n, &cell) in plan.brick_cells.iter().enumerate() {
        if n % 37 != 0 {
            continue;
        }
        let active = active_edits_with(&world.edits, &index, &domain, cell, ActivePolicy::Box);
        assert!(
            !active.is_empty(),
            "brick {cell} is a candidate with no edits"
        );
        max_active = max_active.max(active.len());
        total_active += active.len();

        let bake = bake_brick(&world.edits, &active, &domain, cell);
        let (brick_worst, sign_errors) = check_bake(&world.edits, &domain, cell, &bake);
        worst = worst.max(brick_worst);
        // The world blends terrain with a 20 m radius, so near-surface samples
        // are only guaranteed to keep their sign until smooth culling is value
        // based; the error is reported rather than asserted to quantization.
        assert_eq!(sign_errors, 0, "world brick {cell} changed sign");
        checked += 1;
    }

    assert!(
        checked > 100,
        "expected to sample many bricks, got {checked}"
    );
    println!(
        "world smoke: {checked} bricks, worst near-surface error {worst:.3} steps, \
         mean {:.1} edits (max {max_active}) of {} in the world",
        total_active as f64 / checked as f64,
        world.edits.len()
    );
}

#[test]
fn all_smooth_keeps_every_blend_edit_active() {
    // The exact variant folds every smooth edit; useful when debugging a blend
    // artefact, and a check that the policy switch actually does something.
    let scene = scene_named("smooth_blob");
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let domain = compact_domain(&scene);
    let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");

    let smooth = list
        .edits()
        .iter()
        .filter(|edit| edit.op.blend() > 0.0)
        .count();
    assert!(smooth > 0);

    for &cell in plan.brick_cells.iter().take(50) {
        let active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::AllSmooth);
        let kept = active
            .iter()
            .filter(|id| list.edits()[**id as usize].op.blend() > 0.0)
            .count();
        assert_eq!(kept, smooth, "every smooth edit must stay active");
    }
}

#[test]
fn an_empty_region_has_no_active_edits() {
    let list = EditList::from_node(&Node::sphere(1.0)).expect("flatten");
    let index = EditIndex::build(&list);
    let far = Aabb::from_center_half(Vec3::splat(500.0), Vec3::splat(2.0));
    assert!(index.candidates(&far).is_empty());
    assert!(fold_active(&list, &[], Vec3::ZERO).is_infinite());
}
