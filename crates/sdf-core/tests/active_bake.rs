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
use sdf_core::edit::{EditList, EditOp};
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
fn interval_bake_keeps_dominant_unions_with_slow_fields_or_overlapping_boxes() {
    let cases = [
        // The AABB distance greatly exceeds the scaled sphere's positive field.
        (
            Node::translate(Vec3::X * 10.0, Node::sphere(1.0)),
            Node::scale(Vec3::splat(1000.0), Node::sphere(0.001)),
            Vec3::X * 11.0,
        ),
        // Overlapping boxes give zero distance even deeply inside the operand.
        (Node::sphere(1.0), Node::sphere(2.0), Vec3::ZERO),
    ];
    for (base, operand, origin) in cases {
        let mut authored = EditList::new(base.clone());
        let operand_id = authored.push(EditOp::Union, operand.clone());
        let flattened = EditList::from_node(&Node::union([base, operand])).unwrap();
        let domain = BrickmapDomain::new(origin, BRICK_GRID, 0.25).expect("domain");
        for list in [authored, flattened] {
            let index = EditIndex::build(&list);
            let active = active_edits_with(&list, &index, &domain, 0, ActivePolicy::Interval);
            assert!(active.contains(&operand_id));
            for index in 0..BRICK_SAMPLES_3 {
                let point = sample_position(&domain, 0, index);
                assert_eq!(fold_active(&list, &active, point), list.eval(point));
            }
        }
    }
}

#[test]
fn every_golden_scene_bakes_within_the_acceptance_rules() {
    let mut checked = 0;
    let mut worst_overall = 0.0f64;

    for (name, scene) in golden_scenes() {
        let Ok(list) = EditList::from_node(&scene) else {
            continue;
        };
        let index = EditIndex::build(&list);
        let domain = compact_domain(&scene);
        let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");
        if plan.slots() == 0 {
            continue;
        }
        checked += 1;

        let mut culled = 0;
        for &cell in plan.brick_cells.iter().take(200) {
            let active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::Interval);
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

    assert!(checked >= 20, "only {checked} golden scenes baked");
    println!("goldens: {checked} scenes, worst error {worst_overall:.3} steps");
}

/// Interval dominance is the fix for the box test's blind spot: it compares
/// values, so it sees the blend band that `smooth_blob`'s lobes share.
///
/// This pins both halves — the box policy is measurably wrong on that scene, the
/// interval policy is within quantization — so a regression in either direction
/// is visible.
#[test]
fn interval_dominance_fixes_the_smooth_blind_spot() {
    let scene = scene_named("smooth_blob");
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let domain = compact_domain(&scene);
    let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");
    let all: Vec<u32> = (0..list.len() as u32).collect();

    let mut box_worst = 0.0f64;
    let mut interval_worst = 0.0f64;
    for &cell in plan.brick_cells.iter().take(200) {
        let full = bake_brick(&list, &all, &domain, cell);
        let step = full.step();

        let boxed = bake_brick(
            &list,
            &active_edits_with(&list, &index, &domain, cell, ActivePolicy::Box),
            &domain,
            cell,
        );
        let interval = bake_brick(
            &list,
            &active_edits_with(&list, &index, &domain, cell, ActivePolicy::Interval),
            &domain,
            cell,
        );
        for sample in 0..BRICK_SAMPLES_3 {
            let truth = full.decode(sample);
            if truth.abs() <= 2.0 * step {
                box_worst = box_worst.max((boxed.decode(sample) - truth).abs() / step);
                interval_worst = interval_worst.max((interval.decode(sample) - truth).abs() / step);
            }
        }
    }

    assert!(
        box_worst > 1.0,
        "box culling now matches the full fold on smooth blends; the test that documents the \
         blind spot can go ({box_worst:.2} steps)"
    );
    assert!(
        interval_worst <= 0.5 + 1e-6,
        "interval dominance should be exact to quantization, got {interval_worst:.2} steps"
    );
    println!("smooth_blob: box {box_worst:.1} steps, interval {interval_worst:.2} steps");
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
    let scene = scene_named("smooth_cut");
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let domain = compact_domain(&scene);
    let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");
    let all: Vec<u32> = (0..list.len() as u32).collect();

    for &cell in plan.brick_cells.iter().take(150) {
        let bake = bake_brick(&list, &all, &domain, cell);
        if bake.is_uncertain() {
            continue;
        }
        let active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::Interval);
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
    let scene = Node::smooth_union(
        Node::sphere(0.9),
        Node::translate(Vec3::new(0.6, 0.0, 0.0), Node::sphere(0.7)),
        0.2,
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
        let left_active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::Interval);
        let right_active =
            active_edits_with(&list, &index, &domain, neighbour, ActivePolicy::Interval);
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
        let active = active_edits_with(&world.edits, &index, &domain, cell, ActivePolicy::Interval);
        assert!(
            !active.is_empty(),
            "brick {cell} is a candidate with no edits"
        );
        max_active = max_active.max(active.len());
        total_active += active.len();

        let bake = bake_brick(&world.edits, &active, &domain, cell);
        let (brick_worst, sign_errors) = check_bake(&world.edits, &domain, cell, &bake);
        worst = worst.max(brick_worst);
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
