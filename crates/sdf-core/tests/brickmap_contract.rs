//! The brickmap pruning contract.
//!
//! Every brick carries a pruned tape instead of the whole scene. The tracer may
//! evaluate that tape anywhere in the brick's pruning domain, and the bake
//! samples it on the brick's 8³ lattice, so the tape must agree with the global
//! tape **exactly** over the domain the planner promised:
//!
//! ```text
//! E = brick_aabb.expand(PRUNE_MARGIN_H * h)
//! ```
//!
//! These tests are the guard for that promise. They are cheap (CPU only) and
//! they fail loudly if the pruner, the planner, or the trace window drift.

use sdf_core::brickmap::{PRUNE_MARGIN_H, TRACE_SCAN_H, build_brickmap, prune_value_exact};
use sdf_core::{Aabb, Node, Vec3, compile, golden_scenes, plan_brickmap};

const DOMAIN_SAMPLES: usize = 48;

/// Deterministic xorshift so failures are reproducible.
struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn point(&mut self, domain: &Aabb) -> Vec3 {
        let size = domain.size();
        domain.min
            + Vec3::new(
                self.next_f64() * size.x,
                self.next_f64() * size.y,
                self.next_f64() * size.z,
            )
    }
}

fn in_box(box_aabb: &Aabb, point: Vec3) -> bool {
    point.x >= box_aabb.min.x
        && point.x <= box_aabb.max.x
        && point.y >= box_aabb.min.y
        && point.y <= box_aabb.max.y
        && point.z >= box_aabb.min.z
        && point.z <= box_aabb.max.z
}

fn select_bricks(name: &str, scene: &Node, cap: usize) -> Vec<(u32, Aabb, sdf_core::Tape)> {
    let build = build_brickmap(scene, sdf_core::BRICK_GRID).expect("brickmap build");
    let plan = &build.plan;
    let stride = plan.slots().div_ceil(cap).max(1);
    let mut out = Vec::new();
    for slot in (0..plan.slots()).step_by(stride) {
        let cell = plan.brick_cells[slot];
        let tape = build
            .tapes
            .tape_for_slot(slot as u32)
            .unwrap_or_else(|| panic!("{name}: slot {slot} has no pruned tape"))
            .clone();
        out.push((slot as u32, plan.prune_domain(cell), tape));
    }
    out
}

#[test]
fn pruned_tapes_match_the_global_tape_over_the_pruning_domain() {
    for (name, scene) in golden_scenes() {
        let global = compile(&scene).unwrap();
        for (slot, domain, pruned) in select_bricks(name, &scene, 400) {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (slot as u64 + 1));
            for _ in 0..DOMAIN_SAMPLES {
                let p = rng.point(&domain);
                let (expected, actual) = (global.eval(p), pruned.eval(p));
                assert!(
                    (expected - actual).abs() <= 1e-9 * (1.0 + expected.abs()),
                    "{name}: slot {slot} differs from the global tape at {p:?}: \
                     global {expected} pruned {actual}"
                );
            }
        }
    }
}

#[test]
fn pruned_tapes_match_the_global_tape_at_the_domain_corners() {
    // Corners are the worst case for interval dominance: a `min`/`max` operand
    // that only just loses over the box shows up there first.
    for (name, scene) in golden_scenes() {
        let global = compile(&scene).unwrap();
        for (slot, domain, pruned) in select_bricks(name, &scene, 120) {
            for i in 0..8 {
                let p = Vec3::new(
                    if i & 1 == 0 {
                        domain.min.x
                    } else {
                        domain.max.x
                    },
                    if i & 2 == 0 {
                        domain.min.y
                    } else {
                        domain.max.y
                    },
                    if i & 4 == 0 {
                        domain.min.z
                    } else {
                        domain.max.z
                    },
                );
                let (expected, actual) = (global.eval(p), pruned.eval(p));
                assert!(
                    (expected - actual).abs() <= 1e-9 * (1.0 + expected.abs()),
                    "{name}: slot {slot} differs from the global tape at corner {p:?}: \
                     global {expected} pruned {actual}"
                );
            }
        }
    }
}

#[test]
fn allocated_bricks_all_touch_the_surface() {
    // A brick is only worth allocating if the field reaches zero inside it. The
    // planner used to allocate a whole extra shell of empty bricks and hand them
    // the *global* tape, which was 97% of menger2's bake work.
    for (name, scene) in golden_scenes() {
        let global = compile(&scene).unwrap();
        let (plan, _) = plan_brickmap(&scene, sdf_core::BRICK_GRID).unwrap();
        let stride = plan.slots().div_ceil(600).max(1);
        for slot in (0..plan.slots()).step_by(stride) {
            let cell = plan.brick_cells[slot];
            let brick = plan.brick_aabb(cell);
            let interval = global.eval_interval([
                sdf_core::Interval::new(brick.min.x, brick.max.x),
                sdf_core::Interval::new(brick.min.y, brick.max.y),
                sdf_core::Interval::new(brick.min.z, brick.max.z),
            ]);
            assert!(
                interval.contains_zero(),
                "{name}: slot {slot} is allocated but the field is {interval:?} over its cell"
            );
        }
    }
}

#[test]
fn pruning_domain_covers_the_trace_scan_window() {
    const _: () = assert!(PRUNE_MARGIN_H > TRACE_SCAN_H);
    let scene = sdf_core::Node::sphere(1.0);
    let (plan, _) = plan_brickmap(&scene, sdf_core::BRICK_GRID).unwrap();
    let cell = plan.brick_cells[0];
    let brick = plan.brick_aabb(cell);
    let domain = plan.prune_domain(cell);
    let scan = plan.h() * TRACE_SCAN_H;
    assert!(domain.min.x <= brick.min.x - scan);
    assert!(domain.min.y <= brick.min.y - scan);
    assert!(domain.min.z <= brick.min.z - scan);
    assert!(domain.max.x >= brick.max.x + scan);
    assert!(domain.max.y >= brick.max.y + scan);
    assert!(domain.max.z >= brick.max.z + scan);
}

#[test]
fn value_exact_pruning_never_changes_the_field_anywhere_in_the_domain() {
    // The public entry point: prune over a domain and compare against the global
    // tape everywhere in it, including outside every brick.
    for (name, scene) in golden_scenes() {
        let global = compile(&scene).unwrap();
        let bounds = scene.aabb();
        let domain = Aabb::new(
            bounds.min - Vec3::splat(0.05),
            bounds.max + Vec3::splat(0.05),
        );
        let pruned = prune_value_exact(&scene, domain).unwrap();
        let mut rng = Rng(0x0123_4567_89ab_cdef);
        for _ in 0..256 {
            let p = rng.point(&domain);
            let (expected, actual) = (global.eval(p), pruned.eval(p));
            assert!(
                (expected - actual).abs() <= 1e-9 * (1.0 + expected.abs()),
                "{name}: prune_value_exact changed the field at {p:?}: \
                 global {expected} pruned {actual}"
            );
        }
    }
}

#[test]
fn pruning_shrinks_the_long_tapes() {
    // The pruner is only useful if it actually removes work; this also catches a
    // regression to "keep everything" (which is safe but slow).
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "menger2")
        .unwrap()
        .1;
    let global = compile(&scene).unwrap();
    let build = build_brickmap(&scene, sdf_core::BRICK_GRID).unwrap();
    let mean = build.tapes.total_instructions as f64 / build.tapes.unique_tapes().max(1) as f64;
    assert!(
        mean * 20.0 < global.instruction_count() as f64,
        "menger2 pruned tapes average {mean:.1} instructions against a global tape of {}",
        global.instruction_count()
    );
}

#[test]
fn pruned_tapes_agree_with_the_global_tape_outside_the_brick() {
    // The tracer scans up to TRACE_SCAN_H voxels outside a brick before it gives
    // up on a surface. If the pruner only covered the brick itself, an omitted
    // difference cutter would *add* material there and produce false hits, which
    // is what the old hard-difference failures looked like.
    for (name, scene) in golden_scenes() {
        let global = compile(&scene).unwrap();
        let build = build_brickmap(&scene, sdf_core::BRICK_GRID).unwrap();
        let plan = &build.plan;
        let scan = plan.h() * TRACE_SCAN_H;
        let stride = plan.slots().div_ceil(150).max(1);
        for slot in (0..plan.slots()).step_by(stride) {
            let slot = slot as u32;
            let cell = plan.brick_cells[slot as usize];
            let brick = plan.brick_aabb(cell);
            let shell = brick.expand(scan);
            let tape = build.tapes.tape_for_slot(slot).expect("pruned tape");
            let mut rng = Rng(0xc0ff_ee00_1234_5678 ^ (slot as u64 + 1));
            let mut outside = 0usize;
            for _ in 0..DOMAIN_SAMPLES {
                let p = rng.point(&shell);
                if in_box(&brick, p) {
                    continue;
                }
                outside += 1;
                let (expected, actual) = (global.eval(p), tape.eval(p));
                assert!(
                    (expected - actual).abs() <= 1e-9 * (1.0 + expected.abs()),
                    "{name}: slot {slot} differs {p:?} outside the brick: \
                     global {expected} pruned {actual}"
                );
            }
            assert!(outside > 0, "{name}: sampling produced no shell points");
        }
    }
}
