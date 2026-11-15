//! Measure the size reduction of union-only per-brick pruned tapes.
use std::time::Instant;

use sdf_core::brickmap::{
    BRICK_GRID, build_deduplicated_pruned_tapes, compile_pruned_union, plan_brickmap,
    supports_pruned_union,
};
use sdf_core::{compile, golden_scenes};

fn measure(name: &str) {
    let scene = golden_scenes()
        .into_iter()
        .find(|(n, _)| *n == name)
        .unwrap()
        .1;
    if !supports_pruned_union(&scene) {
        println!("{name}: not a hard-union tree; pruned tapes unsupported");
        return;
    }
    let global = compile(&scene).unwrap();
    let (plan, _) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    let sample = plan.slots().min(500);
    let stride = (plan.slots() / sample.max(1)).max(1);
    let mut total_instr = 0usize;
    let mut max_instr = 0usize;
    let mut total_active = 0usize;
    let start = Instant::now();
    for i in 0..sample {
        let slot = (i * stride).min(plan.slots() - 1);
        let range = plan.active_range(slot as u32);
        let ids = &plan.active_primitives[range];
        total_active += ids.len();
        let tape = compile_pruned_union(&scene, ids).unwrap().unwrap();
        total_instr += tape.instruction_count();
        max_instr = max_instr.max(tape.instruction_count());
    }
    let elapsed = start.elapsed();
    println!(
        "{name}: global {} instr, sampled {}/{} bricks, avg active {:.1}, avg pruned {:.0} instr, max {}, compile {:.1} ms",
        global.instruction_count(),
        sample,
        plan.slots(),
        total_active as f64 / sample.max(1) as f64,
        total_instr as f64 / sample.max(1) as f64,
        max_instr,
        elapsed.as_secs_f64() * 1000.0
    );
    let start = Instant::now();
    if let Some(dedup) = build_deduplicated_pruned_tapes(&scene, &plan).unwrap() {
        let record = std::mem::size_of::<sdf_core::Instr>();
        println!(
            "  dedup: {} unique tapes / {} bricks, {} total instr, ~{:.1} MiB, build {:.1} ms",
            dedup.unique_tapes(),
            dedup.brick_tapes.len(),
            dedup.total_instructions,
            (dedup.total_instructions * record) as f64 / 1048576.0,
            start.elapsed().as_secs_f64() * 1000.0
        );
    }
}

fn main() {
    for name in ["menger2", "menger", "orb_cluster"] {
        measure(name);
    }
}
