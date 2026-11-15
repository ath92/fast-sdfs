//! Measure the size reduction of per-brick pruned tapes.
use std::time::Instant;

use sdf_core::brickmap::BRICK_GRID;
use sdf_core::{build_brickmap, compile, golden_scenes};

fn measure(name: &str) {
    let scene = golden_scenes()
        .into_iter()
        .find(|(n, _)| *n == name)
        .unwrap()
        .1;
    let global = compile(&scene).unwrap();
    let start = Instant::now();
    let build = build_brickmap(&scene, BRICK_GRID).unwrap();
    let plan_ms = start.elapsed().as_secs_f64() * 1000.0;

    let slots = build.plan.slots().max(1);
    let mut total = 0usize;
    let mut max = 0usize;
    let mut work = 0u64;
    for slot in 0..build.plan.slots() {
        let len = build
            .tapes
            .tape_for_slot(slot as u32)
            .expect("pruned tape")
            .instruction_count();
        total += len;
        max = max.max(len);
        work += len as u64 * 512;
    }
    let baseline = slots as u64 * 512 * global.instruction_count() as u64;
    println!(
        "{name}: global {} instr, {} bricks, avg pruned {:.0} instr, max {}, unique tapes {}, \
         {:.1} MiB instructions, bake work {:.2}x smaller, plan {:.1} ms{}",
        global.instruction_count(),
        build.plan.slots(),
        total as f64 / slots as f64,
        max,
        build.tapes.unique_tapes(),
        (build.tapes.total_instructions * 20) as f64 / 1048576.0,
        baseline as f64 / work.max(1) as f64,
        plan_ms,
        if build.plan.tape_budget_exceeded {
            " (tape budget exceeded; global tape)"
        } else {
            ""
        }
    );
}

fn main() {
    for name in [
        "menger2",
        "menger",
        "menger_cut",
        "orb_cluster",
        "trefoil_knot",
        "smooth_maze",
        "helix_tower",
    ] {
        measure(name);
    }
}
