use std::time::Instant;
use sdf_core::{bench_scenes, build_brickmap, compile};

fn main() {
    for (name, scene) in bench_scenes() {
        let started = Instant::now();
        let tape = compile(&scene).unwrap();
        let compile_ms = started.elapsed().as_secs_f64() * 1000.0;
        let started = Instant::now();
        let build = build_brickmap(&scene, 64).unwrap();
        let plan_ms = started.elapsed().as_secs_f64() * 1000.0;
        println!(
            "{name}: {} prims, tape {} instr ({compile_ms:.0} ms compile) | plan {plan_ms:.0} ms | {} slots, {} unique tapes, {} instr ({:.0} MiB), budget_exceeded {}",
            scene.primitive_count(),
            tape.instruction_count(),
            build.plan.candidate_count,
            build.tapes.unique_tapes(),
            build.tapes.total_instructions,
            build.tapes.total_instructions as f64 * 20.0 / (1024.0 * 1024.0),
            build.plan.tape_budget_exceeded,
        );
    }
}
