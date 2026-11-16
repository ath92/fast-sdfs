//! Bake A/B: pruned tapes vs active edit lists, on the generated world.
//!
//! Both produce the same atlas (see `tests/bake_source.rs`); the question this
//! answers is what each costs. `plan` is the CPU brick plan, `tapes` its pruned
//! tape corpus, `pack` the per-edit tape corpus plus per-brick lists, and `bake`
//! the GPU pass.
//!
//! ```text
//! cargo run --release --example brickmap_bake_ab -p sdf-gpu -- [level]
//! ```

use std::time::Instant;

use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain, build_brickmap_in_domain};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{EditIndex, EditList, Vec3};
use sdf_gpu::{BakeSource, BrickmapConfig, BrickmapRenderMode, BrickmapRenderer, GpuContext};

fn main() -> Result<(), String> {
    let level: i32 = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(3);
    let world = LargeWorld::generate(LargeWorldParams::default());
    println!("{}", world.summary());

    let extent = 32.0 * 2f64.powi(level);
    let brick = extent / f64::from(BRICK_GRID);
    let focus = world.poses[1].eye;
    let snapped = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, brick)
        .map_err(|e| e.to_string())?
        .snap_origin(focus);
    let domain = BrickmapDomain::new(snapped, BRICK_GRID, brick).map_err(|e| e.to_string())?;
    println!("level {level}: {extent:.0} m domain, {brick:.2} m bricks\n");

    let node = world.edits.to_node();
    let ctx = GpuContext::new_metal().map_err(|e| e.to_string())?;

    // --- pruned tapes -------------------------------------------------------
    let started = Instant::now();
    let build = build_brickmap_in_domain(&node, domain).map_err(|e| e.to_string())?;
    let plan_ms = started.elapsed().as_secs_f64() * 1e3;
    let slots = build.plan.slots();
    let tape_corpus = build.tapes.total_instructions;
    let tape = sdf_core::compile(&node).map_err(|e| e.to_string())?;
    let config = BrickmapConfig {
        bake_source: BakeSource::PrunedTapes,
        brick_grid: BRICK_GRID,
        width: 64,
        height: 64,
        render_mode: BrickmapRenderMode::Lossy,
    };
    let started = Instant::now();
    let mut tapes = BrickmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        build,
        plan_ms,
        config,
        None,
    )
    .map_err(|e| format!("tape renderer: {e}"))?;
    let setup_tape_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = Instant::now();
    tapes.build().map_err(|e| format!("tape bake: {e}"))?;
    let bake_tape_ms = started.elapsed().as_secs_f64() * 1e3;

    // --- active edit lists --------------------------------------------------
    let started = Instant::now();
    let build = build_brickmap_in_domain(&node, domain).map_err(|e| e.to_string())?;
    let plan_ms_edits = started.elapsed().as_secs_f64() * 1e3;
    let list = EditList::from_node(&node).map_err(|e| e.to_string())?;
    let index = EditIndex::build(&list);
    let config = BrickmapConfig {
        bake_source: BakeSource::ActiveEdits,
        brick_grid: BRICK_GRID,
        width: 64,
        height: 64,
        render_mode: BrickmapRenderMode::Lossy,
    };
    let started = Instant::now();
    let mut edits = BrickmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        build,
        plan_ms_edits,
        config,
        Some((&list, &index)),
    )
    .map_err(|e| format!("edit renderer: {e}"))?;
    let setup_edits_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = Instant::now();
    edits.build().map_err(|e| format!("edit bake: {e}"))?;
    let bake_edits_ms = started.elapsed().as_secs_f64() * 1e3;

    println!(
        "{:<28} {:>12} {:>12}",
        "metric", "pruned tapes", "active edits"
    );
    println!("{:<28} {:>12} {:>12}", "bricks", slots, slots);
    println!(
        "{:<28} {:>12} {:>12}",
        "plan + pruned tapes (ms)",
        format!("{plan_ms:.0}"),
        format!("{plan_ms_edits:.0}")
    );
    println!(
        "{:<28} {:>12} {:>12}",
        "corpus (instrs)",
        tape_corpus,
        format!("{} edit tapes", list.len())
    );
    println!(
        "{:<28} {:>12} {:>12}",
        "renderer setup (ms)",
        format!("{setup_tape_ms:.0}"),
        format!("{setup_edits_ms:.0}")
    );
    println!(
        "{:<28} {:>12} {:>12}",
        "GPU bake (ms)",
        format!("{bake_tape_ms:.2}"),
        format!("{bake_edits_ms:.2}")
    );
    println!(
        "{:<28} {:>12} {:>12}",
        "bake per brick (us)",
        format!("{:.1}", bake_tape_ms * 1000.0 / slots.max(1) as f64),
        format!("{:.1}", bake_edits_ms * 1000.0 / slots.max(1) as f64)
    );
    println!(
        "\nto first frame: tapes {:.0} ms, edits {:.0} ms",
        plan_ms + setup_tape_ms + bake_tape_ms,
        plan_ms_edits + setup_edits_ms + bake_edits_ms
    );
    Ok(())
}
