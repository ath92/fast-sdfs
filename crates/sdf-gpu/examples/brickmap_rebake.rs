//! Dirty-brick rebake A/B: pruned tapes vs active edit lists.
//!
//! The question Phase 7/8 actually asks: when K bricks go dirty, what does it
//! cost to get them back into the atlas? `brickmap_bake_ab` answers this for a
//! full build, which favours tapes 8x. This measures the update path.
//!
//! ```text
//! cargo run --release --example brickmap_rebake -p sdf-gpu
//! ```

use std::time::Instant;

use sdf_core::bake::{ActivePolicy, active_edits_with};
use sdf_core::brickmap::{
    BRICK_GRID, BrickProgram, BrickmapDomain, build_brickmap_in_domain, build_brickmap_with_program,
};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{EditIndex, EditList, Vec3};
use sdf_gpu::{BakeSource, BrickmapConfig, BrickmapRenderMode, BrickmapRenderer, GpuContext};

fn config(source: BakeSource) -> BrickmapConfig {
    BrickmapConfig {
        bake_source: source,
        brick_grid: BRICK_GRID,
        width: 64,
        height: 64,
        render_mode: BrickmapRenderMode::Lossy,
    }
}

fn main() -> Result<(), String> {
    let world = LargeWorld::generate(LargeWorldParams::default());
    println!("{}", world.summary());
    let node = world.edits.to_node();
    let ctx = GpuContext::new_metal().map_err(|e| e.to_string())?;

    // Level 3: 256 m, 4 m bricks, ~20k bricks.
    let extent = 256.0;
    let brick = extent / f64::from(BRICK_GRID);
    let snapped = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, brick)
        .map_err(|e| e.to_string())?
        .snap_origin(world.poses[1].eye);
    let domain = BrickmapDomain::new(snapped, BRICK_GRID, brick).map_err(|e| e.to_string())?;

    let started = Instant::now();
    let build = build_brickmap_in_domain(&node, domain).map_err(|e| e.to_string())?;
    let plan_ms = started.elapsed().as_secs_f64() * 1e3;
    let slots = build.plan.slots();
    let brick_cells = build.plan.brick_cells.clone();
    let tape = sdf_core::compile(&node).map_err(|e| e.to_string())?;
    let list = EditList::from_node(&node).map_err(|e| e.to_string())?;
    let index = EditIndex::build(&list);

    let mut tapes = BrickmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        build,
        plan_ms,
        config(BakeSource::PrunedTapes),
        None,
    )
    .map_err(|e| e.to_string())?;
    tapes.build().map_err(|e| e.to_string())?;

    let build = build_brickmap_in_domain(&node, domain).map_err(|e| e.to_string())?;
    let mut edits = BrickmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        build,
        plan_ms,
        config(BakeSource::ActiveEdits),
        Some((&list, &index)),
    )
    .map_err(|e| e.to_string())?;
    edits.build().map_err(|e| e.to_string())?;

    // Marginal CPU costs from two plan sizes: the difference removes the fixed
    // per-plan work (interning the scene, building the tree).
    let small = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, 128.0 / f64::from(BRICK_GRID))
        .map_err(|e| e.to_string())?;
    let small = BrickmapDomain::new(
        small.snap_origin(world.poses[1].eye),
        BRICK_GRID,
        128.0 / f64::from(BRICK_GRID),
    )
    .map_err(|e| e.to_string())?;
    let started = Instant::now();
    let small_build = build_brickmap_in_domain(&node, small).map_err(|e| e.to_string())?;
    let small_ms = started.elapsed().as_secs_f64() * 1e3;
    let small_slots = small_build.plan.slots();
    let prune_us = ((plan_ms - small_ms) / (slots as f64 - small_slots as f64)) * 1000.0;

    println!(
        "\nlevel 3: {slots} bricks, plan {plan_ms:.0} ms, marginal prune+compile {prune_us:.2} us/brick"
    );
    println!(
        "\n{:>7} {:>12} {:>12} {:>12} {:>12} {:>12}",
        "dirty", "list cpu", "edit gpu", "edit total", "tape cpu", "tape gpu"
    );

    for dirty in [100u32, 1_000, 10_000] {
        // CPU: rebuild the active list for each dirty brick (what an edit update
        // actually does; the per-edit tape corpus is already resident).
        let started = Instant::now();
        let mut total_edits = 0usize;
        for cell in brick_cells.iter().take(dirty as usize) {
            let active = active_edits_with(&list, &index, &domain, *cell, ActivePolicy::Interval);
            total_edits += active.len();
        }
        let list_cpu = started.elapsed().as_secs_f64() * 1e3;

        let started = Instant::now();
        edits.bake_slots(0, dirty).map_err(|e| e.to_string())?;
        let edit_gpu = started.elapsed().as_secs_f64() * 1e3;

        let started = Instant::now();
        tapes.bake_slots(0, dirty).map_err(|e| e.to_string())?;
        let tape_gpu = started.elapsed().as_secs_f64() * 1e3;

        let tape_cpu = dirty as f64 * prune_us / 1000.0;
        println!(
            "{dirty:>7} {list_cpu:>10.2}ms {edit_gpu:>10.2}ms {:>10.2}ms {tape_cpu:>10.2}ms {tape_gpu:>10.2}ms",
            list_cpu + edit_gpu,
        );
        let _ = total_edits;
    }

    // Incremental tape planning: lower the scene once, then prune+compile only
    // the dirty cells. This is the piece the tape path was missing.
    let started = Instant::now();
    let mut program = BrickProgram::new(&node, domain).map_err(|e| e.to_string())?;
    let lower_ms = started.elapsed().as_secs_f64() * 1e3;
    println!("\nlazy tape program: lowering the scene costs {lower_ms:.1} ms once\n");
    println!(
        "{:>7} {:>14} {:>14} {:>14} {:>12}",
        "dirty", "prune+compile", "tape gpu", "tape total", "per brick"
    );
    for dirty in [100usize, 1_000, 10_000] {
        let started = Instant::now();
        for &cell in brick_cells.iter().take(dirty) {
            program.prune_cell(cell).map_err(|e| e.to_string())?;
        }
        let prune_ms = started.elapsed().as_secs_f64() * 1e3;

        let started = Instant::now();
        tapes
            .bake_slots(0, dirty as u32)
            .map_err(|e| e.to_string())?;
        let tape_gpu = started.elapsed().as_secs_f64() * 1e3;

        println!(
            "{dirty:>7} {prune_ms:>12.2}ms {tape_gpu:>12.2}ms {:>12.2}ms {:>10.2}us",
            prune_ms + tape_gpu,
            (prune_ms + tape_gpu) * 1000.0 / dirty as f64
        );
    }

    // Publish: full atlas copy vs only the dirty bricks.
    println!(
        "\n{:>7} {:>16} {:>16} {:>16}",
        "dirty", "full copy", "dirty publish", "nowhere*"
    );
    for dirty in [100usize, 1_000, 5_000] {
        let slots: Vec<u32> = (0..dirty as u32).collect();
        let started = Instant::now();
        tapes.copy_atlas().map_err(|e| e.to_string())?;
        let full_ms = started.elapsed().as_secs_f64() * 1e3;

        let started = Instant::now();
        tapes.publish_slots(&slots).map_err(|e| e.to_string())?;
        let partial_ms = started.elapsed().as_secs_f64() * 1e3;

        println!(
            "{dirty:>7} {full_ms:>14.2}ms {partial_ms:>14.2}ms {:>14.2}us",
            partial_ms * 1000.0 / dirty as f64
        );
    }
    println!("* per brick, for the dirty-publish path\n");
    // End to end through the update API: warm program, append tapes, point the
    // slots, bake the dirty range, publish.
    let (build, mut warm) =
        build_brickmap_with_program(&node, domain).map_err(|e| e.to_string())?;
    let warm_cells = build.plan.brick_cells.clone();
    let mut live = BrickmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        build,
        plan_ms,
        config(BakeSource::PrunedTapes),
        None,
    )
    .map_err(|e| e.to_string())?;
    live.build().map_err(|e| e.to_string())?;

    println!("\nend-to-end update (rebake_cells + publish):\n");
    println!(
        "{:>7} {:>14} {:>14} {:>12}",
        "dirty", "rebake", "publish", "total"
    );
    for dirty in [100usize, 1_000] {
        let cells: Vec<u32> = warm_cells.iter().copied().take(dirty).collect();
        let mut stats = sdf_gpu::RebakeStats::default();
        let started = Instant::now();
        live.rebake_cells(&mut warm, &cells, &mut stats)
            .map_err(|e| e.to_string())?;
        let rebake_ms = started.elapsed().as_secs_f64() * 1e3;

        let started = Instant::now();
        live.copy_atlas().map_err(|e| e.to_string())?;
        let publish_ms = started.elapsed().as_secs_f64() * 1e3;

        println!(
            "{dirty:>7} {rebake_ms:>12.2}ms {publish_ms:>12.2}ms {:>10.2}ms",
            rebake_ms + publish_ms
        );
        let _ = stats;
    }

    println!(
        "\nFor reference, today's tape path has no partial planner: a dirty update\n\
         replans and rebakes the level, {plan_ms:.0} ms plan + full bake."
    );
    Ok(())
}
