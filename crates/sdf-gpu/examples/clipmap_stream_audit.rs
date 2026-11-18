//! Audit a streamed large-world camera against a fresh static stack.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example clipmap_stream_audit -- [metres]
//! ```

use std::fs;
use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{Camera, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};

fn main() -> Result<(), String> {
    let distance: f64 = std::env::args()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(20.0);
    let ctx = GpuContext::new_metal().map_err(|error| format!("Metal: {error}"))?;
    let world = LargeWorld::generate(LargeWorldParams::default());
    let scene = world.edits.to_node();
    let settings = RenderSettings {
        width: 640,
        height: 360,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 2200.0,
    };
    let config = ClipmapConfig {
        base_extent: 16.0,
        levels: 9,
        grid: sdf_core::BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    };
    let start = Vec3::new(0.0, 1.7, 12.0);
    let target = Vec3::new(0.0, 8.0, -30.0);
    let forward = (target - start).normalize_or_zero();
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;

    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, start).map_err(|error| error.to_string())?,
        atlas_capacity(512),
    )
    .map_err(|error| error.to_string())?;
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        ClipmapRenderConfig {
            width: 640,
            height: 360,
            atlas_side: 512,
            step_scale,
            normals: sdf_gpu::ClipmapNormalSource::default(),
        },
    )
    .map_err(|error| error.to_string())?;

    let probe = std::env::var_os("SDF_STREAM_PROBE").is_some();
    let mut recenter_total = 0.0f64;
    let mut plan_total = 0.0f64;
    let mut bake_total = 0.0f64;
    let mut gpu_total = 0.0f64;
    let mut eye = start;
    let mut frames = 0usize;
    while (eye - start).length() < distance && frames < 2000 {
        eye += forward * 0.25;
        frames += 1;
        // Drain this step: a real viewer would keep rendering the old map.
        for _ in 0..200 {
            let step = renderer
                .stream_step(&scene, eye, forward, 45.0_f64.to_radians(), 8192)
                .map_err(|error| format!("frame {frames}: {error}"))?;
            if step.started.is_some() {
                eprintln!(
                    "frame {frames}: recenter at {:.1} m",
                    (eye - start).length()
                );
            }
            recenter_total += step.recenter_ms;
            plan_total += step.plan_ms;
            bake_total += step.bake_ms;
            if probe && (step.planned > 0 || step.published.is_some()) {
                let started = Instant::now();
                ctx.wait().map_err(|error| format!("wait: {error}"))?;
                gpu_total += started.elapsed().as_secs_f64() * 1e3;
            }
            if step.pending == 0 {
                break;
            }
        }
    }
    if probe {
        eprintln!(
            "stream probe: recenter {recenter_total:.0} ms · plan {plan_total:.0} ms · bake submit {bake_total:.0} ms · gpu wait {gpu_total:.0} ms over {frames} steps"
        );
    }
    let camera = Camera::new(eye, target, Vec3::Y, 45.0_f64.to_radians());
    renderer
        .render(&camera, &settings, DebugView::Shaded)
        .map_err(|error| format!("stream render: {error}"))?;
    let streamed = renderer.read_frame().map_err(|e| e.to_string())?;
    fs::write("artifacts/audit_stream.ppm", streamed.image.to_ppm()).map_err(|e| e.to_string())?;

    let published_focus = renderer
        .stream()
        .map(|stream| stream.clipmap().focus())
        .unwrap_or(eye);
    let stream_cells: Vec<Vec<u32>> = renderer
        .stream()
        .map(|stream| {
            (0..stream.level_count())
                .map(|level| stream.published_cells(level).unwrap_or(&[]).to_vec())
                .collect()
        })
        .unwrap_or_default();

    let fresh_plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, eye).map_err(|error| error.to_string())?,
        atlas_capacity(512),
    )
    .map_err(|error| error.to_string())?;
    let list = sdf_core::EditList::from_node(&scene).map_err(|e| e.to_string())?;
    let index = sdf_core::EditIndex::build(&list);
    let mut fresh = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &list,
        &index,
        fresh_plan.clone(),
        ClipmapRenderConfig {
            width: 640,
            height: 360,
            atlas_side: 512,
            step_scale,
            normals: sdf_gpu::ClipmapNormalSource::default(),
        },
    )
    .map_err(|error| error.to_string())?;
    fresh.build().map_err(|e| e.to_string())?;
    fresh
        .render(&camera, &settings, DebugView::Shaded)
        .map_err(|error| format!("fresh render: {error}"))?;
    let reference = fresh.read_frame().map_err(|e| e.to_string())?;
    fs::write("artifacts/audit_fresh.ppm", reference.image.to_ppm()).map_err(|e| e.to_string())?;

    let mut shared = 0usize;
    let mut either = 0usize;
    let mut stream_only = 0usize;
    let mut fresh_only = 0usize;
    for (a, b) in streamed.gbuffer.hit.iter().zip(&reference.gbuffer.hit) {
        if *a != 0 || *b != 0 {
            either += 1;
        }
        if *a != 0 && *b != 0 {
            shared += 1;
        }
        if *a != 0 && *b == 0 {
            stream_only += 1;
        }
        if *a == 0 && *b != 0 {
            fresh_only += 1;
        }
    }
    let mut max_depth = 0.0f64;
    for (a, b) in streamed.gbuffer.depth.iter().zip(&reference.gbuffer.depth) {
        if *a >= 0.0 && *b >= 0.0 {
            max_depth = max_depth.max((a - b).abs() as f64);
        }
    }
    let mut missing = 0usize;
    let mut extra = 0usize;
    for (level, plan) in fresh_plan.levels.iter().enumerate() {
        let Some(cells) = stream_cells.get(level) else {
            continue;
        };
        for (cell, &slot) in plan.cells.iter().enumerate() {
            let stream_occupied = cells[cell] != sdf_core::EMPTY_SLOT;
            let fresh_occupied = slot != sdf_core::EMPTY_SLOT;
            if !stream_occupied && fresh_occupied {
                missing += 1;
            }
            if stream_occupied && !fresh_occupied {
                extra += 1;
            }
        }
    }
    println!(
        "distance {:.1} m · frames {frames} · updates {} · hit IoU {:.4} · stream-only {stream_only} · fresh-only {fresh_only} · max depth diff {max_depth:.2} m · focus lag {:.2} m · map missing {missing} · extra {extra}",
        (eye - start).length(),
        renderer
            .stream()
            .map(|stream| stream.stats().updates)
            .unwrap_or(0),
        shared as f64 / either as f64,
        (eye - published_focus).length(),
    );
    Ok(())
}
