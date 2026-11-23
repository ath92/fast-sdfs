//! Where does an fBM-world clipmap recenter spend its time?
//!
//! Builds the streaming stack once (the expensive cold build), then walks the
//! camera forward in steps and prints every `stream_step`'s recenter/plan/bake
//! split, the bricks baked per level, and how many steps a publication took.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example fbm_world_stream_profile -- [step_m]
//! ```

use std::time::Instant;

use sdf_core::Vec3;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::fbm_world::{CLIPMAP_BASE_EXTENT, CLIPMAP_LEVELS, FbmWorld, FbmWorldParams};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};

fn main() -> Result<(), String> {
    let step_m: f64 = std::env::args()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(1.0);
    // The scene's default: levels 0 and 1 publish as independent regions,
    // with level 2 as their fallback. `r1` shows the old whole-L1-move cost.
    let coverage = match std::env::var("SDF_PROFILE_COVERAGE").as_deref() {
        Ok("ring") => Coverage::Ring,
        Ok("r1") => Coverage::RingRegions(1),
        Ok("r3") => Coverage::RingRegions(3),
        _ => Coverage::RingRegions(2),
    };
    let ctx = GpuContext::new_metal().map_err(|error| format!("Metal context: {error}"))?;
    let mut params = FbmWorldParams::default();
    if let Ok(value) = std::env::var("SDF_FBM_OCTAVES") {
        if let Ok(octaves) = value.parse() {
            params.octaves = octaves;
        }
    }
    if let Ok(value) = std::env::var("SDF_FBM_DENSITY") {
        if let Ok(density) = value.parse() {
            params.density = density;
        }
    }
    let world = FbmWorld::generate(params);
    let scene = world.scene();
    println!("{}", world.summary());

    let base_extent = std::env::var("SDF_FBM_BASE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(CLIPMAP_BASE_EXTENT);
    let levels = std::env::var("SDF_FBM_LEVELS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(CLIPMAP_LEVELS);
    let config = ClipmapConfig {
        base_extent,
        levels,
        coverage,
        ..ClipmapConfig::default()
    };
    let pose = world.poses[0];
    let eye0 = pose.eye;
    let forward = (pose.target - eye0).normalize_or_zero();
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, eye0).map_err(|error| error.to_string())?,
        atlas_capacity(512),
    )
    .map_err(|error| error.to_string())?;
    let render_config = ClipmapRenderConfig {
        width: 1280,
        height: 720,
        atlas_side: 512,
        step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    };
    let cold = Instant::now();
    let mut renderer = ClipmapRenderer::new_streaming_list(
        ctx.device(),
        ctx.queue(),
        &world.edits,
        plan,
        render_config,
    )
    .map_err(|error| format!("streaming renderer: {error}"))?;
    renderer.set_plan_timing(true);
    println!(
        "cold streaming build: {:.0} ms, {} bricks, {:.1}% atlas",
        cold.elapsed().as_secs_f64() * 1000.0,
        renderer.stats().level_slots.iter().sum::<usize>(),
        renderer.stats().occupancy() * 100.0
    );

    println!(
        "\n{:>3} {:>7} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>5} {:>6} {:>6}  per-level baked",
        "step",
        "eye.x",
        "recenter",
        "plan",
        "bake",
        "publish",
        "wall",
        "pending",
        "baked",
        "start",
        "pub"
    );
    let mut eye = eye0;
    let mut totals = [0.0f64; 4];
    for _move_index in 0..4 {
        eye += forward * step_m;
        let mut step = 0;
        loop {
            let wall = Instant::now();
            let update = renderer
                .stream_step(&scene, eye, forward, 45.0_f64.to_radians(), 8192)
                .map_err(|error| error.to_string())?;
            ctx.wait().map_err(|error| error.to_string())?;
            let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
            if let Some(timings) = update.plan_timings {
                totals[0] += timings.occupancy.as_secs_f64() * 1000.0;
                totals[1] += timings.active_edits.as_secs_f64() * 1000.0;
                totals[2] += timings.field_bounds.as_secs_f64() * 1000.0;
                totals[3] += wall_ms;
            }
            let per_level: Vec<String> = update
                .bake_levels
                .iter()
                .filter(|level| level.bricks > 0)
                .map(|level| format!("L{}:{}", level.level, level.bricks))
                .collect();
            println!(
                "{:>3} {:>7.1} {:>8.1} {:>7.1} {:>7.1} {:>7.1} {:>7.1} {:>7} {:>5} {:>6} {:>6}  {}",
                step,
                eye.x,
                update.recenter_ms,
                update.plan_ms,
                update.bake_ms,
                update.publish_ms,
                wall_ms,
                update.pending,
                update.baked,
                update.started.is_some(),
                update.published.is_some(),
                per_level.join(" "),
            );
            if let Some(started) = update.started {
                if started.level_moves > 0 || step == 0 {
                    eprintln!(
                        "  started: moves={} reused={} edge={} dirty={}",
                        started.level_moves, started.reused, started.edge, started.dirty_edit_cells
                    );
                }
            }
            if update.published.is_some() {
                break;
            }
            step += 1;
            if step > 500 {
                return Err("recenter never published".to_string());
            }
        }
        // Render once after each publish so the GPU queue drains before the next
        // recenter; otherwise bake times are measured against a busy queue.
        let camera =
            sdf_core::Camera::new(eye, eye + forward * 30.0, Vec3::Y, 45.0_f64.to_radians());
        renderer
            .render(
                &camera,
                &sdf_core::RenderSettings {
                    width: 1280,
                    height: 720,
                    max_steps: 256,
                    epsilon: 1e-3,
                    max_distance: 600.0,
                },
                DebugView::Shaded,
            )
            .map_err(|error| error.to_string())?;
        ctx.wait().map_err(|error| error.to_string())?;
    }
    println!(
        "\nplan total: occupancy {:.1} ms, active edits {:.1} ms, field bounds {:.1} ms, wall {:.1} ms",
        totals[0], totals[1], totals[2], totals[3]
    );
    Ok(())
}
