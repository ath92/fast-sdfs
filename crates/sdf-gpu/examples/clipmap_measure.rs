//! Phase 6 clipmap measurement: plan, bake, and render the 2 km world at each
//! committed camera pose.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example clipmap_measure -- [out.json]
//! ```
//!
//! Environment:
//! - `SDF_CLIPMAP_WIDTH` / `SDF_CLIPMAP_HEIGHT` — output size (default 1920×1080)
//! - `SDF_CLIPMAP_COVERAGE` — `ring` (default) or `full`
//! - `SDF_CLIPMAP_POSE` — only this committed pose name
//! - `SDF_CLIPMAP_CAPTURE` — write the shaded PPM here
//! - `SDF_CLIPMAP_CAPTURE_POSE` — pose for that capture (default: the first run)
//!
//! The atlas is one shared 512³ R8 texture; every pose rebuilds the stack, which
//! is Phase 6's static-focus behaviour (Phase 7 adds recentring/reuse).

use std::fs;
use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{Camera, EditIndex, RenderSettings};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn main() -> Result<(), String> {
    let out_path = std::env::args()
        .nth(1)
        .filter(|arg| arg.ends_with(".json"))
        .unwrap_or_else(|| "harness/perf/clipmap_seed0.json".to_string());
    let width = env_u32("SDF_CLIPMAP_WIDTH", 1920);
    let height = env_u32("SDF_CLIPMAP_HEIGHT", 1080);
    let coverage = std::env::var("SDF_CLIPMAP_COVERAGE")
        .ok()
        .and_then(|name| Coverage::from_name(&name))
        .unwrap_or(Coverage::Ring);
    let pose_filter = std::env::var("SDF_CLIPMAP_POSE").ok();
    let capture_path = std::env::var("SDF_CLIPMAP_CAPTURE").ok();
    let capture_dir = std::env::var("SDF_CLIPMAP_CAPTURE_DIR").ok();
    let capture_pose = std::env::var("SDF_CLIPMAP_CAPTURE_POSE").ok();
    let debug = std::env::var("SDF_CLIPMAP_DEBUG")
        .ok()
        .and_then(|name| DebugView::from_name(&name))
        .unwrap_or(DebugView::Shaded);

    let ctx = GpuContext::new_metal().map_err(|error| format!("Metal context: {error}"))?;
    let info = ctx.adapter_info();
    let world = LargeWorld::generate(LargeWorldParams::default());
    println!("{}", world.summary());
    let scene = world.edits.to_node();
    let index = EditIndex::build(&world.edits);
    let settings = RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 2200.0,
    };
    let config = ClipmapConfig {
        coverage,
        levels: env_u32("SDF_CLIPMAP_LEVELS", 9),
        ..ClipmapConfig::default()
    };

    println!(
        "{} {:?} {}x{} · {} levels · base {:.0} m · ring {:.0} m\n",
        info.name,
        info.backend,
        width,
        height,
        config.levels,
        config.base_extent,
        config.base_extent * 2f64.powi(config.levels as i32 - 1) * 0.5,
    );
    println!(
        "{:<10} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7} {:>7} {:>7}",
        "pose", "slots", "plan", "bake", "render", "p95", "atlas%", "brk/ray", "seg/ray"
    );

    let mut rows = Vec::new();
    for pose in &world.poses {
        if pose_filter.as_deref().is_some_and(|name| name != pose.name) {
            continue;
        }
        let clipmap =
            Clipmap::around(config, pose.eye).map_err(|error| format!("{}: {error}", pose.name))?;
        let plan_started = Instant::now();
        let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512))
            .map_err(|error| format!("{}: plan: {error}", pose.name))?;
        let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
        let slots = plan.total_slots;

        let render_config = ClipmapRenderConfig {
            width,
            height,
            atlas_side: 512,
            step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
            normals: sdf_gpu::ClipmapNormalSource::default(),
        };
        let mut renderer = ClipmapRenderer::new(
            ctx.device(),
            ctx.queue(),
            &world.edits,
            &index,
            plan,
            render_config,
        )
        .map_err(|error| format!("{}: init: {error}", pose.name))?;
        renderer.set_plan_ms(plan_ms);
        let build_started = Instant::now();
        renderer
            .build()
            .map_err(|error| format!("{}: bake: {error}", pose.name))?;
        let build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
        let stats = renderer.stats();

        let camera = Camera::new(
            pose.eye,
            pose.target,
            sdf_core::Vec3::Y,
            45.0_f64.to_radians(),
        );
        let mut times = Vec::new();
        for _ in 0..3 {
            let started = Instant::now();
            renderer
                .render(&camera, &settings, DebugView::Shaded)
                .map_err(|error| format!("{}: render: {error}", pose.name))?;
            ctx.wait()
                .map_err(|error| format!("{}: poll: {error}", pose.name))?;
            times.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let p50 = times[times.len() / 2];
        let p95 = *times.last().expect("times");
        let counters = renderer.counters().unwrap_or_default();

        println!(
            "{:<10} {:>8} {:>7.0} {:>7.0} {:>7.1} {:>7.1} {:>6.1}% {:>7.2} {:>7.2}",
            pose.name,
            slots,
            plan_ms,
            build_ms,
            p50,
            p95,
            stats.occupancy() * 100.0,
            counters.bricks_per_ray(),
            counters.segments_per_ray(),
        );

        let capture = capture_dir.is_some()
            || capture_path
                .as_deref()
                .is_some_and(|_| capture_pose.as_deref().is_none_or(|name| name == pose.name));
        if capture {
            let started = Instant::now();
            renderer
                .render(&camera, &settings, debug)
                .map_err(|error| format!("{}: capture: {error}", pose.name))?;
            let frame = renderer
                .read_frame()
                .map_err(|error| format!("{}: capture read: {error}", pose.name))?;
            let path = capture_dir
                .as_ref()
                .map(|dir| format!("{dir}/{}.ppm", pose.name))
                .or_else(|| capture_path.clone());
            if let Some(path) = &path {
                if let Some(parent) = std::path::Path::new(path).parent() {
                    fs::create_dir_all(parent)
                        .map_err(|error| format!("create {}: {error}", parent.display()))?;
                }
                fs::write(path, frame.image.to_ppm())
                    .map_err(|error| format!("write {path}: {error}"))?;
                println!(
                    "wrote {path} (captured in {:.0} ms)",
                    started.elapsed().as_secs_f64() * 1000.0
                );
            }
        }

        let level_slots: Vec<String> = stats
            .level_slots
            .iter()
            .map(|slots| slots.to_string())
            .collect();
        rows.push(format!(
            "    {{\"pose\": \"{}\", \"slots\": {}, \"level_slots\": [{}], \"plan_ms\": {:.3}, \
             \"build_ms\": {:.3}, \"bake_ms\": {:.3}, \"render_ms\": {:.3}, \"render_p95_ms\": {:.3}, \
             \"atlas_capacity\": {}, \"atlas_occupancy\": {:.4}, \"bricks_per_ray\": {:.3}, \
             \"segments_per_ray\": {:.3}, \"coverage_scans_per_ray\": {:.3}, \"edits\": {}, \
             \"referenced_edits\": {}, \"atlas_bytes\": {}, \"staging_bytes\": {}, \
             \"persistent_bytes\": {}}}",
            pose.name,
            slots,
            level_slots.join(", "),
            plan_ms,
            build_ms,
            stats.bake_ms,
            p50,
            p95,
            stats.atlas_capacity,
            stats.occupancy(),
            counters.bricks_per_ray(),
            counters.segments_per_ray(),
            counters.coverage_scans_per_ray(),
            stats.edits,
            stats.referenced_edits,
            stats.atlas_bytes,
            stats.staging_bytes,
            stats.persistent_bytes,
        ));
    }

    let notes = std::env::var("SDF_PERF_NOTES")
        .unwrap_or_else(|_| "unrecorded; set SDF_PERF_NOTES when capturing".to_string());
    let out = format!(
        "{{\n  \"version\": 1,\n  \"adapter\": \"{}\",\n  \"backend\": \"{:?}\",\n  \"width\": {},\n  \"height\": {},\n  \"coverage\": \"{}\",\n  \"base_extent\": {:.1},\n  \"levels\": {},\n  \"atlas_side\": 512,\n  \"notes\": \"{}\",\n  \"cases\": [\n{}\n  ]\n}}\n",
        info.name,
        info.backend,
        width,
        height,
        coverage.short(),
        config.base_extent,
        config.levels,
        notes,
        rows.join(",\n")
    );
    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    fs::write(&out_path, out).map_err(|error| format!("write {out_path}: {error}"))?;
    println!("\nwrote {out_path}");
    Ok(())
}
