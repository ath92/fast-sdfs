//! Build, bake, and render the `fbm_world_500m` scene with the clipmap.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example fbm_world_capture -- [pose|all]
//! ```
//!
//! Environment:
//! - `SDF_FBM_POSE` — pose name or index (default `all`)
//! - `SDF_FBM_WIDTH` / `SDF_FBM_HEIGHT` — output size (default 1280×720)
//! - `SDF_FBM_CAPTURE_DIR` — write one PPM per pose (default: none)
//! - `SDF_FBM_DEBUG` — debug view name (default `shaded`)
//! - `SDF_FBM_BASE` / `SDF_FBM_LEVELS` — clipmap shape override
//! - `SDF_FBM_STREAM` — use the streaming renderer instead of the static build

use std::fs;
use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::fbm_world::{CLIPMAP_BASE_EXTENT, CLIPMAP_LEVELS, FbmWorld, FbmWorldParams};
use sdf_core::{Camera, EditIndex, RenderSettings};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn main() -> Result<(), String> {
    let pose_filter = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("SDF_FBM_POSE").ok())
        .unwrap_or_else(|| "all".to_string());
    let width = env_u32("SDF_FBM_WIDTH", 1280);
    let height = env_u32("SDF_FBM_HEIGHT", 720);
    let capture_dir = std::env::var("SDF_FBM_CAPTURE_DIR").ok();
    let debug = std::env::var("SDF_FBM_DEBUG")
        .ok()
        .and_then(|name| DebugView::from_name(&name))
        .unwrap_or(DebugView::Shaded);

    let ctx = GpuContext::new_metal().map_err(|error| format!("Metal context: {error}"))?;
    let info = ctx.adapter_info();
    let mut params = FbmWorldParams::default();
    if let Ok(value) = std::env::var("SDF_FBM_OCTAVES") {
        if let Ok(octaves) = value.parse() {
            params.octaves = octaves;
        }
    }
    if let Ok(value) = std::env::var("SDF_FBM_CELL") {
        if let Ok(cell) = value.parse() {
            params.cell_size = cell;
        }
    }
    let world = FbmWorld::generate(params);
    println!("{}", world.summary());

    let scene = world.scene();
    let index = EditIndex::build(&world.edits);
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
        coverage: Coverage::Ring,
        ..ClipmapConfig::default()
    };
    let settings = RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 512,
        epsilon: 1e-3,
        max_distance: 1400.0,
    };
    println!(
        "{} {:?} {}x{} · {} levels · base {:.1} m · brick {:.3} m · cell {:.4} m · draw {:.0} m",
        info.name,
        info.backend,
        width,
        height,
        config.levels,
        config.base_extent,
        config.base_extent / 64.0,
        config.base_extent / 64.0 / 7.0,
        config.base_extent * 2f64.powi(config.levels as i32 - 1) * 0.5,
    );
    if let Some(dir) = &capture_dir {
        fs::create_dir_all(dir).map_err(|error| format!("create {dir}: {error}"))?;
    }

    println!(
        "{:<10} {:>8} {:>8} {:>8} {:>8} {:>7} {:>7}",
        "pose", "slots", "plan", "build", "render", "p95", "atlas%"
    );

    let mut selected = 0usize;
    for (index_in_list, pose) in world.poses.iter().enumerate() {
        let matches = pose_filter == "all"
            || pose_filter == pose.name
            || pose_filter.parse::<usize>() == Ok(index_in_list);
        if !matches {
            continue;
        }
        selected += 1;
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
        if std::env::var("SDF_FBM_SHADOWS").as_deref() != Ok("0") {
            renderer.set_shadows(true);
        }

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
        for _ in 0..2 {
            let started = Instant::now();
            renderer
                .render(&camera, &settings, debug)
                .map_err(|error| format!("{}: render: {error}", pose.name))?;
            ctx.wait()
                .map_err(|error| format!("{}: poll: {error}", pose.name))?;
            times.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let p50 = times[times.len() / 2];
        let p95 = *times.last().expect("times");
        println!(
            "{:<10} {:>8} {:>7.0} {:>7.0} {:>7.1} {:>7.1} {:>6.1}%",
            pose.name,
            slots,
            plan_ms,
            build_ms,
            p50,
            p95,
            stats.occupancy() * 100.0,
        );

        if let Some(dir) = &capture_dir {
            renderer
                .render(&camera, &settings, debug)
                .map_err(|error| format!("{}: capture: {error}", pose.name))?;
            let frame = renderer
                .read_frame()
                .map_err(|error| format!("{}: read frame: {error}", pose.name))?;
            let path = format!("{dir}/{}.ppm", pose.name);
            fs::write(&path, frame.image.to_ppm())
                .map_err(|error| format!("write {path}: {error}"))?;
            println!("wrote {path}");
        }
    }

    if selected == 0 {
        return Err(format!("no pose matched '{pose_filter}'"));
    }
    Ok(())
}
