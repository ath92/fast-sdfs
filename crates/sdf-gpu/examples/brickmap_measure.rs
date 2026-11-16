//! Phase 4 brickmap build/render measurement.
//!
//!   cargo run -p sdf-gpu --example brickmap_measure --release

use std::fs;
use std::time::Instant;

use sdf_core::{Camera, RenderSettings, bench_scenes, golden_scenes};
use sdf_gpu::{BrickmapConfig, BrickmapRenderMode, DebugView, GpuContext};

const DEFAULT_OUT: &str = "harness/perf/brickmap_v0.json";
const DEFAULT_SCENES: [&str; 8] = [
    "csg",
    "smooth_blob",
    "smooth_maze",
    "orb_cluster",
    "trefoil_knot",
    "helix_tower",
    "menger2",
    "menger_cut",
];

fn main() -> Result<(), String> {
    // Usage: brickmap_measure [out.json] [scene ...]
    // Scenes are golden names or bench names (thousand_spheres, ...).
    // SDF_BRICKMAP_MODE=exact|lossy selects the hit mode (default: exact).
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let out_path = if args.first().is_some_and(|a| a.ends_with(".json")) {
        args.remove(0)
    } else {
        DEFAULT_OUT.to_string()
    };
    let names: Vec<String> = if args.is_empty() {
        DEFAULT_SCENES.iter().map(|s| s.to_string()).collect()
    } else {
        args
    };
    let mode = std::env::var("SDF_BRICKMAP_MODE")
        .ok()
        .and_then(|name| BrickmapRenderMode::from_name(&name))
        .unwrap_or(BrickmapRenderMode::Exact);

    let ctx = GpuContext::new_metal().map_err(|e| format!("Metal context: {e}"))?;
    let settings = RenderSettings {
        width: 1280,
        height: 720,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    };
    let camera = Camera::default();
    let info = ctx.adapter_info();
    let golden = golden_scenes();
    let bench = bench_scenes();
    let scenes: Vec<(&'static str, sdf_core::Node)> = golden.into_iter().chain(bench).collect();
    let mut rows = Vec::new();

    println!("brickmap mode: {} ({})", mode.short(), mode.label());
    println!(
        "{:<16} {:>8} {:>9} {:>9} {:>9} {:>8} {:>7} {:>6} {:>6} {:>6} {:>6}",
        "scene",
        "slots",
        "plan ms",
        "bake ms",
        "render",
        "p95 ms",
        "tapeMB",
        "brk",
        "brkts",
        "near",
        "cover"
    );

    for name in &names {
        let scene = scenes
            .iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, scene)| scene)
            .unwrap_or_else(|| panic!("missing scene {name}"));
        let config = BrickmapConfig {
            bake_source: sdf_gpu::BakeSource::PrunedTapes,
            brick_grid: 64,
            width: settings.width as u32,
            height: settings.height as u32,
            render_mode: mode,
        };
        let mut renderer = ctx
            .brickmap_renderer(scene, config)
            .map_err(|e| format!("{name}: init: {e}"))?;
        let start = Instant::now();
        renderer
            .build()
            .map_err(|e| format!("{name}: build: {e}"))?;
        let build_ms = start.elapsed().as_secs_f64() * 1000.0;

        let mut times = Vec::new();
        for _ in 0..3 {
            let start = Instant::now();
            renderer
                .render(&camera, &settings, DebugView::Shaded)
                .map_err(|e| format!("{name}: render: {e}"))?;
            ctx.wait().map_err(|e| format!("{name}: poll: {e}"))?;
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let p50 = times[times.len() / 2];
        let p95 = *times.last().unwrap_or(&p50);
        let stats = renderer.stats();
        let counters = renderer.read_counters().unwrap_or_default();
        println!(
            "{:<16} {:>8} {:>9.1} {:>9.1} {:>9.1} {:>8.1} {:>7.1} {:>6.2} {:>6.2} {:>6.2} {:>6.2}",
            name,
            stats.slots,
            stats.plan_ms,
            stats.bake_ms,
            p50,
            p95,
            stats.tape_bytes as f64 / (1024.0 * 1024.0),
            counters.bricks_per_ray(),
            counters.brackets_per_ray(),
            counters.near_scans_per_ray(),
            counters.coverage_scans_per_ray()
        );
        rows.push(format!(
            "    {{\"scene\": \"{name}\", \"slots\": {}, \"plan_ms\": {:.3}, \"build_ms\": {:.3}, \"bake_ms\": {:.3}, \"render_ms\": {p50:.3}, \"render_p95_ms\": {p95:.3}, \"tape_count\": {}, \"tape_bytes\": {}, \"tape_fallback\": {}, \"bricks_per_ray\": {:.3}, \"brackets_per_ray\": {:.3}, \"near_scans_per_ray\": {:.3}, \"coverage_scans_per_ray\": {:.3}, \"persistent_bytes\": {}, \"peak_bytes\": {}}}",
            stats.slots,
            stats.plan_ms,
            build_ms,
            stats.bake_ms,
            stats.tape_count,
            stats.tape_bytes,
            stats.tape_budget_exceeded,
            counters.bricks_per_ray(),
            counters.brackets_per_ray(),
            counters.near_scans_per_ray(),
            counters.coverage_scans_per_ray(),
            stats.persistent_bytes,
            stats.peak_bytes
        ));
    }

    // Capture conditions matter: Apple Silicon clocks down on battery, which is
    // worth several percent on these kernels. Set SDF_PERF_NOTES when capturing a
    // baseline so a later comparison knows what it is comparing against.
    let notes = std::env::var("SDF_PERF_NOTES")
        .unwrap_or_else(|_| "unrecorded; set SDF_PERF_NOTES when capturing".to_string());
    let out = format!(
        "{{\n  \"version\": 1,\n  \"adapter\": \"{}\",\n  \"backend\": \"{:?}\",\n  \"width\": {},\n  \"height\": {},\n  \"brick_grid\": 64,\n  \"render_mode\": \"{}\",\n  \"notes\": \"{}\",\n  \"cases\": [\n{}\n  ]\n}}\n",
        info.name,
        info.backend,
        settings.width,
        settings.height,
        mode.short(),
        notes,
        rows.join(",\n")
    );
    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    fs::write(&out_path, out).map_err(|e| format!("write {out_path}: {e}"))?;
    println!("wrote {out_path}");
    Ok(())
}
