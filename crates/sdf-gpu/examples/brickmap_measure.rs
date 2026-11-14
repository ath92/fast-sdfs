//! Phase 4 brickmap build/render measurement.
//!
//!   cargo run -p sdf-gpu --example brickmap_measure --release

use std::fs;
use std::time::Instant;

use sdf_core::{Camera, RenderSettings, golden_scenes};
use sdf_gpu::{BrickmapConfig, DebugView, GpuContext};

const OUT: &str = "harness/perf/brickmap_v0.json";

fn main() -> Result<(), String> {
    let ctx = GpuContext::new_metal().map_err(|e| format!("Metal context: {e}"))?;
    let info = ctx.adapter_info();
    let settings = RenderSettings {
        width: 1280,
        height: 720,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    };
    let camera = Camera::default();
    let names = [
        "csg",
        "smooth_blob",
        "smooth_maze",
        "orb_cluster",
        "trefoil_knot",
        "helix_tower",
        "menger2",
    ];
    let scenes = golden_scenes();
    let mut rows = Vec::new();

    println!(
        "{:<16} {:>8} {:>10} {:>10} {:>9} {:>8}",
        "scene", "slots", "build ms", "render ms", "p95 ms", "mem MiB"
    );

    for name in names {
        let scene = scenes
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .unwrap_or_else(|| panic!("missing scene {name}"));
        let config = BrickmapConfig {
            brick_grid: 64,
            width: settings.width as u32,
            height: settings.height as u32,
            exact_refine: true,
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
        let mem = stats.persistent_bytes as f64 / (1024.0 * 1024.0);
        println!(
            "{:<16} {:>8} {:>10.1} {:>10.1} {:>9.1} {:>8.1}",
            name, stats.slots, build_ms, p50, p95, mem
        );
        rows.push(format!(
            "    {{\"scene\": \"{name}\", \"slots\": {}, \"build_ms\": {build_ms:.3}, \"bake_ms\": {:.3}, \"render_ms\": {p50:.3}, \"render_p95_ms\": {p95:.3}, \"persistent_bytes\": {}, \"peak_bytes\": {}}}",
            stats.slots,
            stats.bake_ms,
            stats.persistent_bytes,
            stats.peak_bytes
        ));
    }

    let out = format!(
        "{{\n  \"version\": 1,\n  \"adapter\": \"{}\",\n  \"backend\": \"{:?}\",\n  \"width\": {},\n  \"height\": {},\n  \"brick_grid\": 64,\n  \"cases\": [\n{}\n  ]\n}}\n",
        info.name,
        info.backend,
        settings.width,
        settings.height,
        rows.join(",\n")
    );
    if let Some(parent) = std::path::Path::new(OUT).parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    fs::write(OUT, out).map_err(|e| format!("write {OUT}: {e}"))?;
    println!("wrote {OUT}");
    Ok(())
}
