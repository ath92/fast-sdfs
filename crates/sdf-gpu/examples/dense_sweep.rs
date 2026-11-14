//! Phase 3 dense-grid quality and performance sweep.
//!
//! Quality is compared against the Metal teacher at 160x120; render timing is
//! measured at 640x360 with exact refine enabled. This is intentionally not a
//! CI test: the 512^3 cases allocate ~537 MB and the heavy scenes are slow.
//!
//!   cargo run -p sdf-gpu --example dense_sweep --release

use std::collections::HashMap;
use std::fs;
use std::time::Instant;

use sdf_core::{Camera, RenderSettings, golden_scenes, thousand_spheres};
use sdf_gpu::{DebugView, GpuContext, GpuFrame};
use sdf_harness::{compare_gbuffers, compare_images};

const OUT_PATH: &str = "harness/perf/dense_v0.json";

const QUALITY_WIDTH: usize = 160;
const QUALITY_HEIGHT: usize = 120;
const PERF_WIDTH: usize = 1280;
const PERF_HEIGHT: usize = 720;
const PERF_SAMPLES: usize = 3;

fn quality_settings() -> RenderSettings {
    RenderSettings {
        width: QUALITY_WIDTH,
        height: QUALITY_HEIGHT,
        max_steps: 128,
        epsilon: 1e-4,
        max_distance: 50.0,
    }
}

fn perf_settings() -> RenderSettings {
    RenderSettings {
        width: PERF_WIDTH,
        height: PERF_HEIGHT,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    }
}

fn main() -> Result<(), String> {
    let ctx = GpuContext::new_metal().map_err(|e| format!("Metal context: {e}"))?;
    let info = ctx.adapter_info();
    let camera = Camera::default();
    let q_settings = quality_settings();
    let p_settings = perf_settings();

    let cases = [
        ("csg", 128),
        ("csg", 256),
        ("csg", 384),
        ("csg", 512),
        ("smooth_blob", 128),
        ("smooth_blob", 256),
        ("smooth_blob", 384),
        ("smooth_blob", 512),
        ("smooth_cut", 128),
        ("smooth_cut", 256),
        ("smooth_cut", 384),
        ("smooth_gear", 128),
        ("smooth_gear", 256),
        ("thin_shell", 128),
        ("thin_shell", 256),
        ("thin_shell", 384),
        ("smooth_maze", 128),
        ("smooth_maze", 256),
        ("repeat_lattice", 128),
        ("repeat_lattice", 256),
        ("repeat_lattice", 384),
        ("repeat_lattice", 512),
        ("scaled_rings", 128),
        ("scaled_rings", 256),
        ("scaled_rings", 384),
        ("menger2", 64),
        ("menger2", 128),
        ("1k_spheres", 64),
    ];

    let scenes = golden_scenes();
    let mut teachers: HashMap<&str, GpuFrame> = HashMap::new();
    let mut rows = Vec::new();

    println!(
        "{:<16} {:>4} {:>9} {:>9} {:>8} {:>7} {:>7} {:>7} {:>8} {:>7}",
        "scene",
        "res",
        "bake ms",
        "render ms",
        "mem MB",
        "psnr",
        "ssim",
        "iou",
        "depth95",
        "norm95"
    );

    for (name, resolution) in cases {
        let scene = if name == "1k_spheres" {
            thousand_spheres()
        } else {
            scenes
                .iter()
                .find(|(candidate, _)| *candidate == name)
                .map(|(_, scene)| scene.clone())
                .unwrap_or_else(|| panic!("missing scene {name}"))
        };

        let teacher = match teachers.get(name) {
            Some(frame) => frame.clone(),
            None => {
                let frame = ctx
                    .render_scene_gbuffer(&scene, &camera, &q_settings, DebugView::Shaded)
                    .map_err(|e| format!("{name}: teacher: {e}"))?;
                teachers.insert(name, frame.clone());
                frame
            }
        };

        let quality = ctx
            .dense_renderer(
                &scene,
                resolution,
                QUALITY_WIDTH as u32,
                QUALITY_HEIGHT as u32,
                true,
            )
            .map_err(|e| format!("{name} @ {resolution}: dense: {e}"))?;
        let bake_start = Instant::now();
        quality
            .bake()
            .map_err(|e| format!("{name} @ {resolution}: bake: {e}"))?;
        ctx.device()
            .poll(wgpu::PollType::Wait)
            .map_err(|e| format!("{name}: bake poll: {e:?}"))?;
        let bake_ms = bake_start.elapsed().as_secs_f64() * 1000.0;

        quality
            .render(&camera, &q_settings, DebugView::Shaded)
            .map_err(|e| format!("{name} @ {resolution}: quality render: {e}"))?;
        let dense = quality
            .read_frame()
            .map_err(|e| format!("{name} @ {resolution}: readback: {e}"))?;
        let image = compare_images(&dense.image, &teacher.image, 24);
        let geo = compare_gbuffers(&dense.gbuffer, &teacher.gbuffer);

        let perf = ctx
            .dense_renderer(
                &scene,
                resolution,
                PERF_WIDTH as u32,
                PERF_HEIGHT as u32,
                true,
            )
            .map_err(|e| format!("{name} @ {resolution}: perf dense: {e}"))?;
        perf.bake()
            .map_err(|e| format!("{name} @ {resolution}: perf bake: {e}"))?;
        ctx.device()
            .poll(wgpu::PollType::Wait)
            .map_err(|e| format!("{name}: perf bake poll: {e:?}"))?;
        let mut times = Vec::with_capacity(PERF_SAMPLES);
        for _ in 0..PERF_SAMPLES {
            let start = Instant::now();
            perf.render(&camera, &p_settings, DebugView::Shaded)
                .map_err(|e| format!("{name} @ {resolution}: perf render: {e}"))?;
            ctx.device()
                .poll(wgpu::PollType::Wait)
                .map_err(|e| format!("{name}: perf poll: {e:?}"))?;
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let render_ms = times[times.len() / 2];
        let memory_mb = (u64::from(resolution).pow(3) * 4) as f64 / 1_000_000.0;

        println!(
            "{:<16} {:>4} {:>9.1} {:>9.1} {:>8.1} {:>7.2} {:>7.4} {:>7.4} {:>8.4} {:>6.2}°",
            name,
            resolution,
            bake_ms,
            render_ms,
            memory_mb,
            image.psnr,
            image.ssim,
            geo.hit_iou,
            geo.depth_p95,
            geo.normal_p95_degrees
        );

        rows.push(format!(
            "    {{\"scene\": \"{name}\", \"res\": {resolution}, \"bake_ms\": {bake_ms:.3}, \"render_ms\": {render_ms:.3}, \"memory_mb\": {memory_mb:.1}, \"psnr\": {}, \"ssim\": {:.6}, \"iou\": {:.6}, \"depth_p95\": {:.6}, \"normal_p95\": {:.6}}}",
            json_float(image.psnr),
            image.ssim,
            geo.hit_iou,
            geo.depth_p95,
            geo.normal_p95_degrees
        ));
    }

    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str("  \"generated_by\": \"sdf-gpu/examples/dense_sweep.rs\",\n");
    out.push_str(&format!("  \"adapter\": \"{}\",\n", info.name));
    out.push_str(&format!("  \"backend\": \"{:?}\",\n", info.backend));
    out.push_str(&format!("  \"quality_width\": {QUALITY_WIDTH},\n"));
    out.push_str(&format!("  \"quality_height\": {QUALITY_HEIGHT},\n"));
    out.push_str(&format!("  \"perf_width\": {PERF_WIDTH},\n"));
    out.push_str(&format!("  \"perf_height\": {PERF_HEIGHT},\n"));
    out.push_str("  \"exact_refine\": true,\n");
    out.push_str("  \"cases\": [\n");
    out.push_str(&rows.join(",\n"));
    out.push_str("\n  ]\n}\n");
    if let Some(parent) = std::path::Path::new(OUT_PATH).parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    fs::write(OUT_PATH, out).map_err(|e| format!("write {OUT_PATH}: {e}"))?;
    println!("wrote {OUT_PATH}");
    Ok(())
}

fn json_float(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.6}")
    } else {
        "null".to_string()
    }
}
