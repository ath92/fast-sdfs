//! Phase 7 camera flythrough: stream the nine-level clipmap along the committed
//! 20 s path and report frame-time percentiles plus update counters.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example clipmap_flythrough -- [out.json]
//! ```
//!
//! Environment:
//! - `SDF_FLY_FRAMES` — frames (default 1200 = 20 s at 60 fps)
//! - `SDF_FLY_WIDTH` / `SDF_FLY_HEIGHT` — output size (default 1920×1080)
//! - `SDF_FLY_BUDGET` — edge bricks planned+baked per frame (default 2048)
//! - `SDF_FLY_CAPTURE` — PPM of the first frame
//! - `SDF_FLY_CAPTURE_FRAME` — frame to capture (default 0)
//!
//! The stream is allowed to lag under fast motion; the published stack keeps
//! covering the view with the coarser levels until the fine edge catches up.
//! Per-frame render time is measured with a device wait, so a bake that is still
//! running shows up as a frame spike rather than disappearing into queue depth.

use std::fs;
use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::large_world::{CameraPose, LargeWorld, LargeWorldParams, default_poses};
use sdf_core::{Camera, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// Catmull-Rom through four control points, `t` in `0..1`.
fn catmull(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f64) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    let f = |a: f64, b: f64, c: f64, d: f64| {
        0.5 * ((2.0 * b)
            + (-a + c) * t
            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
            + (-a + 3.0 * b - 3.0 * c + d) * t3)
    };
    Vec3::new(
        f(p0.x, p1.x, p2.x, p3.x),
        f(p0.y, p1.y, p2.y, p3.y),
        f(p0.z, p1.z, p2.z, p3.z),
    )
}

/// The committed flythrough path: hero_eye → hero_air → mid_air → far_eye →
/// edge_out, with duplicated endpoints for the Catmull-Rom tangents.
fn path() -> Vec<CameraPose> {
    let wanted = ["hero_eye", "hero_air", "mid_air", "far_eye", "edge_out"];
    let poses = default_poses();
    let mut selected: Vec<CameraPose> = Vec::new();
    for name in wanted {
        if let Some(pose) = poses.iter().find(|pose| pose.name == name) {
            selected.push(CameraPose {
                name: pose.name,
                eye: pose.eye,
                target: pose.target,
            });
        }
    }
    assert_eq!(selected.len(), wanted.len(), "missing committed poses");
    selected
}

fn sample_path(poses: &[CameraPose], frame: usize, frames: usize) -> (Vec3, Vec3) {
    let segments = poses.len() - 1;
    let progress = (frame as f64 / (frames.max(1) as f64 - 1.0)).clamp(0.0, 1.0);
    let scaled = progress * segments as f64;
    let segment = (scaled.floor() as usize).min(segments - 1);
    let t = scaled - segment as f64;
    let p0 = poses[segment.saturating_sub(1)];
    let p1 = poses[segment];
    let p2 = poses[segment + 1];
    let p3 = poses[(segment + 2).min(poses.len() - 1)];
    (
        catmull(p0.eye, p1.eye, p2.eye, p3.eye, t),
        catmull(p0.target, p1.target, p2.target, p3.target, t),
    )
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 - 1.0) * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn main() -> Result<(), String> {
    let out_path = std::env::args()
        .nth(1)
        .filter(|arg| arg.ends_with(".json"))
        .unwrap_or_else(|| "harness/perf/clipmap_flythrough.json".to_string());
    let frames = env_usize("SDF_FLY_FRAMES", 1200);
    let width = env_usize("SDF_FLY_WIDTH", 1920) as u32;
    let height = env_usize("SDF_FLY_HEIGHT", 1080) as u32;
    let budget = env_usize("SDF_FLY_BUDGET", 2048);
    let capture = std::env::var("SDF_FLY_CAPTURE").ok();
    let capture_frame = env_usize("SDF_FLY_CAPTURE_FRAME", 0);

    let ctx = GpuContext::new_metal().map_err(|error| format!("Metal context: {error}"))?;
    let info = ctx.adapter_info();
    let world = LargeWorld::generate(LargeWorldParams::default());
    let scene = world.edits.to_node();
    println!("{}", world.summary());
    let settings = RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 2200.0,
    };
    let config = ClipmapConfig {
        coverage: Coverage::Ring,
        levels: 9,
        ..ClipmapConfig::default()
    };
    let poses = path();
    let (start_eye, _) = sample_path(&poses, 0, frames);
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;

    let plan_started = Instant::now();
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, start_eye).map_err(|error| format!("clipmap: {error}"))?,
        atlas_capacity(512),
    )
    .map_err(|error| format!("clipmap plan: {error}"))?;
    let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        ClipmapRenderConfig {
            width,
            height,
            atlas_side: 512,
            step_scale,
            normals: sdf_gpu::ClipmapNormalSource::default(),
        },
    )
    .map_err(|error| format!("clipmap stream init: {error}"))?;

    println!(
        "{} {:?} {}x{} · {} frames · budget {} bricks · plan {:.0} ms",
        info.name, info.backend, width, height, frames, budget, plan_ms
    );

    let mut render_times = Vec::with_capacity(frames);
    let mut frame_times = Vec::with_capacity(frames);
    let mut updates = 0usize;
    let mut total_baked = 0usize;
    let mut total_retired = 0usize;
    let mut max_pending = 0usize;
    let mut worst_pending_frame = 0usize;
    let mut published_levels = 0usize;
    let mut recenter_ms = 0.0;
    let mut plan_ms = 0.0;
    let mut bake_ms = 0.0;

    for frame in 0..frames {
        let (eye, target) = sample_path(&poses, frame, frames);
        let forward = (target - eye).normalize_or_zero();
        let camera = Camera::new(eye, target, Vec3::Y, 45.0_f64.to_radians());
        let before = Instant::now();
        let step = renderer
            .stream_step_interactive(eye, forward, camera.fov_y, budget)
            .map_err(|error| format!("frame {frame}: stream: {error}"))?;
        if let Some(error) = step.failed {
            return Err(format!("frame {frame}: stream transaction: {error}"));
        }
        let stream_ms = before.elapsed().as_secs_f64() * 1000.0;
        recenter_ms += step.recenter_ms;
        plan_ms += step.plan_ms;
        bake_ms += step.bake_ms;
        if step.started.is_some() {
            updates += 1;
        }
        total_baked += step.baked;
        if let Some(published) = &step.published {
            total_retired += published.retired as usize;
            published_levels += published.dirty_count();
        }
        if step.pending > max_pending {
            max_pending = step.pending;
            worst_pending_frame = frame;
        }

        let render_started = Instant::now();
        renderer
            .render(&camera, &settings, DebugView::Shaded)
            .map_err(|error| format!("frame {frame}: render: {error}"))?;
        ctx.wait()
            .map_err(|error| format!("frame {frame}: poll: {error}"))?;
        let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
        render_times.push(render_ms);
        frame_times.push(stream_ms + render_ms);

        if capture.is_some() && frame == capture_frame {
            let frame = renderer
                .read_frame()
                .map_err(|error| format!("capture read: {error}"))?;
            if let Some(path) = &capture {
                if let Some(parent) = std::path::Path::new(path).parent() {
                    fs::create_dir_all(parent)
                        .map_err(|error| format!("create {}: {error}", parent.display()))?;
                }
                fs::write(path, frame.image.to_ppm())
                    .map_err(|error| format!("write {path}: {error}"))?;
                println!("wrote {path}");
            }
        }
    }

    render_times.sort_by(|a, b| a.total_cmp(b));
    frame_times.sort_by(|a, b| a.total_cmp(b));
    let stats = renderer.stream().expect("stream").stats();
    let p50 = percentile(&render_times, 0.50);
    let p95 = percentile(&render_times, 0.95);
    let f50 = percentile(&frame_times, 0.50);
    let f95 = percentile(&frame_times, 0.95);
    let f99 = percentile(&frame_times, 0.99);
    println!(
        "render p50 {p50:.1} ms p95 {p95:.1} ms · frame p50 {f50:.1} p95 {f95:.1} p99 {f99:.1} ms"
    );
    println!(
        "{updates} recenters · {total_baked} edge bricks baked · {total_retired} retired · max pending {max_pending} at frame {worst_pending_frame} · {published_levels} level grids published"
    );
    println!(
        "stream cpu totals: recenter {:.1} ms · plan {:.1} ms · bake submit {:.1} ms",
        recenter_ms, plan_ms, bake_ms
    );

    let json = format!(
        "{{\n  \"version\": 1,\n  \"adapter\": \"{}\",\n  \"backend\": \"{:?}\",\n  \
         \"width\": {},\n  \"height\": {},\n  \"frames\": {},\n  \"budget\": {},\n  \
         \"plan_ms\": {:.3},\n  \"render_p50_ms\": {:.3},\n  \"render_p95_ms\": {:.3},\n  \
         \"frame_p50_ms\": {:.3},\n  \"frame_p95_ms\": {:.3},\n  \"frame_p99_ms\": {:.3},\n  \
         \"recenters\": {},\n  \"edge_baked\": {},\n  \"retired\": {},\n  \
         \"max_pending\": {},\n  \"worst_pending_frame\": {},\n  \"stream\": {{\
         \"updates\": {}, \"level_moves\": {}, \"reused\": {}, \"edge\": {}, \"empty\": {}, \
         \"baked\": {}, \"retired\": {}}}\n}}\n",
        info.name,
        info.backend,
        width,
        height,
        frames,
        budget,
        plan_ms,
        p50,
        p95,
        f50,
        f95,
        f99,
        updates,
        total_baked,
        total_retired,
        max_pending,
        worst_pending_frame,
        stats.updates,
        stats.level_moves,
        stats.reused,
        stats.edge,
        stats.empty,
        stats.baked,
        stats.retired,
    );
    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    fs::write(&out_path, json).map_err(|error| format!("write {out_path}: {error}"))?;
    println!("wrote {out_path}");
    Ok(())
}
