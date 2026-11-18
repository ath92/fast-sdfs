//! A/B pinned fine patches: cargo run --release -p sdf-gpu --example selective_detail_measure -- /tmp/detail
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::{Camera, EditIndex, LargeWorld, LargeWorldParams, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};
use std::time::Instant;
fn main() -> Result<(), String> {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/selective-detail".into());
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let ctx = GpuContext::new_metal().map_err(|e| e.to_string())?;
    let world = LargeWorld::generate(LargeWorldParams::default());
    let scene = world.edits.to_node();
    let index = EditIndex::build(&world.edits);
    let config = ClipmapRenderConfig {
        width: 1280,
        height: 720,
        atlas_side: 512,
        step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    };
    let settings = RenderSettings {
        width: 1280,
        height: 720,
        max_steps: 256,
        epsilon: 0.001,
        max_distance: 2200.0,
    };
    for pose in world
        .poses
        .iter()
        .filter(|p| p.name == "hero_eye" || p.name == "hero_air")
    {
        let shape = ClipmapConfig {
            coverage: Coverage::Ring,
            ..Default::default()
        };
        let plan = ClipmapPlan::plan(
            &scene,
            Clipmap::around(shape, pose.eye).map_err(|e| e.to_string())?,
            atlas_capacity(512),
        )
        .map_err(|e| e.to_string())?;
        let camera = Camera::new(pose.eye, pose.target, Vec3::Y, 45.0_f64.to_radians());
        for refined in [false, true] {
            let started = Instant::now();
            let renderer = if refined {
                ClipmapRenderer::new_refined(
                    ctx.device(),
                    ctx.queue(),
                    &scene,
                    plan.clone(),
                    config,
                    &world.detail_regions,
                    true,
                )?
            } else {
                let mut renderer = ClipmapRenderer::new(
                    ctx.device(),
                    ctx.queue(),
                    &world.edits,
                    &index,
                    plan.clone(),
                    config,
                )?;
                renderer.build()?;
                renderer
            };
            ctx.wait().map_err(|e| e.to_string())?;
            let build_ms = started.elapsed().as_secs_f64() * 1000.0;
            let mut times = Vec::new();
            for frame in 0..33 {
                let start = Instant::now();
                renderer.render(&camera, &settings, DebugView::Shaded)?;
                ctx.wait().map_err(|e| e.to_string())?;
                if frame >= 3 {
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            times.sort_by(f64::total_cmp);
            println!(
                "{} refined={refined} build={build_ms:.0} ms render p50={:.2} p95={:.2} ms slots={} detail={} occupancy={:.1}%",
                pose.name,
                times[15],
                times[28],
                renderer.stats().total_slots,
                renderer.stats().detail_slots,
                renderer.stats().occupancy() * 100.0
            );
            let frame = renderer.read_frame()?;
            std::fs::write(
                format!("{dir}/{}-{refined}.ppm", pose.name),
                frame.image.to_ppm(),
            )
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
