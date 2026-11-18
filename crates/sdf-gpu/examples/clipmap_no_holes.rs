//! Per-pose no-holes gate for the 2 km clipmap against the GPU teacher.
//!
//! Renders the world's folded tape with the teacher and the clipmap at a low
//! resolution, then compares hit masks. A "hole" is a block where the teacher
//! sees geometry and the clipmap sees none. Sub-cell thin features are allowed
//! to disappear pixel-wise (documented lossy trade), so the gate counts blocks
//! rather than pixels and requires whole visible regions, not single rails.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example clipmap_no_holes -- [width height]
//! ```
//!
//! Environment: `SDF_CLIPMAP_POSE` runs one pose; `SDF_CLIPMAP_REPORT=1` only
//! reports (never fails), for baselining.

use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{Camera, EditIndex, RenderSettings, Tape, Vec3, compile};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, GpuTeacher};

const BLOCK: usize = 8;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let width: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(160);
    let height: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(90);
    let pose_filter = std::env::var("SDF_CLIPMAP_POSE").ok();
    let report_only = std::env::var("SDF_CLIPMAP_REPORT").is_ok();

    let ctx = GpuContext::new_metal().map_err(|e| format!("Metal: {e}"))?;
    let world = LargeWorld::generate(LargeWorldParams::default());
    let scene = world.edits.to_node();
    let tape: Tape = compile(&scene).map_err(|e| format!("compile: {e}"))?;
    let index = EditIndex::build(&world.edits);
    let settings = RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 512,
        epsilon: 1e-3,
        max_distance: 2200.0,
    };
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;

    println!("{width}x{height}, block {BLOCK}x{BLOCK}");
    println!(
        "{:<10} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7} {:>7}",
        "pose", "t_hits", "shared", "missed", "false", "hole%", "solid", "iou", "ms"
    );

    let mut failures = 0usize;
    for pose in &world.poses {
        if pose_filter.as_deref().is_some_and(|name| name != pose.name) {
            continue;
        }
        let started = Instant::now();
        let camera = Camera::new(pose.eye, pose.target, Vec3::Y, 45.0_f64.to_radians());
        let teacher = GpuTeacher::new(ctx.device(), ctx.queue(), &tape, width, height, step_scale)
            .map_err(|e| format!("{} teacher: {e}", pose.name))?;
        teacher
            .render(&camera, &settings, DebugView::Shaded)
            .map_err(|e| format!("{} teacher render: {e}", pose.name))?;
        let teacher_frame = teacher
            .read_gbuffer()
            .map_err(|e| format!("{} teacher read: {e}", pose.name))?;

        let clipmap = Clipmap::around(
            ClipmapConfig {
                coverage: Coverage::Ring,
                ..ClipmapConfig::default()
            },
            pose.eye,
        )
        .map_err(|e| format!("{} clipmap: {e}", pose.name))?;
        let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512))
            .map_err(|e| format!("{} plan: {e}", pose.name))?;
        let mut renderer = ClipmapRenderer::new(
            ctx.device(),
            ctx.queue(),
            &world.edits,
            &index,
            plan,
            ClipmapRenderConfig {
                width,
                height,
                atlas_side: 512,
                step_scale,
                normals: sdf_gpu::ClipmapNormalSource::default(),
            },
        )
        .map_err(|e| format!("{} renderer: {e}", pose.name))?;
        renderer
            .build()
            .map_err(|e| format!("{} bake: {e}", pose.name))?;
        renderer
            .render(&camera, &settings, DebugView::Shaded)
            .map_err(|e| format!("{} render: {e}", pose.name))?;
        let clip_frame = renderer
            .read_frame()
            .map_err(|e| format!("{} read: {e}", pose.name))?;

        let mut teacher_hits = 0usize;
        let mut shared = 0usize;
        let mut missed = 0usize;
        let mut false_hits = 0usize;
        let blocks_x = (width as usize).div_ceil(BLOCK);
        let blocks_y = (height as usize).div_ceil(BLOCK);
        let mut covered_blocks = 0usize;
        let mut hole_blocks = 0usize;
        let mut solid_hole_blocks = 0usize;
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let mut tb = 0usize;
                let mut cb = 0usize;
                for y in by * BLOCK..((by + 1) * BLOCK).min(height as usize) {
                    for x in bx * BLOCK..((bx + 1) * BLOCK).min(width as usize) {
                        let i = y * width as usize + x;
                        if teacher_frame.hit[i] == 1 {
                            tb += 1;
                        }
                        if clip_frame.gbuffer.hit[i] == 1 {
                            cb += 1;
                        }
                    }
                }
                if tb > 0 {
                    covered_blocks += 1;
                    if cb == 0 {
                        hole_blocks += 1;
                        if tb * 4 >= BLOCK * BLOCK {
                            solid_hole_blocks += 1;
                        }
                    }
                }
            }
        }
        for i in 0..teacher_frame.pixel_count() {
            let t = teacher_frame.hit[i] == 1;
            let c = clip_frame.gbuffer.hit[i] == 1;
            if t {
                teacher_hits += 1;
            }
            match (t, c) {
                (true, true) => shared += 1,
                (true, false) => missed += 1,
                (false, true) => false_hits += 1,
                (false, false) => {}
            }
        }
        let iou = shared as f64 / (shared + missed + false_hits).max(1) as f64;
        let hole_pct = hole_blocks as f64 / covered_blocks.max(1) as f64 * 100.0;
        println!(
            "{:<10} {:>8} {:>8} {:>8} {:>8} {:>7.2}% {:>8} {:>7.4} {:>7.0}",
            pose.name,
            teacher_hits,
            shared,
            missed,
            false_hits,
            hole_pct,
            solid_hole_blocks,
            iou,
            started.elapsed().as_secs_f64() * 1000.0,
        );
        // Gate: no mostly-covered block may be empty, and the overall hit mask
        // must stay close. Pixel misses are the documented thin-feature trade.
        if !report_only && (solid_hole_blocks > 0 || hole_pct > 2.0 || iou < 0.97) {
            failures += 1;
            eprintln!(
                "{}: {} solid holes, {:.2}% hole blocks, IoU {:.4}",
                pose.name, solid_hole_blocks, hole_pct, iou
            );
        }
    }
    if failures > 0 {
        return Err(format!("{failures} pose(s) failed the no-holes gate"));
    }
    Ok(())
}
