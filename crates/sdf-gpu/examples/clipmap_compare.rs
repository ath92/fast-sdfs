//! A/B the clipmap against the single-cascade brickmap and the teacher.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example clipmap_compare -- [base_extent] [focus]
//! ```
//!
//! `focus` is `eye` (default, the viewer's rule) or `centre` (scene AABB centre).
//! Writes `artifacts/compare_<scene>_*.ppm` and prints image metrics.

use std::fs;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::{Camera, EditIndex, EditList, Image, Node, Preset, RenderSettings, Vec3};
use sdf_gpu::{
    BrickmapConfig, BrickmapRenderMode, ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext,
};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let base_extent: f64 = args
        .first()
        .and_then(|value| value.parse().ok())
        .unwrap_or(32.0);
    let focus_mode = args.get(1).map(String::as_str).unwrap_or("fitted");
    let coverage = args.get(2).map(String::as_str).unwrap_or("ring");
    let coverage = Coverage::from_name(coverage).unwrap_or(Coverage::Ring);
    let scene_name = args.get(3).map(String::as_str).unwrap_or("csg");
    let levels: u32 = args
        .get(4)
        .and_then(|value| value.parse().ok())
        .unwrap_or(9);

    let ctx = GpuContext::new_metal().map_err(|error| format!("Metal: {error}"))?;
    let scene: Node = if let Some(golden) = scene_name.strip_prefix("golden:") {
        sdf_core::golden_scenes()
            .into_iter()
            .find(|(name, _)| *name == golden)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("unknown golden scene {golden}"))?
    } else {
        Preset::from_name(scene_name)
            .ok_or_else(|| format!("unknown scene {scene_name}"))?
            .build()
    };
    let camera = Camera::new(
        Vec3::new(3.0, 2.2, 4.0),
        Vec3::ZERO,
        Vec3::Y,
        45.0_f64.to_radians(),
    );
    let settings = RenderSettings {
        width: 640,
        height: 480,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    };
    let scene_extent = scene.aabb().size().max_element();
    let fitted_config = sdf_core::fitted(&scene.aabb(), camera.eye, levels as u32, coverage);
    let (mut clipmap_config, fitted_focus) = fitted_config;
    let focus = match focus_mode {
        "centre" => {
            clipmap_config.base_extent = base_extent;
            scene.aabb().center()
        }
        "eye" => {
            clipmap_config.base_extent = base_extent;
            camera.eye
        }
        _ => fitted_focus,
    };
    if focus_mode == "fitted" {
        clipmap_config.base_extent = base_extent.max(clipmap_config.base_extent);
    }
    println!(
        "{scene_name} extent {scene_extent:.3} m · clipmap base {:.3} m · {levels} levels · \
         focus {focus_mode} {focus:?}",
        clipmap_config.base_extent
    );

    let teacher_frame = ctx.render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)?;
    let teacher = teacher_frame.image.clone();
    write(
        &teacher,
        &format!("artifacts/compare_{scene_name}_teacher.ppm"),
    )?;

    let _ = ctx.wait();

    let mut single = ctx.brickmap_renderer(
        &scene,
        BrickmapConfig {
            bake_source: sdf_gpu::BakeSource::PrunedTapes,
            brick_grid: 64,
            width: settings.width as u32,
            height: settings.height as u32,
            render_mode: BrickmapRenderMode::Lossy,
        },
    )?;
    single.build()?;
    single.render(&camera, &settings, DebugView::Shaded)?;
    let single_frame = single.read_frame()?;
    write(
        &single_frame.image,
        &format!("artifacts/compare_{scene_name}_single.ppm"),
    )?;

    let list = EditList::from_node(&scene).map_err(|error| format!("flatten: {error}"))?;
    let index = EditIndex::build(&list);
    let clipmap = Clipmap::around(
        ClipmapConfig {
            base_extent: clipmap_config.base_extent,
            levels,
            coverage,
            ..ClipmapConfig::default()
        },
        focus,
    )
    .map_err(|error| format!("clipmap: {error}"))?;
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512))
        .map_err(|error| format!("plan: {error}"))?;
    println!("clipmap slots {:?}", plan.level_slots());
    let mut clip = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &list,
        &index,
        plan,
        ClipmapRenderConfig {
            width: settings.width as u32,
            height: settings.height as u32,
            atlas_side: 512,
            step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
            normals: sdf_gpu::ClipmapNormalSource::default(),
        },
    )?;
    clip.build()?;
    clip.render(&camera, &settings, DebugView::Shaded)?;
    let clip_frame = clip.read_frame()?;
    write(
        &clip_frame.image,
        &format!("artifacts/compare_{scene_name}_clipmap.ppm"),
    )?;

    let diff = difference(&teacher, &clip_frame.image);
    write(&diff, &format!("artifacts/compare_{scene_name}_diff.ppm"))?;
    report(
        "single",
        &teacher,
        &single_frame.image,
        &single_frame.gbuffer.hit,
    );
    report(
        "clipmap",
        &teacher,
        &clip_frame.image,
        &clip_frame.gbuffer.hit,
    );
    // Depth comparison: where the teacher hit, did the clipmap hit the same
    // surface, or pass through it?
    let mut deeper = 0usize;
    let mut shallower = 0usize;
    let mut missing = 0usize;
    let mut worst = (0.0f32, 0usize);
    for i in 0..teacher_frame.gbuffer.pixel_count() {
        if teacher_frame.gbuffer.hit[i] == 0 {
            continue;
        }
        if clip_frame.gbuffer.hit[i] == 0 {
            missing += 1;
            continue;
        }
        let delta = clip_frame.gbuffer.depth[i] - teacher_frame.gbuffer.depth[i];
        if delta > 0.05 {
            deeper += 1;
            if delta > worst.0 {
                worst = (delta, i);
            }
        } else if delta < -0.05 {
            shallower += 1;
        }
    }
    let mut mask = Image::new(settings.width, settings.height);
    for i in 0..teacher_frame.gbuffer.pixel_count() {
        let x = i % settings.width;
        let y = i / settings.width;
        if teacher_frame.gbuffer.hit[i] == 0 {
            continue;
        }
        if clip_frame.gbuffer.hit[i] == 0 {
            mask.set(x, y, [0, 0, 255]);
            continue;
        }
        let delta = clip_frame.gbuffer.depth[i] - teacher_frame.gbuffer.depth[i];
        if delta > 0.05 {
            mask.set(x, y, [255, 0, 0]);
        }
    }
    write(
        &mask,
        &format!("artifacts/compare_{scene_name}_depthmask.ppm"),
    )?;
    println!(
        "depth: {missing} teacher-hit pixels missed, {deeper} deeper, {shallower} shallower, \
         worst deeper {:.2} m at pixel x {} y {} (teacher {:.3}, clip {:.3})",
        worst.0,
        worst.1 % settings.width,
        worst.1 / settings.width,
        teacher_frame.gbuffer.depth[worst.1],
        clip_frame.gbuffer.depth[worst.1],
    );
    let mut deeper_hist = [0usize; 6];
    for i in 0..teacher_frame.gbuffer.pixel_count() {
        if teacher_frame.gbuffer.hit[i] == 0 || clip_frame.gbuffer.hit[i] == 0 {
            continue;
        }
        let delta = clip_frame.gbuffer.depth[i] - teacher_frame.gbuffer.depth[i];
        let bucket = if delta > 2.0 {
            5
        } else if delta > 0.5 {
            4
        } else if delta > 0.1 {
            3
        } else if delta > 0.05 {
            2
        } else if delta > 0.01 {
            1
        } else {
            0
        };
        deeper_hist[bucket] += 1;
    }
    println!("depth delta buckets 0-1cm/1-5/5-10/10-50/50cm-2m/>2m: {deeper_hist:?}");
    Ok(())
}

fn write(image: &Image, path: &str) -> Result<(), String> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    fs::write(path, image.to_ppm()).map_err(|error| format!("{path}: {error}"))
}

fn difference(a: &Image, b: &Image) -> Image {
    let mut out = Image::new(a.width, a.height);
    for y in 0..a.height {
        for x in 0..a.width {
            let pa = a.pixel(x, y);
            let pb = b.pixel(x, y);
            out.set(
                x,
                y,
                [
                    pa[0].abs_diff(pb[0]).saturating_mul(4),
                    pa[1].abs_diff(pb[1]).saturating_mul(4),
                    pa[2].abs_diff(pb[2]).saturating_mul(4),
                ],
            );
        }
    }
    out
}

fn report(name: &str, reference: &Image, candidate: &Image, hit: &[u8]) {
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut count = 0usize;
    let mut max = 0u8;
    let mut mask = 0usize;
    for (index, &h) in hit.iter().enumerate() {
        let x = index % reference.width;
        let y = index / reference.width;
        let a = reference.pixel(x, y);
        let b = candidate.pixel(x, y);
        let d = (i32::from(a[0]) - i32::from(b[0])).abs()
            + (i32::from(a[1]) - i32::from(b[1])).abs()
            + (i32::from(a[2]) - i32::from(b[2])).abs();
        let d = d as f64 / 3.0;
        sum += d;
        sq += d * d;
        max = max.max(d.round() as u8);
        count += 1;
        if h == 0 {
            mask += 1;
        }
    }
    let mean = sum / count as f64;
    let rmse = (sq / count as f64).sqrt();
    let psnr = if rmse > 0.0 {
        20.0 * (255.0 / rmse).log10()
    } else {
        f64::INFINITY
    };
    println!(
        "{name:>8}: mean {mean:.2}/255, rmse {rmse:.2}, psnr {psnr:.1} dB, max {max}, misses {mask}"
    );
}
