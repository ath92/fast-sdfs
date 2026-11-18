//! Measure the clipmap hit-normal sources against the exact teacher.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example clipmap_normals_measure -- [out.json]
//! ```
//!
//! Environment:
//! - `SDF_CLIPMAP_WIDTH` / `SDF_CLIPMAP_HEIGHT` — output size (default 1280×720)
//! - `SDF_CLIPMAP_POSE` — only this committed pose name
//! - `SDF_NORMAL_SOURCES` — comma list of `field,atlas` (default both)
//! - `SDF_NORMAL_COMPARE=0` — skip the teacher and the normal statistics, so a
//!   full-resolution run only measures bake and render cost (the exact teacher
//!   costs a 1503-edit fold per sample and cannot run at 720p in one submit)
//! - `SDF_NORMAL_CAPTURE_DIR` — write shaded and angle-error PPMs
//!
//! Every pose rebuilds the 2 km stack per source, so bake and render costs are
//! like-for-like. Normal error is measured against the tape-exact teacher
//! G-buffer at the same camera.
//!
//! The pixel filter matters more than usual here. A normal is only well posed
//! where the surface is locally smooth and not viewed edge-on: a box crease or
//! a rail thinner than a voxel flips the normal on a sub-voxel shift, and a
//! grazing surface turns a millimetre of depth error into degrees. `same_surface`
//! therefore keeps only pixels where both paths hit the same surface, the
//! teacher's own 3x3 depth is continuous, its 3x3 normals agree to 5 degrees,
//! and the incidence angle is under ~72 degrees. That biases the statistic
//! towards the smooth patches where flat shading is actually judged, and the
//! excluded fraction is reported.

use std::collections::BTreeMap;
use std::fs;
use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{Camera, EditIndex, GBuffer, Image, RenderSettings, Vec3};
use sdf_gpu::{ClipmapNormalSource, ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// The repo's `shade()` from `clipmap_trace.wgsl`, on a CPU normal.
fn shade(n: [f32; 3], light: [f32; 3]) -> f32 {
    let ndl = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]).max(0.0);
    let base = 0.78 * (0.18 + 0.82 * ndl);
    let sky = 0.28 * (0.5 + 0.5 * n[1]) * 0.35;
    base + 0.12 + sky
}

fn angle_degrees(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    dot.clamp(-1.0, 1.0).acos().to_degrees()
}

fn percentile(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f32 - 1.0) * p).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

#[derive(Default, Clone)]
struct NormalStats {
    pixels: usize,
    mean: f64,
    p50: f32,
    p95: f32,
    p99: f32,
    max: f32,
    over_2deg: f64,
    shade_psnr: f64,
    shade_mean_err: f64,
    step_p999: f32,
    differing: usize,
}

/// Per-pixel view directions, matching the trace shader's camera construction.
fn view_directions(camera: &Camera, width: usize, height: usize) -> Vec<[f32; 3]> {
    let forward = (camera.target - camera.eye).normalize_or_zero();
    let right = forward.cross(camera.up).normalize_or_zero();
    let up = right.cross(forward);
    let tan_half = (camera.fov_y * 0.5).tan();
    let aspect = width as f64 / height as f64;
    let mut dirs = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let u = (x as f64 + 0.5) / width as f64 * 2.0 - 1.0;
            let v = 1.0 - (y as f64 + 0.5) / height as f64 * 2.0;
            let d = forward + right * (u * tan_half * aspect) + up * (v * tan_half);
            let d = d.normalize_or_zero();
            dirs.push([d.x as f32, d.y as f32, d.z as f32]);
        }
    }
    dirs
}

fn not_grazing(normal: [f32; 3], dir: [f32; 3]) -> bool {
    -(normal[0] * dir[0] + normal[1] * dir[1] + normal[2] * dir[2]) > 0.30
}

/// True where a normal comparison is meaningful; see the module docs.
fn same_surface(clip: &GBuffer, teacher: &GBuffer, i: usize) -> bool {
    if teacher.hit[i] != 1 || clip.hit[i] != 1 {
        return false;
    }
    let a = f64::from(clip.depth[i]);
    let b = f64::from(teacher.depth[i]);
    if (a - b).abs() > 0.05 + 0.01 * b.abs() {
        return false;
    }
    let x = i % teacher.width;
    let y = i / teacher.width;
    let tolerance = 0.05 + 0.02 * b.abs();
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            let nx = x as i64 + dx;
            let ny = y as i64 + dy;
            if nx < 0 || ny < 0 || nx >= teacher.width as i64 || ny >= teacher.height as i64 {
                continue;
            }
            let j = ny as usize * teacher.width + nx as usize;
            if teacher.hit[j] != 1 {
                return false;
            }
            if (f64::from(teacher.depth[j]) - b).abs() > tolerance {
                return false;
            }
            if angle_degrees(teacher.normal[j], teacher.normal[i]) > 5.0 {
                return false;
            }
        }
    }
    true
}

// The pixel index is the comparison key: `same_surface` walks a 3x3
// neighbourhood, so iterating values instead of indices would lose it.
#[allow(clippy::needless_range_loop)]
fn normal_stats(
    clip: &GBuffer,
    teacher: &GBuffer,
    light: [f32; 3],
    dirs: &[[f32; 3]],
) -> NormalStats {
    let mut angles = Vec::new();
    let mut square_error = 0.0f64;
    let mut absolute_error = 0.0f64;
    for i in 0..teacher.pixel_count() {
        if !same_surface(clip, teacher, i) || !not_grazing(teacher.normal[i], dirs[i]) {
            continue;
        }
        angles.push(angle_degrees(clip.normal[i], teacher.normal[i]));
        let a = shade(clip.normal[i], light);
        let b = shade(teacher.normal[i], light);
        let d = f64::from(a - b);
        square_error += d * d;
        absolute_error += d.abs();
    }
    let mut sorted = angles.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut steps = Vec::new();
    for y in 0..teacher.height {
        for x in 0..teacher.width - 1 {
            let a = y * teacher.width + x;
            let b = a + 1;
            if same_surface(clip, teacher, a)
                && same_surface(clip, teacher, b)
                && not_grazing(teacher.normal[a], dirs[a])
                && not_grazing(teacher.normal[b], dirs[b])
            {
                steps.push((shade(clip.normal[a], light) - shade(clip.normal[b], light)).abs());
            }
        }
    }
    steps.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len().max(1) as f64;
    NormalStats {
        pixels: sorted.len(),
        mean: sorted.iter().map(|v| f64::from(*v)).sum::<f64>() / n,
        p50: percentile(&sorted, 0.5),
        p95: percentile(&sorted, 0.95),
        p99: percentile(&sorted, 0.99),
        max: sorted.last().copied().unwrap_or(0.0),
        over_2deg: sorted.iter().filter(|v| **v > 2.0).count() as f64 / n,
        // Shading is area-weighted, so it is not dominated by the ill-posed
        // tails the angle percentiles pick up.
        shade_psnr: if square_error <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (n / square_error).log10()
        },
        shade_mean_err: absolute_error / n,
        step_p999: percentile(&steps, 0.999),
        differing: 0,
    }
}

fn hit_iou(a: &GBuffer, b: &GBuffer) -> f64 {
    let mut shared = 0usize;
    let mut either = 0usize;
    for i in 0..a.pixel_count() {
        let (ha, hb) = (a.hit[i] == 1, b.hit[i] == 1);
        if ha && hb {
            shared += 1;
        }
        if ha || hb {
            either += 1;
        }
    }
    shared as f64 / either.max(1) as f64
}

fn write_ppm(path: &str, frame: &Image) -> Result<(), String> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    fs::write(path, frame.to_ppm()).map_err(|error| format!("write {path}: {error}"))
}

fn main() -> Result<(), String> {
    let out_path = std::env::args()
        .nth(1)
        .filter(|arg| arg.ends_with(".json"))
        .unwrap_or_else(|| "harness/perf/clipmap_normals_seed0.json".to_string());
    let width = env_u32("SDF_CLIPMAP_WIDTH", 1280);
    let height = env_u32("SDF_CLIPMAP_HEIGHT", 720);
    let pose_filter = std::env::var("SDF_CLIPMAP_POSE").ok();
    let capture_dir = std::env::var("SDF_NORMAL_CAPTURE_DIR").ok();
    let compare = std::env::var("SDF_NORMAL_COMPARE")
        .map(|value| value != "0")
        .unwrap_or(true);
    let sources: Vec<ClipmapNormalSource> = std::env::var("SDF_NORMAL_SOURCES")
        .unwrap_or_else(|_| "field,atlas".to_string())
        .split(',')
        .filter_map(|name| ClipmapNormalSource::from_name(name.trim()))
        .collect();
    if sources.is_empty() {
        return Err("SDF_NORMAL_SOURCES selected no source".to_string());
    }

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
        coverage: Coverage::Ring,
        levels: env_u32("SDF_CLIPMAP_LEVELS", 9),
        ..ClipmapConfig::default()
    };
    let light = {
        let l = Vec3::new(-0.35, 0.8, 0.45).normalize();
        [l.x as f32, l.y as f32, l.z as f32]
    };
    println!(
        "{} {:?} {}x{} · {} levels · base {:.0} m · sources {:?} · compare {}\n",
        info.name,
        info.backend,
        width,
        height,
        config.levels,
        config.base_extent,
        sources.iter().map(|s| s.short()).collect::<Vec<_>>(),
        compare,
    );
    if compare {
        println!(
            "{:<9} {:<6} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6} {:>7} {:>8} {:>6} {:>6} {:>8} {:>7}",
            "pose",
            "src",
            "bake",
            "render",
            "p50°",
            "p95°",
            "p99°",
            "mean°",
            "shPNR",
            "shMean%",
            "step%",
            ">2°",
            "footMB",
            "IoU"
        );
    } else {
        println!(
            "{:<9} {:<6} {:>7} {:>7} {:>8} {:>8}",
            "pose", "src", "bake", "render", "footMB", "atlasMB"
        );
    }

    let mut rows = Vec::new();
    for pose in &world.poses {
        if pose_filter.as_deref().is_some_and(|name| name != pose.name) {
            continue;
        }
        let camera = Camera::new(pose.eye, pose.target, Vec3::Y, 45.0_f64.to_radians());
        let dirs = view_directions(&camera, settings.width, settings.height);
        let teacher = if compare {
            Some(
                ctx.render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
                    .map_err(|error| format!("{}: teacher: {error}", pose.name))?,
            )
        } else {
            None
        };
        if let (Some(dir), Some(teacher)) = (&capture_dir, teacher.as_ref()) {
            write_ppm(&format!("{dir}/{}.ppm", pose.name), &teacher.image)?;
        }
        let mut summary = Vec::new();
        let mut level_json: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();

        for &source in &sources {
            let clipmap = Clipmap::around(config, pose.eye)
                .map_err(|error| format!("{}: {error}", pose.name))?;
            let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512))
                .map_err(|error| format!("{}: plan: {error}", pose.name))?;
            let render_config = ClipmapRenderConfig {
                width,
                height,
                atlas_side: 512,
                step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
                normals: source,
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
            let build_started = Instant::now();
            renderer
                .build()
                .map_err(|error| format!("{}: bake: {error}", pose.name))?;
            let build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
            let stats = renderer.stats();

            let mut times = Vec::new();
            for _ in 0..7 {
                let started = Instant::now();
                renderer
                    .render(&camera, &settings, DebugView::Shaded)
                    .map_err(|error| format!("{}: render: {error}", pose.name))?;
                ctx.wait()
                    .map_err(|error| format!("{}: poll: {error}", pose.name))?;
                times.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let p50_ms = times[times.len() / 2];
            let min_ms = times[0];

            let (normals, iou, filtered) = if let Some(teacher) = teacher.as_ref() {
                let frame = renderer
                    .read_frame()
                    .map_err(|error| format!("{}: read: {error}", pose.name))?;
                let mut normals = normal_stats(&frame.gbuffer, &teacher.gbuffer, light, &dirs);
                normals.differing = (0..teacher.gbuffer.pixel_count())
                    .filter(|i| {
                        same_surface(&frame.gbuffer, &teacher.gbuffer, *i)
                            && angle_degrees(frame.gbuffer.normal[*i], teacher.gbuffer.normal[*i])
                                > 0.01
                    })
                    .count();
                let iou = hit_iou(&frame.gbuffer, &teacher.gbuffer);
                let filtered = (0..teacher.gbuffer.pixel_count())
                    .filter(|i| same_surface(&frame.gbuffer, &teacher.gbuffer, *i))
                    .count();

                // Per approximate owning level: ring coverage gives level L the
                // interval [extent/4, extent/2), and extents double per level.
                let base = config.base_extent;
                let mut buckets: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
                #[allow(clippy::needless_range_loop)]
                for i in 0..teacher.gbuffer.pixel_count() {
                    if !same_surface(&frame.gbuffer, &teacher.gbuffer, i)
                        || !not_grazing(teacher.gbuffer.normal[i], dirs[i])
                    {
                        continue;
                    }
                    let t = f64::from(teacher.gbuffer.depth[i]).max(base * 0.5);
                    let level = (t / (base * 0.5))
                        .log2()
                        .floor()
                        .clamp(0.0, f64::from(config.levels - 1));
                    buckets.entry(level as u32).or_default().push(i);
                }
                let mut rows_for_source = Vec::new();
                for (level, indices) in buckets {
                    let mut angles: Vec<f32> = indices
                        .iter()
                        .map(|&i| angle_degrees(frame.gbuffer.normal[i], teacher.gbuffer.normal[i]))
                        .collect();
                    angles.sort_by(|a, b| a.total_cmp(b));
                    println!(
                        "{:<9} {:<6} L{:<5} {:>7} px · p50 {:5.2} p95 {:5.2} p99 {:5.2} max {:6.2}",
                        pose.name,
                        source.short(),
                        level,
                        angles.len(),
                        percentile(&angles, 0.5),
                        percentile(&angles, 0.95),
                        percentile(&angles, 0.99),
                        angles.last().copied().unwrap_or(0.0)
                    );
                    rows_for_source.push(format!(
                        "{{\"level\": {}, \"pixels\": {}, \"normal_p50_deg\": {:.3}, \
                         \"normal_p95_deg\": {:.3}, \"normal_p99_deg\": {:.3}, \
                         \"normal_max_deg\": {:.3}}}",
                        level,
                        angles.len(),
                        percentile(&angles, 0.5),
                        percentile(&angles, 0.95),
                        percentile(&angles, 0.99),
                        angles.last().copied().unwrap_or(0.0)
                    ));
                }
                level_json.insert(source.short(), rows_for_source);

                if let Some(dir) = &capture_dir {
                    write_ppm(
                        &format!("{dir}/{}_{}.ppm", pose.name, source.short()),
                        &frame.image,
                    )?;
                    let mut image = Image::new(teacher.gbuffer.width, teacher.gbuffer.height);
                    for i in 0..teacher.gbuffer.pixel_count() {
                        let (r, g, b) = if same_surface(&frame.gbuffer, &teacher.gbuffer, i) {
                            let a =
                                angle_degrees(frame.gbuffer.normal[i], teacher.gbuffer.normal[i]);
                            let v = ((a / 30.0).clamp(0.0, 1.0) * 255.0) as u8;
                            (v, v, v)
                        } else {
                            (255, 255, 255)
                        };
                        let o = i * 3;
                        image.pixels[o] = r;
                        image.pixels[o + 1] = g;
                        image.pixels[o + 2] = b;
                    }
                    write_ppm(
                        &format!("{dir}/{}_{}_angle.ppm", pose.name, source.short()),
                        &image,
                    )?;
                }
                (normals, iou, filtered)
            } else {
                (NormalStats::default(), 0.0, 0)
            };

            if compare {
                println!(
                    "{:<9} {:<6} {:>7.0} {:>7.1} {:>6.2} {:>6.2} {:>6.2} {:>6.2} {:>7.1} {:>7.2}% {:>5.2}% {:>5.1}% {:>8.1} {:>7.4}",
                    pose.name,
                    source.short(),
                    build_ms,
                    p50_ms,
                    normals.p50,
                    normals.p95,
                    normals.p99,
                    normals.mean,
                    normals.shade_psnr,
                    normals.shade_mean_err * 100.0,
                    normals.step_p999 * 100.0,
                    normals.over_2deg * 100.0,
                    stats.persistent_bytes as f64 / (1024.0 * 1024.0),
                    iou,
                );
            } else {
                println!(
                    "{:<9} {:<6} {:>7.0} {:>7.1} {:>8.1} {:>8.1}",
                    pose.name,
                    source.short(),
                    build_ms,
                    p50_ms,
                    stats.persistent_bytes as f64 / (1024.0 * 1024.0),
                    stats.normal_atlas_bytes as f64 / (1024.0 * 1024.0),
                );
            }

            summary.push(format!(
                "      {{\"source\": \"{}\", \"bake_ms\": {:.1}, \"render_ms\": {:.2}, \
                 \"normal_p50_deg\": {:.3}, \"normal_p95_deg\": {:.3}, \"normal_p99_deg\": {:.3}, \
                 \"normal_mean_deg\": {:.3}, \"normal_max_deg\": {:.3}, \
                 \"render_min_ms\": {:.2}, \"normal_over_2deg\": {:.4}, \"shade_psnr_db\": {:.2}, \
                 \"shade_mean_err\": {:.5}, \"shade_step_p999\": {:.4}, \
                 \"compared_pixels\": {}, \"same_surface_pixels\": {}, \"differing_normals\": {}, \
                 \"hit_iou\": {:.5}, \"persistent_bytes\": {}, \"atlas_bytes\": {}, \
                 \"normal_atlas_bytes\": {} }}",
                source.short(),
                build_ms,
                p50_ms,
                normals.p50,
                normals.p95,
                normals.p99,
                min_ms,
                normals.mean,
                normals.max,
                normals.over_2deg,
                // JSON has no infinity; a perfect match is reported as 99 dB.
                if normals.shade_psnr.is_finite() {
                    normals.shade_psnr.min(99.0)
                } else {
                    99.0
                },
                normals.shade_mean_err,
                normals.step_p999,
                normals.pixels,
                filtered,
                normals.differing,
                iou,
                stats.persistent_bytes,
                stats.atlas_bytes,
                stats.normal_atlas_bytes,
            ));
        }

        let levels: Vec<String> = level_json
            .iter()
            .map(|(source, rows)| format!("\"{source}\": [{}]", rows.join(", ")))
            .collect();
        rows.push(format!(
            "    {{\"pose\": \"{}\", \"sources\": [\n{}\n    ], \"levels\": {{{}}}}}",
            pose.name,
            summary.join(",\n"),
            levels.join(", ")
        ));
    }

    let out = format!(
        "{{\n  \"version\": 1,\n  \"adapter\": \"{}\",\n  \"backend\": \"{:?}\",\n  \"width\": {},\n  \"height\": {},\n  \"coverage\": \"ring\",\n  \"base_extent\": {:.1},\n  \"levels\": {},\n  \"atlas_side\": 512,\n  \"compare\": {},\n  \"cases\": [\n{}\n  ]\n}}\n",
        info.name,
        info.backend,
        width,
        height,
        config.base_extent,
        config.levels,
        compare,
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
