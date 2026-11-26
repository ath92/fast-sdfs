//! Compare the static native clipmap trace at fixed camera poses.
//!
//! Run with `cargo run --release -p sdf-gpu --example clipmap_static_profile`.
//! The default matrix varies resolution, normals, and selective detail one at
//! a time. Pass committed pose names as arguments to select a subset. Use
//! SDF_STATIC_WARMUP and SDF_STATIC_FRAMES to set the frame counts.
//! Pass --counter-ab first to compare counter texture writes at native 1080p.
//! Pass --native first to time the 1080p control and print output fingerprints.
//! With --native, set SDF_STATIC_CAPTURE_DIR to save RGB, hit masks and ray depths.
//! Pass --trace-work first to collect untimed traversal and sampling counts at 1080p.
//!
//! Stdout is CSV. Render timings include CPU submission and a GPU completion
//! fence. Counter readbacks happen once per case, outside the measured frames.

use std::hash::{DefaultHasher, Hasher};
use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::{Camera, LargeWorld, LargeWorldParams, RenderSettings, Vec3};
use sdf_gpu::{
    ClipmapNormalSource, ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, GpuFrame,
};

const ATLAS_SIDE: u32 = 512;
const LEVELS: u32 = 9;

#[derive(Clone, Copy)]
struct Case {
    width: u32,
    height: u32,
    normals: ClipmapNormalSource,
    detail: bool,
}

impl Case {
    const fn control(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            normals: ClipmapNormalSource::Atlas,
            detail: true,
        }
    }
}

fn count(name: &str, default: usize) -> Result<usize, String> {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .map_err(|_| format!("{name} must be a nonnegative integer")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(format!("{name}: {error}")),
    }
}

fn percentile(sorted_ms: &[f64], percent: usize) -> f64 {
    sorted_ms[(sorted_ms.len() * percent).div_ceil(100) - 1]
}

fn fingerprint(frame: &GpuFrame) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write(&frame.image.pixels);
    hasher.write(&frame.gbuffer.hit);
    hasher.write(bytemuck::cast_slice(&frame.gbuffer.depth));
    hasher.write(bytemuck::cast_slice(&frame.gbuffer.normal));
    hasher.write(bytemuck::cast_slice(&frame.gbuffer.steps));
    hasher.write(bytemuck::cast_slice(&frame.gbuffer.sdf));
    hasher.finish()
}

fn compare_counter_writes(
    ctx: &GpuContext,
    renderer: &ClipmapRenderer,
    camera: &Camera,
    settings: &RenderSettings,
    warmup: usize,
    measured: usize,
) -> Result<[Vec<f64>; 2], String> {
    let mut timings = [Vec::with_capacity(measured), Vec::with_capacity(measured)];
    let total = warmup.checked_add(measured).ok_or("too many frames")?;
    for pair in 0..total {
        // Alternate which mode runs first so neither always follows the other.
        for offset in 0..2 {
            let mode = (pair + offset) % 2;
            let started = Instant::now();
            if mode == 0 {
                renderer.render(camera, settings, DebugView::Shaded)?;
            } else {
                renderer.render_without_counter_writes(camera, settings, DebugView::Shaded)?;
            }
            ctx.wait()?;
            if pair >= warmup {
                timings[mode].push(started.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }

    let counters = || {
        renderer
            .counters()
            .map(|c| (c.bricks, c.segments, c.coverage_scans))
    };
    renderer.render(camera, settings, DebugView::Shaded)?;
    let reference = renderer.read_frame()?;
    let reference_counts = counters()?;
    // Disturb both targets to detect stale color/depth and unwanted counter writes.
    let other_camera = Camera {
        target: camera.target + Vec3::new(4.0, 0.0, 0.0),
        ..*camera
    };
    renderer.render(&other_camera, settings, DebugView::Shaded)?;
    let other_frame = renderer.read_frame()?;
    let other_counts = counters()?;
    if other_frame.image.pixels == reference.image.pixels
        || other_frame.gbuffer.depth == reference.gbuffer.depth
        || other_counts == reference_counts
    {
        return Err("the alternate camera did not change the verification outputs".into());
    }
    drop(other_frame);
    renderer.render_without_counter_writes(camera, settings, DebugView::Shaded)?;
    let reduced = renderer.read_frame()?;
    if reduced.image.pixels != reference.image.pixels || reduced.gbuffer != reference.gbuffer {
        return Err("suppressing counter writes changed the shaded image or G-buffer".into());
    }
    if counters()? != other_counts {
        return Err("the render unexpectedly changed the counter target".into());
    }
    for times in &mut timings {
        times.sort_by(f64::total_cmp);
    }
    Ok(timings)
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1).peekable();
    let mode =
        args.next_if(|arg| matches!(arg.as_str(), "--counter-ab" | "--native" | "--trace-work"));
    let counter_ab = mode.as_deref() == Some("--counter-ab");
    let native_only = mode.as_deref() == Some("--native");
    let trace_work = mode.as_deref() == Some("--trace-work");
    let (warmup, measured) = if trace_work {
        (0, 0)
    } else {
        let measured = count("SDF_STATIC_FRAMES", 72)?;
        if measured == 0 {
            return Err("SDF_STATIC_FRAMES must be greater than zero".into());
        }
        (count("SDF_STATIC_WARMUP", 12)?, measured)
    };

    let world = LargeWorld::generate(LargeWorldParams::default());
    let scene = world.edits.to_node();
    let poses = args.collect::<Vec<_>>();
    let poses = if poses.is_empty() {
        vec![
            "hero_eye".to_string(),
            "hero_air".to_string(),
            "cave".to_string(),
        ]
    } else {
        poses
    };
    let poses = poses
        .iter()
        .map(|name| {
            world
                .poses
                .iter()
                .find(|pose| pose.name == name)
                .ok_or_else(|| format!("unknown clipmap pose {name}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let ctx = GpuContext::new_metal().map_err(|error| error.to_string())?;
    let adapter = ctx.adapter_info();
    let shape = ClipmapConfig {
        coverage: Coverage::Ring,
        levels: LEVELS,
        ..ClipmapConfig::default()
    };
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;
    let native = Case::control(1920, 1080);
    let cases = [
        native,
        Case::control(1600, 900),
        Case::control(1280, 720),
        Case {
            normals: ClipmapNormalSource::Field,
            ..native
        },
        Case {
            detail: false,
            ..native
        },
    ];

    eprintln!(
        "{} {:?} · {}",
        adapter.name,
        adapter.backend,
        world.summary()
    );
    if trace_work {
        eprintln!("ring, {LEVELS} levels, {ATLAS_SIDE}³ atlas, untimed trace work capture");
        println!(
            "pose,width,height,level_dda_per_ray,detail_dda_per_ray,march_samples_per_ray,grazing_samples_per_ray,grazing_samples_per_scan"
        );
    } else if counter_ab {
        println!(
            "pose,width,height,counter_writes,render_p50_ms,render_p95_ms,render_p99_ms,render_max_ms"
        );
    } else {
        println!(
            "pose,width,height,normals,detail,plan_ms,build_ms,render_p50_ms,render_p95_ms,render_p99_ms,render_max_ms,persistent_mib,detail_slots,bricks_per_ray,segments_per_ray,coverage_scans_per_ray"
        );
    }
    if !trace_work {
        eprintln!(
            "ring, {LEVELS} levels, {ATLAS_SIDE}³ atlas, {warmup} warm-up + {measured} measured frames per case"
        );
    }
    let cases = if counter_ab || native_only || trace_work {
        &cases[..1]
    } else {
        &cases
    };
    for pose in poses {
        let camera = Camera::new(pose.eye, pose.target, Vec3::Y, 45.0_f64.to_radians());
        let started = Instant::now();
        let plan = ClipmapPlan::plan(
            &scene,
            Clipmap::around(shape, pose.eye).map_err(|error| error.to_string())?,
            atlas_capacity(ATLAS_SIDE),
        )
        .map_err(|error| error.to_string())?;
        let plan_ms = started.elapsed().as_secs_f64() * 1000.0;

        for &case in cases {
            let config = ClipmapRenderConfig {
                width: case.width,
                height: case.height,
                atlas_side: ATLAS_SIDE,
                step_scale,
                normals: case.normals,
            };
            let settings = RenderSettings {
                width: case.width as usize,
                height: case.height as usize,
                max_steps: 256,
                epsilon: 1e-3,
                max_distance: 2200.0,
            };

            let started = Instant::now();
            let renderer = if case.detail {
                ClipmapRenderer::new_refined_list(
                    ctx.device(),
                    ctx.queue(),
                    &scene,
                    &world.edits,
                    plan.clone(),
                    config,
                    &world.detail_regions,
                    true,
                )?
            } else {
                ClipmapRenderer::new_streaming_list(
                    ctx.device(),
                    ctx.queue(),
                    &world.edits,
                    plan.clone(),
                    config,
                )?
            };
            ctx.wait()?;
            let build_ms = started.elapsed().as_secs_f64() * 1000.0;

            if counter_ab {
                let mode_timings =
                    compare_counter_writes(&ctx, &renderer, &camera, &settings, warmup, measured)
                        .map_err(|error| format!("{}: {error}", pose.name))?;
                for (write, times) in [true, false].into_iter().zip(mode_timings) {
                    println!(
                        "{},{},{},{write},{:.3},{:.3},{:.3},{:.3}",
                        pose.name,
                        case.width,
                        case.height,
                        percentile(&times, 50),
                        percentile(&times, 95),
                        percentile(&times, 99),
                        percentile(&times, 100),
                    );
                }
                eprintln!(
                    "{}: shaded image and G-buffer match, counter writes verified",
                    pose.name
                );
                continue;
            }
            if trace_work {
                renderer.render(&camera, &settings, DebugView::Shaded)?;
                let reference = renderer.read_frame()?;
                let counters = renderer.counters()?;
                let work = renderer.measure_trace_work(&camera, &settings)?;
                let diagnostic = renderer.read_frame()?;
                if diagnostic.image.pixels != reference.image.pixels
                    || diagnostic.gbuffer != reference.gbuffer
                {
                    return Err(format!(
                        "{}: trace work capture changed the frame",
                        pose.name
                    ));
                }
                eprintln!(
                    "{}: trace work frame matches control ({:016x})",
                    pose.name,
                    fingerprint(&reference),
                );
                let rays = counters.pixels as f64;
                println!(
                    "{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4}",
                    pose.name,
                    case.width,
                    case.height,
                    work.level_dda_iterations as f64 / rays,
                    work.detail_dda_iterations as f64 / rays,
                    work.march_field_samples as f64 / rays,
                    work.grazing_field_samples as f64 / rays,
                    work.grazing_field_samples as f64 / counters.coverage_scans.max(1) as f64,
                );
                continue;
            }
            for _ in 0..warmup {
                renderer.render(&camera, &settings, DebugView::Shaded)?;
                ctx.wait()?;
            }
            let mut times = Vec::with_capacity(measured);
            for _ in 0..measured {
                let started = Instant::now();
                renderer.render(&camera, &settings, DebugView::Shaded)?;
                ctx.wait()?;
                times.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(f64::total_cmp);
            let stats = renderer.stats();
            let counters = renderer.counters()?;
            if native_only {
                let frame = renderer.read_frame()?;
                eprintln!(
                    "{}: image and G-buffer fingerprint {:016x}, exact counter totals {}/{}/{}",
                    pose.name,
                    fingerprint(&frame),
                    counters.bricks,
                    counters.segments,
                    counters.coverage_scans,
                );
                if let Some(dir) = std::env::var_os("SDF_STATIC_CAPTURE_DIR") {
                    let dir = std::path::PathBuf::from(dir);
                    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                    for (extension, data) in [
                        ("ppm", frame.image.to_ppm().as_slice()),
                        ("hit", frame.gbuffer.hit.as_slice()),
                        ("depth", bytemuck::cast_slice(&frame.gbuffer.depth)),
                    ] {
                        std::fs::write(dir.join(format!("{}.{extension}", pose.name)), data)
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
            println!(
                "{},{},{},{},{},{plan_ms:.3},{build_ms:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.4},{:.4},{:.4}",
                pose.name,
                case.width,
                case.height,
                case.normals.short(),
                case.detail,
                percentile(&times, 50),
                percentile(&times, 95),
                percentile(&times, 99),
                percentile(&times, 100),
                stats.persistent_bytes as f64 / (1024.0 * 1024.0),
                stats.detail_slots,
                counters.bricks_per_ray(),
                counters.segments_per_ray(),
                counters.coverage_scans_per_ray(),
            );
        }
    }
    Ok(())
}
