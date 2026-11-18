//! Continuous-animation benchmark: the plan's Milestone A workload.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example clipmap_animation -- [out.json]
//! ```
//!
//! Drives the shared [`AnimationScenario`] generator through the revision
//! driver, so desired poses are sampled at 60 Hz, coalesced per handle, and
//! admitted as one immutable target at a time. Every frame records the whole
//! pipeline: command preparation, admission, stream update, render, and the
//! simulation age of the geometry that is actually on screen.
//!
//! Environment:
//! - `SDF_ANIM_SCENARIO` — scenario name (default `trailing_union`); see
//!   `AnimationScenario::ALL`
//! - `SDF_ANIM_FRAMES` — measured frames (default 600, ten seconds at 60 Hz)
//! - `SDF_ANIM_WIDTH` / `SDF_ANIM_HEIGHT` — output size (default 1280×720)
//! - `SDF_ANIM_BUDGET` — planned/baked level bricks per frame (default 4096)
//! - `SDF_ANIM_SCENE` — `world` (default) or `stress` (~10k edits)
//! - `SDF_ANIM_DETAIL` — `0` disables the world's default fine patches
//! - `SDF_ANIM_MODE` — `replay` (default) or `realtime`
//! - `SDF_ANIM_SPEED` — realtime playback speed multiplier (default 1.0)
//! - `SDF_ANIM_CAPTURE` — write a PPM every `SDF_ANIM_CAPTURE_EVERY` frames
//!
//! Replay samples a fixed `frame / 60` simulation clock and reports throughput;
//! it is not a display-performance claim. Realtime samples elapsed monotonic
//! time, applies only the newest sample (no catch-up burst), and reports missed
//! deadlines and skipped intermediate samples.
//!
//! The trace is one JSON object per frame, written next to the summary.
//! Timings are CPU submit and device-completion separated; there are no GPU
//! timestamp queries yet, so GPU bake time is reported as an explicit wait,
//! not as an on-device measurement.

use std::collections::BTreeMap;
use std::fs;
use std::time::{Duration, Instant};

use sdf_core::animation_state::RevisionDriver;
use sdf_core::animation_workload::{
    AnimationInstance, AnimationScenario, CameraSample, FIXED_STEP_S, recenter_crossings,
};
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::revision::EditHandle;
use sdf_core::{Camera, Node, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};

const LEVEL0_BRICK: f64 = 0.25;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_string(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn json_escape(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 - 1.0) * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn stats(values: &mut [f64]) -> (f64, f64, f64, f64) {
    values.sort_by(|a, b| a.total_cmp(b));
    (
        percentile(values, 0.50),
        percentile(values, 0.95),
        percentile(values, 0.99),
        values.last().copied().unwrap_or(0.0),
    )
}

fn worktree_dirty() -> bool {
    std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| !output.stdout.is_empty())
        .unwrap_or(false)
}

fn commit_id() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Cheap cone test: is the mover's bounding sphere anywhere near the view?
fn in_view(sample: &CameraSample, aspect: f64, center: Vec3, radius: f64) -> bool {
    let forward = sample.forward();
    let to_center = center - sample.eye;
    let distance = to_center.length();
    if distance <= radius {
        return true;
    }
    let along = to_center.dot(forward);
    if along < -radius {
        return false;
    }
    let tan_half = (sample.fov_y * 0.5).tan();
    let lateral = (to_center - forward * along).length();
    lateral <= radius + along.max(0.0) * tan_half * (1.0 + aspect)
}

#[derive(Clone, Debug, Default)]
struct FrameTrace {
    frame: usize,
    time_ms: f64,
    sequence: u64,
    desired_ms: f64,
    admitted_ms: f64,
    published_ms: f64,
    geometry_age_ms: Option<f64>,
    visible_geometry_age_ms: Option<f64>,
    unpublished_handles: usize,
    replay_lag_samples: Option<f64>,
    completed_wall_ms: f64,
    focus_lag_m: f64,
    prepare_ms: f64,
    update_cpu_ms: f64,
    update_gpu_ms: f64,
    render_ms: f64,
    frame_ms: f64,
    publication: bool,
    revision: u64,
    dirty_levels: usize,
    dirty_cells: u64,
    upload_bytes: u64,
    reused: u64,
    baked: u64,
    rebaked: u64,
    queued: usize,
    pending: usize,
    conservative: bool,
    failed: bool,
}

fn optional_number(value: Option<f64>) -> String {
    value
        .filter(|v| v.is_finite())
        .map(|v| format!("{v:.3}"))
        .unwrap_or_else(|| "null".into())
}

/// A render-completion proxy, not presentation/display latency. Missing handles
/// must not masquerade as geometry already displayed at simulation time zero.
fn oldest_age_ms(
    now: f64,
    handles: &[EditHandle],
    published: &BTreeMap<EditHandle, f64>,
) -> Option<f64> {
    handles.iter().try_fold(0.0_f64, |oldest, handle| {
        published
            .get(handle)
            .map(|at| oldest.max((now - at).max(0.0) * 1000.0))
    })
}

fn camera_caught_up(renderer: &ClipmapRenderer, eye: Vec3) -> bool {
    let Some(stream) = renderer.stream() else {
        return true;
    };
    // Match the stream's own recenter policy. Exact snap equality is stricter
    // than the threshold the scheduler uses, so drain could wait forever on a
    // sub-brick offset the stream correctly considers covered.
    (eye - stream.clipmap().focus()).length() < stream.recenter_threshold()
}

fn json_line(trace: &FrameTrace) -> String {
    format!(
        "{{\"frame\":{},\"time_ms\":{:.3},\"sequence\":{},\"desired_ms\":{:.3},\
         \"admitted_ms\":{:.3},\"published_ms\":{:.3},\"geometry_age_ms\":{},\
         \"visible_geometry_age_ms\":{},\"prepare_ms\":{:.3},\"update_cpu_ms\":{:.3},\
         \"update_gpu_ms\":{:.3},\"render_ms\":{:.3},\"frame_ms\":{:.3},\
         \"publication\":{},\"revision\":{},\"dirty_levels\":{},\"dirty_cells\":{},\
         \"upload_bytes\":{},\"reused\":{},\"baked\":{},\"rebaked\":{},\"queued\":{},\
         \"pending\":{},\"conservative\":{},\"failed\":{},\"unpublished_handles\":{},\"replay_lag_samples\":{},\"completed_wall_ms\":{:.3},\"focus_lag_m\":{:.4}}}",
        trace.frame,
        trace.time_ms,
        trace.sequence,
        trace.desired_ms,
        trace.admitted_ms,
        trace.published_ms,
        optional_number(trace.geometry_age_ms),
        optional_number(trace.visible_geometry_age_ms),
        trace.prepare_ms,
        trace.update_cpu_ms,
        trace.update_gpu_ms,
        trace.render_ms,
        trace.frame_ms,
        trace.publication,
        trace.revision,
        trace.dirty_levels,
        trace.dirty_cells,
        trace.upload_bytes,
        trace.reused,
        trace.baked,
        trace.rebaked,
        trace.queued,
        trace.pending,
        trace.conservative,
        trace.failed,
        trace.unpublished_handles,
        optional_number(trace.replay_lag_samples),
        trace.completed_wall_ms,
        trace.focus_lag_m,
    )
}

struct BenchConfig {
    scenario: AnimationScenario,
    frames: usize,
    width: u32,
    height: u32,
    budget: usize,
    detail: bool,
    realtime: bool,
    speed: f64,
    scene: String,
    capture: Option<String>,
    capture_every: usize,
}

impl BenchConfig {
    fn from_env() -> Result<Self, String> {
        let scenario_name = env_string("SDF_ANIM_SCENARIO", "trailing_union");
        let scenario = AnimationScenario::from_name(&scenario_name).ok_or_else(|| {
            let names: Vec<&str> = AnimationScenario::ALL.iter().map(|s| s.name()).collect();
            format!(
                "unknown SDF_ANIM_SCENARIO {scenario_name:?}; expected one of {}",
                names.join(", ")
            )
        })?;
        Ok(Self {
            scenario,
            frames: env_usize("SDF_ANIM_FRAMES", 600).max(1),
            width: env_usize("SDF_ANIM_WIDTH", 1280) as u32,
            height: env_usize("SDF_ANIM_HEIGHT", 720) as u32,
            budget: env_usize("SDF_ANIM_BUDGET", 4096).max(1),
            detail: std::env::var("SDF_ANIM_DETAIL").as_deref() != Ok("0"),
            realtime: env_string("SDF_ANIM_MODE", "replay") == "realtime",
            speed: env_f64("SDF_ANIM_SPEED", 1.0).max(0.01),
            scene: env_string("SDF_ANIM_SCENE", "world"),
            capture: std::env::var("SDF_ANIM_CAPTURE").ok(),
            capture_every: env_usize("SDF_ANIM_CAPTURE_EVERY", 30).max(1),
        })
    }
}

struct WorldFixture {
    base_list: sdf_core::EditList,
    scene: Node,
    regions: Vec<sdf_core::Aabb>,
    name: &'static str,
    summary: String,
}

fn build_world(config: &BenchConfig) -> Result<WorldFixture, String> {
    if config.scene == "stress" {
        let params = LargeWorldParams {
            density: 10.0,
            ..LargeWorldParams::default()
        };
        let world = LargeWorld::generate(params);
        Ok(WorldFixture {
            base_list: world.edits.clone(),
            scene: world.edits.to_node(),
            regions: Vec::new(),
            name: "stress",
            summary: world.summary(),
        })
    } else {
        let world = LargeWorld::generate(LargeWorldParams::default());
        Ok(WorldFixture {
            base_list: world.edits.clone(),
            scene: world.edits.to_node(),
            regions: if config.detail {
                world.detail_regions.clone()
            } else {
                Vec::new()
            },
            name: "world",
            summary: world.summary(),
        })
    }
}

/// Install the scenario into the driver and return its handles plus the
/// snapshot of desired sample times.
fn install(
    scenario: AnimationScenario,
    driver: &mut RevisionDriver,
) -> Result<(AnimationInstance, BTreeMap<EditHandle, f64>), String> {
    let mut handles = Vec::new();
    for spec in scenario.movers() {
        let node = spec.pose_at(0, 0.0).node();
        handles.push(
            driver
                .add(spec.op, node)
                .map_err(|error| format!("install mover: {error}"))?,
        );
    }
    let mut suffix = Vec::new();
    for (op, node) in scenario.suffix_ops() {
        let handle = driver
            .add(op, node.clone())
            .map_err(|error| format!("install suffix: {error}"))?;
        suffix.push((handle, op, node));
    }
    let instance = AnimationInstance::bind(scenario, handles, suffix);
    let times = instance
        .handles()
        .map(|handle| (handle, 0.0))
        .collect::<BTreeMap<_, _>>();
    Ok((instance, times))
}

fn age_ms(desired: f64, published: &BTreeMap<EditHandle, f64>) -> f64 {
    if published.is_empty() {
        return 0.0;
    }
    let oldest = published.values().copied().fold(f64::INFINITY, f64::min);
    (desired - oldest).max(0.0) * 1000.0
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<(), String> {
    let config = BenchConfig::from_env()?;
    let scenario = config.scenario;
    let width = config.width;
    let height = config.height;
    let frames = config.frames;
    let budget = config.budget;
    let speed = config.speed;

    let world = build_world(&config)?;
    println!("{}", world.summary);

    let plan_deadline_ms = env_f64("SDF_ANIM_PLAN_MS", 2.0).max(0.1);
    let focus_step = env_f64("SDF_ANIM_FOCUS_STEP", 0.5).max(0.01);
    let combine_limit = env_usize("SDF_ANIM_COMBINE", 65_536).max(1);
    let max_edge = env_usize("SDF_ANIM_MAX_EDGE", 32_768).max(1);
    let ctx = GpuContext::new_metal().map_err(|error| format!("Metal context: {error}"))?;
    let info = ctx.adapter_info();

    let camera0 = scenario.camera_path().sample_at(0.0, scenario.fov_y());
    let settings = RenderSettings {
        width: config.width as usize,
        height: config.height as usize,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 2200.0,
    };
    let step_scale = 1.0 / world.scene.lipschitz().max(1.0) as f32;
    let plan_started = Instant::now();
    let plan = ClipmapPlan::plan(
        &world.scene,
        Clipmap::around(
            ClipmapConfig {
                coverage: Coverage::Ring,
                levels: 9,
                ..ClipmapConfig::default()
            },
            camera0.eye,
        )
        .map_err(|error| format!("clipmap: {error}"))?,
        atlas_capacity(512),
    )
    .map_err(|error| format!("clipmap plan: {error}"))?;
    let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
    let render_config = ClipmapRenderConfig {
        width: config.width,
        height: config.height,
        atlas_side: 512,
        step_scale,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    };
    let build_started = Instant::now();
    let mut renderer = if world.regions.is_empty() {
        ClipmapRenderer::new_streaming_list(
            ctx.device(),
            ctx.queue(),
            &world.base_list,
            plan,
            render_config,
        )?
    } else {
        ClipmapRenderer::new_refined_list(
            ctx.device(),
            ctx.queue(),
            &world.scene,
            &world.base_list,
            plan,
            render_config,
            &world.regions,
            true,
        )?
    };
    let build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{} {:?} · {} · {:.0}x{:.0} · {} frames · budget {} · detail {} · mode {}",
        info.name,
        info.backend,
        scenario.name(),
        config.width,
        config.height,
        config.frames,
        config.budget,
        if world.regions.is_empty() {
            "off"
        } else {
            "on"
        },
        if config.realtime {
            "realtime"
        } else {
            "replay"
        },
    );
    renderer.set_plan_ms(plan_ms);
    renderer.set_stream_plan_budget_ms(plan_deadline_ms);
    renderer.set_max_focus_step(focus_step);
    renderer.set_combine_edit_limit(combine_limit);
    renderer.set_stream_max_edge(max_edge);
    println!(
        "plan {plan_ms:.0} ms · build {build_ms:.0} ms · per-frame planning deadline {plan_deadline_ms:.2} ms"
    );

    let mut driver = RevisionDriver::new(world.base_list.clone());
    let detail = !world.regions.is_empty();
    let movers = scenario.mover_count();
    let (instance, mut desired_times) = install(scenario, &mut driver)?;
    let handles: Vec<EditHandle> = instance.handles().collect();
    let mut published_times = BTreeMap::new();
    let mut desired_wall_times = BTreeMap::new();
    let mut admitted_wall_times = BTreeMap::new();
    let mut published_wall_times = BTreeMap::new();
    let mut admitted_times = desired_times.clone();

    let mut frame_traces: Vec<FrameTrace> = Vec::with_capacity(config.frames);
    let mut frame_times = Vec::with_capacity(config.frames);
    let mut update_times = Vec::with_capacity(config.frames);
    let mut update_gpu_times = Vec::with_capacity(config.frames);
    let mut render_times = Vec::with_capacity(config.frames);
    let mut prepare_times = Vec::new();
    let mut ages = Vec::with_capacity(config.frames);
    let mut visible_ages = Vec::with_capacity(config.frames);
    let mut max_queued = 0usize;
    let mut max_pending = 0usize;
    let mut peak_atlas_in_use = 0usize;
    let mut peak_bytes = renderer.stats().persistent_bytes;
    let mut peak_corpus_cache_bytes = 0u64;
    let mut peak_corpus_entries = 0usize;
    let mut peak_stream_corpus_bytes = 0u64;
    let mut publications = 0usize;
    let mut edit_publications = 0usize;
    let mut frames_with_publication = 0usize;
    let mut dirty_cells_total = 0u64;
    let mut upload_bytes_total = 0u64;
    let mut failures = 0usize;
    let mut skipped_samples = 0u64;
    let mut deadline_misses = 0usize;
    let mut update_budget_misses = 0usize;
    let mut last_stream = renderer.stream().expect("stream").stats();
    let mut previous_sequence = 0u64;
    let mut last_sim_time = 0.0f64;
    let mut frames_with_missing_geometry = 0usize;
    let mut last_publication_render_age = None;
    let mut peak_focus_lag_m = 0.0_f64;

    let playback_started = Instant::now();
    let mut last_sequence = 0u64;
    let mut next_frame_at = playback_started;

    for frame in 0..config.frames {
        if config.realtime {
            std::thread::sleep(next_frame_at.saturating_duration_since(Instant::now()));
        }
        let frame_started = Instant::now();
        let sim_time = if config.realtime {
            playback_started.elapsed().as_secs_f64() * config.speed
        } else {
            frame as f64 * FIXED_STEP_S
        };
        next_frame_at = frame_started + Duration::from_secs_f64(FIXED_STEP_S);
        let sequence = sdf_core::animation_workload::sequence_at(sim_time);
        last_sim_time = sim_time;
        if config.realtime && sequence > last_sequence + 1 {
            skipped_samples += sequence - last_sequence - 1;
        }
        last_sequence = sequence;

        // Desired state: one latest sample per frame, never a catch-up burst.
        let sample_time = sdf_core::animation_workload::sample_time(sequence);
        let latest_sample = instance.sample_at(sample_time);
        let prepare_started = Instant::now();
        if sequence != previous_sequence || frame == 0 {
            driver.apply_poses(&latest_sample.movers);
            for pose in &latest_sample.movers {
                desired_times.insert(pose.handle, latest_sample.time_s);
                let wall_time = if config.realtime {
                    sample_time / config.speed
                } else {
                    frame_started.duration_since(playback_started).as_secs_f64()
                };
                desired_wall_times.insert(pose.handle, wall_time);
            }
            previous_sequence = sequence;
        }
        let camera_sample = instance.camera_at(sim_time);
        let mut admission = None;
        if !driver.has_target() {
            match driver.admit() {
                Ok(Some(revision)) => {
                    admitted_times = desired_times.clone();
                    admitted_wall_times = desired_wall_times.clone();
                    admission = Some(revision);
                }
                Ok(None) => {}
                Err(error) => return Err(format!("frame {frame}: admit: {error}")),
            }
        }
        let prepare_ms = prepare_started.elapsed().as_secs_f64() * 1000.0;

        if let Some(revision) = &admission {
            if !renderer.queue_revision(revision.clone()) {
                driver.on_canceled("revision queue rejected the target");
            }
        }

        let update_started = Instant::now();
        let step = renderer.stream_step(
            &world.scene,
            camera_sample.eye,
            camera_sample.forward(),
            camera_sample.fov_y,
            config.budget,
        );
        let step = match step {
            Ok(step) => step,
            Err(error) => {
                driver.on_canceled(format!("stream step: {error}"));
                return Err(format!("frame {frame}: stream: {error}"));
            }
        };
        let update_ms = update_started.elapsed().as_secs_f64() * 1000.0;
        ctx.wait()
            .map_err(|error| format!("frame {frame}: update wait: {error}"))?;
        let update_gpu_ms = update_started.elapsed().as_secs_f64() * 1000.0 - update_ms;

        let mut publication = false;
        let mut published_revision = 0u64;
        let mut dirty_levels = 0usize;
        let mut dirty_cells = 0u64;
        let mut upload_bytes = 0u64;
        if let Some(reason) = &step.failed {
            failures += 1;
            driver.on_canceled(reason.clone());
            if failures <= 4 {
                eprintln!("frame {frame}: edit failed: {reason}");
            }
        }
        if let Some(published) = &step.published {
            publications += 1;
            frames_with_publication += 1;
            publication = true;
            published_revision = published.revision;
            dirty_levels = published.dirty_count();
            dirty_cells = published.dirty_cells_total;
            upload_bytes = published.upload_bytes;
            dirty_cells_total += dirty_cells;
            upload_bytes_total += upload_bytes;
            if published.edited {
                edit_publications += 1;
            }
            if driver.on_published(published.revision) {
                published_times = admitted_times.clone();
                published_wall_times = admitted_wall_times.clone();
            }
        }
        max_queued = max_queued.max(step.queued_revisions);
        max_pending = max_pending.max(step.pending);
        if let Some(atlas) = renderer.atlas_stats() {
            peak_atlas_in_use = peak_atlas_in_use.max(atlas.in_use);
        }

        let render_started = Instant::now();
        let camera = Camera::new(
            camera_sample.eye,
            camera_sample.target,
            Vec3::Y,
            camera_sample.fov_y,
        );
        renderer
            .render(&camera, &settings, DebugView::Shaded)
            .map_err(|error| format!("frame {frame}: render: {error}"))?;
        ctx.wait()
            .map_err(|error| format!("frame {frame}: render wait: {error}"))?;
        let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
        let frame_ms = frame_started.elapsed().as_secs_f64() * 1000.0;
        let completed_wall_s = playback_started.elapsed().as_secs_f64();
        // Measure after the render's completion fence. Replay measures time
        // since sample emission; realtime includes sample-clock quantization.
        let all_age = oldest_age_ms(completed_wall_s, &handles, &published_wall_times);
        let unpublished_handles = handles
            .iter()
            .filter(|h| !published_wall_times.contains_key(h))
            .count();
        frames_with_missing_geometry += usize::from(unpublished_handles > 0);
        let visible_handles: Vec<_> = handles
            .iter()
            .copied()
            .filter(|handle| {
                driver.published().spec(*handle).is_some_and(|spec| {
                    let bounds = spec.influence();
                    in_view(
                        &camera_sample,
                        config.width as f64 / config.height as f64,
                        bounds.center(),
                        (bounds.max - bounds.min).length() * 0.5,
                    )
                })
            })
            .collect();
        let visible_age = if unpublished_handles > 0 {
            None
        } else if visible_handles.is_empty() {
            all_age
        } else {
            oldest_age_ms(completed_wall_s, &visible_handles, &published_wall_times)
        };
        if publication {
            last_publication_render_age = all_age;
        }
        if let Some(age) = all_age {
            ages.push(age);
        }
        if let Some(age) = visible_age {
            visible_ages.push(age);
        }
        let replay_lag_samples = (!config.realtime)
            .then(|| {
                oldest_age_ms(latest_sample.time_s, &handles, &published_times)
                    .map(|ms| ms / 1000.0 / FIXED_STEP_S)
            })
            .flatten();
        let focus_lag_m =
            (camera_sample.eye - renderer.stream().expect("stream").clipmap().focus()).length();
        peak_focus_lag_m = peak_focus_lag_m.max(focus_lag_m);

        if frame_ms > 16.7 {
            deadline_misses += 1;
        }
        if prepare_ms + update_ms > plan_deadline_ms {
            update_budget_misses += 1;
        }

        if let Some(path) = &config.capture {
            if frame % config.capture_every == 0 {
                let image = renderer.read_frame()?.image;
                let path = format!("{path}.{frame:04}.ppm");
                fs::write(&path, image.to_ppm())
                    .map_err(|error| format!("write {path}: {error}"))?;
            }
        }

        let stream = renderer.stream().expect("stream").stats();
        let delta = |now: u64, then: u64| now.saturating_sub(then);
        frame_traces.push(FrameTrace {
            frame,
            time_ms: sim_time * 1000.0,
            sequence,
            desired_ms: latest_sample.time_s * 1000.0,
            admitted_ms: admission
                .as_ref()
                .map(|_| latest_sample.time_s * 1000.0)
                .unwrap_or(0.0),
            published_ms: if publication {
                published_times.values().copied().next().unwrap_or(0.0) * 1000.0
            } else {
                0.0
            },
            geometry_age_ms: all_age,
            visible_geometry_age_ms: visible_age,
            unpublished_handles,
            replay_lag_samples,
            completed_wall_ms: completed_wall_s * 1000.0,
            focus_lag_m,
            prepare_ms,
            update_cpu_ms: update_ms,
            update_gpu_ms,
            render_ms,
            frame_ms,
            publication,
            revision: published_revision,
            dirty_levels,
            dirty_cells,
            upload_bytes,
            reused: delta(stream.reused, last_stream.reused),
            baked: delta(stream.baked, last_stream.baked),
            rebaked: delta(stream.rebaked, last_stream.rebaked),
            queued: step.queued_revisions,
            pending: step.pending,
            conservative: step.stream.conservative > last_stream.conservative,
            failed: step.failed.is_some(),
        });
        last_stream = stream;
        frame_times.push(frame_ms);
        update_times.push(update_ms);
        update_gpu_times.push(update_gpu_ms);
        render_times.push(render_ms);
        prepare_times.push(prepare_ms);
        let memory = renderer.stats();
        peak_bytes = peak_bytes.max(memory.persistent_bytes);
        peak_corpus_cache_bytes = peak_corpus_cache_bytes.max(memory.corpus_cache_cpu_bytes);
        peak_corpus_entries = peak_corpus_entries.max(memory.corpus_cache_entries);
        peak_stream_corpus_bytes = peak_stream_corpus_bytes.max(memory.stream_corpus_gpu_bytes);
    }

    let measured_seconds = playback_started.elapsed().as_secs_f64().max(1e-6);
    let measured_stream = renderer.stream().expect("stream").stats();
    let measured_driver = driver.stats().clone();

    // Drain: desired state is frozen at the last sample; keep rendering until
    // the publication catches up. This is the convergence the plan requires.
    let drain_started = Instant::now();
    let mut drain_frames = 0usize;
    while drain_frames < 4000 && drain_started.elapsed().as_secs_f64() < 60.0 {
        let stream = renderer.stream().expect("stream");
        let idle = driver.is_converged()
            && !stream.has_pending_update()
            && stream.queued_revisions() == 0
            && camera_caught_up(&renderer, instance.camera_at(last_sim_time).eye);
        if idle {
            break;
        }
        // Desired state was frozen at the last measured sample; both clocks must
        // report the same time or a converged run looks one sample old.
        let sim_time = last_sim_time;
        // Publish the final desired state: the measured loop may have stopped
        // while a pose was coalesced behind an in-flight target.
        if !driver.has_target() && !driver.is_converged() {
            match driver.admit() {
                Ok(Some(revision)) => {
                    admitted_times = desired_times.clone();
                    admitted_wall_times = desired_wall_times.clone();
                    if !renderer.queue_revision(revision) {
                        driver.on_canceled("drain revision queue rejected the target");
                    }
                }
                Ok(None) => {}
                Err(error) => return Err(format!("drain: admit: {error}")),
            }
        }
        let camera_sample = instance.camera_at(sim_time);
        let step = renderer.stream_step(
            &world.scene,
            camera_sample.eye,
            camera_sample.forward(),
            camera_sample.fov_y,
            config.budget,
        )?;
        if std::env::var_os("SDF_ANIM_DEBUG").is_some()
            && (drain_frames < 5 || drain_frames % 200 == 0)
        {
            eprintln!(
                "drain {drain_frames}: pending {} queued {} focus {:?} eye {:?} caught {}",
                step.pending,
                step.queued_revisions,
                renderer.stream().expect("stream").clipmap().focus(),
                camera_sample.eye,
                camera_caught_up(&renderer, camera_sample.eye)
            );
        }
        if let Some(reason) = &step.failed {
            failures += 1;
            driver.on_canceled(reason.clone());
            if failures > 8 {
                break;
            }
        }
        if let Some(published) = &step.published {
            if driver.on_published(published.revision) {
                published_times = admitted_times.clone();
                published_wall_times = admitted_wall_times.clone();
            }
        }
        let camera = Camera::new(
            camera_sample.eye,
            camera_sample.target,
            Vec3::Y,
            camera_sample.fov_y,
        );
        renderer
            .render(&camera, &settings, DebugView::Shaded)
            .map_err(|error| format!("drain {drain_frames}: render: {error}"))?;
        ctx.wait()
            .map_err(|error| format!("drain {drain_frames}: wait: {error}"))?;
        drain_frames += 1;
    }
    let final_age = age_ms(last_sim_time, &published_times);
    let final_render_age = oldest_age_ms(
        playback_started.elapsed().as_secs_f64(),
        &handles,
        &published_wall_times,
    );
    let geometry_converged = driver.is_converged();
    let camera_converged = camera_caught_up(&renderer, instance.camera_at(last_sim_time).eye);
    let stream_idle = renderer
        .stream()
        .is_some_and(|stream| !stream.has_pending_update() && stream.queued_revisions() == 0);
    let converged = geometry_converged && camera_converged && stream_idle;
    println!(
        "drained in {drain_frames} frames · converged {converged} · final desired-pose lag \
         {final_age:.2} ms"
    );

    renderer
        .validate_stream()
        .map_err(|error| format!("published stream invalid: {error}"))?;

    let (f50, f95, f99, fmax) = stats(&mut frame_times);
    let (u50, u95, u99, _) = stats(&mut update_times);
    let (g50, g95, g99, _) = stats(&mut update_gpu_times);
    let (r50, r95, r99, _) = stats(&mut render_times);
    let (p50, p95, p99, _) = stats(&mut prepare_times);
    let (a50, a95, a99, amax) = stats(&mut ages);
    let (v50, v95, v99, _) = stats(&mut visible_ages);
    let stream = measured_stream;
    let driver_stats = measured_driver;
    let atlas = renderer.atlas_stats().unwrap_or_default();
    let elapsed = measured_seconds.max(1e-6);
    let publication_rate = publications as f64 / elapsed;
    let simulation_seconds = if config.realtime {
        elapsed * config.speed
    } else {
        config.frames as f64 * FIXED_STEP_S
    };
    let frame_count = config.frames as f64;
    let deadline_miss_rate = deadline_misses as f64 / frame_count;
    let update_budget_miss_rate = update_budget_misses as f64 / frame_count;
    let publication_frame_share = frames_with_publication as f64 / frame_count;
    let camera_crossings =
        recenter_crossings(&scenario.camera_path(), last_sim_time, LEVEL0_BRICK, 60.0);
    let requires_camera_progress = matches!(
        scenario,
        AnimationScenario::MoversAndCamera
            | AnimationScenario::CameraOnly
            | AnimationScenario::FastFlight
    ) && camera_crossings > 0;
    let camera_progress = !requires_camera_progress || (stream.level_moves > 0 && stream.edge > 0);
    let mover_speeds = scenario
        .movers()
        .iter()
        .map(|spec| format!("{:.2}", spec.motion.speed()))
        .collect::<Vec<String>>()
        .join(",");
    let mover_radii = scenario
        .movers()
        .iter()
        .map(|spec| {
            let (lo, hi) = spec.radius.bounds();
            format!("\"{lo:.2}-{hi:.2}\"")
        })
        .collect::<Vec<String>>()
        .join(",");

    println!(
        "frame p50 {f50:.2} p95 {f95:.2} p99 {f99:.2} max {fmax:.2} ms · render p50 {r50:.2} \
         p95 {r95:.2} p99 {r99:.2}"
    );
    println!(
        "update cpu p50 {u50:.3} p95 {u95:.3} p99 {u99:.3} ms · update wait p50 {g50:.3} p95 \
         {g95:.3} p99 {g99:.3} ms · prepare p50 {p50:.3} p95 {p95:.3} p99 {p99:.3}"
    );
    println!(
        "geometry age p50 {a50:.2} p95 {a95:.2} p99 {a99:.2} max {amax:.2} ms · visible p50 \
         {v50:.2} p95 {v95:.2} p99 {v99:.2}"
    );
    println!(
        "{publications} publications ({edit_publications} edits, {publication_rate:.1}/s, \
         {:.1}% of frames) · {deadline_misses} deadline misses ({:.1}%) · {update_budget_misses} \
         over the 2 ms update budget · {skipped_samples} skipped samples",
        publication_frame_share * 100.0,
        deadline_miss_rate * 100.0,
    );
    println!(
        "driver: {} admissions, {} publications, {} cancellations, {} superseded, {} coalesced, \
         {} backpressure",
        driver_stats.admissions,
        driver_stats.publications,
        driver_stats.cancellations,
        driver_stats.superseded_targets,
        driver_stats.coalesced_transforms,
        driver_stats.backpressure,
    );
    println!(
        "stream: {} updates, {} edits, {} batch, {} conservative, {} rejected · dirty {} cells · \
         refits {} rebuilds {} · planners built {} reused {} rebound {} tapes {} · base-active \
         {} hit / {} miss",
        stream.updates,
        stream.edits,
        stream.batched,
        stream.conservative,
        stream.rejected,
        stream.dirty_edit_cells,
        stream.index_refits,
        stream.index_rebuilds,
        stream.planner_builds,
        stream.planner_reuses,
        stream.planner_rebinds,
        stream.planner_tape_compiles,
        stream.base_active_hits,
        stream.base_active_misses,
    );
    println!(
        "atlas {:.1}% · peak in use {} · high water {} · peak {:.1} MiB · max queued {max_queued} · \
         max pending {max_pending}",
        atlas.occupancy() * 100.0,
        peak_atlas_in_use,
        atlas.high_water,
        peak_bytes as f64 / (1024.0 * 1024.0),
    );

    let trace_path = std::env::args().nth(2).unwrap_or_else(|| {
        format!(
            "harness/perf/clipmap_animation_trace_{}_{}x{}.jsonl",
            scenario.name(),
            config.width,
            config.height
        )
    });
    let mut trace_text = String::with_capacity(frame_traces.len() * 320);
    for trace in &frame_traces {
        trace_text.push_str(&json_line(trace));
        trace_text.push('\n');
    }
    if let Some(parent) = std::path::Path::new(&trace_path).parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    fs::write(&trace_path, trace_text).map_err(|error| format!("write {trace_path}: {error}"))?;

    let final_render_age = optional_number(final_render_age);
    let age_samples = ages.len();
    let a50 = optional_number((age_samples > 0).then_some(a50));
    let a95 = optional_number((age_samples > 0).then_some(a95));
    let a99 = optional_number((age_samples > 0).then_some(a99));
    let amax = optional_number((age_samples > 0).then_some(amax));
    let v50 = optional_number((!visible_ages.is_empty()).then_some(v50));
    let v95 = optional_number((!visible_ages.is_empty()).then_some(v95));
    let v99 = optional_number((!visible_ages.is_empty()).then_some(v99));
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"version\": 2,\n  \"phase\": 9,\n");
    json.push_str(&format!("  \"timing_mode\": \"serial_completion_fences\",\n  \"geometry_age_clock\": \"wall_time_at_render_completion\",\n  \"final_render_age_ms\": {final_render_age},\n  \"last_publication_render_age_ms\": {},\n  \"age_samples\": {age_samples},\n  \"frames_with_missing_geometry\": {frames_with_missing_geometry},\n  \"peak_focus_lag_m\": {peak_focus_lag_m:.4},\n  \"geometry_converged\": {geometry_converged},\n  \"camera_converged\": {camera_converged},\n  \"camera_progress\": {camera_progress},\n  \"requested_plan_budget_ms\": {plan_deadline_ms:.3},\n",
        optional_number(last_publication_render_age),
    ));
    json.push_str(&format!("  \"scenario\": \"{}\",\n", scenario.name()));
    json.push_str(&format!(
        "  \"purpose\": \"{}\",\n",
        json_escape(scenario.purpose())
    ));
    json.push_str(&format!("  \"scene\": \"{}\",\n", world.name));
    json.push_str(&format!(
        "  \"scene_summary\": \"{}\",\n",
        json_escape(&world.summary)
    ));
    json.push_str("  \"seed\": 0,\n");
    json.push_str(&format!(
        "  \"density\": {},\n",
        if config.scene == "stress" { 10.0 } else { 1.0 }
    ));
    json.push_str(&format!("  \"width\": {width},\n"));
    json.push_str(&format!("  \"height\": {height},\n"));
    json.push_str(&format!("  \"frames\": {frames},\n"));
    json.push_str(&format!("  \"budget\": {budget},\n"));
    json.push_str(&format!("  \"detail\": {detail},\n"));
    json.push_str("  \"coverage\": \"ring\",\n");
    json.push_str(&format!(
        "  \"mode\": \"{}\",\n",
        if config.realtime {
            "realtime"
        } else {
            "replay"
        }
    ));
    json.push_str(&format!("  \"speed\": {speed},\n"));
    json.push_str(&format!("  \"movers\": {movers},\n"));
    json.push_str(&format!(
        "  \"mover_speeds_mps\": [{mover_speeds}],\n  \"mover_radii_m\": [{mover_radii}],\n"
    ));
    json.push_str(&format!(
        "  \"camera_recenter_crossings\": {camera_crossings},\n"
    ));
    json.push_str(&format!(
        "  \"adapter\": \"{}\",\n  \"backend\": \"{:?}\",\n  \"commit\": \"{}\",\n  \
         \"worktree_dirty\": {},\n",
        info.name,
        info.backend,
        commit_id(),
        worktree_dirty()
    ));
    json.push_str(&format!(
        "  \"power_context\": \"{}\",\n  \"gpu_timestamps\": false,\n  \"notes\": \"{}\",\n",
        env_string("SDF_POWER_CONTEXT", "unknown"),
        json_escape(&env_string("SDF_PERF_NOTES", ""))
    ));
    json.push_str(&format!(
        "  \"plan_ms\": {plan_ms:.3},\n  \"build_ms\": {build_ms:.3},\n"
    ));
    json.push_str(&format!(
        "  \"frame_p50_ms\": {f50:.3},\n  \"frame_p95_ms\": {f95:.3},\n  \
         \"frame_p99_ms\": {f99:.3},\n  \"frame_max_ms\": {fmax:.3},\n"
    ));
    json.push_str(&format!(
        "  \"render_p50_ms\": {r50:.3},\n  \"render_p95_ms\": {r95:.3},\n  \
         \"render_p99_ms\": {r99:.3},\n"
    ));
    json.push_str(&format!(
        "  \"update_cpu_p50_ms\": {u50:.3},\n  \"update_cpu_p95_ms\": {u95:.3},\n  \
         \"update_cpu_p99_ms\": {u99:.3},\n  \"update_gpu_p50_ms\": {g50:.3},\n  \
         \"update_gpu_p95_ms\": {g95:.3},\n  \"update_gpu_p99_ms\": {g99:.3},\n"
    ));
    json.push_str(&format!(
        "  \"prepare_p50_ms\": {p50:.3},\n  \"prepare_p95_ms\": {p95:.3},\n  \
         \"prepare_p99_ms\": {p99:.3},\n"
    ));
    json.push_str(&format!(
        "  \"geometry_age_p50_ms\": {a50},\n  \"geometry_age_p95_ms\": {a95},\n  \
         \"geometry_age_p99_ms\": {a99},\n  \"geometry_age_max_ms\": {amax},\n  \
         \"visible_geometry_age_p50_ms\": {v50},\n  \
         \"visible_geometry_age_p95_ms\": {v95},\n  \
         \"visible_geometry_age_p99_ms\": {v99},\n  \
         \"final_desired_pose_lag_ms\": {final_age:.3},\n"
    ));
    json.push_str(&format!(
        "  \"deadline_miss_rate\": {deadline_miss_rate:.4},\n  \
         \"update_budget_miss_rate\": {update_budget_miss_rate:.4},\n"
    ));
    json.push_str(&format!(
        "  \"publications\": {publications},\n  \"edit_publications\": {edit_publications},\n  \
         \"publication_rate_hz\": {publication_rate:.3},\n  \
         \"publication_frame_share\": {publication_frame_share:.4},\n"
    ));
    json.push_str(&format!(
        "  \"wall_seconds\": {elapsed:.3},\n  \"simulation_seconds\": {simulation_seconds:.3},\n"
    ));
    json.push_str(&format!(
        "  \"dirty_cells\": {dirty_cells_total},\n  \"upload_bytes\": {upload_bytes_total},\n  \
         \"skipped_samples\": {skipped_samples},\n  \"drain_frames\": {drain_frames},\n  \
         \"converged\": {converged},\n  \
         \"failures\": {failures},\n  \"max_queued\": {max_queued},\n  \
         \"max_pending\": {max_pending},\n"
    ));
    json.push_str(&format!(
        "  \"driver\": {{\"admissions\": {}, \"publications\": {}, \"cancellations\": {}, \
         \"superseded_targets\": {}, \"coalesced_transforms\": {}, \"backpressure\": {}, \
         \"max_authored\": {}}},\n",
        driver_stats.admissions,
        driver_stats.publications,
        driver_stats.cancellations,
        driver_stats.superseded_targets,
        driver_stats.coalesced_transforms,
        driver_stats.backpressure,
        driver_stats.max_authored,
    ));
    json.push_str(&format!(
        "  \"stream\": {{\"updates\": {}, \"edits\": {}, \"batched\": {}, \"conservative\": {}, \
         \"rejected\": {}, \"level_moves\": {}, \"reused\": {}, \"edge\": {}, \"empty\": {}, \
         \"baked\": {}, \"rebaked\": {}, \"retired\": {}, \"dirty_edit_cells\": {}, \
         \"index_refits\": {}, \"index_rebuilds\": {}, \"planner_builds\": {}, \
         \"planner_reuses\": {}, \"planner_rebinds\": {}, \"planner_tape_compiles\": {}, \
         \"base_active_hits\": {}, \"base_active_misses\": {}}},\n",
        stream.updates,
        stream.edits,
        stream.batched,
        stream.conservative,
        stream.rejected,
        stream.level_moves,
        stream.reused,
        stream.edge,
        stream.empty,
        stream.baked,
        stream.rebaked,
        stream.retired,
        stream.dirty_edit_cells,
        stream.index_refits,
        stream.index_rebuilds,
        stream.planner_builds,
        stream.planner_reuses,
        stream.planner_rebinds,
        stream.planner_tape_compiles,
        stream.base_active_hits,
        stream.base_active_misses,
    ));
    json.push_str(&format!(
        "  \"atlas\": {{\"capacity\": {}, \"in_use_peak\": {}, \"high_water\": {}, \
         \"retired\": {}, \"occupancy_peak\": {:.4}}},\n",
        atlas.capacity,
        peak_atlas_in_use,
        atlas.high_water,
        atlas.retired,
        if atlas.capacity == 0 {
            0.0
        } else {
            peak_atlas_in_use as f64 / atlas.capacity as f64
        },
    ));
    json.push_str(&format!(
        "  \"persistent_bytes_peak\": {peak_bytes},\n  \
         \"memory\": {{\"startup_bytes\": {peak_bytes}, \
         \"corpus_cache_cpu_bytes_peak\": {peak_corpus_cache_bytes}, \
         \"corpus_cache_entries_peak\": {peak_corpus_entries}, \
         \"stream_corpus_gpu_bytes_peak\": {peak_stream_corpus_bytes}}},\n  \
         \"trace\": \"{}\"\n",
        json_escape(&trace_path)
    ));
    json.push_str("}\n");

    let out_path = std::env::args().nth(1).unwrap_or_else(|| {
        format!(
            "harness/perf/clipmap_animation_{}_{}x{}.json",
            scenario.name(),
            config.width,
            config.height
        )
    });
    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    fs::write(&out_path, json).map_err(|error| format!("write {out_path}: {error}"))?;
    println!("wrote {out_path} · trace {trace_path}");
    if !geometry_converged {
        return Err(
            "final desired geometry did not publish; see final desired-pose lag and stream state"
                .into(),
        );
    }
    if !camera_progress {
        return Err(
            "camera workload crossed boundaries but recorded no level movement/entering-band work"
                .into(),
        );
    }
    if requires_camera_progress && !camera_converged {
        return Err("camera failed to catch up during drain; see recorded focus lag".into());
    }
    Ok(())
}

#[cfg(test)]
mod measurement_tests {
    use super::*;

    #[test]
    fn freshness_includes_the_work_before_render_completion() {
        let published = BTreeMap::from([(1, 1.0)]);
        assert_eq!(oldest_age_ms(1.05, &[1], &published).unwrap().round(), 50.0);
        // Reusing the same geometry makes it older, even without a new publication.
        assert_eq!(
            oldest_age_ms(1.10, &[1], &published).unwrap().round(),
            100.0
        );
    }

    #[test]
    fn an_unpublished_handle_is_missing_not_zero_age() {
        let published = BTreeMap::from([(1, 1.0)]);
        assert_eq!(oldest_age_ms(1.05, &[1, 2], &published), None);
        assert_eq!(optional_number(None), "null");
        assert_eq!(oldest_age_ms(1.05, &[], &published), Some(0.0));
    }

    #[test]
    fn oldest_handle_determines_freshness_and_replay_lag() {
        let published = BTreeMap::from([(1, 1.0), (2, 1.04)]);
        assert_eq!(
            oldest_age_ms(1.05, &[1, 2], &published).unwrap().round(),
            50.0
        );
        assert_eq!(age_ms(1.05, &published).round(), 50.0);
    }

    #[test]
    fn trace_marks_absent_geometry_and_separates_completion_time() {
        let trace = FrameTrace {
            completed_wall_ms: 50.0,
            unpublished_handles: 1,
            ..Default::default()
        };
        let json = json_line(&trace);
        assert!(json.contains("\"geometry_age_ms\":null"));
        assert!(json.contains("\"completed_wall_ms\":50.000"));
        assert!(json.contains("\"unpublished_handles\":1"));
    }
}
