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
//! - `SDF_ANIM_FRAMES` — measured frames (default 600)
//! - `SDF_ANIM_WARMUP_S` / `SDF_ANIM_MEASURE_S` — realtime warm-up and optional
//!   time-based measurement (default zero warm-up and frame-count measurement)
//! - `SDF_ANIM_WIDTH` / `SDF_ANIM_HEIGHT` — output size (default 1280×720)
//! - `SDF_ANIM_BUDGET` — planned/baked level bricks per frame (default 4096)
//! - `SDF_ANIM_SCENE` — `world` (default) or `stress` (~10k edits)
//! - `SDF_ANIM_DETAIL` — `0` disables the world's default fine patches
//! - `SDF_ANIM_MODE` — `replay` (default) or `realtime`
//! - `SDF_ANIM_SPEED` — realtime playback speed multiplier (default 1.0)
//! - `SDF_ANIM_FOCUS_BIAS` — gaze bias as a fraction of the L0 extent
//!   (default 0.1, 1.6 m ahead; `0` centres on the eye)
//! - `SDF_EDIT_WORKER_THREADS` — edit-planning worker threads (0 = auto)
//! - `SDF_ANIM_PIPELINE=0` — disable one-ahead admission/pre-render worker start
//! - `SDF_PREFETCH_CAMERA=0` — diagnostic: skip the prefetch's camera-plan half
//! - `SDF_STREAM_PHASE_PROFILE=1` — stderr phase timing for `update_camera`,
//!   `build_update`, and `apply_revision`
//! - `SDF_ANIM_WORKER_LOG=1` — stderr per-worker timing and brick count
//! - `SDF_ANIM_SYNC_EDIT=1` — step a queued edit in-frame for up to
//!   `SDF_ANIM_SYNC_EDIT_MS` (default 20) to probe the latency/frame tradeoff
//! - `SDF_ANIM_SPLIT_RECENTER` — publish near camera levels first (default 1;
//!   set `0` for a whole-stack recenter)
//! - `SDF_ANIM_LATEST_CAMERA=1` — redirect stale camera work and adapt catch-up steps
//! - `SDF_ANIM_CAMERA_MS` — camera planning lane (default 4 ms with regions,
//!   6 ms with whole rings; an explicit `SDF_ANIM_PLAN_MS` keeps the old
//!   shared-budget behavior)
//! - `SDF_ANIM_REGION_LEVELS` — independent near region levels (default 1,
//!   matching the Large World viewer; set `0` for whole rings)
//! - `SDF_ANIM_PLAN_TIMINGS=1` — time occupancy, active-edit selection and field bounds
//! - `SDF_ANIM_OCCUPANCY_PROFILE=1` — time block rejection and pruning inside box occupancy
//! - `SDF_ANIM_CAMERA_WORK_BUDGET=1` — budget camera work by octree checks instead of cell volume
//! - `SDF_ANIM_CAPTURE` — write a PPM every `SDF_ANIM_CAPTURE_EVERY` frames
//! - `SDF_GPU_TIMESTAMPS=1` — record GPU spans for bake, copies, detail, and
//!   trace; the summary reports their totals and publication-frame trace time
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
//! L0 reach is the geometric distance to the published grid's edge along the gaze.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::time::{Duration, Instant};

use sdf_core::animation_state::RevisionDriver;
use sdf_core::animation_workload::{
    AnimationInstance, AnimationScenario, CameraSample, FIXED_STEP_S, recenter_crossings,
    sample_time, sequence_at,
};
use sdf_core::brickmap::BoxOccupancyProfile;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::clipmap_stream::PlanTimings;
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::revision::{EditHandle, RevisionScope};
use sdf_core::{Camera, Node, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, GpuSpan, GpuSpanKind};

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
    admitted_scope: &'static str,
    admitted_revision: Option<u64>,
    admitted_sequence: Option<u64>,
    admitted_wall_ms: Option<f64>,
    publication_wall_ms: Option<f64>,
    render_submitted_wall_ms: f64,
    render_cpu_submit_ms: f64,
    failure_reason: Option<String>,
    geometry_age_ms: Option<f64>,
    visible_geometry_age_ms: Option<f64>,
    cutter_sequence: Option<u64>,
    cutter_displayed_sequence: Option<u64>,
    cutter_age_ms: Option<f64>,
    cutter_advanced: bool,
    cutter_repeat_ms: f64,
    first_render_after_publish: bool,
    publish_to_render_ms: f64,
    unpublished_handles: usize,
    replay_lag_samples: Option<f64>,
    completed_wall_ms: f64,
    focus_lag_m: f64,
    requested_focus_lead_m: f64,
    l0_gaze_reach_m: Option<f64>,
    gate: &'static str,
    prepare_ms: f64,
    admit_ms: f64,
    update_cpu_ms: f64,
    update_gpu_ms: f64,
    recenter_ms: f64,
    corpus_ms: f64,
    detail_ms: f64,
    plan_ms: f64,
    plan_timings: Option<PlanTimings>,
    bake_ms: f64,
    publish_ms: f64,
    edit_worker_ms: Option<f64>,
    edit_worker_bricks: usize,
    recenter_levels: u32,
    recenter_edge: u64,
    recenter_edit_changes: u32,
    recenter_dirty_cells: u64,
    conservative_admission: bool,
    render_ms: f64,
    render_cpu_ms: f64,
    prefetch_ms: f64,
    prefetch_camera_ms: f64,
    prefetch_worker_ms: f64,
    render_wait_ms: f64,
    frame_ms: f64,
    publication: bool,
    revision: u64,
    render_revision: u64,
    dirty_levels: usize,
    dirty_cells: u64,
    upload_bytes: u64,
    reused: u64,
    baked: u64,
    rebaked: u64,
    planned: usize,
    detail_baked: usize,
    detail_remaining: usize,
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

fn optional_u64(value: Option<u64>) -> String {
    value
        .map(|v| v.to_string())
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

fn camera_caught_up(renderer: &ClipmapRenderer, eye: Vec3, latest_camera: bool) -> bool {
    let Some(stream) = renderer.stream() else {
        return true;
    };
    if latest_camera {
        // The live scheduler can accept an eye offset when every candidate
        // still snaps to the published lattice, including diagonal offsets.
        return !stream.has_deferred_camera_work(eye);
    }
    // Match the stream's own recenter policy. Exact snap equality is stricter
    // than the threshold the scheduler uses, so drain could wait forever on a
    // sub-brick offset the stream correctly considers covered.
    (eye - stream.clipmap().focus()).length() < stream.recenter_threshold()
        && !stream.has_deferred_camera_work(eye)
}

/// Distance from an L0-covered point to a cube face in a given direction.
/// This measures the published lattice, independent of scene content.
fn l0_reach(bounds: sdf_core::Aabb, point: Vec3, direction: Vec3) -> Option<f64> {
    if !bounds.contains(point) || direction == Vec3::ZERO {
        return None;
    }
    let direction = direction.normalize();
    let mut reach = f64::INFINITY;
    for axis in 0..3 {
        let speed = direction[axis];
        let exit = if speed > 0.0 {
            (bounds.max[axis] - point[axis]) / speed
        } else if speed < 0.0 {
            (bounds.min[axis] - point[axis]) / speed
        } else {
            continue;
        };
        reach = reach.min(exit);
    }
    Some(reach)
}

fn scope_name(scope: RevisionScope) -> &'static str {
    match scope {
        RevisionScope::Unchanged => "unchanged",
        RevisionScope::Local => "local",
        RevisionScope::Batch => "batch",
        RevisionScope::Conservative => "conservative",
    }
}

/// Which stream stage held the gate when the frame ended. `published` and
/// `failed` are outcomes; the rest name the remaining job category.
fn gate_name(step: &sdf_gpu::StreamStep) -> &'static str {
    if step.failed.is_some() {
        "failed"
    } else if step.published.is_some() {
        "published"
    } else if step.pending > 0 {
        "bake"
    } else if step.detail_remaining > 0 {
        "detail"
    } else if step.queued_revisions > 0 {
        "admission"
    } else if step.started.is_some() {
        "plan"
    } else {
        "idle"
    }
}

fn json_line(trace: &FrameTrace) -> String {
    format!(
        "{{\"frame\":{},\"time_ms\":{:.3},\"sequence\":{},\"desired_ms\":{:.3},\
         \"admitted_ms\":{:.3},\"admitted_scope\":\"{}\",\"published_ms\":{:.3},\
         \"admitted_revision\":{},\"admitted_sequence\":{},\"admitted_wall_ms\":{},\
         \"publication_wall_ms\":{},\"render_submitted_wall_ms\":{:.3},\
         \"render_cpu_submit_ms\":{:.3},\"failure_reason\":{},\
         \"geometry_age_ms\":{},\"visible_geometry_age_ms\":{},\
         \"cutter_sequence\":{},\"cutter_displayed_sequence\":{},\"cutter_age_ms\":{},\
         \"cutter_advanced\":{},\"cutter_repeat_ms\":{:.3},\
         \"first_render_after_publish\":{},\"publish_to_render_ms\":{:.3},\
         \"prepare_ms\":{:.3},\"admit_ms\":{:.3},\"update_cpu_ms\":{:.3},\
         \"update_gpu_ms\":{:.3},\"recenter_ms\":{:.3},\"corpus_ms\":{:.3},\
         \"detail_ms\":{:.3},\"plan_ms\":{:.3},\
         \"plan_occupancy_ms\":{},\"plan_active_edits_ms\":{},\"plan_field_bounds_ms\":{},\
         \"bake_ms\":{:.3},\"publish_ms\":{:.3},\"edit_worker_ms\":{},\
         \"edit_worker_bricks\":{},\"recenter_levels\":{},\
         \"recenter_edge\":{},\"recenter_edit_changes\":{},\"recenter_dirty_cells\":{},\
         \"conservative_admission\":{},\"render_ms\":{:.3},\"render_cpu_ms\":{:.3},\
         \"prefetch_ms\":{:.3},\"prefetch_camera_ms\":{:.3},\"prefetch_worker_ms\":{:.3},\
         \"render_wait_ms\":{:.3},\"frame_ms\":{:.3},\
         \"gate\":\"{}\",\"publication\":{},\"revision\":{},\"render_revision\":{},\
         \"dirty_levels\":{},\"dirty_cells\":{},\"upload_bytes\":{},\"reused\":{},\
         \"baked\":{},\"rebaked\":{},\"planned\":{},\"detail_baked\":{},\
         \"detail_remaining\":{},\"queued\":{},\"pending\":{},\"conservative\":{},\
         \"failed\":{},\"unpublished_handles\":{},\"replay_lag_samples\":{},\
         \"completed_wall_ms\":{:.3},\"focus_lag_m\":{:.4},\
         \"requested_focus_lead_m\":{:.4},\"l0_gaze_reach_m\":{}}}",
        trace.frame,
        trace.time_ms,
        trace.sequence,
        trace.desired_ms,
        trace.admitted_ms,
        trace.admitted_scope,
        trace.published_ms,
        optional_u64(trace.admitted_revision),
        optional_u64(trace.admitted_sequence),
        optional_number(trace.admitted_wall_ms),
        optional_number(trace.publication_wall_ms),
        trace.render_submitted_wall_ms,
        trace.render_cpu_submit_ms,
        trace.failure_reason.as_ref().map_or_else(
            || "null".to_string(),
            |reason| format!("\"{}\"", json_escape(reason)),
        ),
        optional_number(trace.geometry_age_ms),
        optional_number(trace.visible_geometry_age_ms),
        optional_u64(trace.cutter_sequence),
        optional_u64(trace.cutter_displayed_sequence),
        optional_number(trace.cutter_age_ms),
        trace.cutter_advanced,
        trace.cutter_repeat_ms,
        trace.first_render_after_publish,
        trace.publish_to_render_ms,
        trace.prepare_ms,
        trace.admit_ms,
        trace.update_cpu_ms,
        trace.update_gpu_ms,
        trace.recenter_ms,
        trace.corpus_ms,
        trace.detail_ms,
        trace.plan_ms,
        optional_number(
            trace
                .plan_timings
                .map(|t| t.occupancy.as_secs_f64() * 1000.0)
        ),
        optional_number(
            trace
                .plan_timings
                .map(|t| t.active_edits.as_secs_f64() * 1000.0)
        ),
        optional_number(
            trace
                .plan_timings
                .map(|t| t.field_bounds.as_secs_f64() * 1000.0)
        ),
        trace.bake_ms,
        trace.publish_ms,
        optional_number(trace.edit_worker_ms),
        trace.edit_worker_bricks,
        trace.recenter_levels,
        trace.recenter_edge,
        trace.recenter_edit_changes,
        trace.recenter_dirty_cells,
        trace.conservative_admission,
        trace.render_ms,
        trace.render_cpu_ms,
        trace.prefetch_ms,
        trace.prefetch_camera_ms,
        trace.prefetch_worker_ms,
        trace.render_wait_ms,
        trace.frame_ms,
        trace.gate,
        trace.publication,
        trace.revision,
        trace.render_revision,
        trace.dirty_levels,
        trace.dirty_cells,
        trace.upload_bytes,
        trace.reused,
        trace.baked,
        trace.rebaked,
        trace.planned,
        trace.detail_baked,
        trace.detail_remaining,
        trace.queued,
        trace.pending,
        trace.conservative,
        trace.failed,
        trace.unpublished_handles,
        optional_number(trace.replay_lag_samples),
        trace.completed_wall_ms,
        trace.focus_lag_m,
        trace.requested_focus_lead_m,
        optional_number(trace.l0_gaze_reach_m),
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
    warmup: Duration,
    measure: Option<Duration>,
    flythrough: bool,
    flythrough_seconds: f64,
    flythrough_cutter_t: f64,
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
        let realtime = env_string("SDF_ANIM_MODE", "replay") == "realtime";
        let capture = std::env::var("SDF_ANIM_CAPTURE").ok();
        let seconds = |name| -> Result<Duration, String> {
            Duration::try_from_secs_f64(env_f64(name, 0.0))
                .map_err(|_| format!("{name} must be a finite nonnegative duration"))
        };
        let warmup = seconds("SDF_ANIM_WARMUP_S")?;
        let measure = seconds("SDF_ANIM_MEASURE_S")?;
        if !realtime && (!warmup.is_zero() || !measure.is_zero()) {
            return Err("time-based warm-up and measurement require realtime mode".into());
        }
        if realtime && capture.is_some() {
            return Err(
                "capture readback changes cadence; capture in a separate replay run".into(),
            );
        }
        let flythrough = std::env::var("SDF_ANIM_FLYTHROUGH").as_deref() == Ok("1");
        if flythrough && scenario != AnimationScenario::CapsuleFixed {
            return Err(
                "SDF_ANIM_FLYTHROUGH=1 requires SDF_ANIM_SCENARIO=capsule_fixed: the path                  follows that scenario's cutter axis"
                    .into(),
            );
        }
        Ok(Self {
            scenario,
            frames: env_usize("SDF_ANIM_FRAMES", 600).max(1),
            width: env_usize("SDF_ANIM_WIDTH", 1280) as u32,
            height: env_usize("SDF_ANIM_HEIGHT", 720) as u32,
            budget: env_usize("SDF_ANIM_BUDGET", 4096).max(1),
            detail: std::env::var("SDF_ANIM_DETAIL").as_deref() != Ok("0"),
            realtime,
            warmup,
            measure: (!measure.is_zero()).then_some(measure),
            speed: env_f64("SDF_ANIM_SPEED", 1.0).max(0.01),
            scene: env_string("SDF_ANIM_SCENE", "world"),
            capture,
            capture_every: env_usize("SDF_ANIM_CAPTURE_EVERY", 30).max(1),
            flythrough,
            flythrough_seconds: env_f64("SDF_ANIM_FLYTHROUGH_SECONDS", 7.0).max(0.5),
            flythrough_cutter_t: env_f64("SDF_ANIM_FLYTHROUGH_CUTTER_T", 0.5).max(0.0),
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
    let cutter = match scenario.cutter() {
        Some(spec) => {
            let camera = scenario.camera_path().sample_at(0.0, scenario.fov_y());
            let node = spec.sample_at(&camera, 0.0).node();
            Some(
                driver
                    .add(spec.op(), node)
                    .map_err(|error| format!("install cutter: {error}"))?,
            )
        }
        None => None,
    };
    let mut suffix = Vec::new();
    for (op, node) in scenario.suffix_ops() {
        let handle = driver
            .add(op, node.clone())
            .map_err(|error| format!("install suffix: {error}"))?;
        suffix.push((handle, op, node));
    }
    let instance = AnimationInstance::bind(scenario, handles, cutter, suffix);
    let times = instance
        .handles()
        .map(|handle| (handle, 0.0))
        .collect::<BTreeMap<_, _>>();
    Ok((instance, times))
}

/// Smoothstep on `[0, 1]`.
fn smoothstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// A deterministic first-person dive through the fixed capsule's cavity.
///
/// `a`/`b` are the cutter endpoints at the frozen pose and `seconds` is the
/// total path length. The camera starts at the hero eye (one metre before `a`),
/// looks down the capsule axis, flies to just short of the far cap, backs out,
/// then rises to an overview. The page is separate from the cutter clock, so
/// the cavity stays put while the camera moves through it.
fn flythrough_camera(a: Vec3, b: Vec3, fov_y: f64, elapsed: f64, seconds: f64) -> CameraSample {
    let aim = (b - a).normalize_or_zero();
    let start = a - aim * 1.0;
    let inside = b - aim * 0.4;
    // Where the capsule axis crosses the ground plane. That is the hole the
    // viewer sees from above, not the endpoint one metre under the surface.
    let ground = if aim.y.abs() > 1e-9 {
        a + aim * (a.y / -aim.y)
    } else {
        a
    };
    let overview = ground - aim * 2.0 + Vec3::new(0.0, 1.8, 0.0);
    let hold = (seconds * 0.12).max(0.1);
    let dive = (seconds * 0.36).max(hold);
    let rise = (seconds * 0.22).max(hold);
    let (eye, target) = if elapsed < hold {
        (start, b)
    } else if elapsed < hold + dive {
        let u = smoothstep((elapsed - hold) / dive);
        (start + (inside - start) * u, b)
    } else if elapsed < hold + dive + rise {
        let u = smoothstep((elapsed - hold - dive) / rise);
        (inside + (start - inside) * u, ground)
    } else {
        let u =
            smoothstep((elapsed - hold - dive - rise) / (seconds - hold - dive - rise).max(0.1));
        (start + (overview - start) * u, ground)
    };
    CameraSample { eye, target, fov_y }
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
    let budget = config.budget;
    let speed = config.speed;

    let world = build_world(&config)?;
    println!("{}", world.summary);

    let plan_deadline_ms = env_f64("SDF_ANIM_PLAN_MS", 2.0).max(0.1);
    // Independent near regions publish smaller coherent groups and are the
    // viewer's production mode. They want a shorter camera slice than whole
    // rings: five 300-frame runs measured 237 publications at p95 12.1 ms for
    // 4 ms, against 182 at p95 12.9 ms for 6 ms.
    let region_levels = env_usize("SDF_ANIM_REGION_LEVELS", 1);
    let camera_default_ms = if region_levels > 0 { 4.0 } else { 6.0 };
    // Camera planning has its own lane. An explicit SDF_ANIM_PLAN_MS keeps the
    // old shared-budget behavior for existing A/B scripts; otherwise camera-only
    // work gets the measured default and edits keep the 2 ms lane.
    let camera_budget_ms = env_f64(
        "SDF_ANIM_CAMERA_MS",
        if std::env::var_os("SDF_ANIM_PLAN_MS").is_some() {
            plan_deadline_ms
        } else {
            camera_default_ms
        },
    )
    .max(0.1);
    let profile_box_occupancy = std::env::var("SDF_ANIM_OCCUPANCY_PROFILE").as_deref() == Ok("1");
    let camera_work_budget = std::env::var("SDF_ANIM_CAMERA_WORK_BUDGET").as_deref() == Ok("1");
    let sync_edit = std::env::var("SDF_ANIM_SYNC_EDIT").as_deref() == Ok("1");
    let pipeline = std::env::var("SDF_ANIM_PIPELINE").as_deref() != Ok("0");
    let sync_edit_ms = env_f64("SDF_ANIM_SYNC_EDIT_MS", 20.0).clamp(0.0, 100.0);
    let measure_plan_timings =
        profile_box_occupancy || std::env::var("SDF_ANIM_PLAN_TIMINGS").as_deref() == Ok("1");
    let focus_step = env_f64("SDF_ANIM_FOCUS_STEP", 0.5).max(0.01);
    let combine_limit = env_usize("SDF_ANIM_COMBINE", 65_536).max(1);
    let split_recenter = std::env::var("SDF_ANIM_SPLIT_RECENTER").as_deref() != Ok("0");
    let latest_camera = std::env::var("SDF_ANIM_LATEST_CAMERA").as_deref() == Ok("1");
    let interleave_camera_edits = std::env::var("SDF_ANIM_INTERLEAVE").as_deref() == Ok("1");
    let max_edge = env_usize("SDF_ANIM_MAX_EDGE", 32_768).max(1);
    let focus_bias = env_f64("SDF_ANIM_FOCUS_BIAS", 0.1);
    let edit_worker_threads = env_usize("SDF_EDIT_WORKER_THREADS", 0);
    if !focus_bias.is_finite() || !(0.0..=0.75).contains(&focus_bias) {
        return Err("SDF_ANIM_FOCUS_BIAS must be in 0..=0.75".into());
    }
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
    // Match the viewer's production coverage. The viewer streams Large World
    // as independent L0 regions; `SDF_ANIM_REGION_LEVELS=0` keeps the whole-ring
    // path for cross-version A/B.
    let coverage = match region_levels {
        0 => Coverage::Ring,
        count => Coverage::RingRegions(count as u32),
    };
    let plan_started = Instant::now();
    let plan = ClipmapPlan::plan(
        &world.scene,
        Clipmap::around(
            ClipmapConfig {
                coverage,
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
    renderer.set_plan_timing(measure_plan_timings);
    renderer.set_box_occupancy_profile(profile_box_occupancy);
    renderer.set_camera_work_budget(camera_work_budget.then_some(camera_budget_ms));
    renderer.set_max_focus_step(focus_step);
    renderer.set_focus_bias(focus_bias);
    renderer.set_edit_worker_threads(edit_worker_threads);
    renderer.set_combine_edit_limit(combine_limit);
    renderer.set_split_recenter(split_recenter);
    renderer.set_latest_camera(latest_camera);
    renderer.set_interleave_camera_edits(interleave_camera_edits);
    renderer.set_stream_max_edge(max_edge);
    // One animation pose is one target: let its dirty set fit inside a frame
    // instead of publishing across a dozen 256-cell chunks.
    let edit_plan_chunk = env_usize("SDF_ANIM_EDIT_CHUNK", 4096).max(1);
    renderer.set_edit_plan_chunk(edit_plan_chunk);
    println!(
        "plan {plan_ms:.0} ms · build {build_ms:.0} ms · per-frame edit deadline {plan_deadline_ms:.2} ms · camera lane {camera_budget_ms:.2} ms"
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
    let mut admission_started_wall: BTreeMap<u64, f64> = BTreeMap::new();
    let mut transaction_latencies: Vec<f64> = Vec::new();
    let mut admitted_times = desired_times.clone();

    let mut frame_traces: Vec<FrameTrace> = Vec::with_capacity(config.frames);
    let mut frame_times = Vec::with_capacity(config.frames);
    let mut update_times = Vec::with_capacity(config.frames);
    let mut update_gpu_times = Vec::with_capacity(config.frames);
    let mut render_times = Vec::with_capacity(config.frames);
    let mut render_cpu_times = Vec::with_capacity(config.frames);
    let mut prefetch_times = Vec::with_capacity(config.frames);
    let mut prefetch_camera_times = Vec::with_capacity(config.frames);
    let mut prefetch_worker_times = Vec::with_capacity(config.frames);
    let mut render_wait_times = Vec::with_capacity(config.frames);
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
    let mut last_sample_time = 0.0f64;
    let mut last_camera = camera0;
    let flythrough_axis = config.flythrough.then(|| {
        let cutter = scenario.cutter().expect("flythrough scenario has a cutter");
        let sample = cutter.sample_at(&camera0, config.flythrough_cutter_t);
        (sample.a, sample.b, sample.radius)
    });
    if let Some((a, b, radius)) = flythrough_axis {
        println!(
            "flythrough · frozen cutter t {:.2}s · axis {a:?} → {b:?} · radius {radius:.2} · \
             {:.1}s",
            config.flythrough_cutter_t, config.flythrough_seconds
        );
    }
    let mut frames_with_missing_geometry = 0usize;
    let mut last_publication_render_age = None;
    let mut peak_focus_lag_m = 0.0_f64;

    // Cutter-specific freshness. The controls have no cutter, so every one of
    // these stays empty and the summary reports null/zero rather than a fake
    // zero-age pose.
    let cutter_handle = instance.cutter.map(|cutter| cutter.handle);
    let mut desired_sequences: BTreeMap<EditHandle, u64> = BTreeMap::new();
    let mut admitted_sequences: BTreeMap<EditHandle, u64> = BTreeMap::new();
    let mut published_cutter_sequence: Option<u64> = None;
    let mut displayed_cutter_sequence: Option<u64> = None;
    let mut cutter_repeat_started: Option<f64> = None;
    let mut longest_cutter_repeat_ms = 0.0_f64;
    let mut cutter_advances = 0usize;
    let mut cutter_publications = 0usize;
    let mut first_render_publications = 0usize;
    let mut cutter_missing_frames = 0usize;
    let mut cutter_ages: Vec<f64> = Vec::with_capacity(config.frames);
    let serial_fences = std::env::var("SDF_SERIAL_FENCES").as_deref() == Ok("1");
    let mut scope_counts = [0usize; 4];
    let mut recenter_times = Vec::with_capacity(config.frames);
    let mut corpus_times = Vec::with_capacity(config.frames);
    let mut detail_times = Vec::with_capacity(config.frames);
    let mut plan_times = Vec::with_capacity(config.frames);
    let mut plan_totals = PlanTimings::default();
    let mut occupancy_totals = BoxOccupancyProfile::default();
    let mut plan_total_ms = 0.0;
    let mut bake_times = Vec::with_capacity(config.frames);
    let mut publish_times_ms = Vec::with_capacity(config.frames);
    let mut publish_to_render_times = Vec::with_capacity(config.frames);
    let mut gate_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut admit_times = Vec::with_capacity(config.frames);
    let mut gpu_spans: Vec<GpuSpan> = Vec::new();
    let mut publication_frames: BTreeSet<u64> = BTreeSet::new();

    let playback_started = Instant::now();
    let camera_at = |time_s: f64| match flythrough_axis {
        Some((a, b, _)) => {
            flythrough_camera(a, b, scenario.fov_y(), time_s, config.flythrough_seconds)
        }
        None => instance.camera_at(if scenario.is_capsule() {
            sample_time(sequence_at(time_s))
        } else {
            time_s
        }),
    };
    let mut last_sequence = 0u64;
    let mut next_frame_at = playback_started;

    let mut measurement_started = None;
    let mut last_measured_completion = playback_started;
    let mut frame = 0;
    loop {
        if config.realtime {
            // Sleep most of the gap, then spin the last millisecond. A plain
            // sleep overshoots by ~1 ms on macOS, which leaves the run at
            // ~56 Hz and understates the nominal 60 Hz advance share.
            let wait = next_frame_at.saturating_duration_since(Instant::now());
            if wait > Duration::from_millis(1) {
                std::thread::sleep(wait - Duration::from_millis(1));
            }
            while Instant::now() < next_frame_at {
                std::hint::spin_loop();
            }
        }
        let frame_started = Instant::now();
        let warming_up = frame_started.duration_since(playback_started) < config.warmup;
        if !warming_up {
            let start = *measurement_started.get_or_insert_with(|| {
                // Retain the displayed sequence across the boundary but don't
                // charge a measured repeat for time spent in warm-up.
                cutter_repeat_started = displayed_cutter_sequence
                    .map(|_| frame_started.duration_since(playback_started).as_secs_f64());
                frame_started
            });
            if frame > 0
                && config.measure.map_or(frame >= config.frames, |duration| {
                    frame_started.duration_since(start) >= duration
                })
            {
                break;
            }
        }
        let sim_time = if config.realtime {
            playback_started.elapsed().as_secs_f64() * config.speed
        } else {
            frame as f64 * FIXED_STEP_S
        };
        next_frame_at = frame_started + Duration::from_secs_f64(FIXED_STEP_S);
        let sim_sequence = sdf_core::animation_workload::sequence_at(sim_time);
        let (sequence, sample_time) = if config.flythrough {
            // Keep the cutter at one pose so the path has a stable cavity; the
            // camera runs on its own clock.
            (
                sequence_at(config.flythrough_cutter_t),
                config.flythrough_cutter_t,
            )
        } else {
            (sim_sequence, sample_time(sim_sequence))
        };
        last_sim_time = sim_time;
        last_sample_time = sample_time;
        if !warming_up && config.realtime && !config.flythrough && sim_sequence > last_sequence + 1
        {
            skipped_samples += sim_sequence - last_sequence - 1;
        }
        last_sequence = sim_sequence;

        // Desired state: one latest sample per frame, never a catch-up burst.
        let latest_sample = instance.sample_at(sample_time);
        let prepare_started = Instant::now();
        if sequence != previous_sequence || desired_wall_times.is_empty() {
            driver.apply_sample(&latest_sample);
            let wall_time = if config.realtime {
                sample_time / config.speed
            } else {
                frame_started.duration_since(playback_started).as_secs_f64()
            };
            for handle in instance.handles() {
                desired_times.insert(handle, latest_sample.time_s);
                desired_wall_times.insert(handle, wall_time);
                desired_sequences.insert(handle, latest_sample.sequence);
            }
            previous_sequence = sequence;
        }
        let camera_sample = camera_at(sim_time);
        last_camera = camera_sample;
        let admit_started = Instant::now();
        let mut admission = None;
        {
            let admitted = if pipeline {
                driver.admit_ahead()
            } else if !driver.has_target() {
                driver.admit()
            } else {
                Ok(None)
            };
            match admitted {
                Ok(Some(revision)) => {
                    admitted_times = desired_times.clone();
                    admitted_wall_times = desired_wall_times.clone();
                    admitted_sequences = desired_sequences.clone();
                    let slot = match revision.scope {
                        RevisionScope::Unchanged => 0,
                        RevisionScope::Local => 1,
                        RevisionScope::Batch => 2,
                        RevisionScope::Conservative => 3,
                    };
                    if !warming_up {
                        scope_counts[slot] += 1;
                    }
                    admission_started_wall.insert(
                        revision.number,
                        admit_started.duration_since(playback_started).as_secs_f64() * 1000.0,
                    );
                    admission = Some(revision);
                }
                Ok(None) => {}
                Err(error) => return Err(format!("frame {frame}: admit: {error}")),
            }
        }
        // Preparation is the desired-state apply before admission; admission is
        // the immutable target construction (index refit plus composition).
        let admit_ms = admit_started.elapsed().as_secs_f64() * 1000.0;
        let prepare_ms = admit_started.duration_since(prepare_started).as_secs_f64() * 1000.0;

        let queue_failure = admission.as_ref().and_then(|revision| {
            (!renderer.queue_revision(revision.clone()))
                .then_some("revision queue rejected the target")
        });
        if let Some(reason) = queue_failure {
            driver.on_canceled(reason);
        }

        let update_started = Instant::now();
        if !warming_up {
            renderer.begin_gpu_frame(frame as u64, renderer.revision_number());
        }
        let step = renderer.stream_step(
            &world.scene,
            camera_sample.eye,
            camera_sample.forward(),
            camera_sample.fov_y,
            config.budget,
        );
        let mut step = match step {
            Ok(step) => step,
            Err(error) => {
                driver.on_canceled(format!("stream step: {error}"));
                return Err(format!("frame {frame}: stream: {error}"));
            }
        };
        if sync_edit && step.published.is_none() && step.failed.is_none() {
            // Optional latency probe: keep stepping the same queued revision
            // while its off-thread edit worker finishes, so publication does
            // not wait for the next redraw. This trades frame time for latency.
            let deadline = Instant::now() + Duration::from_secs_f64(sync_edit_ms.max(0.1) / 1000.0);
            while Instant::now() < deadline {
                std::thread::yield_now();
                match renderer.stream_step(
                    &world.scene,
                    camera_sample.eye,
                    camera_sample.forward(),
                    camera_sample.fov_y,
                    config.budget,
                ) {
                    Ok(next) => {
                        step = next;
                        if step.published.is_some() || step.failed.is_some() {
                            break;
                        }
                    }
                    Err(error) => {
                        driver.on_canceled(format!("stream step: {error}"));
                        return Err(format!("frame {frame}: sync stream: {error}"));
                    }
                }
            }
        }
        let update_ms = update_started.elapsed().as_secs_f64() * 1000.0;
        let step_finished = Instant::now();
        if let Some(published) = step.published.as_ref() {
            if let Some(started) = admission_started_wall.remove(&published.revision) {
                transaction_latencies.push(
                    step_finished.duration_since(playback_started).as_secs_f64() * 1000.0 - started,
                );
            }
        }
        // The update's atlas copies and the trace are submitted on the same
        // queue, so the render waits for them in submission order. Only a
        // diagnostic run pays the serial fence here.
        if serial_fences {
            ctx.wait()
                .map_err(|error| format!("frame {frame}: update wait: {error}"))?;
        }
        let update_gpu_ms = if serial_fences {
            update_started.elapsed().as_secs_f64() * 1000.0 - update_ms
        } else {
            0.0
        };
        let publication = step.published.is_some();
        if !warming_up && publication {
            publication_frames.insert(frame as u64);
        }
        let published_revision = step.published.as_ref().map_or(0, |p| p.revision);
        let edited = step.published.as_ref().is_some_and(|p| p.edited);
        let dirty_levels = step.published.as_ref().map_or(0, |p| p.dirty_count());
        let dirty_cells = step.published.as_ref().map_or(0, |p| p.dirty_cells_total);
        let upload_bytes = step.published.as_ref().map_or(0, |p| p.upload_bytes);
        let failure_reason = step
            .failed
            .clone()
            .or_else(|| queue_failure.map(str::to_owned));
        if let Some(reason) = &step.failed {
            driver.on_canceled(reason.clone());
        }
        let edit_acknowledged = edited && driver.on_published(published_revision);
        if edit_acknowledged {
            published_times = admitted_times.clone();
            published_wall_times = admitted_wall_times.clone();
            published_cutter_sequence =
                cutter_handle.and_then(|handle| admitted_sequences.get(&handle).copied());
        }

        let render_started = Instant::now();
        let camera = Camera::new(
            camera_sample.eye,
            camera_sample.target,
            Vec3::Y,
            camera_sample.fov_y,
        );
        let render_revision = renderer.revision_number();
        let render_cutter_sequence = published_cutter_sequence;
        renderer
            .render(&camera, &settings, DebugView::Shaded)
            .map_err(|error| format!("frame {frame}: render: {error}"))?;
        let render_submitted = Instant::now();
        let render_cpu_ms = render_submitted
            .duration_since(render_started)
            .as_secs_f64()
            * 1000.0;
        // The driver promoted the next revision. Start its edit worker after
        // the render is submitted so planning overlaps the GPU wait without
        // competing with render encoding.
        let prefetch_started = Instant::now();
        let (_, prefetch_camera_ms, prefetch_worker_ms) = if pipeline && edit_acknowledged {
            renderer.prefetch_queued_edit_timed(
                camera_sample.eye,
                camera_sample.forward(),
                camera_sample.fov_y,
            )
        } else {
            (false, 0.0, 0.0)
        };
        let prefetch_ms = prefetch_started.elapsed().as_secs_f64() * 1000.0;
        let wait_started = Instant::now();
        ctx.wait()
            .map_err(|error| format!("frame {frame}: render wait: {error}"))?;
        let completed = Instant::now();
        let render_wait_ms = completed.duration_since(wait_started).as_secs_f64() * 1000.0;
        if !warming_up {
            gpu_spans.extend(renderer.poll_gpu_spans());
        }
        let render_ms = completed.duration_since(render_started).as_secs_f64() * 1000.0;
        let frame_ms = completed.duration_since(frame_started).as_secs_f64() * 1000.0;
        let completed_wall_s = completed.duration_since(playback_started).as_secs_f64();
        let cutter_advanced = render_cutter_sequence.is_some_and(|sequence| {
            displayed_cutter_sequence.is_none_or(|previous| sequence > previous)
        });
        displayed_cutter_sequence = render_cutter_sequence;
        if warming_up {
            last_stream = renderer.stream().expect("stream").stats();
            continue;
        }
        last_measured_completion = completed;
        if cutter_advanced {
            if let Some(started) = cutter_repeat_started.replace(completed_wall_s) {
                longest_cutter_repeat_ms =
                    longest_cutter_repeat_ms.max((completed_wall_s - started) * 1000.0);
            }
            cutter_advances += 1;
        }
        cutter_publications += usize::from(edit_acknowledged && cutter_handle.is_some());
        publications += usize::from(publication);
        frames_with_publication += usize::from(publication);
        edit_publications += usize::from(edited);
        dirty_cells_total += dirty_cells;
        upload_bytes_total += upload_bytes;
        if let Some(reason) = &failure_reason {
            failures += 1;
            if failures <= 4 {
                eprintln!("frame {frame}: edit failed: {reason}");
            }
        }
        max_queued = max_queued.max(step.queued_revisions);
        max_pending = max_pending.max(step.pending);
        if let Some(atlas) = renderer.atlas_stats() {
            peak_atlas_in_use = peak_atlas_in_use.max(atlas.in_use);
        }
        admit_times.push(admit_ms);
        prepare_times.push(prepare_ms);
        recenter_times.push(step.recenter_ms);
        corpus_times.push(step.corpus_ms);
        detail_times.push(step.detail_ms);
        plan_times.push(step.plan_ms);
        if let Some(times) = step.plan_timings {
            plan_total_ms += step.plan_ms;
            plan_totals.occupancy += times.occupancy;
            plan_totals.active_edits += times.active_edits;
            plan_totals.field_bounds += times.field_bounds;
            if let Some(profile) = times.box_occupancy {
                occupancy_totals += profile;
            }
        }
        bake_times.push(step.bake_ms);
        publish_times_ms.push(step.publish_ms);
        // Cutter latency: from the source sample emission to render completion.
        // A missing handle is never reported as zero age.
        let cutter_age = cutter_handle
            .and_then(|handle| published_wall_times.get(&handle))
            .map(|at| (completed_wall_s - at).max(0.0) * 1000.0);
        if cutter_handle.is_some() {
            if displayed_cutter_sequence.is_none() {
                cutter_missing_frames += 1;
            }
            if let Some(age) = cutter_age {
                cutter_ages.push(age);
            }
        }
        let cutter_repeat_ms = cutter_repeat_started
            .map(|started| (completed_wall_s - started).max(0.0) * 1000.0)
            .unwrap_or(0.0);
        longest_cutter_repeat_ms = longest_cutter_repeat_ms.max(cutter_repeat_ms);
        let publish_to_render_ms = if publication {
            render_started.duration_since(step_finished).as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let first_render_after_publish = edited && render_revision == published_revision;
        if first_render_after_publish {
            first_render_publications += 1;
            publish_to_render_times.push(publish_to_render_ms);
        }
        *gate_counts.entry(gate_name(&step)).or_default() += 1;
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
        let published_clipmap = renderer.stream().expect("stream").clipmap();
        let focus_lag_m = step.focus_lag;
        peak_focus_lag_m = peak_focus_lag_m.max(focus_lag_m);
        let l0 = published_clipmap.level(0).expect("L0").aabb();
        let l0_gaze_reach_m = l0_reach(l0, camera_sample.eye, camera_sample.forward());

        if frame_ms > FIXED_STEP_S * 1000.0 {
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

        if std::env::var_os("SDF_ANIM_WORKER_LOG").is_some() {
            if let Some(worker) = &step.edit_worker {
                eprintln!(
                    "edit-worker frame={frame} ms={:.2} bricks={} levels={} threads={} \
                     planner={:.2} occupancy={:.2} active={:.2} bounds={:.2}",
                    worker.ms,
                    worker.bricks,
                    worker.levels,
                    worker.timings.threads,
                    worker.timings.planner_ms,
                    worker.timings.occupancy_ms,
                    worker.timings.active_ms,
                    worker.timings.bounds_ms,
                );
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
            admitted_scope: admission.as_ref().map_or("none", |r| scope_name(r.scope)),
            admitted_revision: admission.as_ref().map(|r| r.number),
            admitted_sequence: admission.as_ref().map(|_| sequence),
            admitted_wall_ms: admission
                .as_ref()
                .map(|_| admit_started.duration_since(playback_started).as_secs_f64() * 1000.0),
            publication_wall_ms: publication
                .then(|| step_finished.duration_since(playback_started).as_secs_f64() * 1000.0),
            render_submitted_wall_ms: render_submitted
                .duration_since(playback_started)
                .as_secs_f64()
                * 1000.0,
            render_cpu_submit_ms: render_submitted
                .duration_since(render_started)
                .as_secs_f64()
                * 1000.0,
            published_ms: if publication {
                published_times.values().copied().next().unwrap_or(0.0) * 1000.0
            } else {
                0.0
            },
            geometry_age_ms: all_age,
            visible_geometry_age_ms: visible_age,
            cutter_sequence: cutter_handle.map(|_| latest_sample.sequence),
            cutter_displayed_sequence: displayed_cutter_sequence,
            cutter_age_ms: cutter_age,
            cutter_advanced,
            cutter_repeat_ms,
            first_render_after_publish,
            publish_to_render_ms,
            unpublished_handles,
            replay_lag_samples,
            completed_wall_ms: completed_wall_s * 1000.0,
            focus_lag_m,
            requested_focus_lead_m: (step.requested_focus - camera_sample.eye).length(),
            l0_gaze_reach_m,
            gate: gate_name(&step),
            prepare_ms,
            admit_ms,
            update_cpu_ms: update_ms,
            update_gpu_ms,
            recenter_ms: step.recenter_ms,
            corpus_ms: step.corpus_ms,
            detail_ms: step.detail_ms,
            plan_ms: step.plan_ms,
            plan_timings: step.plan_timings,
            bake_ms: step.bake_ms,
            publish_ms: step.publish_ms,
            edit_worker_ms: step.edit_worker.as_ref().map(|worker| worker.ms),
            edit_worker_bricks: step.edit_worker.as_ref().map_or(0, |worker| worker.bricks),
            recenter_levels: step.started.map(|started| started.level_moves).unwrap_or(0),
            recenter_edge: step.started.map(|started| started.edge).unwrap_or(0),
            recenter_edit_changes: step
                .started
                .map(|started| started.edit_changes)
                .unwrap_or(0),
            recenter_dirty_cells: step
                .started
                .map(|started| started.dirty_edit_cells)
                .unwrap_or(0),
            conservative_admission: admission
                .as_ref()
                .is_some_and(|r| r.scope == RevisionScope::Conservative),
            render_ms,
            render_cpu_ms,
            prefetch_ms,
            prefetch_camera_ms,
            prefetch_worker_ms,
            render_wait_ms,
            frame_ms,
            publication,
            revision: published_revision,
            render_revision,
            dirty_levels,
            dirty_cells,
            upload_bytes,
            reused: delta(stream.reused, last_stream.reused),
            baked: delta(stream.baked, last_stream.baked),
            rebaked: delta(stream.rebaked, last_stream.rebaked),
            planned: step.planned,
            detail_baked: step.detail_baked,
            detail_remaining: step.detail_remaining,
            queued: step.queued_revisions,
            pending: step.pending,
            conservative: step.stream.conservative > last_stream.conservative,
            failed: failure_reason.is_some(),
            failure_reason,
        });
        last_stream = stream;
        frame_times.push(frame_ms);
        update_times.push(update_ms);
        update_gpu_times.push(update_gpu_ms);
        render_times.push(render_ms);
        render_cpu_times.push(render_cpu_ms);
        prefetch_times.push(prefetch_ms);
        prefetch_camera_times.push(prefetch_camera_ms);
        prefetch_worker_times.push(prefetch_worker_ms);
        render_wait_times.push(render_wait_ms);
        let memory = renderer.stats();
        peak_bytes = peak_bytes.max(memory.persistent_bytes);
        peak_corpus_cache_bytes = peak_corpus_cache_bytes.max(memory.corpus_cache_cpu_bytes);
        peak_corpus_entries = peak_corpus_entries.max(memory.corpus_cache_entries);
        peak_stream_corpus_bytes = peak_stream_corpus_bytes.max(memory.stream_corpus_gpu_bytes);
        frame += 1;
    }

    let frames = frame;
    let measured_seconds = last_measured_completion
        .duration_since(measurement_started.expect("completed a measured frame"))
        .as_secs_f64()
        .max(1e-6);
    let completed_wall_s = last_measured_completion
        .duration_since(playback_started)
        .as_secs_f64();
    // Close the final displayed-pose run at the end of the measured interval;
    // drain time is excluded from the freshness gates.
    if let Some(started) = cutter_repeat_started {
        longest_cutter_repeat_ms =
            longest_cutter_repeat_ms.max((completed_wall_s - started).max(0.0) * 1000.0);
    }
    let measured_failures = failures;
    let measured_stream = renderer.stream().expect("stream").stats();
    let measured_driver = driver.stats().clone();

    // Drain: desired state is frozen at the last sample; keep rendering until
    // the publication catches up. This is the convergence the plan requires.
    renderer.set_focus_bias(0.0);
    let drain_started = Instant::now();
    let mut drain_frames = 0usize;
    while drain_frames < 4000 && drain_started.elapsed().as_secs_f64() < 60.0 {
        let stream = renderer.stream().expect("stream");
        let idle = driver.is_converged()
            && !stream.has_pending_work()
            && stream.queued_revisions() == 0
            && camera_caught_up(&renderer, last_camera.eye, latest_camera);
        if idle {
            break;
        }
        // Desired state was frozen at the last measured sample; both clocks must
        // report the same time or a converged run looks one sample old.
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
        let camera_sample = last_camera;
        renderer.begin_gpu_frame((frames + drain_frames) as u64, renderer.revision_number());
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
                camera_caught_up(&renderer, camera_sample.eye, latest_camera)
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
            if published.edited && driver.on_published(published.revision) {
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
        gpu_spans.extend(renderer.poll_gpu_spans());
        drain_frames += 1;
    }
    let final_age = age_ms(last_sim_time, &published_times);
    let final_render_age = oldest_age_ms(
        playback_started.elapsed().as_secs_f64(),
        &handles,
        &published_wall_times,
    );
    let geometry_converged = driver.is_converged();
    let camera_converged = camera_caught_up(&renderer, last_camera.eye, latest_camera);
    let stream_idle = renderer
        .stream()
        .is_some_and(|stream| !stream.has_pending_work() && stream.queued_revisions() == 0);
    let converged = geometry_converged && camera_converged && stream_idle;
    println!(
        "drained in {drain_frames} frames · converged {converged} · final desired-pose lag \
         {final_age:.2} ms"
    );

    // GPU spans resolve asynchronously a few frames late. Drive the device a
    // little so the final publication's bake and trace spans are included.
    for _ in 0..8 {
        ctx.wait()
            .map_err(|error| format!("timer drain wait: {error}"))?;
        let batch = renderer.poll_gpu_spans();
        let empty = batch.is_empty();
        gpu_spans.extend(batch);
        if empty {
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    let mut span_frames: BTreeMap<u64, [u64; 5]> = BTreeMap::new();
    let mut span_totals = [0u64; 5];
    for span in &gpu_spans {
        let entry = span_frames.entry(span.frame).or_default();
        let slot = match span.kind {
            GpuSpanKind::Bake { .. } | GpuSpanKind::ClassifyBake { .. } => 0,
            GpuSpanKind::BakeCopies { .. } | GpuSpanKind::ClassifyCopies => 1,
            GpuSpanKind::DetailBake => 2,
            GpuSpanKind::Trace => 3,
            GpuSpanKind::Classify { .. } => 4,
        };
        entry[slot] += span.duration_ns;
        span_totals[slot] += span.duration_ns;
    }
    let [
        bake_total,
        copies_total,
        detail_total,
        trace_total,
        classify_total,
    ] = span_totals;
    let mut bake_frame_ms = Vec::new();
    let mut copies_frame_ms = Vec::new();
    let mut detail_frame_ms = Vec::new();
    let mut trace_frame_ms = Vec::new();
    for entry in span_frames.values() {
        if entry[0] > 0 {
            bake_frame_ms.push(entry[0] as f64 / 1e6);
        }
        if entry[1] > 0 {
            copies_frame_ms.push(entry[1] as f64 / 1e6);
        }
        if entry[2] > 0 {
            detail_frame_ms.push(entry[2] as f64 / 1e6);
        }
        if entry[3] > 0 {
            trace_frame_ms.push(entry[3] as f64 / 1e6);
        }
    }
    let mut publication_trace_ms = Vec::new();
    for frame in &publication_frames {
        if let Some(entry) = span_frames.get(frame) {
            if entry[3] > 0 {
                publication_trace_ms.push(entry[3] as f64 / 1e6);
            }
        }
    }
    let (bake50, bake95, _, _) = stats(&mut bake_frame_ms);
    let (copies50, copies95, _, _) = stats(&mut copies_frame_ms);
    let (detail50, detail95, _, _) = stats(&mut detail_frame_ms);
    let (trace50, trace95, _, _) = stats(&mut trace_frame_ms);
    let (pub_trace50, pub_trace95, _, _) = stats(&mut publication_trace_ms);
    let gpu_spans_enabled = renderer.gpu_timers_enabled();
    if gpu_spans_enabled {
        println!(
            "gpu spans: {} spans over {} frames · classify {:.1} ms · bake {:.1} · copies {:.1} · detail {:.1} · \
             trace {:.1} ms",
            gpu_spans.len(),
            span_frames.len(),
            classify_total as f64 / 1e6,
            bake_total as f64 / 1e6,
            copies_total as f64 / 1e6,
            detail_total as f64 / 1e6,
            trace_total as f64 / 1e6,
        );
        println!(
            "gpu per frame: bake p50 {bake50:.2} p95 {bake95:.2} · copies p50 {copies50:.2} p95 \
             {copies95:.2} · detail p50 {detail50:.2} p95 {detail95:.2} · trace p50 {trace50:.2} \
             p95 {trace95:.2} ms"
        );
        println!(
            "gpu publication trace: p50 {pub_trace50:.2} p95 {pub_trace95:.2} ms over {} of {} \
             publication frames",
            publication_trace_ms.len(),
            publication_frames.len(),
        );
    } else {
        println!("gpu spans: disabled (set SDF_GPU_TIMESTAMPS=1 to record bake/trace spans)");
    }

    renderer
        .validate_stream()
        .map_err(|error| format!("published stream invalid: {error}"))?;

    // Publish removal after the final desired pose has drained. Its work and
    // final render are deliberately excluded from the measured interval.
    let mut cutter_removal_revision = None;
    if let Some(handle) = cutter_handle.filter(|_| converged) {
        if !driver.remove(handle) {
            return Err("missing cutter handle at teardown".into());
        }
        let revision = driver
            .admit()
            .map_err(|e| e.to_string())?
            .ok_or("cutter removal was not admitted")?;
        let number = revision.number;
        if !renderer.queue_revision(revision) {
            return Err("cutter removal queue rejected the target".into());
        }
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut idle = 0;
        for _ in 0..60_000 {
            if Instant::now() >= deadline {
                break;
            }
            let step = renderer.stream_step(
                &world.scene,
                last_camera.eye,
                last_camera.forward(),
                last_camera.fov_y,
                budget,
            )?;
            // A removal edit worker runs off-thread; do not burn the whole
            // iteration cap while it is still planning.
            if step.started.is_none()
                && step.planned == 0
                && step.pending > 0
                && step.queued_revisions == 0
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            if let Some(reason) = step.failed {
                eprintln!("cutter removal failed: {reason}");
                break;
            }
            if step
                .published
                .as_ref()
                .is_some_and(|p| p.edited && p.revision == number)
            {
                if !driver.on_published(number) || driver.published().spec(handle).is_some() {
                    return Err("cutter removal publication was not acknowledged".into());
                }
                let camera = Camera::new(
                    last_camera.eye,
                    last_camera.target,
                    Vec3::Y,
                    last_camera.fov_y,
                );
                renderer.render(&camera, &settings, DebugView::Shaded)?;
                ctx.wait()?;
                renderer.validate_stream()?;
                cutter_removal_revision = Some(number);
                break;
            }
            if step.started.is_none()
                && step.pending == 0
                && step.detail_remaining == 0
                && !step.pending_work
                && step.queued_revisions == 0
                && step.published.as_ref().is_none()
            {
                idle += 1;
                if idle >= 3 {
                    break;
                }
            } else {
                idle = 0;
            }
            // Only wait when this step submitted GPU work. A removal edit
            // worker runs on the CPU; waiting on an empty queue can block past
            // the loop deadline.
            if step.baked > 0 || step.detail_baked > 0 || step.published.is_some() {
                ctx.wait()?;
            }
        }
    }

    let (f50, f95, f99, fmax) = stats(&mut frame_times);
    let (u50, u95, u99, _) = stats(&mut update_times);
    let (g50, g95, g99, _) = stats(&mut update_gpu_times);
    let (r50, r95, r99, _) = stats(&mut render_times);
    let (rcpu50, rcpu95, _, _) = stats(&mut render_cpu_times);
    let (pf50, pf95, _, _) = stats(&mut prefetch_times);
    let (pfc50, pfc95, _, _) = stats(&mut prefetch_camera_times);
    let (pfw50, pfw95, _, _) = stats(&mut prefetch_worker_times);
    let (rw50, rw95, _, _) = stats(&mut render_wait_times);
    let (p50, p95, p99, _) = stats(&mut prepare_times);
    let (a50, a95, a99, amax) = stats(&mut ages);
    let (v50, v95, v99, _) = stats(&mut visible_ages);
    let (ad50, ad95, ad99, _) = stats(&mut admit_times);
    let (rc50, rc95, rc99, _) = stats(&mut recenter_times);
    let (co50, co95, co99, _) = stats(&mut corpus_times);
    let (dt50, dt95, dt99, _) = stats(&mut detail_times);
    let (pl50, pl95, pl99, _) = stats(&mut plan_times);
    let (bk50, bk95, bk99, _) = stats(&mut bake_times);
    let (pb50, pb95, pb99, _) = stats(&mut publish_times_ms);
    let (pr50, pr95, _pr99, _) = stats(&mut publish_to_render_times);
    let (tx50, tx95, _tx99, txmax) = stats(&mut transaction_latencies);
    let (ca50, ca95, ca99, camax) = stats(&mut cutter_ages);
    let cutter_enabled = cutter_handle.is_some();
    let cutter_advance_share = if cutter_enabled {
        cutter_advances as f64 / frames as f64
    } else {
        0.0
    };
    let stream = measured_stream;
    let driver_stats = measured_driver;
    let atlas = renderer.atlas_stats().unwrap_or_default();
    let elapsed = measured_seconds.max(1e-6);
    let publication_rate = publications as f64 / elapsed;
    let simulation_seconds = if config.realtime {
        elapsed * config.speed
    } else {
        frames as f64 * FIXED_STEP_S
    };
    let frame_count = frames as f64;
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
            | AnimationScenario::CapsuleWalk
            | AnimationScenario::CapsuleWalkControl
    ) && camera_crossings > 0;
    // Region coverage advances the camera through region publications or
    // level moves with no entering edge band, so edge > 0 is ring-only.
    let camera_progress =
        !requires_camera_progress || stream.level_moves > 0 || stream.region_publications > 0;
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
        "render split cpu p50 {rcpu50:.2} p95 {rcpu95:.2} · prefetch p50 {pf50:.2} p95 {pf95:.2} \
         · wait p50 {rw50:.2} p95 {rw95:.2} ms"
    );
    println!(
        "prefetch split camera p50 {pfc50:.2} p95 {pfc95:.2} · worker start p50 {pfw50:.2} p95 \
         {pfw95:.2} ms"
    );
    println!(
        "update cpu p50 {u50:.3} p95 {u95:.3} p99 {u99:.3} ms · update wait p50 {g50:.3} p95 \
         {g95:.3} p99 {g99:.3} ms · prepare p50 {p50:.3} p95 {p95:.3} p99 {p99:.3}"
    );
    println!(
        "geometry age p50 {a50:.2} p95 {a95:.2} p99 {a99:.2} max {amax:.2} ms · visible p50 \
         {v50:.2} p95 {v95:.2} p99 {v99:.2}"
    );
    if cutter_enabled {
        println!(
            "cutter {cutter_advances} advances ({:.1}% of frames, {} publications, {} missing) · \
             age p50 {ca50:.2} p95 {ca95:.2} p99 {ca99:.2} max {camax:.2} ms · longest repeat \
             {longest_cutter_repeat_ms:.1} ms · first render after publish p50 {pr50:.3} p95 \
             {pr95:.3} ms",
            cutter_advance_share * 100.0,
            cutter_publications,
            cutter_missing_frames,
        );
    }
    println!(
        "stages admit p50 {ad50:.3} p95 {ad95:.3} · recenter p50 {rc50:.3} p95 {rc95:.3} · \
         corpus p50 {co50:.3} p95 {co95:.3} · detail p50 {dt50:.3} p95 {dt95:.3} · plan p50 \
         {pl50:.3} p95 {pl95:.3} · bake p50 {bk50:.3} p95 {bk95:.3} · publish p50 {pb50:.3} \
         p95 {pb95:.3} ms"
    );
    println!(
        "admission scopes: {} local · {} batch · {} conservative · gate {:?}",
        scope_counts[1], scope_counts[2], scope_counts[3], gate_counts,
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
    let cutter_age_samples = cutter_ages.len();
    let ca50 = optional_number((cutter_age_samples > 0).then_some(ca50));
    let ca95 = optional_number((cutter_age_samples > 0).then_some(ca95));
    let ca99 = optional_number((cutter_age_samples > 0).then_some(ca99));
    let camax = optional_number((cutter_age_samples > 0).then_some(camax));
    let cutter_final_desired =
        cutter_handle.map(|_| sdf_core::animation_workload::sequence_at(last_sample_time));
    let cutter_refresh = if cutter_enabled {
        format!("{cutter_advance_share:.4}")
    } else {
        "null".to_string()
    };
    let cutter_age_p50 = if cutter_enabled {
        ca50
    } else {
        "null".to_string()
    };
    let cutter_age_p95 = if cutter_enabled {
        ca95
    } else {
        "null".to_string()
    };
    let cutter_age_p99 = if cutter_enabled {
        ca99
    } else {
        "null".to_string()
    };
    let cutter_age_max = if cutter_enabled {
        camax
    } else {
        "null".to_string()
    };
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"version\": 2,\n  \"phase\": 9,\n");
    let timing_mode = if serial_fences {
        "serial_completion_fences"
    } else {
        "same_queue_render_completion_fence"
    };
    json.push_str(&format!("  \"timing_mode\": \"{timing_mode}\",\n  \"geometry_age_clock\": \"wall_time_at_render_completion\",\n  \"transaction_latency_p50_ms\": {tx50:.3},\n  \"transaction_latency_p95_ms\": {tx95:.3},\n  \"transaction_latency_max_ms\": {txmax:.3},\n  \"final_render_age_ms\": {final_render_age},\n  \"last_publication_render_age_ms\": {},\n  \"age_samples\": {age_samples},\n  \"frames_with_missing_geometry\": {frames_with_missing_geometry},\n  \"peak_focus_lag_m\": {peak_focus_lag_m:.4},\n  \"geometry_converged\": {geometry_converged},\n  \"camera_converged\": {camera_converged},\n  \"camera_progress\": {camera_progress},\n  \"requested_plan_budget_ms\": {plan_deadline_ms:.3},\n",
        optional_number(last_publication_render_age),
    ));
    json.push_str(&format!("  \"scenario\": \"{}\",\n", scenario.name()));
    json.push_str(&format!("  \"camera_focus_bias\": {focus_bias},\n"));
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
    let nominal_refreshes = config
        .realtime
        .then(|| (measured_seconds / FIXED_STEP_S).ceil().max(frame_count) as u64);
    let nominal_cutter_share = nominal_refreshes
        .filter(|_| cutter_enabled)
        .map(|refreshes| cutter_advances as f64 / refreshes as f64);
    json.push_str(&format!("  \"frames\": {frames},\n  \"warmup_seconds_requested\": {:.3},\n  \"measurement_seconds_requested\": {},\n  \"nominal_60hz_refreshes\": {},\n  \"nominal_60hz_cutter_advance_share_proxy\": {},\n  \"presentation_measured\": false,\n",
        config.warmup.as_secs_f64(), optional_number(config.measure.map(|duration| duration.as_secs_f64())),
        optional_u64(nominal_refreshes), nominal_cutter_share.map_or_else(|| "null".to_string(), |v| format!("{v:.4}")),
    ));
    json.push_str(&format!(
        "  \"world_fingerprint\": \"{:#018x}\",\n  \"levels\": 9,\n",
        world.base_list.fingerprint()
    ));
    json.push_str(&format!("  \"budget\": {budget},\n"));
    json.push_str(&format!("  \"focus_step_m\": {focus_step:.3},\n"));
    json.push_str(&format!("  \"combine_limit\": {combine_limit},\n"));
    json.push_str(&format!("  \"split_recenter\": {split_recenter},\n"));
    json.push_str(&format!("  \"latest_camera\": {latest_camera},\n"));
    json.push_str(&format!(
        "  \"interleave_camera_edits\": {interleave_camera_edits},\n"
    ));
    json.push_str(&format!(
        "  \"camera_pauses\": {},\n  \"camera_rebases\": {},\n",
        stream.camera_pauses, stream.camera_rebases
    ));
    json.push_str(&format!(
        "  \"camera_retargets\": {},\n  \"camera_retained_bricks\": {},\n",
        stream.camera_retargets, stream.camera_retained_bricks
    ));
    json.push_str(&format!("  \"max_edge\": {max_edge},\n"));
    json.push_str(&format!("  \"edit_plan_chunk\": {edit_plan_chunk},\n"));
    json.push_str(&format!(
        "  \"flythrough\": {}, \"flythrough_seconds\": {:.2}, \"flythrough_cutter_t\": {:.2},\n",
        config.flythrough, config.flythrough_seconds, config.flythrough_cutter_t,
    ));
    json.push_str("  \"atlas_side\": 512,\n  \"normals\": \"atlas_corner\",\n");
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
    json.push_str(&format!("  \"cutters\": {},\n", scenario.cutter_count()));
    json.push_str(&format!(
        "  \"cutter_removal_revision\": {},\n  \"drain_failures\": {},\n",
        optional_u64(cutter_removal_revision),
        failures - measured_failures
    ));
    json.push_str(&format!(
        "  \"cutter\": {{\"enabled\": {cutter_enabled}, \"advances\": {cutter_advances}, \
         \"advance_share\": {cutter_refresh}, \"missing_frames\": {cutter_missing_frames}, \
         \"publications\": {cutter_publications}, \"age_samples\": {cutter_age_samples}, \
         \"age_p50_ms\": {cutter_age_p50}, \"age_p95_ms\": {cutter_age_p95}, \
         \"age_p99_ms\": {cutter_age_p99}, \"age_max_ms\": {cutter_age_max}, \
         \"longest_repeated_pose_ms\": {longest_cutter_repeat_ms:.3}, \
         \"first_render_after_publish\": {first_render_publications}, \
         \"publish_to_render_p95_ms\": {pr95:.3}, \
         \"final_desired_sequence\": {}, \"final_displayed_sequence\": {}}},\n",
        optional_u64(cutter_final_desired),
        optional_u64(displayed_cutter_sequence),
    ));
    json.push_str(&format!(
        "  \"scope_admissions\": {{\"local\": {}, \"batch\": {}, \"conservative\": {}}},\n",
        scope_counts[1], scope_counts[2], scope_counts[3],
    ));
    json.push_str(&format!(
        "  \"gpu_spans\": {{\"enabled\": {gpu_spans_enabled}, \"spans\": {}, \"frames\": {}, \
         \"classify_total_ms\": {:.3}, \"bake_total_ms\": {:.3}, \"copies_total_ms\": {:.3}, \"detail_total_ms\": {:.3}, \
         \"trace_total_ms\": {:.3}, \"bake_frame_p50_ms\": {bake50:.3}, \
         \"bake_frame_p95_ms\": {bake95:.3}, \"copies_frame_p50_ms\": {copies50:.3}, \
         \"copies_frame_p95_ms\": {copies95:.3}, \"detail_frame_p50_ms\": {detail50:.3}, \
         \"detail_frame_p95_ms\": {detail95:.3}, \"trace_frame_p50_ms\": {trace50:.3}, \
         \"trace_frame_p95_ms\": {trace95:.3}, \"publication_frames\": {}, \
         \"publication_trace_samples\": {}, \"publication_trace_p50_ms\": {pub_trace50:.3}, \
         \"publication_trace_p95_ms\": {pub_trace95:.3}}},\n",
        gpu_spans.len(),
        span_frames.len(),
        classify_total as f64 / 1e6,
        bake_total as f64 / 1e6,
        copies_total as f64 / 1e6,
        detail_total as f64 / 1e6,
        trace_total as f64 / 1e6,
        publication_frames.len(),
        publication_trace_ms.len(),
    ));
    json.push_str(&format!(
        "  \"stages_ms\": {{\"admit_p50\": {ad50:.3}, \"admit_p95\": {ad95:.3}, \
         \"admit_p99\": {ad99:.3}, \"recenter_p50\": {rc50:.3}, \"recenter_p95\": {rc95:.3}, \
         \"recenter_p99\": {rc99:.3}, \"corpus_p50\": {co50:.3}, \"corpus_p95\": {co95:.3}, \
         \"corpus_p99\": {co99:.3}, \"detail_p50\": {dt50:.3}, \"detail_p95\": {dt95:.3}, \
         \"detail_p99\": {dt99:.3}, \"plan_p50\": {pl50:.3}, \"plan_p95\": {pl95:.3}, \
         \"plan_p99\": {pl99:.3}, \"bake_p50\": {bk50:.3}, \"bake_p95\": {bk95:.3}, \
         \"bake_p99\": {bk99:.3}, \"publish_p50\": {pb50:.3}, \"publish_p95\": {pb95:.3}, \
         \"publish_p99\": {pb99:.3}}},\n"
    ));
    json.push_str(&format!(
        "  \"camera_work_budget\": {camera_work_budget},\n"
    ));
    if measure_plan_timings {
        json.push_str(&format!(
            "  \"plan_breakdown_ms\": {{\"total\": {plan_total_ms:.3}, \"occupancy\": {:.3}, \
             \"active_edits\": {:.3}, \"field_bounds\": {:.3}}},\n",
            plan_totals.occupancy.as_secs_f64() * 1000.0,
            plan_totals.active_edits.as_secs_f64() * 1000.0,
            plan_totals.field_bounds.as_secs_f64() * 1000.0,
        ));
    }
    if profile_box_occupancy {
        let profile = occupancy_totals;
        json.push_str(&format!(
            "  \"box_occupancy\": {{\"candidate_cells\": {}, \"surviving_cells\": {}, \
             \"rejected_blocks\": {}, \"large_rejected_blocks\": {}, \"large_rejected_cells\": {}, \
             \"rejected_ms\": {:.3}, \"large_rejected_ms\": {:.3}, \
             \"surviving_interval_ms\": {:.3}, \"prune_ms\": {:.3}}},\n",
            profile.candidate_cells,
            profile.surviving_cells,
            profile.rejected_blocks,
            profile.large_rejected_blocks,
            profile.large_rejected_cells,
            profile.rejected_time.as_secs_f64() * 1000.0,
            profile.large_rejected_time.as_secs_f64() * 1000.0,
            profile.surviving_interval_time.as_secs_f64() * 1000.0,
            profile.prune_time.as_secs_f64() * 1000.0,
        ));
    }
    let gates = gate_counts
        .iter()
        .map(|(gate, count)| format!("\"{gate}\": {count}"))
        .collect::<Vec<_>>()
        .join(", ");
    json.push_str(&format!("  \"gates\": {{{gates}}},\n"));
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
         \"render_p99_ms\": {r99:.3},\n  \"render_cpu_p50_ms\": {rcpu50:.3},\n  \
         \"render_cpu_p95_ms\": {rcpu95:.3},\n  \"prefetch_p50_ms\": {pf50:.3},\n  \
         \"prefetch_p95_ms\": {pf95:.3},\n  \"prefetch_camera_p50_ms\": {pfc50:.3},\n  \
         \"prefetch_camera_p95_ms\": {pfc95:.3},\n  \"prefetch_worker_p50_ms\": {pfw50:.3},\n  \
         \"prefetch_worker_p95_ms\": {pfw95:.3},\n  \"render_wait_p50_ms\": {rw50:.3},\n  \
         \"render_wait_p95_ms\": {rw95:.3},\n"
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
         \"failures\": {measured_failures},\n  \"max_queued\": {max_queued},\n  \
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
         \"rejected\": {}, \"level_moves\": {}, \"region_publications\": {}, \"reused\": {}, \"edge\": {}, \"empty\": {}, \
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
        stream.region_publications,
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
    if cutter_enabled && cutter_removal_revision.is_none() {
        return Err("cutter removal did not publish".into());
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
    fn flythrough_stays_on_the_capsule_axis_and_ends_above_the_hole() {
        let a = Vec3::new(0.0, 1.0, 10.0);
        let b = Vec3::new(0.0, -1.0, 8.0);
        let axis = (b - a).normalize();
        let start = flythrough_camera(a, b, 0.7, 0.0, 7.0);
        assert!((start.eye - (a - axis * 1.0)).length() < 1e-9);
        assert!(start.forward().dot(axis) > 0.99);
        let mid = flythrough_camera(a, b, 0.7, 2.0, 7.0);
        let offset = mid.eye - (a - axis * 1.0);
        assert!((offset - axis * offset.dot(axis)).length() < 1e-6);
        let end = flythrough_camera(a, b, 0.7, 10.0, 7.0);
        assert!(end.eye.y > 0.0);
        assert!((end.fov_y - 0.7).abs() < 1e-12);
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
