//! Phase 8 edit stress and acceptance workload.
//!
//! ```text
//! cargo run --release -p sdf-gpu --example clipmap_edit_stress -- [out.json]
//! ```
//!
//! Runs one deterministic camera + edit sequence against the 2 km world (with
//! its default selective detail) or the 10k-edit lattice scene, and reports:
//!
//! - frame/update/render time percentiles (CPU submit and GPU wait separated),
//! - edit-to-visible and queue-inclusive latency,
//! - publications, rejections, conservative invalidations, and backlog,
//! - atlas high water, occupancy, and persistent memory.
//!
//! Environment:
//! - `SDF_EDIT_SCENE` — `world` (default) or `stress`
//! - `SDF_EDIT_FRAMES` — frames (default 240)
//! - `SDF_EDIT_WIDTH` / `SDF_EDIT_HEIGHT` — output size (default 1280×720)
//! - `SDF_EDIT_BUDGET` — planned/baked level bricks per frame (default 4096)
//! - `SDF_EDIT_EVERY` — issue one edit command every N frames (default 6)
//! - `SDF_EDIT_DETAIL` — `0` disables the world's default fine patches
//! - `SDF_EDIT_CONTROL` — `1` runs the camera only (the Phase 7 baseline)
//! - `SDF_EDIT_HELD_BRUSH` — `1` issues a deterministic additive sphere stroke
//!   every `SDF_EDIT_EVERY` frames instead of the mixed commands
//!
//! The workload is deterministic: command `i` is chosen by `i % 6` and its
//! position/size comes from a fixed hash of `i`, so two runs with the same
//! environment perform the same operations at the same frames.

use std::collections::BTreeMap;
use std::fs;
use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::revision::EditSession;
use sdf_core::{Camera, EditOp, Node, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};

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

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 - 1.0) * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn stats(values: &mut [f64]) -> (f64, f64, f64) {
    values.sort_by(|a, b| a.total_cmp(b));
    (
        percentile(values, 0.50),
        percentile(values, 0.95),
        percentile(values, 0.99),
    )
}

/// Deterministic command position offset in a small box around the focus.
fn offset(command: usize, index: usize) -> Vec3 {
    let mut state = (command as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (index as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    Vec3::new(next() * 0.9, next() * 0.15 + 0.05, next() * 0.9)
}

struct Workload {
    session: EditSession,
    handles: Vec<u64>,
    issued: BTreeMap<u64, Instant>,
    command: usize,
    held_brush: bool,
}

impl Workload {
    fn new(list: &sdf_core::EditList, held_brush: bool) -> Result<Self, String> {
        Ok(Self {
            session: EditSession::from_edit_list(list.clone()),
            handles: Vec::new(),
            issued: BTreeMap::new(),
            command: 0,
            held_brush,
        })
    }

    /// Author one held-brush stamp without freezing it.
    fn author_held_stamp(&mut self, focus: Vec3) {
        let command = self.command;
        self.command += 1;
        let angle = command as f64 * 0.35;
        let at = focus + Vec3::new(angle.sin() * 1.5, 0.05, angle.cos() * 0.6 - 0.6);
        self.session
            .add(EditOp::Union, Node::translate(at, Node::sphere(0.18)));
    }

    fn freeze(&mut self) -> sdf_core::revision::RevisionRef {
        self.session.freeze()
    }

    /// Issue the next deterministic command and return its frozen revision.
    fn next(&mut self, focus: Vec3) -> Result<sdf_core::revision::RevisionRef, String> {
        let command = self.command;
        self.command += 1;
        if self.held_brush {
            self.command -= 1;
            self.author_held_stamp(focus);
            return Ok(self.session.freeze());
        }
        let at = focus + offset(command, 0);
        match command % 6 {
            0 => {
                let handle = self
                    .session
                    .add(EditOp::Union, Node::translate(at, Node::sphere(0.18)));
                self.handles.push(handle);
            }
            1 => {
                let handle = self.session.add(
                    EditOp::Union,
                    Node::translate(at + Vec3::new(0.25, 0.0, 0.0), Node::sphere(0.12)),
                );
                self.handles.push(handle);
            }
            2 => {
                if let Some(&handle) = self.handles.last() {
                    let node = Node::translate(at, Node::sphere(0.14));
                    self.session.replace(handle, EditOp::Union, node);
                } else {
                    self.session
                        .add(EditOp::Union, Node::translate(at, Node::sphere(0.3)));
                }
            }
            3 => {
                if let Some(&handle) = self.handles.last() {
                    self.session.replace(
                        handle,
                        EditOp::Union,
                        Node::translate(at, Node::sphere(0.22)),
                    );
                }
            }
            4 => {
                let handle = self
                    .session
                    .add(EditOp::Subtract, Node::translate(at, Node::sphere(0.1)));
                self.handles.push(handle);
            }
            _ => {
                // Removing the trailing edit is a local change; removing an
                // earlier one would correctly fall back to conservative.
                if let Some(handle) = self.handles.pop() {
                    self.session.remove(handle);
                } else {
                    self.session.undo();
                }
            }
        }
        Ok(self.session.freeze())
    }
}

fn trace_interval(node: &Node, bounds: &sdf_core::Aabb, depth: usize) {
    let interval = node.interval(bounds);
    if depth <= 3 {
        let kind = match node {
            Node::Primitive(p) => format!("Primitive {p:?}"),
            Node::Transform { .. } => "Transform".to_string(),
            Node::Union(_) => "Union".to_string(),
            Node::Intersection(_) => "Intersection".to_string(),
            Node::Difference { .. } => "Difference".to_string(),
            Node::SmoothUnion { .. } => "SmoothUnion".to_string(),
            Node::SmoothIntersection { .. } => "SmoothIntersection".to_string(),
            Node::SmoothDifference { .. } => "SmoothDifference".to_string(),
            Node::Shell { .. } => "Shell".to_string(),
            Node::Offset { .. } => "Offset".to_string(),
            Node::ScaleExact { .. } => "ScaleExact".to_string(),
            Node::Repeat { .. } => "Repeat".to_string(),
            Node::RepeatMod { .. } => "RepeatMod".to_string(),
        };
        eprintln!("{depth} {kind} -> {interval:?}");
    }
    match node {
        Node::Transform { child, .. }
        | Node::Shell { child, .. }
        | Node::Offset { child, .. }
        | Node::ScaleExact { child, .. } => trace_interval(child, bounds, depth + 1),
        Node::Union(children) | Node::Intersection(children) => {
            for child in children {
                trace_interval(child, bounds, depth + 1);
            }
        }
        Node::Difference { a, b }
        | Node::SmoothUnion { a, b, .. }
        | Node::SmoothIntersection { a, b, .. }
        | Node::SmoothDifference { a, b, .. } => {
            trace_interval(a, bounds, depth + 1);
            trace_interval(b, bounds, depth + 1);
        }
        _ => {}
    }
}

fn main() -> Result<(), String> {
    let scene_kind = std::env::var("SDF_EDIT_SCENE").unwrap_or_else(|_| "world".to_string());
    let frames = env_usize("SDF_EDIT_FRAMES", 240);
    let width = env_usize("SDF_EDIT_WIDTH", 1280) as u32;
    let height = env_usize("SDF_EDIT_HEIGHT", 720) as u32;
    let budget = env_usize("SDF_EDIT_BUDGET", 4096);
    let every = env_usize("SDF_EDIT_EVERY", 6).max(1);
    let detail = std::env::var("SDF_EDIT_DETAIL").as_deref() != Ok("0");
    let control = std::env::var("SDF_EDIT_CONTROL").as_deref() == Ok("1");
    let held_brush = std::env::var("SDF_EDIT_HELD_BRUSH").as_deref() == Ok("1");
    let orbit = env_f64("SDF_EDIT_ORBIT", 0.0006);
    let max_edge = env_usize("SDF_EDIT_MAX_EDGE", 32768);
    let combine = env_usize("SDF_EDIT_COMBINE", 2048);
    let focus_step = env_f64("SDF_EDIT_FOCUS_STEP", 0.5);

    let ctx = GpuContext::new_metal().map_err(|error| format!("Metal context: {error}"))?;
    let info = ctx.adapter_info();

    let (scene, base_list, regions, eye, target, config, name) = if scene_kind == "stress" {
        // The 10k-edit stress scene is the 2 km world at ~7.5x density. The
        // dense 10k-sphere lattice puts thousands of edits in every brick's
        // active list, which exceeds the storage-binding limit by design; this
        // scaled world keeps the product path's per-brick lists representative.
        let params = LargeWorldParams {
            density: 10.0,
            ..LargeWorldParams::default()
        };
        let world = LargeWorld::generate(params);
        println!("{}", world.summary());
        let mut base_list = world.edits.clone();
        let focus = world
            .detail_regions
            .first()
            .map(|region| region.center())
            .unwrap_or(Vec3::ZERO);
        let scene = base_list.to_node();
        let _ = &mut base_list;
        (
            scene,
            base_list,
            Vec::new(),
            focus + Vec3::new(0.0, 1.1, 3.6),
            focus,
            ClipmapConfig {
                coverage: Coverage::Ring,
                levels: 9,
                ..ClipmapConfig::default()
            },
            "stress",
        )
    } else {
        let world = LargeWorld::generate(LargeWorldParams::default());
        println!("{}", world.summary());
        // A brush clicks on a surface. Anchor the workload on the ground at the
        // hero pose and add one thin rail so the default refinement path has a
        // local fine patch to edit.
        let rail = Node::translate(
            Vec3::new(0.0, 0.12, 2.0),
            Node::cuboid(Vec3::new(1.6, 0.04, 0.04)),
        );
        // Keep the generated world as its flat ordered list: re-flattening the
        // composed scene would repackage the base and widen its intervals.
        let mut base_list = world.edits.clone();
        base_list.push(EditOp::Union, rail.clone());
        let scene = base_list.to_node();
        let focus = Vec3::new(0.0, 0.12, 2.0);
        let eye = focus + Vec3::new(0.0, 1.1, 3.6);
        let mut regions = vec![rail.aabb()];
        if detail {
            regions.extend(world.detail_regions.iter().copied());
        }
        (
            scene,
            base_list,
            regions,
            eye,
            focus,
            ClipmapConfig {
                coverage: Coverage::Ring,
                levels: 9,
                ..ClipmapConfig::default()
            },
            "world",
        )
    };

    let settings = RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 2200.0,
    };
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;
    let plan_started = Instant::now();
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, eye).map_err(|error| format!("clipmap: {error}"))?,
        atlas_capacity(512),
    )
    .map_err(|error| format!("clipmap plan: {error}"))?;
    let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
    let scene_plan = plan.clone();
    let render_config = ClipmapRenderConfig {
        width,
        height,
        atlas_side: 512,
        step_scale,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    };
    let build_started = Instant::now();
    let mut renderer = if regions.is_empty() {
        ClipmapRenderer::new_streaming_list(
            ctx.device(),
            ctx.queue(),
            &base_list,
            plan,
            render_config,
        )?
    } else {
        ClipmapRenderer::new_refined_list(
            ctx.device(),
            ctx.queue(),
            &scene,
            &base_list,
            plan,
            render_config,
            &regions,
            true,
        )?
    };
    let build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{} {:?} · {name} scene · {width}x{height} · {frames} frames · budget {budget} · every \
         {every} frames · detail {} · control {control} · held brush {held_brush}",
        info.name,
        info.backend,
        if regions.is_empty() { "off" } else { "on" },
    );
    renderer.set_stream_max_edge(max_edge);
    renderer.set_combine_edit_limit(combine);
    renderer.set_stream_focus_step(focus_step);
    println!("plan {plan_ms:.0} ms · build {build_ms:.0} ms");

    if std::env::var_os("SDF_EDIT_DEBUG_BOUNDS").is_some() {
        let domain = scene_plan
            .clipmap
            .level(0)
            .expect("level")
            .domain()
            .expect("domain");
        let bounds = domain.brick_aabb(domain.index(32, 24, 32));
        eprintln!("debug bounds {bounds:?}");
        for edit in base_list.edits() {
            let interval = edit.node.interval(&bounds);
            if interval.lo < -2.0 {
                eprintln!(
                    "edit {} op {:?} aabb {:?} interval {:?}",
                    edit.id, edit.op, edit.aabb, interval
                );
                let text = format!("{:?}", edit.node);
                eprintln!("  node {}", &text[..text.len().min(6000)]);
                trace_interval(&edit.node, &bounds, 0);
                break;
            }
        }
    }

    let mut workload = if control {
        None
    } else {
        Some(Workload::new(&base_list, held_brush)?)
    };
    let focus = target;

    let mut frame_times = Vec::with_capacity(frames);
    let mut update_times = Vec::with_capacity(frames);
    let mut update_gpu_times = Vec::with_capacity(frames);
    let mut render_times = Vec::with_capacity(frames);
    let mut latencies = Vec::new();
    let mut max_queued = 0usize;
    let mut max_pending = 0usize;
    let mut publications = 0usize;
    let mut edit_publications = 0usize;
    let mut failures = 0usize;
    let mut peak_bytes = renderer.stats().persistent_bytes;
    let mut peak_atlas_in_use = 0usize;
    let mut commands = 0usize;
    let mut pending_queue: Option<sdf_core::revision::RevisionRef> = None;
    let mut backpressure = 0usize;
    let mut batch_waiting = false;
    let mut batch_started: Option<Instant> = None;

    for frame in 0..frames {
        let angle = frame as f64 * orbit;
        let eye = eye + Vec3::new(angle.sin() * 1.2, 0.0, angle.cos() * 1.2 - 1.2);
        let camera = Camera::new(eye, target, Vec3::Y, 45.0_f64.to_radians());
        let forward = (target - eye).normalize_or_zero();

        let mut retried_pending = false;
        if let Some(revision) = pending_queue.take() {
            if renderer.queue_revision(revision.clone()) {
                retried_pending = true;
                batch_waiting = true;
            } else {
                backpressure += 1;
                pending_queue = Some(revision);
            }
        }
        if frame % every == 0 && held_brush {
            if let Some(workload) = workload.as_mut() {
                workload.author_held_stamp(focus);
                commands += 1;
                batch_started.get_or_insert_with(Instant::now);
            }
        }
        let should_freeze = held_brush
            && frame % every == 0
            && !batch_waiting
            && pending_queue.is_none()
            && batch_started.is_some();
        if should_freeze {
            if let Some(workload) = workload.as_mut() {
                let revision = workload.freeze();
                let issued = batch_started.take().unwrap_or_else(Instant::now);
                workload.issued.insert(revision.number, issued);
                if renderer.queue_revision(revision.clone()) {
                    batch_waiting = true;
                } else {
                    backpressure += 1;
                    pending_queue = Some(revision);
                }
            }
        } else if !held_brush && frame % every == 0 && !retried_pending && pending_queue.is_none() {
            if let Some(workload) = workload.as_mut() {
                let revision = workload.next(focus)?;
                workload.issued.insert(revision.number, Instant::now());
                commands += 1;
                if !renderer.queue_revision(revision.clone()) {
                    backpressure += 1;
                    pending_queue = Some(revision);
                }
            }
        }

        let update_started = Instant::now();
        let step = renderer
            .stream_step(&scene, eye, forward, camera.fov_y, budget)
            .map_err(|error| format!("frame {frame}: stream: {error}"))?;
        let update_ms = update_started.elapsed().as_secs_f64() * 1000.0;
        // Split submission from device completion so a queued bake is visible.
        ctx.wait()
            .map_err(|error| format!("frame {frame}: update wait: {error}"))?;
        let update_gpu_ms = update_started.elapsed().as_secs_f64() * 1000.0 - update_ms;

        if let Some(reason) = &step.failed {
            failures += 1;
            if failures <= 4 {
                eprintln!("frame {frame}: edit failed: {reason}");
            }
        }
        max_queued = max_queued.max(step.queued_revisions);
        max_pending = max_pending.max(step.pending);
        if let Some(published) = &step.published {
            publications += 1;
            if published.edited {
                edit_publications += 1;
                batch_waiting = false;
            }
            let now = Instant::now();
            if let Some(workload) = workload.as_mut() {
                while let Some((&number, _)) = workload.issued.first_key_value() {
                    if number > published.revision {
                        break;
                    }
                    let issued = workload.issued.remove(&number).expect("first entry");
                    latencies.push(now.saturating_duration_since(issued).as_secs_f64() * 1000.0);
                }
            }
        }
        if let Some(atlas) = renderer.atlas_stats() {
            peak_atlas_in_use = peak_atlas_in_use.max(atlas.in_use);
        }

        let render_started = Instant::now();
        renderer
            .render(&camera, &settings, DebugView::Shaded)
            .map_err(|error| format!("frame {frame}: render: {error}"))?;
        ctx.wait()
            .map_err(|error| format!("frame {frame}: render wait: {error}"))?;
        let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;

        update_times.push(update_ms);
        update_gpu_times.push(update_gpu_ms);
        render_times.push(render_ms);
        frame_times.push(update_ms + update_gpu_ms + render_ms);
        peak_bytes = peak_bytes.max(renderer.stats().persistent_bytes);
    }

    // Drain the remaining queue without issuing new commands, as the viewer
    // would while the user pauses. This is where backlog latency shows up.
    let drain_started = Instant::now();
    let mut drain_frames = 0usize;
    while drain_frames < 4000 && drain_started.elapsed().as_secs_f64() < 60.0 {
        let idle = renderer
            .stream()
            .is_some_and(|stream| !stream.has_pending_update() && stream.queued_revisions() == 0);
        if idle {
            break;
        }
        let camera = Camera::new(eye, target, Vec3::Y, 45.0_f64.to_radians());
        let forward = (target - eye).normalize_or_zero();
        let step = renderer
            .stream_step(&scene, eye, forward, camera.fov_y, budget)
            .map_err(|error| format!("drain {drain_frames}: stream: {error}"))?;
        drain_frames += 1;
        if let Some(reason) = &step.failed {
            failures += 1;
            if failures <= 4 {
                eprintln!("drain {drain_frames}: edit failed: {reason}");
            }
        }
        max_queued = max_queued.max(step.queued_revisions);
        max_pending = max_pending.max(step.pending);
        if let Some(published) = &step.published {
            publications += 1;
            if published.edited {
                edit_publications += 1;
            }
            let now = Instant::now();
            if let Some(workload) = workload.as_mut() {
                while let Some((&number, _)) = workload.issued.first_key_value() {
                    if number > published.revision {
                        break;
                    }
                    let issued = workload.issued.remove(&number).expect("first entry");
                    latencies.push(now.saturating_duration_since(issued).as_secs_f64() * 1000.0);
                }
            }
        }
        if let Some(atlas) = renderer.atlas_stats() {
            peak_atlas_in_use = peak_atlas_in_use.max(atlas.in_use);
        }
    }
    println!("drained in {drain_frames} frames");

    renderer
        .validate_stream()
        .map_err(|error| format!("published stream invalid: {error}"))?;

    let (f50, f95, f99) = stats(&mut frame_times);
    let (u50, u95, u99) = stats(&mut update_times);
    let (g50, g95, g99) = stats(&mut update_gpu_times);
    let (r50, r95, r99) = stats(&mut render_times);
    let (l50, l95, l99) = stats(&mut latencies);
    let stream = renderer.stream().expect("stream").stats();
    let atlas = renderer.atlas_stats().unwrap_or_default();
    let edits_per_second = commands as f64 / (frames as f64 * f50.max(0.001) / 1000.0).max(1e-6);

    println!(
        "frame  p50 {f50:.2} p95 {f95:.2} p99 {f99:.2} ms · render p50 {r50:.2} p95 {r95:.2} \
         p99 {r99:.2}"
    );
    println!(
        "update cpu p50 {u50:.3} p95 {u95:.3} p99 {u99:.3} ms · update gpu p50 {g50:.3} p95 \
         {g95:.3} p99 {g99:.3} ms"
    );
    println!(
        "edit-to-visible p50 {l50:.1} p95 {l95:.1} p99 {l99:.1} ms over {} commands at {:.1}/s",
        latencies.len(),
        if control { 0.0 } else { edits_per_second }
    );
    println!(
        "{publications} publications ({edit_publications} edits) · max queued {max_queued} · max \
         pending {max_pending} · {failures} failures · {} rejected · {} conservative",
        stream.rejected, stream.conservative
    );
    println!(
        "queue high-water {} · {} full retries · {backpressure} author backpressure frames",
        stream.max_queued_revisions, stream.queue_full
    );
    println!(
        "atlas {:.1}% · in use {} · high water {} · retired {} · peak {:.1} MiB · detail slots {}",
        atlas.occupancy() * 100.0,
        peak_atlas_in_use,
        atlas.high_water,
        atlas.retired,
        peak_bytes as f64 / (1024.0 * 1024.0),
        renderer.stats().detail_slots,
    );

    let json = format!(
        "{{\n  \"version\": 1,\n  \"phase\": 8,\n  \"scene\": \"{name}\",\n  \
         \"control\": {control},\n  \"detail\": {detail},\n  \"adapter\": \"{}\",\n  \
         \"backend\": \"{:?}\",\n  \"width\": {width},\n  \"height\": {height},\n  \
         \"frames\": {frames},\n  \"budget\": {budget},\n  \"edit_every\": {every},\n  \
         \"held_brush\": {held_brush},\n  \
         \"plan_ms\": {plan_ms:.3},\n  \"build_ms\": {build_ms:.3},\n  \
         \"frame_p50_ms\": {f50:.3},\n  \"frame_p95_ms\": {f95:.3},\n  \"frame_p99_ms\": {f99:.3},\n  \
         \"render_p50_ms\": {r50:.3},\n  \"render_p95_ms\": {r95:.3},\n  \"render_p99_ms\": {r99:.3},\n  \
         \"update_cpu_p50_ms\": {u50:.3},\n  \"update_cpu_p95_ms\": {u95:.3},\n  \
         \"update_cpu_p99_ms\": {u99:.3},\n  \"update_gpu_p50_ms\": {g50:.3},\n  \
         \"update_gpu_p95_ms\": {g95:.3},\n  \"update_gpu_p99_ms\": {g99:.3},\n  \
         \"edit_latency_p50_ms\": {l50:.3},\n  \"edit_latency_p95_ms\": {l95:.3},\n  \
         \"edit_latency_p99_ms\": {l99:.3},\n  \"edit_latency_samples\": {},\n  \
         \"commands\": {commands},\n  \"commands_per_second\": {edits_per_second:.2},\n  \
         \"publications\": {publications},\n  \"edit_publications\": {edit_publications},\n  \
         \"max_queued\": {max_queued},\n  \"max_pending\": {max_pending},\n  \
         \"failures\": {failures},\n  \"rejected\": {},\n  \"conservative\": {},\n  \
         \"queue_full\": {},\n  \"max_queued_revisions\": {},\n  \
         \"author_backpressure\": {backpressure},\n  \
         \"stream\": {{\"updates\": {}, \"edits\": {}, \"level_moves\": {}, \"reused\": {}, \
         \"edge\": {}, \"empty\": {}, \"baked\": {}, \"rebaked\": {}, \"retired\": {}}},\n  \
         \"atlas\": {{\"capacity\": {}, \"in_use_peak\": {}, \"high_water\": {}, \
         \"retired\": {}, \"occupancy_peak\": {:.4}}},\n  \
         \"persistent_bytes_peak\": {}\n}}\n",
        info.name,
        info.backend,
        latencies.len(),
        stream.rejected,
        stream.conservative,
        stream.queue_full,
        stream.max_queued_revisions,
        stream.updates,
        stream.edits,
        stream.level_moves,
        stream.reused,
        stream.edge,
        stream.empty,
        stream.baked,
        stream.rebaked,
        stream.retired,
        atlas.capacity,
        peak_atlas_in_use,
        atlas.high_water,
        atlas.retired,
        if atlas.capacity == 0 {
            0.0
        } else {
            peak_atlas_in_use as f64 / atlas.capacity as f64
        },
        peak_bytes,
    );

    let out_path = std::env::args().nth(1).unwrap_or_else(|| {
        format!(
            "harness/perf/clipmap_edit_stress_{name}_{}_{}x{}.json",
            if control { "control" } else { "edits" },
            width,
            height
        )
    });
    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    fs::write(&out_path, json).map_err(|error| format!("write {out_path}: {error}"))?;
    println!("wrote {out_path}");
    Ok(())
}
