//! Renderer backends for the viewer, behind one interface.
//!
//! All three GPU backends are built from the same scene and tape; only the
//! acceleration structure differs. Keeping them behind this enum lets the UI
//! switch backends without knowing anything about their GPU resources.

use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::revision::RevisionRef;
use sdf_core::{
    BrickmapDomain, Camera, EditIndex, EditList, Node, RenderSettings, Tape, Vec3, compile,
};
use sdf_gpu::{
    BrickmapConfig, BrickmapRenderMode, BrickmapRenderer, ClipmapRenderConfig, ClipmapRenderer,
    ClipmapStats, DebugView, DenseRenderer, GpuTeacher,
};

use crate::scenes::SceneId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Teacher,
    Brickmap,
    Clipmap,
    Dense,
}

impl Backend {
    pub const ALL: [Self; 4] = [Self::Teacher, Self::Brickmap, Self::Clipmap, Self::Dense];

    pub fn label(self) -> &'static str {
        match self {
            Self::Teacher => "Teacher (exact sphere trace)",
            Self::Brickmap => "Brickmap (single cascade)",
            Self::Clipmap => "Clipmap (LOD)",
            Self::Dense => "Dense grid",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            Self::Teacher => "teacher",
            Self::Brickmap => "brickmap",
            Self::Clipmap => "clipmap",
            Self::Dense => "dense",
        }
    }
}

/// Output resolution presets. The renderer is built for one size; the image is
/// scaled to the window, so timings stay comparable across window sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputSize {
    W360p,
    W540p,
    W720p,
    W1080p,
}

impl OutputSize {
    pub const ALL: [Self; 4] = [Self::W360p, Self::W540p, Self::W720p, Self::W1080p];

    pub fn dims(self) -> (u32, u32) {
        match self {
            Self::W360p => (640, 360),
            Self::W540p => (960, 540),
            Self::W720p => (1280, 720),
            Self::W1080p => (1920, 1080),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::W360p => "640×360",
            Self::W540p => "960×540",
            Self::W720p => "1280×720",
            Self::W1080p => "1920×1080",
        }
    }
}

/// Everything needed to build one backend; kept in a struct so the constructor
/// stays readable (and clippy-quiet).
pub struct BuildRequest<'a> {
    pub scene: &'a Node,
    pub tape: &'a Tape,
    pub backend: Backend,
    pub width: u32,
    pub height: u32,
    pub dense_grid: u32,
    pub brickmap_mode: BrickmapRenderMode,
    /// Plan the brick grid at this origin and extent instead of fitting it to
    /// the scene AABB. Required for the large world: one 64³ grid fitted to a
    /// 2 km scene would be 32 m bricks.
    pub brickmap_domain: Option<BrickmapDomain>,
    /// Focus point for the multi-level clipmap. The viewer rebuilds on demand,
    /// so this is the camera position at build time.
    pub clipmap_focus: Vec3,
    /// A world scene's fixed clipmap shape. Compact scenes let [`fitted`] pick
    /// one from their bounds; a generated world spends the atlas on a known
    /// near-field cell size instead.
    pub clipmap_base_extent: Option<f64>,
    pub clipmap_levels: u32,
    /// Follow the camera with the budgeted incremental clipmap update instead of
    /// making `B` the only way to move the stack.
    pub clipmap_streaming: bool,
    pub clipmap_coverage: Coverage,
    pub detail_regions: &'a [sdf_core::Aabb],
    /// Turn the fine patches into a world-anchored floor at this resolution.
    /// The generated worlds use it; compact scenes leave it off.
    pub pinned_detail: Option<sdf_gpu::PinnedDetail>,
    /// The composed ordered edit list when the caller already owns it (the
    /// viewer's edit session). Using it avoids re-flattening the scene.
    pub edit_list: Option<&'a EditList>,
}

pub struct Renderer {
    kind: Kind,
    backend: Backend,
    build_ms: f64,
}

enum Kind {
    Teacher(Box<GpuTeacher>),
    Brickmap(Box<BrickmapRenderer>),
    Clipmap(Box<ClipmapRenderer>),
    Dense(Box<DenseRenderer>),
}

impl Renderer {
    pub fn set_materials(&self, regions: &[sdf_core::MaterialRegion]) -> Result<(), String> {
        match &self.kind {
            Kind::Teacher(renderer) => renderer.set_materials(regions),
            Kind::Brickmap(renderer) => renderer.set_materials(regions),
            Kind::Clipmap(renderer) => renderer.set_materials(regions),
            Kind::Dense(renderer) => renderer.set_materials(regions),
        }
    }

    /// Build (and, where needed, bake) the selected backend.
    ///
    /// This is the expensive step: a brickmap bake or a dense 256³ bake takes
    /// hundreds of milliseconds, so the UI calls it only when the scene,
    /// backend, output size, or grid resolution changes.
    pub fn create(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        request: BuildRequest<'_>,
        platform: &'static dyn sdf_core::platform::Platform,
    ) -> Result<Self, String> {
        let BuildRequest {
            scene,
            tape,
            backend,
            width,
            height,
            dense_grid,
            brickmap_mode,
            brickmap_domain,
            clipmap_focus,
            clipmap_base_extent,
            clipmap_levels,
            clipmap_streaming,
            clipmap_coverage,
            detail_regions,
            pinned_detail,
            edit_list,
        } = request;
        let started = Instant::now();
        let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;
        let kind = match backend {
            Backend::Teacher => Kind::Teacher(Box::new(
                GpuTeacher::new(device, queue, tape, width, height, step_scale)
                    .map_err(|e| format!("teacher: {e}"))?
                    .with_camera_fill(),
            )),
            Backend::Brickmap => {
                let plan_started = Instant::now();
                let build = match brickmap_domain {
                    Some(domain) => sdf_core::build_brickmap_in_domain(scene, domain),
                    None => sdf_core::build_brickmap(scene, sdf_core::BRICK_GRID),
                }
                .map_err(|e| format!("brickmap plan: {e}"))?;
                let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
                let config = BrickmapConfig {
                    bake_source: sdf_gpu::BakeSource::PrunedTapes,
                    brick_grid: sdf_core::BRICK_GRID,
                    width,
                    height,
                    render_mode: brickmap_mode,
                };
                let mut renderer =
                    BrickmapRenderer::new(device, queue, tape, build, plan_ms, config, None)
                        .map_err(|e| format!("brickmap: {e}"))?
                        .with_step_scale(step_scale)
                        .with_camera_fill();
                renderer
                    .build()
                    .map_err(|e| format!("brickmap bake: {e}"))?;
                Kind::Brickmap(Box::new(renderer))
            }
            Backend::Clipmap => {
                let list = match edit_list {
                    Some(list) => list.clone(),
                    None => EditList::from_node(scene)
                        .map_err(|error| format!("clipmap edit list: {error}"))?,
                };
                let index = EditIndex::build(&list);
                let (clipmap_config, focus) = match clipmap_base_extent {
                    Some(base_extent) => (
                        ClipmapConfig {
                            base_extent,
                            levels: clipmap_levels,
                            coverage: clipmap_coverage,
                            ..ClipmapConfig::default()
                        },
                        clipmap_focus,
                    ),
                    None => sdf_core::fitted(
                        &scene.aabb(),
                        clipmap_focus,
                        sdf_core::clipmap::DEFAULT_LEVEL_COUNT,
                        clipmap_coverage,
                    ),
                };
                let plan_started = Instant::now();
                // The pinned 5 m patch set (122k slots) cannot share a 512³
                // atlas with 8 levels; other scenes keep the smaller atlas.
                let requested_atlas = if pinned_detail.is_some() { 768 } else { 512 };
                let atlas_side = sdf_gpu::atlas_side_for_limits(&device.limits(), requested_atlas)
                    .ok_or_else(|| "adapter cannot hold an 8-texel 3D atlas".to_string())?;
                let capacity = atlas_capacity(atlas_side);
                // A smaller atlas may not hold the requested level count. Drop
                // coarse levels until the plan fits rather than failing the
                // whole renderer; the HUD reports the chosen level count.
                let mut levels = clipmap_config.levels;
                let fixed_fallback = clipmap_streaming
                    && clipmap_base_extent.is_some()
                    && std::env::var("SDF_STREAM_FIXED_FALLBACK").as_deref() == Ok("1");
                let plan = loop {
                    let config = ClipmapConfig {
                        levels,
                        ..clipmap_config
                    };
                    let clipmap = Clipmap::around(config, focus)
                        .map_err(|error| format!("clipmap: {error}"))?;
                    let clipmap = if fixed_fallback {
                        clipmap
                            .with_world_fallback(scene.aabb())
                            .map_err(|error| format!("clipmap: {error}"))?
                    } else {
                        clipmap
                    };
                    match ClipmapPlan::plan(scene, clipmap, capacity) {
                        Ok(plan) => break plan,
                        Err(_) if levels > 1 => levels -= 1,
                        Err(error) => return Err(format!("clipmap plan: {error}")),
                    }
                };
                let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
                let config = ClipmapRenderConfig {
                    width,
                    height,
                    atlas_side,
                    step_scale,
                    // The analytic field gradient is the default: no second
                    // atlas (512 MiB less). `SDF_CLIPMAP_NORMALS=atlas` opts
                    // into the baked per-corner atlas for smoother coarse LODs.
                    normals: std::env::var("SDF_CLIPMAP_NORMALS")
                        .ok()
                        .and_then(|name| sdf_gpu::ClipmapNormalSource::from_name(&name))
                        .unwrap_or_default(),
                };
                let renderer = if !detail_regions.is_empty() {
                    ClipmapRenderer::new_refined_list_pinned_with_platform(
                        device,
                        queue,
                        scene,
                        &list,
                        plan,
                        config,
                        detail_regions,
                        clipmap_streaming,
                        pinned_detail,
                        platform,
                    )?
                } else if clipmap_streaming {
                    ClipmapRenderer::new_streaming_list_with_platform(
                        device, queue, &list, plan, config, platform,
                    )
                    .map_err(|error| format!("clipmap stream: {error}"))?
                } else {
                    let mut renderer =
                        ClipmapRenderer::new(device, queue, &list, &index, plan, config)
                            .map_err(|error| format!("clipmap: {error}"))?;
                    renderer
                        .build()
                        .map_err(|error| format!("clipmap bake: {error}"))?;
                    renderer
                };
                let mut renderer = renderer.with_camera_fill();
                renderer.set_plan_ms(plan_ms);
                // The world presets ship with sun shadows on; SDF_SHADOWS=0
                // keeps the cheaper unshadowed path for A/B.
                renderer.set_shadows(std::env::var("SDF_SHADOWS").as_deref() != Ok("0"));
                Kind::Clipmap(Box::new(renderer))
            }
            Backend::Dense => {
                let renderer = DenseRenderer::new(
                    device,
                    queue,
                    tape,
                    scene.aabb(),
                    dense_grid,
                    width,
                    height,
                    true,
                    step_scale,
                )
                .map_err(|e| format!("dense: {e}"))?
                .with_camera_fill();
                renderer.bake().map_err(|e| format!("dense bake: {e}"))?;
                device
                    .poll(wgpu::PollType::Wait)
                    .map_err(|e| format!("dense bake poll: {e:?}"))?;
                Kind::Dense(Box::new(renderer))
            }
        };
        Ok(Self {
            kind,
            backend,
            build_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn backend(&self) -> Backend {
        self.backend
    }

    pub fn build_ms(&self) -> f64 {
        self.build_ms
    }

    /// True when this renderer can publish an appended edit without a rebuild.
    pub fn supports_live_edits(&self) -> bool {
        matches!(&self.kind, Kind::Clipmap(renderer) if renderer.is_streaming())
    }

    /// Queue a frozen edit revision for the streaming clipmap.
    pub fn queue_revision(&mut self, revision: RevisionRef) -> bool {
        match &mut self.kind {
            Kind::Clipmap(renderer) => renderer.queue_revision(revision),
            _ => false,
        }
    }

    /// Discard revisions waiting behind the in-flight clipmap transaction.
    pub fn discard_queued_edits(&mut self) -> usize {
        match &mut self.kind {
            Kind::Clipmap(renderer) => renderer.discard_queued_edits(),
            _ => 0,
        }
    }

    /// Start the queued clipmap edit worker before the current frame renders.
    pub fn prefetch_queued_edit(&mut self, eye: Vec3, forward: Vec3, fov_y: f64) -> bool {
        match &mut self.kind {
            Kind::Clipmap(renderer) => renderer.prefetch_queued_edit(eye, forward, fov_y),
            _ => false,
        }
    }

    /// Preserve session handles/base identity when replacing a whole renderer.
    pub fn adopt_built_revision(&mut self, revision: RevisionRef) -> Result<(), String> {
        match &mut self.kind {
            Kind::Clipmap(renderer) if renderer.is_streaming() => {
                renderer.adopt_built_revision(revision)
            }
            _ => Ok(()),
        }
    }

    /// Revision the streaming clipmap now renders.
    /// Start GPU timestamp collection for this redraw (no-op unless
    /// `SDF_GPU_TIMESTAMPS` enabled it).
    pub fn begin_gpu_frame(&self, frame: u64, revision: u64) {
        if let Kind::Clipmap(renderer) = &self.kind {
            renderer.begin_gpu_frame(frame, revision);
        }
    }

    /// Resolved GPU timestamp spans since the previous call.
    pub fn poll_gpu_spans(&self) -> Vec<sdf_gpu::GpuSpan> {
        match &self.kind {
            Kind::Clipmap(renderer) => renderer.poll_gpu_spans(),
            _ => Vec::new(),
        }
    }

    pub fn clipmap_revision(&self) -> Option<u64> {
        match &self.kind {
            Kind::Clipmap(renderer) if renderer.is_streaming() => Some(renderer.revision_number()),
            _ => None,
        }
    }

    /// Reason the last live edit could not publish, if it failed.
    pub fn clipmap_edit_failed(&self) -> Option<&str> {
        match &self.kind {
            Kind::Clipmap(renderer) => renderer.failed_reason(),
            _ => None,
        }
    }

    /// Published revision, for rebasing after a rejected target.
    pub fn clipmap_published_revision(&self) -> Option<RevisionRef> {
        match &self.kind {
            Kind::Clipmap(renderer) => renderer.published_revision_ref(),
            _ => None,
        }
    }

    /// Clear a failed edit after the caller rebased on the published revision.
    pub fn clear_clipmap_failure(&mut self) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.clear_failed_reason();
        }
    }

    /// World origin and brick size of one clipmap level, for the debug overlay.
    pub fn clipmap_level_frame(&self, level: usize) -> Option<(Vec3, f64)> {
        match &self.kind {
            Kind::Clipmap(renderer) => renderer.level_frame(level),
            _ => None,
        }
    }

    pub fn classifier_batch_in_flight(&self) -> bool {
        matches!(&self.kind, Kind::Clipmap(renderer) if renderer.classifier_batch_in_flight())
    }

    pub fn enable_world_pages(&mut self) -> bool {
        match &mut self.kind {
            Kind::Clipmap(renderer) => renderer.enable_world_pages(),
            _ => false,
        }
    }

    pub fn submit_background_streaming(&mut self) -> Option<sdf_gpu::ClassifierSubmission> {
        match &mut self.kind {
            Kind::Clipmap(renderer) => renderer.submit_background_streaming(),
            _ => None,
        }
    }

    /// Advance the camera-following clipmap update, if this renderer streams.
    pub fn clipmap_stream_step(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        fov_y: f64,
        budget: usize,
    ) -> Option<Result<sdf_gpu::StreamStep, String>> {
        match &mut self.kind {
            Kind::Clipmap(renderer) if renderer.is_streaming() => {
                Some(renderer.stream_step_interactive(eye, forward, fov_y, budget))
            }
            _ => None,
        }
    }

    /// Clipmap build statistics, or `None` for other backends.
    pub fn clipmap_stats(&self) -> Option<ClipmapStats> {
        match &self.kind {
            Kind::Clipmap(renderer) => Some(renderer.stats()),
            _ => None,
        }
    }

    /// Streaming counters and queued edge work, or `None` for a static clipmap.
    pub fn clipmap_stream_stats(&self) -> Option<(sdf_core::StreamStats, usize)> {
        match &self.kind {
            Kind::Clipmap(renderer) => renderer
                .stream()
                .map(|stream| (stream.stats(), stream.pending_bricks())),
            _ => None,
        }
    }

    /// Forward focus bias for the streaming clipmap, as a fraction of level 0.
    pub fn set_focus_bias(&mut self, bias: f64) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_focus_bias(bias);
        }
    }

    pub fn set_split_recenter(&mut self, enabled: bool) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_split_recenter(enabled);
        }
    }

    pub fn set_latest_camera(&mut self, enabled: bool) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_latest_camera(enabled);
        }
    }

    pub fn set_plan_timing(&mut self, enabled: bool) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_plan_timing(enabled);
        }
    }

    pub fn set_camera_work_budget(&mut self, budget_ms: Option<f64>) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_camera_work_budget(budget_ms);
        }
    }

    /// Largest focus chase step for the streaming clipmap, in metres.
    pub fn set_stream_focus_step(&mut self, step: f64) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_max_focus_step(step);
        }
    }

    pub fn set_stream_plan_budget_ms(&mut self, budget_ms: f64) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_stream_plan_budget_ms(budget_ms);
        }
    }

    /// Change the live stream's entering-band cap.
    pub fn set_stream_max_edge(&mut self, max_edge: usize) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_stream_max_edge(max_edge);
        }
    }

    /// Largest recenter that may share a transaction with an edit.
    pub fn set_combine_edit_limit(&mut self, limit: usize) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_combine_edit_limit(limit);
        }
    }

    pub fn set_interleave_camera_edits(&mut self, enabled: bool) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_interleave_camera_edits(enabled);
        }
    }

    /// Edit cells one planning call may schedule.
    pub fn set_edit_alias_coincident(&mut self, enabled: bool) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_edit_alias_coincident(enabled);
        }
    }

    pub fn set_edit_worker_threads(&mut self, threads: usize) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_edit_worker_threads(threads);
        }
    }

    pub fn set_edit_plan_chunk(&mut self, chunk: usize) {
        if let Kind::Clipmap(renderer) = &mut self.kind {
            renderer.set_edit_plan_chunk(chunk);
        }
    }

    /// Whether the camera has outrun a clipmap without fixed world coverage.
    pub fn clipmap_needs_camera_rebuild(&self, eye: Vec3) -> bool {
        matches!(&self.kind, Kind::Clipmap(renderer)
            if !renderer.has_world_fallback()
                && (eye - renderer.focus()).length() > renderer.draw_distance() * 0.75)
    }

    /// Focus the clipmap was built around, or `None` for other backends.
    pub fn clipmap_focus(&self) -> Option<Vec3> {
        match &self.kind {
            Kind::Clipmap(renderer) => Some(renderer.focus()),
            _ => None,
        }
    }

    /// Switch the brickmap hit mode in place; no rebuild or rebake.
    pub fn set_brickmap_mode(&mut self, mode: BrickmapRenderMode) {
        if let Kind::Brickmap(r) = &mut self.kind {
            r.set_render_mode(mode);
        }
    }

    pub fn width(&self) -> u32 {
        match &self.kind {
            Kind::Teacher(r) => r.width(),
            Kind::Brickmap(r) => r.width(),
            Kind::Clipmap(r) => r.width(),
            Kind::Dense(r) => r.width(),
        }
    }

    pub fn height(&self) -> u32 {
        match &self.kind {
            Kind::Teacher(r) => r.height(),
            Kind::Brickmap(r) => r.height(),
            Kind::Clipmap(r) => r.height(),
            Kind::Dense(r) => r.height(),
        }
    }

    pub fn texture_view(&self) -> &wgpu::TextureView {
        match &self.kind {
            Kind::Teacher(r) => r.texture_view(),
            Kind::Brickmap(r) => r.texture_view(),
            Kind::Clipmap(r) => r.texture_view(),
            Kind::Dense(r) => r.texture_view(),
        }
    }

    pub fn render(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
        pipe: Option<(sdf_core::player::CutPipe, &Node)>,
    ) -> Result<(), String> {
        let shape = pipe.map(|(shape, _)| shape);
        match &self.kind {
            Kind::Teacher(r) => r.render_with_cut_pipe(camera, settings, debug, shape),
            Kind::Brickmap(r) => r.render_with_cut_pipe(camera, settings, debug, shape),
            Kind::Dense(r) => r.render_with_cut_pipe(camera, settings, debug, shape),
            Kind::Clipmap(r) => {
                let presentation = std::env::var("SDF_VIEWER_PRESENT_ONLY").as_deref() != Ok("0");
                match (pipe, presentation) {
                    (Some((pipe, scene)), true) => r.render_presentation_with_cut_pipe(
                        camera,
                        settings,
                        debug,
                        (self.width(), self.height()),
                        scene,
                        pipe,
                    ),
                    (Some((pipe, scene)), false) => {
                        r.render_with_cut_pipe(camera, settings, debug, scene, pipe)
                    }
                    (None, true) => r.render_for_presentation(camera, settings, debug),
                    (None, false) => r.render(camera, settings, debug),
                }
            }
        }
    }

    /// One-line acceleration-structure summary for the HUD.
    /// Ray distance at an output pixel, for picking an edit position.
    ///
    /// Reads the G-buffer the last render produced; `None` means the pixel
    /// missed or the backend has no readback.
    pub fn depth_at(&self, x: usize, y: usize) -> Option<f32> {
        let gbuffer = match &self.kind {
            Kind::Brickmap(renderer) => renderer.read_frame().ok()?.gbuffer,
            Kind::Clipmap(renderer) => return renderer.read_depth_at(x, y).ok().flatten(),
            Kind::Dense(renderer) => renderer.read_frame().ok()?.gbuffer,
            Kind::Teacher(teacher) => teacher.read_gbuffer().ok()?,
        };
        if x >= gbuffer.width || y >= gbuffer.height {
            return None;
        }
        let index = y * gbuffer.width + x;
        if gbuffer.hit.get(index).copied().unwrap_or(0) == 0 {
            return None;
        }
        gbuffer.depth.get(index).copied().filter(|d| *d > 0.0)
    }

    pub fn details(&self) -> String {
        match &self.kind {
            Kind::Teacher(_) => "no acceleration · exact tape".to_string(),
            Kind::Brickmap(r) => {
                let stats = r.stats();
                format!(
                    "grid {} · {} bricks · atlas {:.1}% · {} · plan {:.0} ms · bake {:.0} ms · \
                     {:.0} MiB",
                    r.grid(),
                    stats.slots,
                    if stats.atlas_capacity == 0 {
                        0.0
                    } else {
                        stats.atlas_used as f64 / stats.atlas_capacity as f64 * 100.0
                    },
                    r.render_mode().label(),
                    stats.plan_ms,
                    stats.bake_ms,
                    stats.persistent_bytes as f64 / (1024.0 * 1024.0),
                )
            }
            Kind::Clipmap(r) => {
                let stats = r.stats();
                let levels = if r.has_world_fallback() {
                    format!("{} moving levels + fixed world map", stats.levels - 1)
                } else {
                    format!("{} levels", stats.levels)
                };
                format!(
                    "{levels} · {} bricks · atlas {:.1}% · plan {:.0} ms · bake {:.0} ms · {:.0} MiB",
                    stats.total_slots,
                    stats.occupancy() * 100.0,
                    stats.plan_ms,
                    stats.bake_ms,
                    stats.persistent_bytes as f64 / (1024.0 * 1024.0),
                )
            }
            Kind::Dense(r) => format!("grid {}³ · exact refine", r.resolution()),
        }
    }
}

/// Compile a scene's tape, reporting a scene-specific error string.
pub fn compile_tape(scene: &Node, id: SceneId) -> Result<Tape, String> {
    compile(scene).map_err(|e| format!("{}: {e}", id.label()))
}
