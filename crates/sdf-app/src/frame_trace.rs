//! Opt-in, buffered CSV of viewer redraws, including failed surface acquisitions.
//!
//! Timestamps are microseconds since tracing started. Serial render completion
//! is observed at a blocking device poll. Pipelined rows record when the next
//! redraw observed the prior frame's GPU fence. Neither is a GPU timestamp.
//! Present submission brackets SurfaceTexture::present on the CPU.

use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy)]
pub struct RenderedImage {
    pub texture: egui::TextureId,
    pub render_frame: u64,
    pub revision: Option<u64>,
    pub cutter_sequence: Option<u64>,
    pub width: u32,
    pub height: u32,
}

pub struct ViewerTrace {
    start: Instant,
    output: BufWriter<File>,
    next_frame: u64,
    pub image: Option<RenderedImage>,
}

impl ViewerTrace {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut output = BufWriter::with_capacity(64 * 1024, File::create(path)?);
        writeln!(
            output,
            "frame,redraw_start_us,scenario,animation_clock_us,animation_time_s,desired_sequence,\
             prepare_us,queued_us,queued_revision,queued_cutter_sequence,rebuild_us,stream_start_us,stream_end_us,\
             stream_recenter_ms,stream_corpus_ms,stream_plan_ms,stream_detail_ms,stream_bake_ms,\
             stream_publish_ms,stream_planned,stream_pending,stream_published_revision,stream_failed,\
             published_focus_lag_m,requested_focus_offset_m,\
             render_start_us,render_submit_return_us,render_completed_us,render_revision,render_cutter_sequence,\
             surface_acquire_start_us,surface_acquire_end_us,surface_status,\
             compositor_submit_return_us,present_call_us,present_submit_return_us,\
             present_image_frame,present_image_revision,present_cutter_sequence,\
             trace_width,trace_height,surface_width,surface_height,\
             stream_cell_budget,stream_plan_budget_ms,stream_focus_step_m,\
             pipelined,prior_gpu_frame,prior_wait_us,prior_gpu_completion_observed_us,\
             stream_plan_occupancy_ms,stream_plan_active_edits_ms,stream_plan_field_bounds_ms,\
             stream_l0_regions,stream_visible_bakes,stream_upload_bytes,\
             stream_atlas_in_use,brush_pick_us,brush_authored_us,stream_l1_regions,\
             stream_region_level,stream_region_count,gpu_frame,\
             classifier_submitted_us,classifier_submitted_candidates,\
             classifier_completed_submit_us,classifier_readback_observed_us"
        )?;
        Ok(Self {
            start: Instant::now(),
            output,
            next_frame: 0,
            image: None,
        })
    }

    pub fn begin(&mut self) -> FrameTrace {
        let frame = self.next_frame;
        self.next_frame += 1;
        let mut sample = FrameTrace {
            start: self.start,
            frame,
            ..FrameTrace::default()
        };
        sample.redraw_start = sample.now();
        sample
    }

    pub fn write(&mut self, frame: FrameTrace) -> io::Result<()> {
        frame.write(&mut self.output)
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}

pub struct FrameTrace {
    start: Instant,
    pub frame: u64,
    redraw_start: u128,
    pub scenario: &'static str,
    pub animation_clock: Option<u128>,
    pub animation_time: Option<f64>,
    pub desired_sequence: Option<u64>,
    pub prepare_us: Option<u128>,
    pub queued_us: Option<u128>,
    pub queued_revision: Option<u64>,
    pub queued_cutter_sequence: Option<u64>,
    pub rebuild_us: Option<u128>,
    pub stream_start: Option<u128>,
    pub stream_end: Option<u128>,
    pub stream: Option<StreamTrace>,
    pub stream_error: bool,
    pub brush_pick_us: Option<u128>,
    pub brush_authored_us: Option<u128>,
    pub requested_focus_offset: Option<f64>,
    pub render_start: Option<u128>,
    pub render_submitted: Option<u128>,
    pub render_completed: Option<u128>,
    pub render_revision: Option<u64>,
    pub render_cutter_sequence: Option<u64>,
    pub acquire_start: Option<u128>,
    pub acquire_end: Option<u128>,
    pub surface_status: &'static str,
    pub compositor_submitted: Option<u128>,
    pub present_call: Option<u128>,
    pub present_submitted: Option<u128>,
    pub present_image: Option<RenderedImage>,
    pub surface_size: [u32; 2],
    pub stream_budget: usize,
    pub stream_plan_budget_ms: f64,
    pub stream_focus_step: f64,
    pub pipelined: bool,
    pub prior_gpu_frame: Option<u64>,
    pub prior_wait_us: Option<u128>,
    pub prior_gpu_completion_observed: Option<u128>,
    pub gpu_frame: Option<u64>,
    pub classifier_submitted: Option<sdf_gpu::ClassifierSubmission>,
    pub classifier_completed: Option<sdf_gpu::ClassifierCompletion>,
}

impl Default for FrameTrace {
    fn default() -> Self {
        Self {
            start: Instant::now(),
            frame: 0,
            redraw_start: 0,
            scenario: "",
            animation_clock: None,
            animation_time: None,
            desired_sequence: None,
            prepare_us: None,
            queued_us: None,
            queued_revision: None,
            queued_cutter_sequence: None,
            rebuild_us: None,
            stream_start: None,
            stream_end: None,
            stream: None,
            stream_error: false,
            brush_pick_us: None,
            brush_authored_us: None,
            requested_focus_offset: None,
            render_start: None,
            render_submitted: None,
            render_completed: None,
            render_revision: None,
            render_cutter_sequence: None,
            acquire_start: None,
            acquire_end: None,
            surface_status: "",
            compositor_submitted: None,
            present_call: None,
            present_submitted: None,
            present_image: None,
            surface_size: [0, 0],
            stream_budget: 0,
            stream_plan_budget_ms: 0.0,
            stream_focus_step: 0.0,
            pipelined: false,
            prior_gpu_frame: None,
            prior_wait_us: None,
            prior_gpu_completion_observed: None,
            gpu_frame: None,
            classifier_submitted: None,
            classifier_completed: None,
        }
    }
}

impl FrameTrace {
    pub fn at(&self, time: Instant) -> u128 {
        time.duration_since(self.start).as_micros()
    }

    pub fn now(&self) -> u128 {
        self.at(Instant::now())
    }

    fn write(self, output: &mut impl Write) -> io::Result<()> {
        write!(
            output,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},",
            self.frame,
            self.redraw_start,
            self.scenario,
            Cell(self.animation_clock),
            Cell(self.animation_time),
            Cell(self.desired_sequence),
            Cell(self.prepare_us),
            Cell(self.queued_us),
            Cell(self.queued_revision),
            Cell(self.queued_cutter_sequence),
            Cell(self.rebuild_us),
            Cell(self.stream_start),
            Cell(self.stream_end),
        )?;
        let plan_timings = self.stream.as_ref().and_then(|stream| stream.plan_timings);
        let publication = self.stream.as_ref().and_then(|stream| stream.publication);
        let atlas_in_use = self.stream.as_ref().map(|stream| stream.atlas_in_use);
        if let Some(stream) = &self.stream {
            write!(
                output,
                "{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{:.3},{},",
                stream.recenter_ms,
                stream.corpus_ms,
                stream.plan_ms,
                stream.detail_ms,
                stream.bake_ms,
                stream.publish_ms,
                stream.planned,
                stream.pending,
                Cell(stream.published_revision),
                stream.failed,
                stream.focus_lag,
                Cell(self.requested_focus_offset),
            )?;
        } else {
            write!(output, ",,,,,,,,,{},,,", self.stream_error)?;
        }
        let image = self.present_image;
        write!(
            output,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{},{},{},{},{},{},{},{}",
            Cell(self.render_start),
            Cell(self.render_submitted),
            Cell(self.render_completed),
            Cell(self.render_revision),
            Cell(self.render_cutter_sequence),
            Cell(self.acquire_start),
            Cell(self.acquire_end),
            self.surface_status,
            Cell(self.compositor_submitted),
            Cell(self.present_call),
            Cell(self.present_submitted),
            Cell(image.map(|image| image.render_frame)),
            Cell(image.and_then(|image| image.revision)),
            Cell(image.and_then(|image| image.cutter_sequence)),
            Cell(image.map(|image| image.width)),
            Cell(image.map(|image| image.height)),
            self.surface_size[0],
            self.surface_size[1],
            self.stream_budget,
            self.stream_plan_budget_ms,
            self.stream_focus_step,
            self.pipelined,
            Cell(self.prior_gpu_frame),
            Cell(self.prior_wait_us),
            Cell(self.prior_gpu_completion_observed),
            Cell(plan_timings.map(|t| t.occupancy.as_secs_f64() * 1000.0)),
            Cell(plan_timings.map(|t| t.active_edits.as_secs_f64() * 1000.0)),
            Cell(plan_timings.map(|t| t.field_bounds.as_secs_f64() * 1000.0)),
            Cell(publication.map(|p| p.regions_at(0))),
            Cell(publication.map(|p| p.bakes)),
            Cell(publication.map(|p| p.bytes)),
            Cell(atlas_in_use),
            Cell(self.brush_pick_us),
            Cell(self.brush_authored_us),
            Cell(publication.map(|p| p.regions_at(1))),
            Cell(publication.and_then(|p| p.region_level)),
            Cell(publication.map(|p| p.region_count)),
        )?;
        writeln!(
            output,
            ",{},{},{},{},{}",
            Cell(self.gpu_frame),
            Cell(
                self.classifier_submitted
                    .map(|batch| self.at(batch.submitted_at))
            ),
            Cell(self.classifier_submitted.map(|batch| batch.candidates)),
            Cell(
                self.classifier_completed
                    .map(|batch| self.at(batch.submission.submitted_at))
            ),
            Cell(
                self.classifier_completed
                    .map(|batch| self.at(batch.observed_at))
            ),
        )
    }
}

#[derive(Clone, Copy)]
struct PublicationTrace {
    region_level: Option<u32>,
    region_count: usize,
    bakes: usize,
    bytes: u64,
}

impl PublicationTrace {
    fn regions_at(self, level: u32) -> usize {
        if self.region_level == Some(level) {
            self.region_count
        } else {
            0
        }
    }
}

pub struct StreamTrace {
    recenter_ms: f64,
    corpus_ms: f64,
    plan_ms: f64,
    plan_timings: Option<sdf_core::clipmap_stream::PlanTimings>,
    detail_ms: f64,
    bake_ms: f64,
    publish_ms: f64,
    planned: usize,
    pending: usize,
    published_revision: Option<u64>,
    publication: Option<PublicationTrace>,
    atlas_in_use: usize,
    failed: bool,
    focus_lag: f64,
}

impl From<&sdf_gpu::StreamStep> for StreamTrace {
    fn from(step: &sdf_gpu::StreamStep) -> Self {
        Self {
            recenter_ms: step.recenter_ms,
            corpus_ms: step.corpus_ms,
            plan_ms: step.plan_ms,
            plan_timings: step.plan_timings,
            detail_ms: step.detail_ms,
            bake_ms: step.bake_ms,
            publish_ms: step.publish_ms,
            planned: step.planned,
            atlas_in_use: step.atlas_in_use,
            pending: step.pending,
            published_revision: step
                .published
                .as_ref()
                .map(|publication| publication.revision),
            publication: step.published.as_ref().map(|published| PublicationTrace {
                region_level: published.regions.as_ref().map(|regions| regions.level),
                region_count: published
                    .regions
                    .as_ref()
                    .map_or(0, |regions| regions.bounds.len()),
                bakes: published.baked_slots.len(),
                bytes: published.upload_bytes,
            }),
            failed: step.failed.is_some(),
            focus_lag: step.focus_lag,
        }
    }
}

struct Cell<T>(Option<T>);

impl<T: fmt::Display> fmt::Display for Cell<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(value) = &self.0 {
            value.fmt(f)?;
        }
        Ok(())
    }
}

/// Opt-in CSV of edit-pipeline events (`SDF_EDIT_TRACE`).
///
/// One row per event, so a brush stamp can be followed from the redraw that
/// issued it through the CPU planning worker, the per-level bake, publication,
/// and the first presented image that shows it. Frame pacing stays in
/// [`ViewerTrace`]; this file is small and only written when the variable is
/// set.
pub struct EditTrace {
    start: Instant,
    output: BufWriter<File>,
}

/// One edit-pipeline event.
#[derive(Default)]
pub struct EditEvent {
    /// `stamp`, `queued`, `worker`, `bake`, `publish`, `present`, `rejected`,
    /// or `conservative`.
    pub event: &'static str,
    pub frame: u64,
    /// Microseconds since the event trace opened.
    pub t_us: u128,
    /// Viewer-side stamp sequence (edit attempts).
    pub stamp: Option<u64>,
    pub revision: Option<u64>,
    pub level: Option<u32>,
    pub bricks: Option<u64>,
    pub active_refs: Option<u64>,
    pub chunks: Option<u32>,
    /// Planning threads used by a worker event.
    pub threads: Option<usize>,
    /// Bricks copied from a coincident-lattice slot instead of baked.
    pub copied: Option<usize>,
    /// Host-side time for this stage.
    pub host_us: Option<u64>,
    /// GPU time for this stage, when timestamps are enabled.
    pub gpu_us: Option<u64>,
    pub bytes: Option<u64>,
    /// Revisions waiting behind the in-flight transaction.
    pub backlog: Option<usize>,
    pub atlas_in_use: Option<usize>,
    pub note: &'static str,
}

impl EditTrace {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut output = BufWriter::with_capacity(16 * 1024, File::create(path)?);
        writeln!(
            output,
            "event,frame,t_us,stamp,revision,level,bricks,active_refs,chunks,threads,copied,\
             host_us,gpu_us,bytes,backlog,atlas_in_use,note"
        )?;
        Ok(Self {
            start: Instant::now(),
            output,
        })
    }

    pub fn now(&self) -> u128 {
        self.start.elapsed().as_micros()
    }

    pub fn write(&mut self, event: EditEvent) -> io::Result<()> {
        writeln!(
            self.output,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            event.event,
            event.frame,
            event.t_us,
            Cell(event.stamp),
            Cell(event.revision),
            Cell(event.level),
            Cell(event.bricks),
            Cell(event.active_refs),
            Cell(event.chunks),
            Cell(event.threads),
            Cell(event.copied),
            Cell(event.host_us),
            Cell(event.gpu_us),
            Cell(event.bytes),
            Cell(event.backlog),
            Cell(event.atlas_in_use),
            event.note,
        )
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}
