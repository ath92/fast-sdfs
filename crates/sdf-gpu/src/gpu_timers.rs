//! Opt-in GPU timestamp spans for the streaming bake and the trace pass.
//!
//! `SDF_GPU_TIMESTAMPS=1` enables this when the adapter supports
//! [`wgpu::Features::TIMESTAMP_QUERY`] and
//! [`wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS`]; otherwise [`GpuTimers::new`]
//! returns `None` and the renderer runs exactly as it does without profiling.
//!
//! Timestamps are resolved once per frame and read back asynchronously: the next
//! frame polls the mapping, so a profiling run never waits on a mapped buffer and
//! its pacing stays representative. Results are [`GpuSpan`]s in nanoseconds,
//! relative to the first span of their frame.

use std::mem::size_of;
use std::sync::mpsc::{self, Receiver, Sender};

/// At most this many timestamps per frame. A nine-level edit publication needs
/// three per level plus the trace pair, so this bounds pathological frames.
const QUERY_COUNT: u32 = 192;
/// Query sets kept in flight. Reading back four frames later is enough to keep
/// the mapper off the critical path without unbounded memory.
const SLOTS: usize = 4;

/// Which part of the frame a span measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSpanKind {
    /// One compute pass of GPU classification or compaction.
    Classify { pass: &'static str },
    /// A streaming bake dispatched from the classifier's output.
    ClassifyBake { level: u32 },
    /// Atlas copies for the classifier's reserved slot runs.
    ClassifyCopies,
    /// One level's streaming bake compute dispatch.
    Bake { level: u32 },
    /// The 8³ atlas copies recorded after that level's bake dispatch.
    BakeCopies { level: u32 },
    /// A fine-patch (selective detail) bake dispatch.
    DetailBake,
    /// The clipmap trace pass.
    Trace,
}

impl GpuSpanKind {
    pub fn label(self) -> String {
        match self {
            Self::Classify { pass } => pass.to_string(),
            Self::ClassifyBake { level } => format!("classify-bake-l{level}"),
            Self::ClassifyCopies => "classify-copies".to_string(),
            Self::Bake { level } => format!("bake-l{level}"),
            Self::BakeCopies { level } => format!("copies-l{level}"),
            Self::DetailBake => "detail-bake".to_string(),
            Self::Trace => "trace".to_string(),
        }
    }

    pub fn level(self) -> Option<u32> {
        match self {
            Self::Bake { level } | Self::BakeCopies { level } | Self::ClassifyBake { level } => {
                Some(level)
            }
            Self::Classify { .. } | Self::ClassifyCopies | Self::DetailBake | Self::Trace => None,
        }
    }
}

/// One resolved GPU span.
#[derive(Clone, Debug)]
pub struct GpuSpan {
    pub frame: u64,
    pub revision: u64,
    pub kind: GpuSpanKind,
    /// Nanoseconds from the frame's first recorded timestamp.
    pub start_ns: u64,
    pub duration_ns: u64,
    /// Work size for this stage. Classifier passes report input items, GPU
    /// classifier bakes report candidate workgroups, and classifier copies
    /// report reserved atlas slots.
    pub jobs: u32,
}

struct Slot {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
}

struct OpenSpan {
    kind: GpuSpanKind,
    jobs: u32,
    start: u32,
}

struct Batch {
    frame: u64,
    revision: u64,
    count: u32,
    open: Vec<OpenSpan>,
    pairs: Vec<(GpuSpanKind, u32, u32, u32)>,
}

pub struct GpuTimers {
    encoder_timestamps: bool,
    period_ns: f64,
    slots: Vec<Slot>,
    free: Vec<usize>,
    batches: Vec<Option<Batch>>,
    tx: Sender<(usize, bool)>,
    rx: Receiver<(usize, bool)>,
    spans: Vec<GpuSpan>,
    skipped: u64,
    active: Option<usize>,
}

impl GpuTimers {
    /// Create the timer pool when the device supports it and profiling is asked
    /// for. Returns `None` (silently, except for the unsupported-feature case)
    /// when disabled, so the render path is unchanged by default.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !crate::gpu_timing_requested() {
            return None;
        }
        let features = device.features();
        let needed =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if !features.contains(needed) {
            eprintln!(
                "gpu timestamps: SDF_GPU_TIMESTAMPS is set but the device lacks {:?}; profiling \
                 disabled (have {:?})",
                needed - (features & needed),
                features
            );
            return None;
        }
        Self::for_passes(device, queue)
    }

    /// WebGPU supports timestamps at compute-pass boundaries without
    /// supporting explicit timestamp writes on an encoder.
    pub(crate) fn for_passes(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        let features = device.features();
        if !features.contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let slots = (0..SLOTS)
            .map(|_| {
                let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("sdf-gpu-timer-queries"),
                    ty: wgpu::QueryType::Timestamp,
                    count: QUERY_COUNT,
                });
                let bytes = u64::from(QUERY_COUNT) * size_of::<u64>() as u64;
                let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sdf-gpu-timer-resolve"),
                    size: bytes,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let read = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sdf-gpu-timer-read"),
                    size: bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                Slot {
                    query_set,
                    resolve,
                    read,
                }
            })
            .collect();
        let (tx, rx) = mpsc::channel();
        eprintln!(
            "gpu timestamps: enabled · {SLOTS} query sets × {QUERY_COUNT} · period {:.3} ns",
            queue.get_timestamp_period()
        );
        Some(Self {
            encoder_timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            period_ns: f64::from(queue.get_timestamp_period()),
            slots,
            free: (0..SLOTS).collect(),
            batches: (0..SLOTS).map(|_| None).collect(),
            tx,
            rx,
            spans: Vec::new(),
            skipped: 0,
            active: None,
        })
    }

    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Start a frame's batch. Returns false when every query set is still in
    /// flight; the frame is then simply not profiled.
    pub fn begin_frame(&mut self, frame: u64, revision: u64) -> bool {
        if self.active.is_some() {
            // A previous frame never rendered; drop its batch rather than
            // attributing later work to it.
            if let Some(slot) = self.active.take() {
                self.batches[slot] = None;
                self.free.push(slot);
            }
        }
        let Some(slot) = self.free.pop() else {
            self.skipped += 1;
            return false;
        };
        self.batches[slot] = Some(Batch {
            frame,
            revision,
            count: 0,
            open: Vec::new(),
            pairs: Vec::new(),
        });
        self.active = Some(slot);
        true
    }

    fn batch(&mut self) -> Option<(&mut Batch, usize)> {
        let slot = self.active?;
        let batch = self.batches[slot].as_mut()?;
        Some((batch, slot))
    }

    fn stamp(&mut self, encoder: &mut wgpu::CommandEncoder) -> Option<u32> {
        if !self.encoder_timestamps {
            return None;
        }
        let slot = self.active?;
        let count = self.batches[slot].as_ref()?.count;
        if count >= QUERY_COUNT {
            return None;
        }
        encoder.write_timestamp(&self.slots[slot].query_set, count);
        let batch = self.batches[slot].as_mut()?;
        batch.count += 1;
        Some(count)
    }

    /// Time the GPU work at the compute pass boundaries.
    pub(crate) fn compute_pass_timestamps(
        &mut self,
        kind: GpuSpanKind,
        jobs: u32,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (batch, slot) = self.batch()?;
        let start = batch.count;
        let end = start + 1;
        if end >= QUERY_COUNT {
            return None;
        }
        batch.count += 2;
        batch.pairs.push((kind, end, start, jobs));
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.slots[slot].query_set,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Open a span. `jobs` is the dispatched work size for bake spans (0
    /// otherwise) so a bake's cost can be compared against its brick count.
    pub fn begin_span(&mut self, encoder: &mut wgpu::CommandEncoder, kind: GpuSpanKind, jobs: u32) {
        let Some(index) = self.stamp(encoder) else {
            return;
        };
        if let Some((batch, _)) = self.batch() {
            batch.open.push(OpenSpan {
                kind,
                jobs,
                start: index,
            });
        }
    }

    /// Close the most recent open span of `kind`.
    pub fn end_span(&mut self, encoder: &mut wgpu::CommandEncoder, kind: GpuSpanKind) {
        let Some(index) = self.stamp(encoder) else {
            return;
        };
        if let Some((batch, _)) = self.batch() {
            if let Some(position) = batch.open.iter().rposition(|span| span.kind == kind) {
                let open = batch.open.remove(position);
                batch.pairs.push((kind, index, open.start, open.jobs));
            }
        }
    }

    /// Resolve this frame's timestamps and copy them to the readback buffer.
    /// Call before the submission that ends the frame; then call
    /// [`Self::after_submit`].
    pub fn finish(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(slot) = self.active else {
            return;
        };
        let count = self.batches[slot].as_ref().map_or(0, |batch| batch.count);
        if count == 0 {
            self.batches[slot] = None;
            self.free.push(slot);
            self.active = None;
            return;
        }
        let slot_ref = &self.slots[slot];
        encoder.resolve_query_set(&slot_ref.query_set, 0..count, &slot_ref.resolve, 0);
        encoder.copy_buffer_to_buffer(
            &slot_ref.resolve,
            0,
            &slot_ref.read,
            0,
            u64::from(count) * size_of::<u64>() as u64,
        );
    }

    /// Map the finished batch asynchronously. Must run after the submit that
    /// carried [`Self::finish`]'s encoder.
    pub fn after_submit(&mut self) {
        let Some(slot) = self.active.take() else {
            return;
        };
        let count = self.batches[slot].as_ref().map_or(0, |batch| batch.count);
        let tx = self.tx.clone();
        let bytes = u64::from(count) * size_of::<u64>() as u64;
        self.slots[slot]
            .read
            .slice(0..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send((slot, result.is_ok()));
            });
    }

    /// Collect finished batches. Never blocks: only completed mappings are
    /// consumed, and their query sets return to the pool.
    pub fn poll(&mut self) -> Vec<GpuSpan> {
        while let Ok((slot, mapped)) = self.rx.try_recv() {
            let Some(batch) = self.batches[slot].take() else {
                continue;
            };
            if !mapped {
                self.free.push(slot);
                continue;
            }
            let bytes = u64::from(batch.count) * size_of::<u64>() as u64;
            let read = &self.slots[slot].read;
            let data = read.slice(0..bytes).get_mapped_range();
            let values: Vec<u64> = data
                .chunks_exact(size_of::<u64>())
                .map(|word| u64::from_le_bytes(word.try_into().expect("timestamp word")))
                .collect();
            drop(data);
            read.unmap();
            let origin = batch
                .pairs
                .iter()
                .map(|(_, _, start, _)| values.get(*start as usize).copied().unwrap_or(0))
                .filter(|value| *value != u64::MAX)
                .min()
                .unwrap_or(0);
            for (kind, end, start, jobs) in batch.pairs {
                let (Some(&start_at), Some(&end_at)) =
                    (values.get(start as usize), values.get(end as usize))
                else {
                    continue;
                };
                if start_at == u64::MAX || end_at == u64::MAX || end_at < start_at {
                    continue;
                }
                let ticks = end_at - start_at;
                self.spans.push(GpuSpan {
                    frame: batch.frame,
                    revision: batch.revision,
                    kind,
                    start_ns: ticks_to_ns(start_at.saturating_sub(origin), self.period_ns),
                    duration_ns: ticks_to_ns(ticks, self.period_ns),
                    jobs,
                });
            }
            self.free.push(slot);
        }
        std::mem::take(&mut self.spans)
    }
}

fn ticks_to_ns(ticks: u64, period_ns: f64) -> u64 {
    (ticks as f64 * period_ns).round().max(0.0) as u64
}
