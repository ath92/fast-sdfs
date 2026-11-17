//! Multi-level clipmap renderer (Phase 6).
//!
//! One shared R8 atlas, one pointer grid per level, one metadata array indexed
//! by global slot, and a fine-to-coarse traversal. The bake is the Phase 5
//! active-edit path: a shared per-edit tape corpus plus a per-brick list, packed
//! across levels by [`ClipmapBake`]. Rendering is field-only (lossy): the
//! trilinear R8 values are the surface, as the product path requires.
//!
//! Coordinates are **focus-relative** on the GPU. The camera and every level
//! origin are uploaded relative to [`Clipmap::focus`], so the f32 shader works
//! with numbers near the camera even when the clipmap covers ±2048 m. Returning
//! `t` (a distance) and the field value is all the caller needs; no hit point is
//! consumed in world coordinates yet.

use std::collections::BTreeMap;
use std::mem::size_of;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use sdf_core::brickmap::EMPTY_SLOT;
use sdf_core::clipmap::{ClipmapPlan, Coverage};
use sdf_core::clipmap_stream::{
    ClipmapStream, PublishStats, RecenterStats, StreamJob, StreamStats, StreamView,
};
use sdf_core::detail::DetailPlan;
use sdf_core::{Aabb, Camera, EditIndex, EditList, GBuffer, Image, Node, RenderSettings, Vec3};

use crate::brickmap::BakeParams;
use crate::clipmap_bake::ClipmapBake;
use crate::{DebugView, GpuFrame, create_gbuffer_texture, create_texture};

const ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
/// Bricks per axis in one occupancy-summary cell.
const OCCUPANCY_BLOCK: usize = 4;
const TRACE_WORKGROUP: (u32, u32) = (8, 8);
/// Bricks a streaming bake submits in one dispatch. The job buffer is sized for
/// this; larger frames split at a level boundary.
const STREAM_JOBS: usize = 8192;
/// Reference words a streaming bake can hold at once. A brick costs two words
/// per active edit; the worst measured coarse brick has 231 active edits, so a
/// 8192-brick batch needs under 4 Mi words.
const STREAM_REFS: usize = 4 << 20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ClipTraceParams {
    eye: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    light: [f32; 4],
    /// `[width, height, debug, max steps]`.
    resolution: [u32; 4],
    /// `[tan(fov/2), aspect, epsilon, max distance]`.
    misc: [f32; 4],
    /// `[atlas side, atlas bricks per axis, level count, ring flag]`.
    atlas_info: [u32; 4],
    /// `[step scale, 0, 0, 0]`.
    step_scale: [f32; 4],
    focus: [f32; 4],
    detail: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuLevelDesc {
    /// Origin xyz relative to the focus, then the level extent.
    origin_extent: [f32; 4],
    /// Cell size, voxel `h`, brick size, unused.
    cell: [f32; 4],
    /// Map z offset, level index, grid, unused.
    info: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuBrickMeta {
    aabb_min: [f32; 3],
    scale: f32,
    aabb_max: [f32; 3],
    flags: u32,
}

/// Stackless BVH: internal nodes have dims.x == 0; escape skips a subtree.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DetailNode {
    min: [f32; 3],
    escape: u32,
    max: [f32; 3],
    map: u32,
    dims: [u32; 4],
}

fn detail_buffers(plan: &DetailPlan, slot_base: u32) -> (Vec<DetailNode>, Vec<u32>) {
    let mut maps = Vec::new();
    let mut leaves = Vec::new();
    for patch in &plan.patches {
        let bounds = patch.bounds(plan.brick_size);
        leaves.push(DetailNode {
            min: bounds.min.as_vec3().to_array(),
            max: bounds.max.as_vec3().to_array(),
            escape: 0,
            map: maps.len() as u32,
            dims: [patch.dims[0], patch.dims[1], patch.dims[2], 0],
        });
        maps.extend(patch.cells.iter().map(|&slot| {
            if slot == EMPTY_SLOT {
                slot
            } else {
                slot + slot_base
            }
        }));
    }
    fn emit(leaves: &mut [DetailNode], nodes: &mut Vec<DetailNode>) {
        if leaves.is_empty() {
            return;
        }
        let at = nodes.len();
        let mut node = leaves[0];
        for leaf in leaves.iter().skip(1) {
            for axis in 0..3 {
                node.min[axis] = node.min[axis].min(leaf.min[axis]);
                node.max[axis] = node.max[axis].max(leaf.max[axis]);
            }
        }
        nodes.push(node);
        if leaves.len() > 1 {
            nodes[at].dims = [0; 4];
            let axis = (0..3)
                .max_by(|&a, &b| {
                    (node.max[a] - node.min[a]).total_cmp(&(node.max[b] - node.min[b]))
                })
                .unwrap();
            leaves.sort_by(|a, b| {
                (a.min[axis] + a.max[axis]).total_cmp(&(b.min[axis] + b.max[axis]))
            });
            let mid = leaves.len() / 2;
            let (a, b) = leaves.split_at_mut(mid);
            emit(a, nodes);
            emit(b, nodes);
        }
        nodes[at].escape = nodes.len() as u32;
    }
    let mut nodes = Vec::new();
    emit(&mut leaves, &mut nodes);
    (nodes, maps)
}

/// Render configuration for the clipmap backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipmapRenderConfig {
    pub width: u32,
    pub height: u32,
    /// Cubic R8 atlas side in texels. Must be a multiple of 8, so `side/8` is
    /// the brick count per axis.
    pub atlas_side: u32,
    /// `1 / 1.1 * Lipschitz scale` style safety factor handed to the marcher.
    pub step_scale: f32,
}

impl Default for ClipmapRenderConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            atlas_side: 512,
            step_scale: 1.0,
        }
    }
}

impl ClipmapRenderConfig {
    /// Slots the configured atlas holds.
    pub fn atlas_capacity(&self) -> usize {
        let per_axis = (self.atlas_side / 8) as usize;
        per_axis * per_axis * per_axis
    }
}

/// Build and frame counters for the clipmap.
#[derive(Clone, Debug, Default)]
pub struct ClipmapStats {
    pub levels: usize,
    pub detail_slots: usize,
    pub detail_patches: usize,
    /// Bricks per level, in level order.
    pub level_slots: Vec<usize>,
    pub total_slots: usize,
    pub atlas_capacity: usize,
    pub atlas_bytes: u64,
    /// The packed R8 staging buffer used by the bake (transient per build, but
    /// it lives for the renderer's lifetime, so it is counted in memory).
    pub staging_bytes: u64,
    pub plan_ms: f64,
    pub bake_ms: f64,
    pub persistent_bytes: u64,
    /// Distinct edits packed into the shared bake corpus.
    pub edits: usize,
    /// Edits referenced by at least one brick.
    pub referenced_edits: usize,
}

impl ClipmapStats {
    pub fn occupancy(&self) -> f64 {
        if self.atlas_capacity == 0 {
            0.0
        } else {
            self.total_slots as f64 / self.atlas_capacity as f64
        }
    }
}

/// Work one [`ClipmapRenderer::stream_step`] performed.
#[derive(Clone, Debug, Default)]
pub struct StreamStep {
    pub started: Option<RecenterStats>,
    pub planned: usize,
    pub baked: usize,
    pub published: Option<PublishStats>,
    pub pending: usize,
    pub stream: StreamStats,
    pub recenter_ms: f64,
    pub plan_ms: f64,
    pub bake_ms: f64,
    /// Distance from the camera eye to the published stack focus after this step.
    pub focus_lag: f64,
}

/// Per-frame clipmap traversal counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClipmapCounters {
    pub pixels: u64,
    /// Bricks whose AABB a ray entered.
    pub bricks: u64,
    /// Level segments a ray entered (one per level, two when a ring shell splits).
    pub segments: u64,
    /// End-of-march field coverage scans.
    pub coverage_scans: u64,
}

impl ClipmapCounters {
    pub fn bricks_per_ray(&self) -> f64 {
        self.bricks as f64 / self.pixels.max(1) as f64
    }

    pub fn segments_per_ray(&self) -> f64 {
        self.segments as f64 / self.pixels.max(1) as f64
    }

    pub fn coverage_scans_per_ray(&self) -> f64 {
        self.coverage_scans as f64 / self.pixels.max(1) as f64
    }
}

/// A multi-level clipmap renderer.
pub struct ClipmapRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bake_pipeline: wgpu::ComputePipeline,
    trace_pipeline: wgpu::ComputePipeline,
    bake_bind_groups: Vec<wgpu::BindGroup>,
    trace_bind_group: wgpu::BindGroup,
    bake_params: Vec<wgpu::Buffer>,
    trace_params: wgpu::Buffer,
    _cells: Vec<wgpu::Buffer>,
    _instrs: wgpu::Buffer,
    _consts: wgpu::Buffer,
    _info: wgpu::Buffer,
    /// First word of the streaming reference arena in `_instrs` (past the
    /// baked edit tapes).
    stream_ref_base: usize,
    _levels: wgpu::Buffer,
    meta: wgpu::Buffer,
    atlas: wgpu::Texture,
    atlas_staging: wgpu::Buffer,
    _maps: wgpu::Texture,
    /// 4³-block occupancy summary per level, used by the tracer's DDA.
    occupancy: wgpu::Texture,
    counters_texture: wgpu::Texture,
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    normal_texture: wgpu::Texture,
    plan: ClipmapPlan,
    /// Per-edit fold words for streaming jobs, in edit-id order.
    edit_opk: Vec<u32>,
    /// Offset of the per-edit tape info in `_info` (the full build's slot count).
    info_slots: usize,
    /// Forward focus bias as a fraction of level 0's extent. `0` centres the
    /// stack on the eye.
    focus_bias: f64,
    /// Set for a renderer built by [`Self::new_streaming`].
    stream: Option<ClipmapStream>,
    /// When the in-flight recenter started, for latency diagnostics.
    stream_update_started: Option<Instant>,
    /// Edit list/index kept for the streaming planner.
    stream_edits: Option<(EditList, EditIndex)>,
    atlas_side: u32,
    width: u32,
    height: u32,
    step_scale: f32,
    stats: ClipmapStats,
    detail_brick: f64,
    detail_nodes: usize,
    detail_slots: usize,
    bake_cells_repurposed: bool,
}

impl ClipmapRenderer {
    /// Build the CPU-side structure and GPU resources; call [`Self::build`] to
    /// bake. Planning is the caller's job (`ClipmapPlan::plan`) so it can be
    /// timed separately and reused by the viewer.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &EditList,
        index: &EditIndex,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
    ) -> Result<Self, String> {
        Self::new_inner(
            device,
            queue,
            list,
            index,
            plan,
            config,
            &DetailPlan::default(),
        )
    }

    fn new_inner(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &EditList,
        index: &EditIndex,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        detail: &DetailPlan,
    ) -> Result<Self, String> {
        if config.width == 0 || config.height == 0 {
            return Err("clipmap output size must be non-zero".to_string());
        }
        if config.atlas_side == 0 || config.atlas_side % 8 != 0 {
            return Err("clipmap atlas side must be a non-zero multiple of 8".to_string());
        }
        if plan.total_slots + detail.slots > config.atlas_capacity() {
            return Err(format!(
                "clipmap plan needs {} slots, the {}^3 atlas holds {}",
                plan.total_slots,
                config.atlas_side,
                config.atlas_capacity()
            ));
        }
        if plan.levels.len() != plan.clipmap.levels().len() {
            return Err("clipmap plan and clipmap level counts disagree".to_string());
        }

        let bake = ClipmapBake::build(list, index, &plan)?;
        let level_count = plan.levels.len() as u32;
        if level_count == 0 {
            return Err("clipmap must have at least one level".to_string());
        }
        let atlas_width = config.atlas_side;
        let atlas_bytes = u64::from(atlas_width).pow(3);
        let focus = plan.clipmap.focus();

        // --- shaders -----------------------------------------------------
        let bake_source = format!(
            "{}\n{}\n{}",
            include_str!("tape_eval.wgsl"),
            include_str!("bake_tape_eval.wgsl"),
            include_str!("clipmap_bake.wgsl")
        );
        let trace_source = include_str!("clipmap_trace.wgsl");
        let bake_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-clipmap-bake"),
            source: wgpu::ShaderSource::Wgsl(bake_source.into()),
        });
        let trace_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-clipmap-trace"),
            source: wgpu::ShaderSource::Wgsl(trace_source.into()),
        });

        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-clipmap-bake-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(10, true),
                storage_entry(11, true),
                storage_entry(12, true),
            ],
        });
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-clipmap-trace-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                sampled_texture_entry_3d_uint(2),
                sampled_texture_entry_3d(3),
                storage_entry(4, true),
                storage_texture_entry_2d(5, wgpu::TextureFormat::Rgba8Unorm),
                storage_texture_entry_2d(6, wgpu::TextureFormat::Rgba32Float),
                storage_texture_entry_2d(7, wgpu::TextureFormat::Rgba32Float),
                storage_texture_entry_2d(8, wgpu::TextureFormat::Rgba32Uint),
                sampled_texture_entry_3d_uint(9),
                storage_entry(10, true),
                storage_entry(11, true),
            ],
        });
        let bake_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdf-clipmap-bake-pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sdf-clipmap-bake-pipeline-layout"),
                    bind_group_layouts: &[&bake_layout],
                    push_constant_ranges: &[],
                }),
            ),
            module: &bake_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdf-clipmap-trace-pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sdf-clipmap-trace-pipeline-layout"),
                    bind_group_layouts: &[&trace_layout],
                    push_constant_ranges: &[],
                }),
            ),
            module: &trace_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // --- atlas, maps, metadata ---------------------------------------
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-clipmap-atlas"),
            size: wgpu::Extent3d {
                width: atlas_width,
                height: atlas_width,
                depth_or_array_layers: atlas_width,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: ATLAS_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let atlas_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-atlas-staging"),
            size: atlas_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor::default());

        // One pointer grid per level, stacked along z. Cell -> global slot.
        let grid = plan.clipmap.level(0).expect("level 0").grid();
        let maps = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-clipmap-maps"),
            size: wgpu::Extent3d {
                width: grid,
                height: grid,
                depth_or_array_layers: grid * level_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: MAP_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let cells_per_level = (grid * grid * grid) as usize;
        let mut map_words = vec![EMPTY_SLOT; cells_per_level * plan.levels.len()];
        for (level_index, level_plan) in plan.levels.iter().enumerate() {
            let base = level_index * cells_per_level;
            for (cell, &local_slot) in level_plan.cells.iter().enumerate() {
                if local_slot != EMPTY_SLOT {
                    map_words[base + cell] = plan.slot_base[level_index] + local_slot;
                }
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &maps,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&map_words),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(grid * 4),
                rows_per_image: Some(grid),
            },
            wgpu::Extent3d {
                width: grid,
                height: grid,
                depth_or_array_layers: grid * level_count,
            },
        );

        // A 16³ occupancy summary per level: one word per 4³ block of bricks,
        // set when any cell in the block is occupied. The DDA uses it to skip an
        // empty 4³ block (up to 64 pointer-grid loads) with one texture load.
        let blocks = grid / OCCUPANCY_BLOCK as u32;
        let mut occupancy_words =
            Vec::with_capacity((blocks * blocks * blocks * level_count) as usize);
        for level_plan in &plan.levels {
            occupancy_words.extend(occupancy_of(&level_plan.cells, grid as usize));
        }
        let occupancy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-clipmap-occupancy"),
            size: wgpu::Extent3d {
                width: blocks,
                height: blocks,
                depth_or_array_layers: blocks * level_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &occupancy,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&occupancy_words),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(blocks * 4),
                rows_per_image: Some(blocks),
            },
            wgpu::Extent3d {
                width: blocks,
                height: blocks,
                depth_or_array_layers: blocks * level_count,
            },
        );

        // Streaming allocates slots past the initial dense range, so the meta
        // array covers the whole atlas, not just this plan.
        let meta_count = config.atlas_capacity().max(1);
        let meta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-meta"),
            size: (meta_count * size_of::<GpuBrickMeta>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let meta_init = vec![
            GpuBrickMeta {
                aabb_min: [0.0; 3],
                scale: 0.0,
                aabb_max: [0.0; 3],
                flags: 0,
            };
            meta_count
        ];
        queue.write_buffer(&meta, 0, bytemuck::cast_slice(&meta_init));

        // --- level descriptors (focus-relative) --------------------------
        let mut level_descs = Vec::with_capacity(plan.levels.len());
        for level in plan.clipmap.levels() {
            let origin = level.origin() - focus;
            level_descs.push(GpuLevelDesc {
                origin_extent: [
                    origin.x as f32,
                    origin.y as f32,
                    origin.z as f32,
                    level.extent() as f32,
                ],
                // `cell.x` is the distance between brick origins (7 voxels),
                // `cell.y` is one voxel; the shader names them cell and h.
                cell: [
                    level.brick_size() as f32,
                    level.cell_size() as f32,
                    level.brick_size() as f32,
                    0.0,
                ],
                info: [level.level() * grid, level.level(), grid, 0],
            });
        }
        let levels = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-levels"),
            size: (level_descs.len() * size_of::<GpuLevelDesc>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&levels, 0, bytemuck::cast_slice(&level_descs));

        // --- shared bake corpus -----------------------------------------
        let stream_ref_base = bake.instrs.len();
        let instrs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-instrs"),
            size: ((bake.instrs.len() + STREAM_REFS) * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&instrs, 0, bytemuck::cast_slice(&bake.instrs));
        let consts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-consts"),
            size: (bake.consts.len() * size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&consts, 0, bytemuck::cast_slice(&bake.consts));
        let info = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-info"),
            size: (bake.info.len() * size_of::<crate::GpuTapeInfo>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&info, 0, bytemuck::cast_slice(&bake.info));

        // --- per-level bake bindings -------------------------------------
        let mut cells_buffers = Vec::with_capacity(plan.levels.len());
        let mut bake_params = Vec::with_capacity(plan.levels.len());
        let mut bake_bind_groups = Vec::with_capacity(plan.levels.len());
        for level_plan in plan.levels.iter() {
            let cells = if level_plan.brick_cells.is_empty() {
                vec![0u32]
            } else {
                level_plan.brick_cells.clone()
            };
            // A streaming bake packs four job words here in place of the cell
            // list, so the buffer has room for whichever is larger.
            let words = cells.len().max(STREAM_JOBS * 4);
            let cells_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdf-clipmap-cells"),
                size: (words * size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&cells_buffer, 0, bytemuck::cast_slice(&cells));
            cells_buffers.push(cells_buffer);

            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdf-clipmap-bake-params"),
                size: size_of::<BakeParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            bake_params.push(params);
            bake_bind_groups.push(
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sdf-clipmap-bake-bindings"),
                    layout: &bake_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: bake_params.last().expect("just pushed").as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: instrs.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: consts.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: cells_buffers
                                .last()
                                .expect("just pushed")
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: meta.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: atlas_staging.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: instrs.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: consts.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: info.as_entire_binding(),
                        },
                    ],
                }),
            );
        }

        // --- trace resources ---------------------------------------------
        let trace_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-trace-params"),
            size: size_of::<ClipTraceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output_texture = create_texture(device, config.width, config.height);
        let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture =
            create_gbuffer_texture(device, config.width, config.height, "sdf-clipmap-depth");
        let normal_texture =
            create_gbuffer_texture(device, config.width, config.height, "sdf-clipmap-normal");
        let counters_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf-clipmap-counters"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let counters_view = counters_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let maps_view = maps.create_view(&wgpu::TextureViewDescriptor::default());
        let occupancy_view = occupancy.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_view = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (mut detail_tree, mut detail_maps) =
            detail_buffers(detail, (config.atlas_capacity() - detail.slots) as u32);
        let detail_nodes = detail_tree.len();
        // Bindings cannot be zero-sized, including for ordinary clipmaps.
        if detail_tree.is_empty() {
            detail_tree.push(DetailNode::zeroed());
        }
        if detail_maps.is_empty() {
            detail_maps.push(EMPTY_SLOT);
        }
        let detail_bytes = detail_tree.len() * size_of::<DetailNode>() + detail_maps.len() * 4;
        let detail_tree_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("detail-bvh"),
            size: (detail_tree.len() * size_of::<DetailNode>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let detail_map_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("detail-maps"),
            size: (detail_maps.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&detail_tree_buffer, 0, bytemuck::cast_slice(&detail_tree));
        queue.write_buffer(&detail_map_buffer, 0, bytemuck::cast_slice(&detail_maps));
        let trace_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-clipmap-trace-bindings"),
            layout: &trace_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: detail_tree_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: detail_map_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: trace_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: levels.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&maps_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&counters_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&occupancy_view),
                },
            ],
        });

        let level_slots = plan.level_slots();
        let staging_bytes = atlas_bytes;
        let persistent_bytes = detail_bytes as u64
            + atlas_bytes
            + staging_bytes
            + (meta_count * size_of::<GpuBrickMeta>()) as u64
            + (bake.instrs.len() * size_of::<u32>()) as u64
            + (STREAM_REFS * size_of::<u32>()) as u64
            + (bake.consts.len() * size_of::<f32>()) as u64
            + (bake.info.len() * size_of::<crate::GpuTapeInfo>()) as u64
            + (level_descs.len() * size_of::<GpuLevelDesc>()) as u64
            + (map_words.len() * size_of::<u32>()) as u64;

        let stats = ClipmapStats {
            levels: plan.levels.len(),
            detail_slots: detail.slots,
            detail_patches: detail.patches.len(),
            level_slots,
            total_slots: plan.total_slots + detail.slots,
            atlas_capacity: config.atlas_capacity(),
            atlas_bytes,
            staging_bytes,
            plan_ms: 0.0,
            bake_ms: 0.0,
            persistent_bytes,
            edits: bake.edits,
            referenced_edits: bake.referenced,
        };

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            bake_pipeline,
            trace_pipeline,
            bake_bind_groups,
            trace_bind_group,
            bake_params,
            trace_params,
            _cells: cells_buffers,
            _instrs: instrs,
            _consts: consts,
            _info: info,
            stream_ref_base,
            _levels: levels,
            meta,
            atlas,
            atlas_staging,
            _maps: maps,
            occupancy,
            counters_texture,
            output_texture,
            output_view,
            depth_texture,
            normal_texture,
            edit_opk: bake.opk.clone(),
            info_slots: bake.slots,
            stream: None,
            stream_edits: None,
            stream_update_started: None,
            focus_bias: 0.0,
            plan,
            atlas_side: atlas_width,
            width: config.width,
            height: config.height,
            step_scale: config.step_scale,
            stats,
            detail_brick: detail.brick_size,
            detail_nodes,
            detail_slots: detail.slots,
            bake_cells_repurposed: false,
        })
    }

    /// Build a renderer whose initial state comes from a full plan, then keep
    /// that stack following the camera with budgeted edge bakes.
    ///
    /// The initial atlas and pointer grids are the proven Phase 6 build; the
    /// stream adopts the plan's slots and only replaces bricks that enter or
    /// leave a window. `B` in the viewer still takes the full path.
    pub fn new_streaming(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Node,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
    ) -> Result<Self, String> {
        let list =
            EditList::from_node(scene).map_err(|error| format!("clipmap edit list: {error}"))?;
        let index = EditIndex::build(&list);
        let stream = ClipmapStream::from_plan(&plan, config.atlas_capacity())
            .map_err(|error| format!("clipmap stream: {error}"))?;
        let mut renderer = Self::new(device, queue, &list, &index, plan, config)?;
        renderer.build()?;
        renderer.stream = Some(stream);
        renderer.stream_edits = Some((list, index));
        Ok(renderer)
    }

    /// Build pinned world-space detail and optionally enable clipmap streaming.
    /// Fine patches share the atlas; their tail slots are excluded from the
    /// stream allocator. Rebuild this renderer after scene edits.
    pub fn new_refined(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Node,
        plan: ClipmapPlan,
        config: ClipmapRenderConfig,
        regions: &[Aabb],
        streaming: bool,
    ) -> Result<Self, String> {
        let list = EditList::from_node(scene).map_err(|e| e.to_string())?;
        let index = EditIndex::build(&list);
        // Leave at least 32k slots for entering bands/retirement in addition to
        // the current clipmap. No silent partial refinement on overflow.
        let budget = config
            .atlas_capacity()
            .saturating_sub(plan.total_slots + 32768)
            .min(131072);
        let brick = plan
            .clipmap
            .level(0)
            .map(|level| level.brick_size())
            .unwrap_or(0.25)
            .min(0.25);
        let detail = DetailPlan::plan(scene, regions, brick, budget)?;
        let capacity = config.atlas_capacity() - detail.slots;
        let stream = if streaming {
            Some(ClipmapStream::from_plan(&plan, capacity).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let mut renderer = Self::new_inner(device, queue, &list, &index, plan, config, &detail)?;
        let bake_started = Instant::now();
        renderer.build()?;
        for batch in &detail.batches {
            let jobs: Vec<StreamJob> = batch
                .cells
                .iter()
                .map(|&(cell, slot)| StreamJob {
                    level: 0,
                    cell,
                    slot: capacity as u32 + slot,
                    active: sdf_core::active_edits_with(
                        &list,
                        &index,
                        &batch.domain,
                        cell,
                        sdf_core::ActivePolicy::Interval,
                    ),
                })
                .collect();
            let refs: Vec<_> = jobs.iter().collect();
            renderer.bake_jobs_in_domain(
                0,
                batch.domain.origin(),
                batch.domain.side(),
                64,
                &refs,
            )?;
        }
        renderer.wait()?;
        renderer.stats.bake_ms = bake_started.elapsed().as_secs_f64() * 1000.0;
        renderer.stream = stream;
        if streaming {
            renderer.stream_edits = Some((list, index));
        }
        Ok(renderer)
    }

    /// Shift the stream's focus forward by a fraction of level 0's extent.
    ///
    /// This is the experiment knob for spending more fine-level coverage in the
    /// gaze direction. Keep it small: rotating the camera moves the focus too.
    pub fn set_focus_bias(&mut self, bias: f64) {
        self.focus_bias = bias.clamp(0.0, 0.75);
    }

    /// Largest focus move one streaming recenter may chase, in metres.
    pub fn set_max_focus_step(&mut self, step: f64) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_max_focus_step(step);
        }
    }

    pub fn stream(&self) -> Option<&ClipmapStream> {
        self.stream.as_ref()
    }

    pub fn is_streaming(&self) -> bool {
        self.stream.is_some()
    }

    /// Raise or lower the entering-band cap for the live stream.
    pub fn set_stream_max_edge(&mut self, max_edge: usize) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_max_edge(max_edge);
        }
    }

    /// Radius the published stack can still cover.
    pub fn draw_distance(&self) -> f64 {
        self.stream
            .as_ref()
            .map(|stream| stream.clipmap().draw_distance())
            .unwrap_or_else(|| self.plan.clipmap.draw_distance())
    }

    /// Advance the camera-following update by at most `max_bricks` edge bricks.
    ///
    /// The published stack keeps rendering until every edge brick of the new
    /// window is baked; only then are the pointer grids and origins swapped.
    pub fn stream_step(
        &mut self,
        scene: &Node,
        eye: Vec3,
        forward: Vec3,
        fov_y: f64,
        max_bricks: usize,
    ) -> Result<StreamStep, String> {
        if self.stream.is_none() {
            return Err("clipmap renderer is not streaming".to_string());
        }
        let forward = forward.normalize_or_zero();
        let base_extent = self
            .plan
            .clipmap
            .level(0)
            .map(|level| level.extent())
            .unwrap_or(sdf_core::clipmap::DEFAULT_BASE_EXTENT);
        let focus = eye + forward * (self.focus_bias * base_extent);
        let recenter_started = Instant::now();
        let skipped_before = self.stream.as_ref().expect("checked above").stats().skipped;
        let started = self
            .stream
            .as_mut()
            .expect("checked above")
            .maybe_recenter(focus);
        let recenter_ms = recenter_started.elapsed().as_secs_f64() * 1000.0;
        if std::env::var_os("SDF_STREAM_LOG").is_some() {
            if started.is_some() {
                self.stream_update_started = Some(Instant::now());
            }
            if let Some(started) = started {
                eprintln!(
                    "stream: recenter at ({:.2}, {:.2}, {:.2}) · {} levels · {} edge",
                    focus.x, focus.y, focus.z, started.level_moves, started.edge
                );
            } else if self.stream.as_ref().expect("stream").stats().skipped > skipped_before {
                eprintln!(
                    "stream: skipped at ({:.2}, {:.2}, {:.2}) · {} skipped so far",
                    focus.x,
                    focus.y,
                    focus.z,
                    self.stream.as_ref().expect("stream").stats().skipped
                );
            }
        }
        let plan_started = Instant::now();
        let deadline = plan_started + std::time::Duration::from_millis(20);
        let mut jobs = Vec::new();
        let (list, index) = self
            .stream_edits
            .as_ref()
            .ok_or_else(|| "streaming renderer has no edit list".to_string())?;
        let mut remaining = max_bricks;
        while remaining > 0 && Instant::now() < deadline {
            // `plan_pending` splits its own boxes to the budget, so a 4k-cell
            // chunk keeps a whole entering slab together instead of scattering
            // it over 512-cell pieces.
            let chunk = remaining.min(4096);
            let before = self
                .stream
                .as_ref()
                .expect("checked above")
                .pending_bricks();
            let batch = self
                .stream
                .as_mut()
                .expect("checked above")
                .plan_pending(
                    scene,
                    list,
                    index,
                    StreamView::new(eye, forward, fov_y, self.width as f64 / self.height as f64),
                    chunk,
                )
                .map_err(|error| format!("clipmap edge plan: {error}"))?;
            let after = self
                .stream
                .as_ref()
                .expect("checked above")
                .pending_bricks();
            remaining = remaining.saturating_sub(chunk);
            jobs.extend(batch);
            if after == before {
                break;
            }
        }
        let planned = jobs.len();
        let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
        let bake_started = Instant::now();
        if planned > 0 {
            self.bake_stream_jobs(&jobs)?;
        }
        let bake_ms = bake_started.elapsed().as_secs_f64() * 1000.0;
        let pending = self.stream.as_ref().expect("stream").pending_bricks();
        let published = if self.stream.as_ref().expect("stream").ready_to_publish() {
            let published = self.publish_stream()?;
            let update_ms = self
                .stream_update_started
                .take()
                .map(|started| started.elapsed().as_secs_f64() * 1000.0)
                .unwrap_or(0.0);
            if std::env::var_os("SDF_STREAM_LOG").is_some() {
                eprintln!(
                    "stream: published {} level grids · {} retired · update {:.0} ms",
                    published.dirty_count(),
                    published.retired,
                    update_ms
                );
            }
            Some(published)
        } else {
            None
        };
        Ok(StreamStep {
            started,
            planned,
            baked: planned,
            published,
            pending,
            stream: self.stream.as_ref().expect("stream").stats(),
            recenter_ms,
            plan_ms,
            bake_ms,
            focus_lag: (eye - self.plan.clipmap.focus()).length(),
        })
    }

    /// Bake dirty edge bricks into their existing atlas slots.
    ///
    /// One dispatch per level batch, then an 8³ buffer-to-texture copy per
    /// brick. The copy is what lets reused bricks stay put: only the entering
    /// band touches the atlas.
    fn bake_stream_jobs(&mut self, jobs: &[StreamJob]) -> Result<(), String> {
        let pending_origins: Vec<Vec3> = {
            let clipmap = self
                .stream
                .as_ref()
                .and_then(|stream| stream.pending_clipmap())
                .ok_or_else(|| "streaming bake without a pending clipmap".to_string())?;
            clipmap
                .levels()
                .iter()
                .map(|level| level.origin())
                .collect()
        };
        let started = Instant::now();
        let mut by_level: BTreeMap<u32, Vec<&StreamJob>> = BTreeMap::new();
        for job in jobs {
            by_level.entry(job.level).or_default().push(job);
        }

        for (level_index, level_jobs) in by_level {
            let level = self
                .plan
                .clipmap
                .level(level_index)
                .ok_or_else(|| format!("clipmap has no level {level_index}"))?;
            let grid = level.grid();
            let origin = pending_origins
                .get(level_index as usize)
                .copied()
                .ok_or_else(|| format!("clipmap has no pending level {level_index}"))?;

            self.bake_jobs_in_domain(level_index, origin, level.extent(), grid, &level_jobs)?;
        }

        self.stats.bake_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    fn bake_jobs_in_domain(
        &mut self,
        level_index: u32,
        origin: Vec3,
        extent: f64,
        grid: u32,
        level_jobs: &[&StreamJob],
    ) -> Result<(), String> {
        self.bake_cells_repurposed |= !level_jobs.is_empty();
        for chunk in level_jobs.chunks(STREAM_JOBS) {
            // Four words per job in the level's cell buffer, and the
            // references in the instruction arena past the edit tapes.
            let mut job_words: Vec<u32> = Vec::with_capacity(chunk.len() * 4);
            let mut refs: Vec<u32> = Vec::new();
            for job in chunk {
                // `stream_ref_base` is a word offset; the shader indexes
                // references, two words each.
                let first = (self.stream_ref_base / 2 + refs.len() / 2) as u32;
                for &id in &job.active {
                    let opk = self
                        .edit_opk
                        .get(id as usize)
                        .copied()
                        .ok_or_else(|| format!("edit {id} is outside the clipmap corpus"))?;
                    refs.push(id);
                    refs.push(opk);
                }
                job_words.push(job.slot);
                job_words.push(job.cell);
                job_words.push(first);
                job_words.push(job.active.len() as u32);
            }
            if refs.len() > STREAM_REFS {
                return Err(format!(
                    "streaming bake needs {} reference words, the buffer holds {STREAM_REFS}",
                    refs.len()
                ));
            }
            self.queue.write_buffer(
                &self._cells[level_index as usize],
                0,
                bytemuck::cast_slice(&job_words),
            );
            self.queue.write_buffer(
                &self._instrs,
                (self.stream_ref_base * size_of::<u32>()) as u64,
                bytemuck::cast_slice(&refs),
            );

            let params = BakeParams {
                grid_min: [origin.x as f32, origin.y as f32, origin.z as f32, 1.0],
                grid_extent: [extent as f32, extent as f32, extent as f32, 0.0],
                grid_info: [grid, self.info_slots as u32, 0, self.atlas_side],
                // 3 = streaming jobs; [first, end) is the job range and
                // `.w` is the edit-info offset in `_info`.
                bake_info: [3, 0, chunk.len() as u32, self.info_slots as u32],
            };
            self.queue.write_buffer(
                &self.bake_params[level_index as usize],
                0,
                bytemuck::bytes_of(&params),
            );

            // One submit per chunk: the job/ref buffers are reused by the
            // next chunk, so the writes and this dispatch must be ordered.
            // Only the dirty 8³ brick regions are copied into the atlas;
            // a full 128 MiB blit costs ~1.5× more per update.
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sdf-clipmap-stream-bake"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sdf-clipmap-stream-bake-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.bake_pipeline);
                pass.set_bind_group(0, &self.bake_bind_groups[level_index as usize], &[]);
                let count = chunk.len() as u32;
                pass.dispatch_workgroups(count.min(65535), count.div_ceil(65535), 1);
            }
            let per_axis = self.atlas_side / 8;
            let side = self.atlas_side;
            for job in chunk {
                let x = (job.slot % per_axis) * 8;
                let y = ((job.slot / per_axis) % per_axis) * 8;
                let z = (job.slot / (per_axis * per_axis)) * 8;
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.atlas_staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: u64::from(x)
                                + u64::from(side) * (u64::from(y) + u64::from(side) * u64::from(z)),
                            bytes_per_row: Some(side),
                            rows_per_image: Some(side),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.atlas,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: 8,
                        height: 8,
                        depth_or_array_layers: 8,
                    },
                );
            }

            self.queue.submit(Some(encoder.finish()));
        }
        Ok(())
    }

    /// Swap the stream's pending window in, upload its pointer grids, and update
    /// the focus-relative level descriptors the tracer reads.
    fn publish_stream(&mut self) -> Result<PublishStats, String> {
        let published = self
            .stream
            .as_mut()
            .ok_or_else(|| "clipmap renderer is not streaming".to_string())?
            .publish()
            .map_err(|error| format!("clipmap publish: {error}"))?;

        let grid = self
            .plan
            .clipmap
            .level(0)
            .map(|level| level.grid())
            .unwrap_or(sdf_core::BRICK_GRID);
        {
            let stream = self.stream.as_ref().expect("stream");
            for &level in &published.dirty_levels {
                let Some(cells) = stream.published_cells(level as usize) else {
                    continue;
                };
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self._maps,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: level * grid,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(cells),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(grid * 4),
                        rows_per_image: Some(grid),
                    },
                    wgpu::Extent3d {
                        width: grid,
                        height: grid,
                        depth_or_array_layers: grid,
                    },
                );
                // Refresh this level's 4³-block occupancy summary too.
                let blocks = grid / OCCUPANCY_BLOCK as u32;
                let words = occupancy_of(cells, grid as usize);
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.occupancy,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: level * blocks,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(&words),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(blocks * 4),
                        rows_per_image: Some(blocks),
                    },
                    wgpu::Extent3d {
                        width: blocks,
                        height: blocks,
                        depth_or_array_layers: blocks,
                    },
                );
            }
        }

        self.plan.clipmap = self.stream.as_ref().expect("stream").clipmap().clone();
        self.upload_level_descs()?;
        self.refresh_stream_stats();
        Ok(published)
    }

    fn upload_level_descs(&mut self) -> Result<(), String> {
        let focus = self.plan.clipmap.focus();
        let grid = self
            .plan
            .clipmap
            .level(0)
            .map(|level| level.grid())
            .unwrap_or(sdf_core::BRICK_GRID);
        let mut level_descs = Vec::with_capacity(self.plan.clipmap.levels().len());
        for level in self.plan.clipmap.levels() {
            let origin = level.origin() - focus;
            level_descs.push(GpuLevelDesc {
                origin_extent: [
                    origin.x as f32,
                    origin.y as f32,
                    origin.z as f32,
                    level.extent() as f32,
                ],
                cell: [
                    level.brick_size() as f32,
                    level.cell_size() as f32,
                    level.brick_size() as f32,
                    0.0,
                ],
                info: [level.level() * grid, level.level(), grid, 0],
            });
        }
        self.queue
            .write_buffer(&self._levels, 0, bytemuck::cast_slice(&level_descs));
        Ok(())
    }

    fn refresh_stream_stats(&mut self) {
        let Some(stream) = self.stream.as_ref() else {
            return;
        };
        self.stats.total_slots = stream.resident_total() + self.detail_slots;
        self.stats.level_slots = (0..stream.level_count())
            .map(|level| stream.resident_count(level))
            .collect();
        self.stats.plan_ms = 0.0;
    }

    /// Bake every level into the staging atlas and publish it once.
    ///
    /// This is the static Phase 6 path. A streaming renderer has overwritten its
    /// cell buffers with job words, so a full build from it would address the
    /// wrong bricks; build a new renderer instead.
    pub fn build(&mut self) -> Result<(), String> {
        if self.stream.is_some() || self.bake_cells_repurposed {
            return Err(
                "cannot full-build after incremental/detail baking; create a new renderer"
                    .to_string(),
            );
        }
        let started = Instant::now();
        for (level_index, level_plan) in self.plan.levels.iter().enumerate() {
            let level = self.plan.clipmap.level(level_index as u32).expect("level");
            let domain = level.domain().map_err(|error| error.to_string())?;
            let base = self.plan.slot_base[level_index];
            let count = level_plan.slots() as u32;
            let grid = level.grid();
            let params = BakeParams {
                grid_min: [
                    domain.origin().x as f32,
                    domain.origin().y as f32,
                    domain.origin().z as f32,
                    1.0,
                ],
                grid_extent: [
                    domain.side() as f32,
                    domain.side() as f32,
                    domain.side() as f32,
                    0.0,
                ],
                grid_info: [grid, self.plan.total_slots as u32, 0, self.atlas_side],
                // 1 = active edit lists; [base, base + count) is this level's
                // global slot range.
                bake_info: [1, base, base + count, 0],
            };
            self.queue.write_buffer(
                &self.bake_params[level_index],
                0,
                bytemuck::bytes_of(&params),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-bake"),
            });
        for (level_index, level_plan) in self.plan.levels.iter().enumerate() {
            let count = level_plan.slots() as u32;
            if count == 0 {
                continue;
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-clipmap-bake-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bake_pipeline);
            pass.set_bind_group(0, &self.bake_bind_groups[level_index], &[]);
            pass.dispatch_workgroups(count.min(65535), count.div_ceil(65535), 1);
        }
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.atlas_staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.atlas_side),
                    rows_per_image: Some(self.atlas_side),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.atlas_side,
                height: self.atlas_side,
                depth_or_array_layers: self.atlas_side,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        self.wait()?;
        self.stats.bake_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Record the plan time the caller measured (planning happens before `new`).
    pub fn set_plan_ms(&mut self, plan_ms: f64) {
        self.stats.plan_ms = plan_ms;
    }

    pub fn stats(&self) -> ClipmapStats {
        self.stats.clone()
    }

    pub fn counters(&self) -> Result<ClipmapCounters, String> {
        let bytes_per_row = (self.width * 16 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-counters-readback"),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.copy_texture_to_buffer(&self.counters_texture, &buffer, bytes_per_row)?;
        let data = self.map_buffer(&buffer)?;
        let mut counters = ClipmapCounters {
            pixels: u64::from(self.width) * u64::from(self.height),
            ..Default::default()
        };
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            for x in 0..self.width {
                let i = start + (x * 16) as usize;
                let read = |offset: usize| {
                    u32::from_le_bytes([
                        data[i + offset],
                        data[i + offset + 1],
                        data[i + offset + 2],
                        data[i + offset + 3],
                    ]) as u64
                };
                counters.bricks += read(0);
                counters.segments += read(8);
                counters.coverage_scans += read(12);
            }
        }
        drop(data);
        buffer.unmap();
        Ok(counters)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn texture_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }

    pub fn coverage(&self) -> Coverage {
        self.plan.clipmap.coverage()
    }

    pub fn focus(&self) -> Vec3 {
        self.plan.clipmap.focus()
    }

    pub fn level_slots(&self) -> &[usize] {
        &self.stats.level_slots
    }

    /// Global atlas slot of a level-local brick, if the brick was planned.
    pub fn slot_of(&self, level: u32, coords: (u32, u32, u32)) -> Option<u32> {
        let clip = self.plan.clipmap.level(level)?;
        let cell = clip.brick_index(coords) as usize;
        if let Some(stream) = &self.stream {
            let slot = *stream.published_cells(level as usize)?.get(cell)?;
            return (slot != EMPTY_SLOT).then_some(slot);
        }
        let plan = self.plan.levels.get(level as usize)?;
        let local = *plan.cells.get(cell)?;
        if local == EMPTY_SLOT {
            return None;
        }
        Some(self.plan.slot_base[level as usize] + local)
    }

    /// The world position of a brick lattice sample.
    pub fn sample_position(
        &self,
        level: u32,
        coords: (u32, u32, u32),
        sample: (u32, u32, u32),
    ) -> Option<Vec3> {
        let clip = self.plan.clipmap.level(level)?;
        let brick = clip.brick_aabb(coords)?;
        let h = clip.cell_size();
        Some(
            brick.min
                + Vec3::new(
                    f64::from(sample.0),
                    f64::from(sample.1),
                    f64::from(sample.2),
                ) * h,
        )
    }

    /// Read a brick's eight R8 texels per axis and its metadata.
    ///
    /// This is the readback the bake-value oracle uses: decode the atlas bytes,
    /// the metadata scale, and compare against the CPU teacher at
    /// [`Self::sample_position`].
    pub fn read_brick(&self, slot: u32) -> Result<(Vec<u8>, f32), String> {
        let meta = self.read_meta(slot)?;
        let per_axis = i32::try_from(self.atlas_side / 8).map_err(|_| "atlas too wide")?;
        let s = i32::try_from(slot).map_err(|_| "slot too large")?;
        let x0 = (s % per_axis) * 8;
        let y0 = ((s / per_axis) % per_axis) * 8;
        let z0 = (s / (per_axis * per_axis)) * 8;
        let bytes_per_row = 256u32;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-brick-readback"),
            size: u64::from(bytes_per_row) * 8 * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-brick-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: x0 as u32,
                    y: y0 as u32,
                    z: z0 as u32,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(8),
                },
            },
            wgpu::Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 8,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let mut samples = Vec::with_capacity(512);
        for z in 0..8u32 {
            for y in 0..8u32 {
                let row = (z * 8 + y) as usize * bytes_per_row as usize;
                for x in 0..8u32 {
                    samples.push(data[row + x as usize]);
                }
            }
        }
        drop(data);
        buffer.unmap();
        Ok((samples, meta.1))
    }

    /// Read the packed pointer grids back to the CPU. Test/diagnostic helper:
    /// this is the cell-to-slot table the tracer actually walks.
    pub fn read_maps(&self) -> Result<Vec<u32>, String> {
        let grid = self.plan.clipmap.level(0).expect("level").grid();
        let levels = self.plan.levels.len() as u32;
        let bytes_per_row = 256u32;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-maps-readback"),
            size: u64::from(bytes_per_row) * u64::from(grid) * u64::from(grid * levels),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-maps-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self._maps,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(grid),
                },
            },
            wgpu::Extent3d {
                width: grid,
                height: grid,
                depth_or_array_layers: grid * levels,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let mut words = Vec::with_capacity((grid * grid * grid * levels) as usize);
        for z in 0..grid * levels {
            for y in 0..grid {
                let row = ((z * grid + y) * bytes_per_row) as usize;
                for x in 0..grid {
                    let i = row + x as usize * 4;
                    words.push(u32::from_le_bytes([
                        data[i],
                        data[i + 1],
                        data[i + 2],
                        data[i + 3],
                    ]));
                }
            }
        }
        drop(data);
        buffer.unmap();
        Ok(words)
    }

    /// Metadata for one global slot: `(aabb, scale, flags)`.
    pub fn read_meta(&self, slot: u32) -> Result<(Aabb, f32, u32), String> {
        let size = size_of::<GpuBrickMeta>() as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-meta-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-meta-copy"),
            });
        encoder.copy_buffer_to_buffer(&self.meta, u64::from(slot) * size, &buffer, 0, size);
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_buffer(&buffer)?;
        let min = [
            f32::from_le_bytes([data[0], data[1], data[2], data[3]]) as f64,
            f32::from_le_bytes([data[4], data[5], data[6], data[7]]) as f64,
            f32::from_le_bytes([data[8], data[9], data[10], data[11]]) as f64,
        ];
        let scale = f32::from_le_bytes([data[12], data[13], data[14], data[15]]);
        let max = [
            f32::from_le_bytes([data[16], data[17], data[18], data[19]]) as f64,
            f32::from_le_bytes([data[20], data[21], data[22], data[23]]) as f64,
            f32::from_le_bytes([data[24], data[25], data[26], data[27]]) as f64,
        ];
        let flags = u32::from_le_bytes([data[28], data[29], data[30], data[31]]);
        drop(data);
        buffer.unmap();
        Ok((
            Aabb::new(Vec3::from_array(min), Vec3::from_array(max)),
            scale,
            flags,
        ))
    }

    pub fn render(
        &self,
        camera: &Camera,
        settings: &RenderSettings,
        debug: DebugView,
    ) -> Result<(), String> {
        if settings.width as u32 != self.width || settings.height as u32 != self.height {
            return Err(format!(
                "clipmap renderer is {}x{}, settings are {}x{}",
                self.width, self.height, settings.width, settings.height
            ));
        }
        let focus = self.plan.clipmap.focus();
        let eye = camera.eye - focus;
        let target = camera.target - focus;
        let forward = (target - eye).normalize_or_zero();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let tan_half = (camera.fov_y * 0.5).tan();
        let aspect = self.width as f64 / self.height as f64;
        let light = Vec3::new(-0.35, 0.8, 0.45).normalize();
        // The stack is a radius around the focus, but the eye may sit outside
        // it (compact scenes focus on their own bounds). Let rays reach the far
        // side of the stack from the eye, then cap by the caller's distance.
        let reach = (camera.eye - focus).length() + self.plan.clipmap.draw_distance();
        let max_distance = settings.max_distance.min(reach).max(1.0);
        let params = ClipTraceParams {
            eye: [eye.x as f32, eye.y as f32, eye.z as f32, 1.0],
            forward: [forward.x as f32, forward.y as f32, forward.z as f32, 0.0],
            right: [right.x as f32, right.y as f32, right.z as f32, 0.0],
            up: [up.x as f32, up.y as f32, up.z as f32, 0.0],
            light: [light.x as f32, light.y as f32, light.z as f32, 0.0],
            resolution: [self.width, self.height, debug.as_u32(), settings.max_steps],
            misc: [
                tan_half as f32,
                aspect as f32,
                settings.epsilon as f32,
                max_distance as f32,
            ],
            atlas_info: [
                self.atlas_side,
                self.atlas_side / 8,
                self.plan.levels.len() as u32,
                u32::from(self.plan.clipmap.coverage() == Coverage::Ring),
            ],
            step_scale: [self.step_scale, 0.0, 0.0, 0.0],
            focus: [focus.x as f32, focus.y as f32, focus.z as f32, 0.0],
            detail: [
                self.detail_brick as f32,
                (self.detail_brick / 7.0) as f32,
                self.detail_nodes as f32,
                0.0,
            ],
        };
        self.queue
            .write_buffer(&self.trace_params, 0, bytemuck::bytes_of(&params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-trace"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf-clipmap-trace-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.trace_pipeline);
            pass.set_bind_group(0, &self.trace_bind_group, &[]);
            pass.dispatch_workgroups(
                self.width.div_ceil(TRACE_WORKGROUP.0),
                self.height.div_ceil(TRACE_WORKGROUP.1),
                1,
            );
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    pub fn read_frame(&self) -> Result<GpuFrame, String> {
        Ok(GpuFrame {
            image: self.read_rgb()?,
            gbuffer: self.read_gbuffer()?,
        })
    }

    fn read_rgb(&self) -> Result<Image, String> {
        let bytes_per_row = (self.width * 4 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-rgb-readback"),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.copy_texture_to_buffer(&self.output_texture, &buffer, bytes_per_row)?;
        let data = self.map_buffer(&buffer)?;
        let mut pixels = Vec::with_capacity((self.width * self.height * 3) as usize);
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            for x in 0..self.width {
                let i = start + (x * 4) as usize;
                pixels.push(data[i]);
                pixels.push(data[i + 1]);
                pixels.push(data[i + 2]);
            }
        }
        drop(data);
        buffer.unmap();
        let mut image = Image::new(self.width as usize, self.height as usize);
        image.pixels = pixels;
        Ok(image)
    }

    fn read_gbuffer(&self) -> Result<GBuffer, String> {
        let depth_hit = self.read_rgba32f(&self.depth_texture, "sdf-clipmap-depth")?;
        let normal = self.read_rgba32f(&self.normal_texture, "sdf-clipmap-normal")?;
        let mut gbuffer = GBuffer::new(self.width as usize, self.height as usize);
        for i in 0..gbuffer.pixel_count() {
            let d = depth_hit[i];
            gbuffer.depth[i] = d[0];
            gbuffer.hit[i] = u8::from(d[1] > 0.5);
            gbuffer.steps[i] = d[2].max(0.0) as u32;
            gbuffer.sdf[i] = d[3];
            let n = normal[i];
            gbuffer.normal[i] = [n[0], n[1], n[2]];
        }
        Ok(gbuffer)
    }

    fn read_rgba32f(&self, texture: &wgpu::Texture, label: &str) -> Result<Vec<[f32; 4]>, String> {
        let bytes_per_row = (self.width * 16 + 255) & !255;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(bytes_per_row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.copy_texture_to_buffer(texture, &buffer, bytes_per_row)?;
        let data = self.map_buffer(&buffer)?;
        let mut out = Vec::with_capacity((self.width * self.height) as usize);
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            for x in 0..self.width {
                let i = start + (x * 16) as usize;
                let f = |offset: usize| {
                    f32::from_le_bytes([
                        data[i + offset],
                        data[i + offset + 1],
                        data[i + offset + 2],
                        data[i + offset + 3],
                    ])
                };
                out.push([f(0), f(4), f(8), f(12)]);
            }
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }

    fn copy_texture_to_buffer(
        &self,
        texture: &wgpu::Texture,
        buffer: &wgpu::Buffer,
        bytes_per_row: u32,
    ) -> Result<(), String> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdf-clipmap-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    fn map_buffer<'a>(&self, buffer: &'a wgpu::Buffer) -> Result<wgpu::BufferView<'a>, String> {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.wait()?;
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(format!("readback map failed: {e:?}")),
            Err(e) => return Err(format!("readback channel failed: {e}")),
        }
        Ok(slice.get_mapped_range())
    }

    fn wait(&self) -> Result<(), String> {
        self.device
            .poll(wgpu::PollType::Wait)
            .map(|_| ())
            .map_err(|e| format!("clipmap poll failed: {e:?}"))
    }
}

/// One word per 4³ block of bricks: 1 when any cell in the block is occupied.
///
/// The tracer uses this to skip an empty block with one texture load instead of
/// walking up to 64 pointer-grid cells.
fn occupancy_of(cells: &[u32], grid: usize) -> Vec<u32> {
    let blocks = grid / OCCUPANCY_BLOCK;
    let mut words = vec![0u32; blocks * blocks * blocks];
    for z in 0..grid {
        for y in 0..grid {
            let row = grid * (y + grid * z);
            for x in 0..grid {
                if cells[row + x] == EMPTY_SLOT {
                    continue;
                }
                let block = (x / OCCUPANCY_BLOCK)
                    + blocks * ((y / OCCUPANCY_BLOCK) + blocks * (z / OCCUPANCY_BLOCK));
                words[block] = 1;
            }
        }
    }
    words
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: if read_only {
                wgpu::BufferBindingType::Storage { read_only: true }
            } else {
                wgpu::BufferBindingType::Storage { read_only: false }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_texture_entry_2d(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampled_texture_entry_3d(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn sampled_texture_entry_3d_uint(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}
