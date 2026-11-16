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

use std::mem::size_of;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use sdf_core::brickmap::EMPTY_SLOT;
use sdf_core::clipmap::{ClipmapPlan, Coverage};
use sdf_core::{Aabb, Camera, EditIndex, EditList, GBuffer, Image, RenderSettings, Vec3};

use crate::brickmap::BakeParams;
use crate::clipmap_bake::ClipmapBake;
use crate::{DebugView, GpuFrame, create_gbuffer_texture, create_texture};

const ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const TRACE_WORKGROUP: (u32, u32) = (8, 8);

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
    _levels: wgpu::Buffer,
    meta: wgpu::Buffer,
    atlas: wgpu::Texture,
    atlas_staging: wgpu::Buffer,
    _maps: wgpu::Texture,
    counters_texture: wgpu::Texture,
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    normal_texture: wgpu::Texture,
    plan: ClipmapPlan,
    atlas_side: u32,
    width: u32,
    height: u32,
    step_scale: f32,
    stats: ClipmapStats,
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
        if config.width == 0 || config.height == 0 {
            return Err("clipmap output size must be non-zero".to_string());
        }
        if config.atlas_side == 0 || config.atlas_side % 8 != 0 {
            return Err("clipmap atlas side must be a non-zero multiple of 8".to_string());
        }
        if plan.total_slots > config.atlas_capacity() {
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
            include_str!("brickmap_bake.wgsl")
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

        let meta_count = plan.total_slots.max(1);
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
        let instrs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-clipmap-instrs"),
            size: (bake.instrs.len() * size_of::<u32>()) as u64,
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
            let cells_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdf-clipmap-cells"),
                size: (cells.len() * size_of::<u32>()) as u64,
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
        let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_view = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let trace_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-clipmap-trace-bindings"),
            layout: &trace_layout,
            entries: &[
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
            ],
        });

        let level_slots = plan.level_slots();
        let staging_bytes = atlas_bytes;
        let persistent_bytes = atlas_bytes
            + staging_bytes
            + (meta_count * size_of::<GpuBrickMeta>()) as u64
            + (bake.instrs.len() * size_of::<u32>()) as u64
            + (bake.consts.len() * size_of::<f32>()) as u64
            + (bake.info.len() * size_of::<crate::GpuTapeInfo>()) as u64
            + (level_descs.len() * size_of::<GpuLevelDesc>()) as u64
            + (map_words.len() * size_of::<u32>()) as u64;

        let stats = ClipmapStats {
            levels: plan.levels.len(),
            level_slots,
            total_slots: plan.total_slots,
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
            _levels: levels,
            meta,
            atlas,
            atlas_staging,
            _maps: maps,
            counters_texture,
            output_texture,
            output_view,
            depth_texture,
            normal_texture,
            plan,
            atlas_side: atlas_width,
            width: config.width,
            height: config.height,
            step_scale: config.step_scale,
            stats,
        })
    }

    /// Bake every level into the staging atlas and publish it once.
    pub fn build(&mut self) -> Result<(), String> {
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
        let plan = self.plan.levels.get(level as usize)?;
        let clip = self.plan.clipmap.level(level)?;
        let cell = clip.brick_index(coords) as usize;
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
