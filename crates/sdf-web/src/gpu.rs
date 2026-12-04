//! WebGPU boot and the final blit to the canvas.
//!
//! The renderer writes a fixed-size `Rgba8Unorm` texture. A two-triangle pass
//! samples it into the swap chain, letterboxing to keep the output aspect. The
//! renderer's own resolution is independent of the canvas so timings stay
//! comparable when the window changes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use web_sys::HtmlCanvasElement;

/// Sample the portion of the engine's `Rgba8Unorm` output written this frame.
const PRESENT_WGSL: &str = r#"
struct Params {
    scale: vec2f,
    source_crop: vec2f,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var source_sampler: sampler;

struct VsOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VsOut {
    // Two triangles covering exactly the letterboxed target rectangle. Scaling
    // an oversized full-screen triangle instead would still cover part of the
    // empty margin: those fragments clamp to the source edge and smear the last
    // row/column across the letterbox.
    var positions = array<vec2f, 6>(
        vec2f(-1.0, -1.0),
        vec2f(1.0, -1.0),
        vec2f(-1.0, 1.0),
        vec2f(-1.0, 1.0),
        vec2f(1.0, -1.0),
        vec2f(1.0, 1.0),
    );
    let p = positions[index];
    var out: VsOut;
    out.position = vec4f(p * params.scale, 0.0, 1.0);
    // Texture row 0 is the top of the rendered image; WebGPU clip space y is up.
    out.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let half_texel = 0.5 / vec2f(textureDimensions(source));
    let uv = clamp(in.uv * params.source_crop, half_texel, params.source_crop - half_texel);
    return textureSample(source, source_sampler, uv);
}
"#;

pub struct Gpu {
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    pub adapter_name: String,
    present: Presenter,
}

/// Mark the end of an optional stream batch with a mappable queue operation.
/// The foreground never waits on it. A busy or failed marker gates extra work.
pub struct StreamFence {
    marker: QueueMarker,
}

impl StreamFence {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            marker: QueueMarker::new(device, "sdf-between-frames-fence"),
        }
    }

    pub fn ready(&self) -> bool {
        self.marker.ready()
    }

    pub fn mark(&self, gpu: &Gpu) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.marker.encode(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        self.marker.map(false);
    }
}

struct QueueMarker {
    marker: wgpu::Buffer,
    ready: Arc<AtomicBool>,
}

impl QueueMarker {
    fn new(device: &wgpu::Device, label: &str) -> Self {
        Self {
            marker: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            ready: Arc::new(AtomicBool::new(true)),
        }
    }

    fn ready(&self) -> bool {
        self.ready.load(Ordering::Relaxed)
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.ready.store(false, Ordering::Relaxed);
        encoder.clear_buffer(&self.marker, 0, None);
    }

    fn map(&self, release_on_error: bool) {
        let marker = self.marker.clone();
        let ready = self.ready.clone();
        self.marker
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if result.is_ok() {
                    marker.unmap();
                }
                if result.is_ok() || release_on_error {
                    ready.store(true, Ordering::Relaxed);
                }
            });
    }
}

impl Gpu {
    /// Boot WebGPU against `canvas`.
    ///
    /// Returns a readable string for the overlay when the browser has no
    /// adapter: WebGPU can be unavailable because of the browser, a flag, or a
    /// managed/remote GPU process, and a blank canvas would be a worse answer.
    pub async fn new(
        canvas: &'static HtmlCanvasElement,
        measure_gpu: bool,
        limit_frame_queue: bool,
        normal_atlas_bytes: u64,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..Default::default()
        });
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|error| format!("could not create a canvas surface: {error}"))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .map_err(|error| {
                format!(
                    "no WebGPU adapter ({error}). Use Chrome or Edge 113+, Safari 18+, \
                     or Firefox Nightly with WebGPU enabled."
                )
            })?;
        let info = adapter.get_info();
        let timestamp_features = if measure_gpu {
            adapter.features() & wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        let mut required_limits = wgpu::Limits::default();
        // Chrome may use an atlas-sized staging buffer to initialize a 3D texture.
        required_limits.max_buffer_size = required_limits
            .max_buffer_size
            .max(normal_atlas_bytes.min(adapter.limits().max_buffer_size));
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("sdf-web-device"),
                required_features: timestamp_features,
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|error| format!("could not create a WebGPU device: {error}"))?;

        device.on_uncaptured_error(Box::new(|error| {
            log::error!("wgpu uncaptured error: {error}");
        }));
        let capabilities = surface.get_capabilities(&adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(|format| !format.is_srgb())
            .unwrap_or_else(|| capabilities.formats[0]);
        let (width, height) = canvas_size(canvas);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: capabilities.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let present = Presenter::new(&device, format, limit_frame_queue);
        log::info!(
            "WebGPU adapter: {} ({:?}), surface {:?} {width}x{height}",
            info.name,
            info.backend,
            format
        );
        Ok(Self {
            surface,
            device,
            queue,
            config,
            adapter_name: info.name,
            present,
        })
    }

    /// Match the swap chain to the canvas' physical size.
    ///
    /// Called every frame; a no-op unless layout changed.
    pub fn resize_to_canvas(&mut self, canvas: &HtmlCanvasElement) {
        let (width, height) = canvas_size(canvas);
        if width == self.config.width && height == self.config.height {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    /// Point the blit at a freshly built renderer texture.
    pub fn set_source(&mut self, view: &wgpu::TextureView) {
        self.present.set_source(&self.device, view);
    }

    pub fn can_present(&self) -> bool {
        self.present
            .frame_markers
            .as_ref()
            .is_none_or(|markers| markers.iter().any(QueueMarker::ready))
    }

    /// Blit the last rendered image to the canvas.
    pub fn present(
        &mut self,
        source_size: (u32, u32),
        trace_size: (u32, u32),
        fill_viewport: bool,
    ) -> Result<(), String> {
        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                self.surface
                    .get_current_texture()
                    .map_err(|error| format!("surface acquisition failed: {error}"))?
            }
            Err(error) => return Err(format!("surface acquisition failed: {error}")),
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let aspect = Aspect {
            source: source_size,
            target: (self.config.width, self.config.height),
        };
        let crop = [
            trace_size.0 as f32 / source_size.0 as f32,
            trace_size.1 as f32 / source_size.1 as f32,
        ];
        let scale = if fill_viewport {
            [1.0, 1.0]
        } else {
            aspect.scale()
        };
        self.present
            .draw(&self.device, &self.queue, &view, scale, crop);
        frame.present();
        Ok(())
    }
}

fn canvas_size(canvas: &HtmlCanvasElement) -> (u32, u32) {
    let dpr = web_sys::window()
        .map(|window| window.device_pixel_ratio())
        .unwrap_or(1.0)
        .clamp(1.0, 2.0);
    let css_width = canvas.client_width().max(1) as f64;
    let css_height = canvas.client_height().max(1) as f64;
    let width = ((css_width * dpr).round() as u32).clamp(1, 8192);
    let height = ((css_height * dpr).round() as u32).clamp(1, 8192);
    if canvas.width() != width {
        canvas.set_width(width);
    }
    if canvas.height() != height {
        canvas.set_height(height);
    }
    (width, height)
}

struct Aspect {
    source: (u32, u32),
    target: (u32, u32),
}

impl Aspect {
    /// Letterbox scale in clip space, preserving the renderer's aspect.
    fn scale(&self) -> [f32; 2] {
        let source_aspect = self.source.0.max(1) as f32 / self.source.1.max(1) as f32;
        let target_aspect = self.target.0.max(1) as f32 / self.target.1.max(1) as f32;
        if target_aspect > source_aspect {
            [source_aspect / target_aspect, 1.0]
        } else {
            [1.0, target_aspect / source_aspect]
        }
    }
}

struct Presenter {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    bind_group: Option<wgpu::BindGroup>,
    frame_markers: Option<[QueueMarker; 2]>,
}

impl Presenter {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat, limit_frame_queue: bool) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf-web-present"),
            source: wgpu::ShaderSource::Wgsl(PRESENT_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf-web-present-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sdf-web-present-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sdf-web-present-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-web-present-uniform"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sdf-web-present-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        Self {
            pipeline,
            uniform,
            layout,
            sampler,
            bind_group: None,
            // Permit overlap with the previous frame while bounding the queue
            // when tracing is slower than the browser's frame timer.
            frame_markers: limit_frame_queue
                .then(|| std::array::from_fn(|_| QueueMarker::new(device, "sdf-web-frame-fence"))),
        }
    }

    fn set_source(&mut self, device: &wgpu::Device, view: &wgpu::TextureView) {
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf-web-present-bind-group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        }));
    }

    fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        scale: [f32; 2],
        crop: [f32; 2],
    ) {
        let Some(bind_group) = self.bind_group.as_ref() else {
            log::error!("present: no source texture bound");
            return;
        };
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::cast_slice(&[scale[0], scale[1], crop[0], crop[1]]),
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdf-web-present-encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sdf-web-present-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..6, 0..1);
        }
        let marker = self.frame_markers.as_ref().map(|markers| {
            markers
                .iter()
                .find(|marker| marker.ready())
                .expect("presentation requires an available frame slot")
        });
        if let Some(marker) = marker {
            marker.encode(&mut encoder);
        }
        queue.submit(Some(encoder.finish()));
        if let Some(marker) = marker {
            marker.map(true);
        }
    }
}
