//! Phase 0 native shell: wgpu surface, egui controls, and a CPU-rendered image.
//!
//! The renderer is still the CPU reference. The point of this crate is to prove
//! the window/GPU/UI stack before the WGSL teacher arrives in Phase 1.
//!
//! The `Save UI snapshot` feature captures the egui frame for documentation. It is
//! NOT a verification capture: verification renders raw scene/G-buffer output with
//! no UI, via `sdf-cli` (Phase 0) or an offscreen GPU readback (Phase 1+).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use egui_wgpu::ScreenDescriptor;
use sdf_core::{Camera, Preset, RenderSettings, Vec3, compile, render};
use sdf_gpu::{DebugView, GpuTeacher};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Cpu,
    Gpu,
}

impl Backend {
    const ALL: [Self; 2] = [Self::Cpu, Self::Gpu];

    fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU reference",
            Self::Gpu => "GPU teacher",
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}

#[derive(Default)]
struct App {
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title("SDF Phase 0 — CPU reference")
            .with_inner_size(LogicalSize::new(1040.0, 800.0));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => {
                window.focus_window();
                Arc::new(window)
            }
            Err(e) => {
                eprintln!("failed to create window: {e}");
                event_loop.exit();
                return;
            }
        };
        match State::new(window) {
            Ok(state) => self.state = Some(state),
            Err(e) => {
                eprintln!("failed to initialize: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        if matches!(&event, WindowEvent::CloseRequested) {
            event_loop.exit();
            return;
        }
        if let WindowEvent::KeyboardInput {
            event:
                KeyEvent {
                    physical_key: PhysicalKey::Code(KeyCode::Escape),
                    state: ElementState::Pressed,
                    ..
                },
            ..
        } = &event
        {
            event_loop.exit();
            return;
        }
        if let WindowEvent::KeyboardInput {
            event:
                KeyEvent {
                    physical_key: PhysicalKey::Code(KeyCode::KeyS),
                    state: ElementState::Pressed,
                    repeat: false,
                    ..
                },
            ..
        } = &event
        {
            state.capture_requested = true;
            state.window.request_redraw();
            return;
        }

        let response = state
            .egui_state
            .on_window_event(state.window.as_ref(), &event);
        if response.repaint {
            state.window.request_redraw();
        }
        if response.consumed {
            return;
        }

        match event {
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    state.config.width = size.width;
                    state.config.height = size.height;
                    state.surface.configure(&state.device, &state.config);
                }
            }
            WindowEvent::RedrawRequested => match state.render_frame() {
                Ok(()) => {}
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                    state.reconfigure();
                    state.window.request_redraw();
                }
                Err(wgpu::SurfaceError::OutOfMemory) => {
                    eprintln!("surface out of memory");
                    event_loop.exit();
                }
                Err(e) => log::error!("surface error: {e:?}"),
            },
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            // Repaint only when egui asks for it; a static image should not spin.
            if state.egui_ctx.has_requested_repaint() {
                state.window.request_redraw();
            }
        }
    }
}

struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    texture: Option<egui::TextureHandle>,
    gpu: Option<GpuTeacher>,
    gpu_texture_id: Option<egui::TextureId>,
    backend: Backend,
    debug: DebugView,
    scene_dirty: bool,
    preset: Preset,
    yaw: f32,
    pitch: f32,
    distance: f32,
    render_requested: bool,
    capture_requested: bool,
    snapshot_path: PathBuf,
    frame_index: u64,
    status: String,
    /// Last measured renderer time and a rolling average for the HUD.
    last_render_ms: f64,
    avg_render_ms: f64,
    render_samples: u64,
}

/// Documentation/UI snapshot of the egui frame. Verification captures are UI-free
/// and come from the headless renderer, not this path.
struct Capture {
    /// Kept alive until the copy command has been submitted.
    _texture: wgpu::Texture,
    buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    bytes_per_row: u32,
}

impl State {
    fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("create_surface: {e}"))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .map_err(|e| format!("request_adapter: {e:?}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdf-app"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("request_device: {e:?}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "surface has no formats".to_string())?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Opaque),
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        let snapshot_path = std::env::var_os("SDF_SNAPSHOT_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("artifacts/app_snapshot.ppm"));
        let capture_requested = std::env::var_os("SDF_SNAPSHOT_ON_START").is_some();

        let mut state = Self {
            window,
            surface,
            device,
            queue,
            config,
            egui_ctx,
            egui_state,
            egui_renderer,
            texture: None,
            gpu: None,
            gpu_texture_id: None,
            backend: Backend::Gpu,
            debug: DebugView::Shaded,
            scene_dirty: true,
            preset: Preset::Csg,
            yaw: 0.62,
            pitch: 0.32,
            distance: 4.6,
            render_requested: false,
            capture_requested,
            snapshot_path,
            frame_index: 0,
            status: "rendering…".to_string(),
            last_render_ms: 0.0,
            avg_render_ms: 0.0,
            render_samples: 0,
        };
        state.render_now();
        state.init_gpu();
        Ok(state)
    }

    fn init_gpu(&mut self) {
        let scene = self.preset.build();
        let tape = match compile(&scene) {
            Ok(tape) => tape,
            Err(e) => {
                self.backend = Backend::Cpu;
                self.status = format!("GPU teacher unavailable: {e}");
                return;
            }
        };
        let step_scale = 1.0 / scene.lipschitz().max(1.0);
        match GpuTeacher::new(
            &self.device,
            &self.queue,
            &tape,
            1280,
            720,
            step_scale as f32,
        ) {
            Ok(gpu) => {
                let id = self.egui_renderer.register_native_texture(
                    &self.device,
                    gpu.texture_view(),
                    wgpu::FilterMode::Linear,
                );
                self.gpu = Some(gpu);
                self.gpu_texture_id = Some(id);
                self.backend = Backend::Gpu;
                self.scene_dirty = false;
                self.status = format!(
                    "GPU teacher · 1280×720 · {} tape instructions",
                    tape.instruction_count()
                );
            }
            Err(e) => {
                self.gpu = None;
                self.gpu_texture_id = None;
                self.backend = Backend::Cpu;
                self.status = format!("GPU teacher unavailable: {e}");
            }
        }
    }

    fn camera(&self) -> Camera {
        let pitch = self.pitch as f64;
        let yaw = self.yaw as f64;
        let distance = self.distance as f64;
        let eye = Vec3::new(
            distance * pitch.cos() * yaw.sin(),
            distance * pitch.sin(),
            distance * pitch.cos() * yaw.cos(),
        );
        Camera::new(eye, Vec3::ZERO, Vec3::Y, 45.0_f64.to_radians())
    }

    fn rebuild_gpu_tape(&mut self) {
        let scene = self.preset.build();
        let tape = match compile(&scene) {
            Ok(tape) => tape,
            Err(e) => {
                self.status = format!("GPU compile failed: {e}");
                return;
            }
        };
        let step_scale = 1.0 / scene.lipschitz().max(1.0);
        if let Some(gpu) = self.gpu.as_mut() {
            if let Err(e) = gpu.set_tape(&tape, step_scale as f32) {
                self.status = format!("GPU tape update failed: {e}");
            }
        }
        self.scene_dirty = false;
    }

    fn render_gpu(&mut self) {
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        let camera = self.camera();
        let settings = RenderSettings {
            width: gpu.width() as usize,
            height: gpu.height() as usize,
            max_steps: 256,
            epsilon: 1e-4,
            max_distance: 100.0,
        };

        let start = Instant::now();
        let result = gpu.render(&camera, &settings, self.debug);
        if let Err(e) = self.device.poll(wgpu::PollType::Wait) {
            self.status = format!("GPU poll failed: {e:?}");
            return;
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        self.record_render_time(elapsed_ms);

        if let Err(e) = result {
            self.status = format!("GPU render failed: {e}");
        }
    }

    fn record_render_time(&mut self, ms: f64) {
        self.last_render_ms = ms;
        self.render_samples += 1;
        let n = self.render_samples as f64;
        self.avg_render_ms += (ms - self.avg_render_ms) / n;
    }

    fn reconfigure(&mut self) {
        let size = self.window.inner_size();
        if size.width > 0 && size.height > 0 {
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn render_now(&mut self) {
        let scene = self.preset.build();
        let camera = self.camera();
        let settings = RenderSettings {
            width: 480,
            height: 360,
            max_steps: 256,
            epsilon: 1e-4,
            max_distance: 100.0,
        };

        let start = Instant::now();
        match render(&scene, &camera, &settings) {
            Ok(result) => {
                let image = egui::ColorImage::from_rgb(
                    [settings.width, settings.height],
                    &result.image.pixels,
                );
                self.texture = Some(self.egui_ctx.load_texture(
                    "sdf-render",
                    image,
                    egui::TextureOptions::LINEAR,
                ));
                let hit_rate = if result.stats.rays == 0 {
                    0.0
                } else {
                    result.stats.hits as f64 / result.stats.rays as f64 * 100.0
                };
                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                self.record_render_time(elapsed_ms);
                self.status = format!(
                    "{} · {}x{} · {:.0} ms · {:.1}% hit · {:.1} steps/ray · {} primitives",
                    self.preset.label(),
                    settings.width,
                    settings.height,
                    elapsed_ms,
                    hit_rate,
                    result.stats.steps as f64 / result.stats.rays.max(1) as f64,
                    scene.primitive_count(),
                );
            }
            Err(e) => self.status = format!("render failed: {e}"),
        }
        self.egui_ctx.request_repaint();
    }

    fn ui(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("controls").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("SDF Phase 1");
                ui.separator();
                egui::ComboBox::from_id_salt("preset")
                    .selected_text(self.preset.label())
                    .show_ui(ui, |ui| {
                        for preset in Preset::ALL {
                            if ui
                                .selectable_value(&mut self.preset, preset, preset.label())
                                .clicked()
                            {
                                self.scene_dirty = true;
                                self.render_requested = true;
                            }
                        }
                    });
                ui.separator();
                egui::ComboBox::from_id_salt("backend")
                    .selected_text(self.backend.label())
                    .show_ui(ui, |ui| {
                        for backend in Backend::ALL {
                            if ui
                                .selectable_value(&mut self.backend, backend, backend.label())
                                .clicked()
                            {
                                self.render_requested = true;
                            }
                        }
                    });
            });

            ui.horizontal(|ui| {
                if self.backend == Backend::Gpu {
                    ui.label("Debug:");
                    egui::ComboBox::from_id_salt("debug")
                        .selected_text(self.debug.label())
                        .show_ui(ui, |ui| {
                            for debug in DebugView::ALL {
                                if ui
                                    .selectable_value(&mut self.debug, debug, debug.label())
                                    .clicked()
                                {
                                    self.render_requested = true;
                                }
                            }
                        });
                    ui.separator();
                }
                if ui.button("Render").clicked() {
                    self.render_requested = true;
                }
                if ui.button("Save UI snapshot").clicked() {
                    self.capture_requested = true;
                }
                if ui.button("Reset camera").clicked() {
                    self.yaw = 0.62;
                    self.pitch = 0.32;
                    self.distance = 4.6;
                    self.render_requested = true;
                }
            });

            ui.horizontal(|ui| {
                let yaw = ui.add(egui::Slider::new(&mut self.yaw, -3.2..=3.2).text("yaw"));
                let pitch = ui.add(egui::Slider::new(&mut self.pitch, -1.35..=1.35).text("pitch"));
                let distance =
                    ui.add(egui::Slider::new(&mut self.distance, 2.0..=12.0).text("distance"));
                if yaw.drag_stopped() || pitch.drag_stopped() || distance.drag_stopped() {
                    self.render_requested = true;
                }
            });

            ui.label(&self.status);
            ui.label("GPU teacher: 1280×720 WGSL tape interpreter. CPU reference: 480×360. S saves a UI snapshot.");
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            let image = match self.backend {
                Backend::Gpu => self.gpu.as_ref().and_then(|gpu| {
                    self.gpu_texture_id
                        .map(|id| (id, egui::vec2(gpu.width() as f32, gpu.height() as f32)))
                }),
                Backend::Cpu => self
                    .texture
                    .as_ref()
                    .map(|texture| (texture.id(), texture.size_vec2())),
            };

            if let Some((id, size)) = image {
                let available = ui.available_size();
                let scale = (available.x / size.x).min(available.y / size.y).max(0.01);
                ui.centered_and_justified(|ui| {
                    ui.image(egui::load::SizedTexture::new(id, size * scale));
                });
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label("Rendering…");
                });
            }
        });

        let (width, height) = match self.backend {
            Backend::Gpu => self
                .gpu
                .as_ref()
                .map(|gpu| (gpu.width(), gpu.height()))
                .unwrap_or((0, 0)),
            Backend::Cpu => (480, 360),
        };
        let fps = if self.avg_render_ms > 0.0 {
            1000.0 / self.avg_render_ms
        } else {
            0.0
        };
        egui::Window::new("Performance HUD")
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                ui.monospace(format!("{} · {}×{}", self.backend.label(), width, height));
                ui.monospace(format!("last  {:>7.2} ms", self.last_render_ms));
                ui.monospace(format!(
                    "avg   {:>7.2} ms  ({:.0} fps, {} samples)",
                    self.avg_render_ms, fps, self.render_samples
                ));
            });
    }

    fn begin_capture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        clipped: &[egui::ClippedPrimitive],
        screen: &ScreenDescriptor,
    ) -> Result<Capture, String> {
        let width = self.config.width;
        let height = self.config.height;
        let bytes_per_row = (width * 4 + 255) & !255;

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("snapshot-color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("snapshot-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.04,
                                g: 0.05,
                                b: 0.08,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                })
                .forget_lifetime();
            self.egui_renderer.render(&mut pass, clipped, screen);
        }

        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snapshot-readback"),
            size: u64::from(bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        Ok(Capture {
            _texture: texture,
            buffer,
            width,
            height,
            bytes_per_row,
        })
    }

    fn finish_capture(&mut self, capture: Capture) {
        let slice = capture.buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        if let Err(e) = self.device.poll(wgpu::PollType::Wait) {
            self.status = format!("snapshot poll failed: {e:?}");
            return;
        }
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                self.status = format!("snapshot map failed: {e:?}");
                return;
            }
            Err(e) => {
                self.status = format!("snapshot channel failed: {e}");
                return;
            }
        }

        let data = slice.get_mapped_range();
        let is_bgra = matches!(
            self.config.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let rgb = readback_to_rgb(
            capture.width,
            capture.height,
            capture.bytes_per_row,
            is_bgra,
            &data,
        );
        drop(data);
        capture.buffer.unmap();

        let mut ppm = Vec::with_capacity(rgb.len() + 32);
        ppm.extend_from_slice(
            format!("P6\n{} {}\n255\n", capture.width, capture.height).as_bytes(),
        );
        ppm.extend_from_slice(&rgb);

        if let Some(parent) = self.snapshot_path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = fs::create_dir_all(parent) {
                    self.status = format!("snapshot mkdir failed: {e}");
                    return;
                }
            }
        }
        match fs::write(&self.snapshot_path, ppm) {
            Ok(()) => {
                self.status = format!("UI snapshot saved: {}", self.snapshot_path.display());
                log::info!("UI snapshot saved: {}", self.snapshot_path.display());
            }
            Err(e) => self.status = format!("snapshot write failed: {e}"),
        }
        self.egui_ctx.request_repaint();
    }

    fn render_frame(&mut self) -> Result<(), wgpu::SurfaceError> {
        let raw_input = self.egui_state.take_egui_input(self.window.as_ref());
        // Clone the context handle so the UI closure can borrow `self` mutably.
        let egui_ctx = self.egui_ctx.clone();
        let full_output = egui_ctx.run(raw_input, |ctx| self.ui(ctx));

        if self.backend == Backend::Gpu {
            if self.gpu.is_none() {
                self.init_gpu();
            }
            if self.backend == Backend::Gpu && self.gpu.is_some() {
                if self.scene_dirty {
                    self.rebuild_gpu_tape();
                }
                self.render_gpu();
            }
        }
        if self.backend == Backend::Cpu && self.render_requested {
            self.render_now();
        }
        self.render_requested = false;

        self.egui_state
            .handle_platform_output(self.window.as_ref(), full_output.platform_output);
        let clipped = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen = ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("egui"),
            });
        let user_cmds = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &clipped,
            &screen,
        );

        // egui needs a couple of frames to settle panel auto-sizing; capturing on
        // frame 0 can clip rows that appear on later frames.
        let can_capture = self.frame_index >= 2;
        let capture = if self.capture_requested && can_capture {
            self.capture_requested = false;
            match self.begin_capture(&mut encoder, &clipped, &screen) {
                Ok(capture) => Some(capture),
                Err(e) => {
                    log::error!("snapshot: {e}");
                    self.status = format!("snapshot failed: {e}");
                    None
                }
            }
        } else {
            None
        };

        let frame = self.surface.get_current_texture()?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.04,
                                g: 0.05,
                                b: 0.08,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                })
                .forget_lifetime();
            self.egui_renderer.render(&mut pass, &clipped, &screen);
        }

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.window.pre_present_notify();
        self.queue.submit(
            user_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        frame.present();

        if let Some(capture) = capture {
            self.finish_capture(capture);
        }
        if self.capture_requested {
            self.egui_ctx.request_repaint();
        }
        self.frame_index = self.frame_index.saturating_add(1);
        Ok(())
    }
}

/// Convert a padded BGRA/RGBA readback buffer to tightly packed RGB.
fn readback_to_rgb(
    width: u32,
    height: u32,
    bytes_per_row: u32,
    bgra: bool,
    data: &[u8],
) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for row in 0..height {
        let row_start = (row * bytes_per_row) as usize;
        for x in 0..width {
            let i = row_start + (x * 4) as usize;
            if bgra {
                rgb.push(data[i + 2]);
                rgb.push(data[i + 1]);
                rgb.push(data[i]);
            } else {
                rgb.push(data[i]);
                rgb.push(data[i + 1]);
                rgb.push(data[i + 2]);
            }
        }
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::readback_to_rgb;

    #[test]
    fn readback_unpads_and_swizzles() {
        let bgra = [
            10, 20, 30, 255, 40, 50, 60, 255, // row 0: B,G,R,A
            70, 80, 90, 255, 100, 110, 120, 255, // row 1
        ];
        assert_eq!(
            readback_to_rgb(2, 2, 8, true, &bgra),
            vec![30, 20, 10, 60, 50, 40, 90, 80, 70, 120, 110, 100]
        );

        let rgba = [1, 2, 3, 255, 4, 5, 6, 255];
        assert_eq!(
            readback_to_rgb(2, 1, 8, false, &rgba),
            vec![1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn readback_respects_row_padding() {
        // 1 pixel per row, 256-byte aligned stride.
        let mut data = vec![0u8; 256 * 2];
        data[0..4].copy_from_slice(&[9, 8, 7, 255]);
        data[256..260].copy_from_slice(&[6, 5, 4, 255]);
        assert_eq!(
            readback_to_rgb(1, 2, 256, true, &data),
            vec![7, 8, 9, 4, 5, 6]
        );
    }
}
