//! Browser viewer for the field-only SDF clipmap.
//!
//! The native `sdf-app` shell owns winit and egui. This crate is the same
//! renderer without a window system: WebGPU through `wgpu`, a DOM HUD, and a
//! requestAnimationFrame loop. It deliberately supports one backend, the
//! product clipmap path; the teacher/brickmap debug backends stay native.
//!
//! Query parameters (also handy for captures):
//!   `scene=large_world|fbm_world|csg|golden:menger|example:...`
//!   `quality=540|720|900|1080`
//!   `pose=hero_eye|hero_air|mid_air|far_eye|edge_out|cave`
//!   `debug=shaded|depth|normal|steps|hit|sdf|level|updates|shadow`
//!   `shadows=0|1`

#![cfg(target_arch = "wasm32")]

mod camera;
mod gpu;
mod input;
mod scenes;

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

use camera::OrbitCamera;
use gpu::Gpu;
use input::Input;
use scenes::SceneId;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, atlas_capacity};
use sdf_core::examples::{
    CAKE_WORLD_CLIPMAP_EXTENT, CAKE_WORLD_FLY_SPEED, CAKE_WORLD_NAME, example_materials,
    example_pose,
};
use sdf_core::player::PlayerPhysics;
use sdf_core::revision::EditSession;
use sdf_core::{Aabb, Camera, Coverage, EditIndex, EditOp, Node, RenderSettings, Vec3};
use sdf_gpu::{
    ClipmapNormalSource, ClipmapRenderConfig, ClipmapRenderer, DebugView, atlas_side_for_limits,
};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{Document, HtmlCanvasElement, HtmlElement, HtmlInputElement, HtmlSelectElement};
use web_time::Instant;

struct Quality {
    short: &'static str,
    label: &'static str,
    width: u32,
    height: u32,
}

const QUALITIES: &[Quality] = &[
    Quality {
        short: "540",
        label: "540p",
        width: 960,
        height: 540,
    },
    Quality {
        short: "720",
        label: "720p",
        width: 1280,
        height: 720,
    },
    Quality {
        short: "900",
        label: "900p",
        width: 1600,
        height: 900,
    },
    Quality {
        short: "1080",
        label: "1080p",
        width: 1920,
        height: 1080,
    },
];

const DEFAULT_QUALITY: usize = 1;
const DEFAULT_STREAM_BUDGET: usize = 512;
const SPRAY_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 30);

#[wasm_bindgen]
pub async fn start() -> Result<(), JsValue> {
    console_error_panic_hook::set_once();
    init_logging();

    let window = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
    let document = window
        .document()
        .ok_or_else(|| JsValue::from_str("no document"))?;
    let canvas: HtmlCanvasElement = document
        .get_element_by_id("view")
        .ok_or_else(|| JsValue::from_str("missing #view canvas"))?
        .dyn_into()
        .map_err(|_| JsValue::from_str("#view is not a canvas"))?;
    // The surface borrows the canvas for the life of the page.
    let canvas: &'static HtmlCanvasElement = Box::leak(Box::new(canvas));

    let starts = js_sys::Reflect::get(&window, &JsValue::from_str("__sdfStarts"))
        .ok()
        .and_then(|value| value.as_f64())
        .unwrap_or(0.0);
    set_global("__sdfStarts", &JsValue::from_f64(starts + 1.0));
    let hud = Hud::new(&document)?;
    hud.set_overlay(true, "Starting WebGPU…");
    // Two frames so the overlay is painted before the adapter request and the
    // first (synchronous) scene build can block the main thread.
    next_frame().await;
    next_frame().await;

    let gpu = match Gpu::new(canvas).await {
        Ok(gpu) => gpu,
        Err(error) => {
            hud.set_overlay(true, &error);
            log::error!("{error}");
            return Ok(());
        }
    };
    if let Some(adapter_line) = hud.adapter() {
        let name = gpu.adapter_name.trim();
        adapter_line.set_inner_text(&if name.is_empty() {
            "WebGPU · wasm · single-threaded planning".to_string()
        } else {
            format!("WebGPU · {name} · single-threaded planning")
        });
    }

    let app = Rc::new(RefCell::new(App::new(gpu, canvas, document, hud)?));
    {
        let app = app.borrow_mut();
        app.hud.set_overlay(true, "Building the first clipmap…");
    }
    next_frame().await;
    {
        let mut app = app.borrow_mut();
        if let Err(error) = app.rebuild() {
            app.fail(&error);
            return Ok(());
        }
    }

    let app_ref = app.borrow();
    let handlers = input::install(canvas, &app_ref.hud.start_button, app_ref.input.clone());
    let resize = input::watch_viewport(canvas, app_ref.input.clone());
    app_ref.hud.show_start("");
    drop(app_ref);
    // Event listeners live for the page.
    Box::leak(Box::new(handlers));
    Box::leak(Box::new(resize));

    start_loop(app);
    Ok(())
}

fn init_logging() {
    let _ = console_error_panic_hook::set_once();
    struct Console;
    impl log::Log for Console {
        fn enabled(&self, metadata: &log::Metadata) -> bool {
            metadata.level() <= log::Level::Info
        }
        fn log(&self, record: &log::Record) {
            if !self.enabled(record.metadata()) {
                return;
            }
            let line = format!("{}: {}", record.level(), record.args());
            match record.level() {
                log::Level::Error => web_sys::console::error_1(&line.into()),
                log::Level::Warn => web_sys::console::warn_1(&line.into()),
                _ => web_sys::console::log_1(&line.into()),
            }
        }
        fn flush(&self) {}
    }
    static LOGGER: Console = Console;
    let _ = log::set_logger(&LOGGER).map(|()| log::set_max_level(log::LevelFilter::Info));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditTool {
    Off,
    Add,
    Cut,
    SmoothAdd,
    SmoothCut,
}

impl EditTool {
    const ALL: [Self; 5] = [
        Self::Off,
        Self::Add,
        Self::Cut,
        Self::SmoothAdd,
        Self::SmoothCut,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Add => "add sphere",
            Self::Cut => "cut sphere",
            Self::SmoothAdd => "smooth union",
            Self::SmoothCut => "smooth subtract",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Add => 1,
            Self::Cut => 2,
            Self::SmoothAdd => 3,
            Self::SmoothCut => 4,
        }
    }

    fn from_index(index: usize) -> Option<Self> {
        Self::ALL.get(index).copied()
    }

    fn is_smooth(self) -> bool {
        matches!(self, Self::SmoothAdd | Self::SmoothCut)
    }

    /// The edit op, with the smooth radius derived from the brush and the
    /// smoothness fraction (the native viewer's `% of r`).
    fn op(self, radius: f64, smoothness: f64) -> Option<EditOp> {
        let blend = radius * smoothness;
        Some(match self {
            Self::Off => return None,
            Self::Add => EditOp::Union,
            Self::Cut => EditOp::Subtract,
            Self::SmoothAdd if blend > 0.0 => EditOp::SmoothUnion { k: blend },
            Self::SmoothAdd => EditOp::Union,
            Self::SmoothCut if blend > 0.0 => EditOp::SmoothSubtract { k: blend },
            Self::SmoothCut => EditOp::Subtract,
        })
    }

    fn swapped(self) -> Self {
        match self {
            Self::Add => Self::Cut,
            Self::Cut => Self::Add,
            Self::SmoothAdd => Self::SmoothCut,
            Self::SmoothCut => Self::SmoothAdd,
            Self::Off => Self::Cut,
        }
    }
}

struct App {
    gpu: Gpu,
    canvas: &'static HtmlCanvasElement,
    hud: Hud,
    input: Rc<RefCell<Input>>,
    renderer: Option<ClipmapRenderer>,
    camera: OrbitCamera,
    player: Option<PlayerPhysics>,
    scene_field: Option<Node>,
    home: OrbitCamera,
    bounds: Aabb,
    scene: SceneId,
    quality: usize,
    debug: DebugView,
    shadows: bool,
    fly_speed: Option<f64>,
    pose_name: Option<String>,
    details: String,
    status: String,
    build_ms: f64,
    last: Instant,
    last_hud: Instant,
    frame_ms: f64,
    interval_ms: f64,
    max_frame_ms: f64,
    stream_ms: f64,
    render_ms: f64,
    present_ms: f64,
    queue_ms: f64,
    stream_enabled: bool,
    autopilot: f64,
    stream_budget: usize,
    detail_enabled: bool,
    session: Option<EditSession>,
    edit_tool: EditTool,
    last_edit_tool: EditTool,
    brush: f64,
    smoothness: f64,
    next_spray: Option<Instant>,
    baked_edits: usize,
    pointer_locked: bool,
    last_camera: Camera,
    started: bool,
    pending_scene: Option<SceneId>,
    pending_quality: Option<usize>,
    defer: u32,
    streaming: bool,
    frame_count: u64,
    built: bool,
}

impl App {
    fn new(
        gpu: Gpu,
        canvas: &'static HtmlCanvasElement,
        document: Document,
        hud: Hud,
    ) -> Result<Self, JsValue> {
        let scene = input::query_param("scene")
            .and_then(|name| SceneId::from_name(&name))
            .unwrap_or_else(scenes::default_scene);
        let quality = input::query_param("quality")
            .and_then(|value| {
                QUALITIES
                    .iter()
                    .position(|quality| quality.short == value || quality.label == value)
            })
            .unwrap_or(DEFAULT_QUALITY);
        let debug = input::query_param("debug")
            .and_then(|name| DebugView::from_name(&name))
            .unwrap_or(DebugView::Shaded);
        let shadows = input::query_param("shadows").as_deref() != Some("0");
        let pose_name = input::query_param("pose");
        let autopilot = input::query_param("autopilot")
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|speed| speed.is_finite() && *speed > 0.0)
            .unwrap_or(0.0);
        let walking = autopilot == 0.0;
        let input = Rc::new(RefCell::new(Input::new(walking)));

        populate_scene_select(&document, &hud.scene_select)?;
        populate_quality_select(&document, &hud.quality_select)?;
        hud.scene_select.set_value(&scene.index().to_string());
        hud.quality_select.set_value(&quality.to_string());
        hud.shadows.set_checked(shadows);

        wire_controls(&hud, &input);

        let now = Instant::now();
        Ok(Self {
            gpu,
            canvas,
            hud,
            input,
            renderer: None,
            camera: OrbitCamera::default(),
            player: walking.then(PlayerPhysics::default),
            scene_field: None,
            home: OrbitCamera::default(),
            bounds: Aabb::empty(),
            scene,
            quality,
            debug,
            shadows,
            fly_speed: None,
            pose_name,
            details: String::new(),
            status: "Loading…".into(),
            build_ms: 0.0,
            last: now,
            last_hud: now,
            frame_ms: 16.7,
            interval_ms: 16.7,
            max_frame_ms: 0.0,
            stream_ms: 0.0,
            render_ms: 0.0,
            present_ms: 0.0,
            queue_ms: 0.0,
            stream_enabled: input::query_param("stream").as_deref() != Some("0"),
            autopilot,
            stream_budget: input::query_param("stream_budget")
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|budget| *budget > 0)
                .unwrap_or(DEFAULT_STREAM_BUDGET),
            // Selective detail patches are ~80k extra bricks at 0.25 m. Their
            // streaming rebakes cost seconds on the browser's single thread,
            // so the web shell keeps the plain clipmap unless asked.
            detail_enabled: input::query_param("detail").as_deref() == Some("1"),
            session: None,
            edit_tool: EditTool::SmoothCut,
            last_edit_tool: EditTool::SmoothCut,
            brush: 0.5,
            smoothness: 0.8,
            next_spray: None,
            baked_edits: 0,
            pointer_locked: false,
            last_camera: Camera::default(),
            started: false,
            pending_scene: None,
            pending_quality: None,
            defer: 0,
            streaming: false,
            frame_count: 0,
            built: false,
        })
    }

    fn quality_dims(&self, quality: usize) -> (u32, u32) {
        let quality = QUALITIES
            .get(quality)
            .unwrap_or(&QUALITIES[DEFAULT_QUALITY]);
        (quality.width, quality.height)
    }

    fn frame(&mut self) -> bool {
        let now = Instant::now();
        let frame = self.input.borrow_mut().take_frame();
        if !self.started {
            if !frame.started {
                if frame.pointer_lock_error {
                    self.hud
                        .show_start("Pointer capture was blocked. Click Start to try again.");
                }
                return true;
            }
            self.started = true;
            self.last = now;
            self.hud.set_overlay(false, "");
        }
        if frame.toggle_ui {
            self.hud.viewer_ui.set_hidden(!self.hud.viewer_ui.hidden());
        }
        let raw_dt = now.saturating_duration_since(self.last).as_secs_f64();
        let dt = raw_dt.min(0.1);
        self.last = now;
        self.interval_ms = raw_dt * 1000.0;
        self.frame_ms = if self.frame_ms <= 0.0 {
            self.interval_ms
        } else {
            self.frame_ms * 0.9 + self.interval_ms * 0.1
        };
        let frame_started = Instant::now();

        self.frame_count += 1;
        if self.frame_count % 10 == 0 {
            set_global("__sdfFrames", &JsValue::from_f64(self.frame_count as f64));
        }
        if frame.scene_request.is_some() || frame.quality_request.is_some() {
            if let Some(index) = frame.scene_request {
                if let Some(entry) = scenes::catalog().get(index) {
                    if entry.id != self.scene {
                        self.pending_scene = Some(entry.id);
                    }
                }
            }
            if let Some(index) = frame.quality_request {
                if index != self.quality {
                    self.pending_quality = Some(index);
                }
            }
            if self.pending_scene.is_some() || self.pending_quality.is_some() {
                let label = self.pending_scene.unwrap_or(self.scene).label();
                self.hud.set_overlay(
                    true,
                    &format!("Building {label}…\nBaking the clipmap atlas on the GPU."),
                );
                // Give the browser one frame to paint the overlay before the
                // synchronous scene plan + bake.
                self.defer = 1;
                return true;
            }
        }

        if self.defer > 0 {
            self.defer -= 1;
            if self.defer == 0 {
                self.hud.set_overlay(
                    true,
                    &format!(
                        "Building {}…",
                        self.pending_scene.unwrap_or(self.scene).label()
                    ),
                );
                if let Err(error) = self.rebuild() {
                    self.fail(&error);
                    return false;
                }
            }
            return true;
        }

        if let Some(index) = frame.edit_mode_request {
            if let Some(tool) = EditTool::from_index(index as usize) {
                self.set_edit_tool(tool);
            }
        }
        if frame.edit_toggle {
            self.toggle_edit();
        }
        if frame.edit_swap {
            let next = self.edit_tool.swapped();
            self.set_edit_tool(next);
        }
        if let Some(radius) = frame.brush_request {
            self.brush = radius.clamp(0.05, 8.0);
            self.status = format!("brush radius {:.2} m", self.brush);
        }
        if let Some(smoothness) = frame.smoothness_request {
            self.smoothness = smoothness.clamp(0.0, 1.0);
            self.status = format!("smoothness {:.0}%", self.smoothness * 100.0);
        }
        if frame.brush_minus {
            self.brush = (self.brush * 0.8).max(0.05);
            self.status = format!("brush radius {:.2} m", self.brush);
        }
        if frame.brush_plus {
            self.brush = (self.brush * 1.25).min(8.0);
            self.status = format!("brush radius {:.2} m", self.brush);
        }
        if frame.undo {
            self.undo_edit();
        }
        if let Some(shadows) = frame.shadows_request {
            self.shadows = shadows;
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.set_shadows(shadows);
            }
        }

        let mut moved = false;
        if frame.walking != self.player.is_some() {
            self.player = frame.walking.then(PlayerPhysics::default);
        }
        if frame.pointer_lock_error {
            self.status = "pointer lock was refused by the browser".into();
        }
        if let Some((dx, dy)) = frame.look {
            self.camera.look(dx, dy);
            moved = true;
        }
        if frame.pointer_locked != self.pointer_locked {
            self.pointer_locked = frame.pointer_locked;
            self.refresh_cursor();
            self.status = if self.pointer_locked {
                "pointer locked · move to look · F or Esc releases".into()
            } else {
                "pointer released".into()
            };
        }
        self.paint_brush(&frame, now);
        if let Some((mode, dx, dy)) = frame.drag {
            if dx != 0.0 || dy != 0.0 {
                match (mode, frame.walking) {
                    (input::DragMode::Orbit, true) => self.camera.look(dx, dy),
                    (input::DragMode::Orbit, false) => self.camera.orbit(dx, dy),
                    (input::DragMode::Pan, false) => {
                        self.camera.pan(dx, dy, frame.viewport_height.max(1.0));
                    }
                    (input::DragMode::Pan, true) => {}
                }
                moved |= mode == input::DragMode::Orbit || !frame.walking;
            }
        }
        if frame.scroll != 0.0 && !frame.walking {
            self.camera.zoom(frame.scroll);
            moved = true;
        }
        if self.autopilot > 0.0 && !frame.walking {
            self.camera.translate(self.autopilot * dt, 0.0, 0.0);
            moved = true;
        }
        if let Some(player) = self.player.as_mut() {
            let published = self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::published_revision);
            if let Some(scene) = published
                .map(|revision| &revision.scene)
                .or(self.scene_field.as_ref())
            {
                let translation = player.advance(
                    self.camera.eye(),
                    self.camera.yaw,
                    [frame.forward, frame.right],
                    frame.jump,
                    dt,
                    scene,
                );
                self.camera.target += translation;
                moved |= translation != Vec3::ZERO;
            }
        } else if frame.forward != 0.0 || frame.right != 0.0 || frame.up != 0.0 {
            let mut speed = self.fly_speed.unwrap_or(self.camera.distance * 1.5);
            if frame.fast {
                speed *= 4.0;
            } else if frame.slow {
                speed *= 0.25;
            }
            let step = speed * dt;
            self.camera
                .translate(frame.forward * step, frame.right * step, frame.up * step);
            moved = true;
        }
        if frame.reset_camera || frame.frame_scene {
            self.camera = self.home;
            if frame.frame_scene {
                self.camera.frame(self.bounds);
            }
            if let Some(player) = self.player.as_mut() {
                *player = PlayerPhysics::default();
            }
            moved = true;
        }
        if frame.cycle_debug {
            let views = DebugView::ALL;
            let index = views
                .iter()
                .position(|view| *view == self.debug)
                .unwrap_or(0);
            self.debug = views[(index + 1) % views.len()];
            self.status = format!("debug view: {}", self.debug.label());
        }
        if self.streaming {
            if let Some(renderer) = self.renderer.as_mut() {
                let stream_working = renderer.stream().is_some_and(|stream| {
                    stream.has_pending_work() || stream.queued_revisions() > 0
                });
                // The stream can still owe edge bricks from the previous
                // transaction; keep advancing it so a released camera never
                // leaves holes. `moved` only gates the cheap path.
                if moved || stream_working {
                    let eye = self.camera.eye();
                    let forward = self.camera.forward();
                    let stream_started = Instant::now();
                    if let Err(error) = renderer.stream_step_interactive(
                        eye,
                        forward,
                        self.camera.fov_y,
                        self.stream_budget,
                    ) {
                        self.status = format!("stream: {error}");
                    }
                    self.stream_ms = stream_started.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }
        self.sync_edit_failure();

        self.gpu.resize_to_canvas(self.canvas);
        let Some(renderer) = self.renderer.as_ref() else {
            return true;
        };
        let (width, height) = self.quality_dims(self.quality);
        let settings = RenderSettings {
            width: width as usize,
            height: height as usize,
            max_steps: 256,
            epsilon: 1e-3,
            max_distance: 2100.0,
        };
        let camera = self.camera.to_camera();
        self.last_camera = camera;
        let started = Instant::now();
        let result = renderer.render_for_presentation(&camera, &settings, self.debug);
        if let Err(error) = result {
            self.status = format!("render: {error}");
        } else {
            self.render_ms = started.elapsed().as_secs_f64() * 1000.0;
            let source = (renderer.width(), renderer.height());
            let present_started = Instant::now();
            if let Err(error) = self.gpu.present(source) {
                self.fail(&error);
                return false;
            }
            self.present_ms = present_started.elapsed().as_secs_f64() * 1000.0;
        }

        let work_ms = frame_started.elapsed().as_secs_f64() * 1000.0;
        self.max_frame_ms = self.max_frame_ms.max(work_ms);
        if work_ms > 100.0 {
            log::warn!(
                "slow frame: {work_ms:.0} ms (stream {:.0}, render {:.0}, present {:.0}, queue {:.0}, interval {:.0})",
                self.stream_ms,
                self.render_ms,
                self.present_ms,
                self.queue_ms,
                self.interval_ms
            );
        }
        if now.duration_since(self.last_hud).as_secs_f64() > 0.2 {
            self.last_hud = now;
            self.update_hud();
        }
        true
    }

    fn edit_count(&self) -> usize {
        self.session.as_ref().map_or(0, |session| session.len())
    }

    fn total_edits(&self) -> usize {
        self.baked_edits + self.edit_count()
    }

    fn refresh_cursor(&self) {
        let cursor = if self.pointer_locked {
            "none"
        } else if self.edit_tool == EditTool::Off {
            "grab"
        } else {
            "crosshair"
        };
        let _ = self.canvas.style().set_property("cursor", cursor);
    }

    fn set_edit_tool(&mut self, tool: EditTool) {
        if tool == EditTool::Off {
            if self.edit_tool != EditTool::Off {
                self.last_edit_tool = self.edit_tool;
            }
        } else if self.session.is_none() {
            self.status = "live editing needs a streaming world scene".into();
            return;
        } else {
            self.last_edit_tool = tool;
        }
        self.edit_tool = tool;
        self.input
            .borrow_mut()
            .set_brush_enabled(tool != EditTool::Off);
        self.status = format!("edit: {}", tool.label());
        self.refresh_cursor();
    }

    fn toggle_edit(&mut self) {
        let next = if self.edit_tool == EditTool::Off {
            self.last_edit_tool
        } else {
            EditTool::Off
        };
        self.set_edit_tool(next);
    }

    fn undo_edit(&mut self) {
        let revision = {
            let Some(session) = self.session.as_mut() else {
                self.status = "live editing needs a streaming world scene".into();
                return;
            };
            if !session.undo() {
                self.status = if self.baked_edits > 0 {
                    format!(
                        "nothing to undo; {} edit(s) are baked into this build",
                        self.baked_edits
                    )
                } else {
                    "nothing to undo".into()
                };
                return;
            }
            session.freeze()
        };
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        let queue_started = Instant::now();
        let queued = renderer.queue_revision(revision);
        self.queue_ms = queue_started.elapsed().as_secs_f64() * 1000.0;
        if queued {
            self.status = "undo queued".into();
        } else {
            self.status = "undo rejected: renderer is not streaming".into();
        }
    }

    fn paint_brush(&mut self, frame: &input::FrameInput, now: Instant) {
        if self.edit_tool == EditTool::Off {
            self.next_spray = None;
            return;
        }
        let held = frame.brush_held.filter(|_| !frame.fast);
        if let Some((x, y)) = frame.brush_press {
            self.next_spray = held.map(|_| now + SPRAY_INTERVAL);
            self.begin_pick(x, y);
        } else if let Some((x, y)) = held {
            if self.next_spray.is_some_and(|next| now >= next)
                && self
                    .renderer
                    .as_ref()
                    .and_then(ClipmapRenderer::stream)
                    .is_some_and(|stream| stream.queued_revisions() == 0)
            {
                // Leave room for the stream to keep up and aim each new stamp
                // at the current cursor instead of banking missed intervals.
                self.next_spray = Some(now + SPRAY_INTERVAL);
                self.begin_pick(x, y);
            }
        } else {
            self.next_spray = None;
        }
    }

    /// Map a brush position in CSS pixels to an output pixel inside the letterbox.
    fn pick_pixel(&self, x: f64, y: f64) -> Option<(u32, u32)> {
        let (width, height) = self.quality_dims(self.quality);
        let canvas_width = self.canvas.client_width() as f64;
        let canvas_height = self.canvas.client_height() as f64;
        // While the pointer is locked there is no cursor position; stamp at
        // the centre of the view like a first-person crosshair.
        let (x, y) = if self.pointer_locked {
            (canvas_width * 0.5, canvas_height * 0.5)
        } else {
            (x, y)
        };
        if canvas_width <= 0.0 || canvas_height <= 0.0 {
            return None;
        }
        // Matches the present pass: fit the output aspect inside the canvas.
        let scale = (canvas_width / width as f64).min(canvas_height / height as f64);
        let shown_width = width as f64 * scale;
        let shown_height = height as f64 * scale;
        let origin_x = (canvas_width - shown_width) * 0.5;
        let origin_y = (canvas_height - shown_height) * 0.5;
        if x < origin_x
            || y < origin_y
            || x >= origin_x + shown_width
            || y >= origin_y + shown_height
        {
            return None;
        }
        let px = (((x - origin_x) / scale) as u32).min(width - 1);
        let py = (((y - origin_y) / scale) as u32).min(height - 1);
        Some((px, py))
    }

    fn begin_pick(&mut self, x: f64, y: f64) {
        let Some(op) = self.edit_tool.op(self.brush, self.smoothness) else {
            self.status = "edit is off".into();
            return;
        };
        let Some(pixel) = self.pick_pixel(x, y) else {
            self.status = format!(
                "brush position {x:.0},{y:.0} is outside the {}x{} letterbox",
                self.canvas.client_width(),
                self.canvas.client_height()
            );
            return;
        };
        let (width, height) = self.quality_dims(self.quality);
        let (px, py) = pixel;
        let ray = self.last_camera.ray(
            (f64::from(px) + 0.5) / f64::from(width),
            (f64::from(py) + 0.5) / f64::from(height),
            f64::from(width) / f64::from(height),
        );
        let Some(session) = self.session.as_ref() else {
            self.status = "live editing needs a streaming world scene".into();
            return;
        };
        let scene = session.scene();
        let started = Instant::now();
        let hit = trace_scene(&scene, &ray);
        let pick_ms = started.elapsed().as_secs_f64() * 1000.0;
        let Some((_, centre)) = hit else {
            self.status = format!("edit: the brush ray missed ({pick_ms:.0} ms pick)");
            return;
        };
        self.apply_sphere(op, centre, self.brush, pick_ms);
    }

    fn apply_sphere(&mut self, op: EditOp, centre: Vec3, radius: f64, pick_ms: f64) {
        let revision = {
            let Some(session) = self.session.as_mut() else {
                return;
            };
            session.add(op, Node::translate(centre, Node::sphere(radius)));
            session.freeze()
        };
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        let queue_started = Instant::now();
        let queued = renderer.queue_revision(revision);
        self.queue_ms = queue_started.elapsed().as_secs_f64() * 1000.0;
        if queued {
            set_global(
                "__sdfPick",
                &JsValue::from_str(&format!(
                    "centre {:.2},{:.2},{:.2} pick {pick_ms:.0} ms",
                    centre.x, centre.y, centre.z
                )),
            );
            let smooth_note = if self.edit_tool.is_smooth() {
                format!(" · smooth {:.0}%", self.smoothness * 100.0)
            } else {
                String::new()
            };
            self.status = format!(
                "{} at {:.1}, {:.1}, {:.1} · r {:.2} m{smooth_note} · pick {pick_ms:.0} ms",
                match op {
                    EditOp::Subtract => "cut sphere",
                    EditOp::SmoothUnion { .. } => "smooth union",
                    EditOp::SmoothSubtract { .. } => "smooth subtract",
                    _ => "added sphere",
                },
                centre.x,
                centre.y,
                centre.z,
                radius,
            );
        } else {
            // The stream refused the revision (queue backpressure or a
            // non-streaming renderer). Roll the authored edit back so the
            // session keeps matching what is on screen.
            if let Some(session) = self.session.as_mut() {
                session.undo();
            }
            self.status = "edit rejected: the stream queue is full; rolled back".into();
        }
    }

    /// Rebase the authored session if the stream rejected a queued revision.
    fn sync_edit_failure(&mut self) {
        let Some(reason) = self
            .renderer
            .as_ref()
            .and_then(|renderer| renderer.failed_reason().map(str::to_owned))
        else {
            return;
        };
        let published = self
            .renderer
            .as_ref()
            .and_then(|renderer| renderer.published_revision_ref());
        let restored = match (published, self.session.as_mut()) {
            (Some(published), Some(session)) => session.restore_from_revision(&published),
            _ => false,
        };
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.clear_failed_reason();
        }
        self.status = if restored {
            format!("edit failed: {reason} · rebased on the published revision")
        } else {
            format!("edit failed: {reason}")
        };
    }

    fn rebuild(&mut self) -> Result<(), String> {
        self.input.borrow_mut().cancel_pointer();
        self.next_spray = None;
        let started = Instant::now();
        let scene = self.pending_scene.take().unwrap_or(self.scene);
        let quality = self.pending_quality.take().unwrap_or(self.quality);
        // The first build has no previous camera to keep, so treat it as a
        // scene change even though `self.scene` already names it.
        let scene_changed = !self.built || scene != self.scene;
        self.built = true;
        let (width, height) = self.quality_dims(quality);

        let mut loaded = scenes::load(scene)?;
        // Keeping the same scene while changing the output size must not throw
        // away authored edits: rebuild from the composed list. Undo history is
        // dropped because the new renderer's revision 0 is the composed base.
        if !scene_changed {
            if let Some(composed) = self.session.as_ref().map(|session| session.composed_list()) {
                loaded.node = composed.to_node();
                loaded.list = composed;
            }
        }
        let world = loaded.world.clone();
        let bounds = loaded.node.aabb();
        let lipschitz = loaded.node.lipschitz().max(1.0);

        let example = match scene {
            SceneId::Example(name) => name,
            _ => "",
        };
        let pose = world
            .as_ref()
            .and_then(|world| pick_pose(&world.poses, self.pose_name.as_deref()).copied())
            .or_else(|| example_pose(example));
        let focus_eye = if scene_changed {
            pose.map(|pose| pose.eye)
                .unwrap_or_else(|| self.camera.eye())
        } else {
            self.camera.eye()
        };
        let (clipmap_config, focus) = match &world {
            Some(world) => (
                ClipmapConfig {
                    base_extent: world.clipmap_base_extent,
                    levels: world.clipmap_levels,
                    coverage: Coverage::RingRegions(world.stream_region_levels),
                    ..ClipmapConfig::default()
                },
                focus_eye,
            ),
            None if example == CAKE_WORLD_NAME => (
                ClipmapConfig {
                    base_extent: CAKE_WORLD_CLIPMAP_EXTENT,
                    levels: 1,
                    ..ClipmapConfig::default()
                },
                bounds.center(),
            ),
            None => sdf_core::fitted(
                &bounds,
                focus_eye,
                sdf_core::clipmap::DEFAULT_LEVEL_COUNT,
                Coverage::Ring,
            ),
        };

        // Compact scenes are a few thousand bricks; only the worlds need a
        // 512³ atlas. A smaller atlas saves ~200 MiB on the compact presets.
        let requested_atlas = if world.is_some() { 512 } else { 384 };
        let atlas_side = atlas_side_for_limits(&self.gpu.device.limits(), requested_atlas)
            .ok_or_else(|| "adapter cannot hold a brick atlas".to_string())?;
        let capacity = atlas_capacity(atlas_side);

        let plan_started = Instant::now();
        let mut levels = clipmap_config.levels;
        let plan = loop {
            let config = ClipmapConfig {
                levels,
                ..clipmap_config
            };
            let clipmap =
                Clipmap::around(config, focus).map_err(|error| format!("clipmap: {error}"))?;
            match ClipmapPlan::plan(&loaded.node, clipmap, capacity) {
                Ok(plan) => break plan,
                Err(_) if levels > 1 => levels -= 1,
                Err(error) => return Err(format!("clipmap plan: {error}")),
            }
        };
        let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;

        let render_config = ClipmapRenderConfig {
            width,
            height,
            atlas_side,
            step_scale: 1.0 / lipschitz as f32,
            normals: ClipmapNormalSource::default(),
        };

        let streaming = world.is_some() && self.stream_enabled;
        let mut renderer = if let Some(world) = world
            .as_ref()
            .filter(|w| self.detail_enabled && !w.detail_regions.is_empty())
        {
            ClipmapRenderer::new_refined_list_pinned_with_platform(
                &self.gpu.device,
                &self.gpu.queue,
                &loaded.node,
                &loaded.list,
                plan,
                render_config,
                &world.detail_regions,
                true,
                None,
                &sdf_platform_web::WEB,
            )?
        } else if streaming {
            ClipmapRenderer::new_streaming_list_with_platform(
                &self.gpu.device,
                &self.gpu.queue,
                &loaded.list,
                plan,
                render_config,
                &sdf_platform_web::WEB,
            )?
        } else {
            let index = EditIndex::build(&loaded.list);
            let mut renderer = ClipmapRenderer::new(
                &self.gpu.device,
                &self.gpu.queue,
                &loaded.list,
                &index,
                plan,
                render_config,
            )?;
            renderer.build()?;
            renderer
        };
        renderer.set_plan_ms(plan_ms);
        let materials = example_materials(example);
        if !materials.is_empty() {
            renderer.set_materials(materials)?;
        }
        renderer.set_shadows(self.shadows);
        renderer.set_stream_plan_budget_ms(2.0);
        renderer.set_camera_work_budget(Some(4.0));

        // A streaming clipmap owns a revision pipeline; the edit session is
        // its authored base. Static compact builds have no live edit path.
        let previous_edits = self.edit_count();
        self.session = if streaming {
            Some(EditSession::from_edit_list(loaded.list.clone()))
        } else {
            self.edit_tool = EditTool::Off;
            None
        };
        self.input
            .borrow_mut()
            .set_brush_enabled(self.edit_tool != EditTool::Off);
        // Rebuilding from the composed list keeps the geometry but folds the
        // authored suffix into the new base, so undo history cannot span it.
        self.baked_edits = if scene_changed {
            0
        } else {
            self.baked_edits + previous_edits
        };

        let stats = renderer.stats();
        self.details = format!(
            "{} levels · {} bricks · atlas {:.1}% · plan {:.0} ms · bake {:.0} ms · {:.0} MiB",
            stats.levels,
            stats.total_slots,
            stats.occupancy() * 100.0,
            stats.plan_ms,
            stats.bake_ms,
            stats.persistent_bytes as f64 / (1024.0 * 1024.0),
        );

        let view = renderer.texture_view();
        self.gpu.set_source(view);
        self.renderer = Some(renderer);
        self.scene_field = Some(loaded.node);
        self.streaming = streaming;
        self.scene = scene;
        self.quality = quality;
        self.bounds = bounds;
        self.fly_speed = world
            .as_ref()
            .map(|world| world.fly_speed)
            .or((example == CAKE_WORLD_NAME).then_some(CAKE_WORLD_FLY_SPEED));
        self.build_ms = started.elapsed().as_secs_f64() * 1000.0;

        if scene_changed {
            if let Some(player) = self.player.as_mut() {
                *player = PlayerPhysics::default();
            }
            self.pose_name = None;
            if let Some(pose) = pose {
                self.camera.look_from(pose.eye, pose.target);
            } else {
                self.camera = OrbitCamera::default();
                self.camera.frame(bounds);
            }
        }
        self.home = self.camera;
        self.refresh_cursor();
        if self.started {
            self.hud.set_overlay(false, "");
        }
        self.status = if streaming {
            "clipmap follows the camera".into()
        } else {
            "static clipmap".into()
        };
        self.update_hud();
        set_global("__sdfReady", &JsValue::TRUE);
        set_global("__sdfBuildMs", &JsValue::from_f64(self.build_ms));
        set_global("__sdfScene", &JsValue::from_str(scene.label()));
        log::info!(
            "built {} at {width}x{height} in {:.0} ms ({} levels, {} slots)",
            scene.label(),
            self.build_ms,
            stats.levels,
            stats.total_slots
        );
        Ok(())
    }

    fn update_hud(&self) {
        let (width, height) = self.quality_dims(self.quality);
        let edits = self.total_edits();
        let noun = if edits == 1 { "edit" } else { "edits" };
        let edit_note = if self.baked_edits > 0 {
            format!(" · {edits} {noun} ({} baked)", self.baked_edits)
        } else if edits > 0 {
            format!(" · {edits} {noun}")
        } else {
            String::new()
        };
        self.hud.title.set_inner_text(&format!(
            "{} · clipmap · {width}×{height}{edit_note}",
            self.scene.label()
        ));
        self.hud.fps.set_inner_text(&format!(
            "{:.0} fps · {:.1} ms · submit {:.1} ms · max {:.0} ms · build {:.0} ms",
            1000.0 / self.frame_ms.max(0.1),
            self.frame_ms,
            self.render_ms,
            self.max_frame_ms,
            self.build_ms
        ));
        self.hud.stats.set_inner_text(&self.details);
        let stream = self.renderer.as_ref().and_then(|renderer| {
            let stream = renderer.stream()?;
            let stats = stream.stats();
            Some(format!(
                "{} recenters · {} edge bricks pending · {} baked",
                stats.updates,
                stream.pending_bricks(),
                stats.baked
            ))
        });
        if let Some(stream) = stream {
            self.hud.stream.set_inner_text(&stream);
        } else {
            self.hud.stream.set_inner_text("static build");
        }
        self.hud.status.set_inner_text(&format!(
            "{} · {} · view: {} · shadows: {} · edit: {} · r {:.2} m{}",
            self.status,
            if self.player.is_some() {
                "walking"
            } else {
                "flight"
            },
            self.debug.label(),
            if self.shadows { "on" } else { "off" },
            self.edit_tool.label(),
            self.brush,
            if self.pointer_locked {
                " · pointer locked"
            } else {
                ""
            }
        ));
        let mode = self.edit_tool.index().to_string();
        if self.hud.edit_mode.value() != mode {
            self.hud.edit_mode.set_value(&mode);
        }
        let brush = format!("{:.2}", self.brush);
        if self.hud.brush.value() != brush {
            self.hud.brush.set_value(&brush);
        }
        self.hud
            .brush_value
            .set_inner_text(&format!("{:.2} m", self.brush));
        let smoothness = (self.smoothness * 100.0).round();
        let smooth = format!("{smoothness:.0}");
        if self.hud.smoothness.value() != smooth {
            self.hud.smoothness.set_value(&smooth);
        }
        self.hud
            .smooth_value
            .set_inner_text(&format!("{smoothness:.0}%"));
        self.hud
            .smoothness
            .set_disabled(!self.edit_tool.is_smooth());
        self.hud.edit_mode.set_disabled(self.session.is_none());
        set_global(
            "__sdfEditMode",
            &JsValue::from_f64(self.edit_tool.index() as f64),
        );
        set_global("__sdfEdits", &JsValue::from_f64(self.total_edits() as f64));
        set_global(
            "__sdfPointerLocked",
            &JsValue::from_bool(self.pointer_locked),
        );
        set_global(
            "__sdfTiming",
            &JsValue::from_str(&format!(
                "interval {:.0} work {:.0} stream {:.0} render {:.0} max {:.0}",
                self.interval_ms, self.render_ms, self.stream_ms, self.render_ms, self.max_frame_ms
            )),
        );
        let camera = self.camera.to_camera();
        set_global(
            "__sdfCamera",
            &JsValue::from_str(&format!(
                "eye {:.2},{:.2},{:.2} target {:.2},{:.2},{:.2}",
                camera.eye.x,
                camera.eye.y,
                camera.eye.z,
                camera.target.x,
                camera.target.y,
                camera.target.z
            )),
        );
    }

    fn fail(&mut self, error: &str) {
        log::error!("{error}");
        self.status = error.to_string();
        self.hud.set_overlay(true, error);
        self.hud.status.set_inner_text(error);
        set_global("__sdfError", &JsValue::from_str(error));
    }
}

/// Sphere-trace the authored field for a click.
///
/// The rendered depth is a lossy atlas and a GPU readback would need an async
/// map round trip (seconds in headless Chrome). The authored scene is small
/// enough to trace on the CPU, is exactly what an edit is applied to, and stays
/// synchronous.
fn trace_scene(node: &Node, ray: &sdf_core::Ray) -> Option<(f64, Vec3)> {
    let mut t = 0.0;
    for _ in 0..256 {
        let point = ray.at(t);
        let distance = node.eval(point);
        if !distance.is_finite() {
            return None;
        }
        if distance.abs() < 1e-3 {
            return Some((t, point));
        }
        t += distance.max(1e-4);
        if t > 5000.0 {
            return None;
        }
    }
    None
}

fn pick_pose<'a>(
    poses: &'a [sdf_core::CameraPose],
    name: Option<&str>,
) -> Option<&'a sdf_core::CameraPose> {
    match name {
        Some(name) => poses
            .iter()
            .find(|pose| pose.name.eq_ignore_ascii_case(name))
            .or_else(|| poses.first()),
        None => poses.first(),
    }
}

fn populate_scene_select(document: &Document, select: &HtmlSelectElement) -> Result<(), JsValue> {
    for (index, entry) in scenes::catalog().iter().enumerate() {
        let option = document
            .create_element("option")?
            .dyn_into::<web_sys::HtmlOptionElement>()?;
        option.set_value(&index.to_string());
        option.set_label(entry.label);
        select.append_child(&option)?;
    }
    Ok(())
}

fn populate_quality_select(document: &Document, select: &HtmlSelectElement) -> Result<(), JsValue> {
    for (index, quality) in QUALITIES.iter().enumerate() {
        let option = document
            .create_element("option")?
            .dyn_into::<web_sys::HtmlOptionElement>()?;
        option.set_value(&index.to_string());
        option.set_label(quality.label);
        select.append_child(&option)?;
    }
    Ok(())
}

fn wire_controls(hud: &Hud, input: &Rc<RefCell<Input>>) {
    {
        let select = hud.scene_select.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(index) = select.value().parse::<usize>() {
                input.borrow_mut().scene_request = Some(index);
            }
        });
        let _ = hud
            .scene_select
            .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let select = hud.quality_select.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(index) = select.value().parse::<usize>() {
                input.borrow_mut().quality_request = Some(index);
            }
        });
        let _ = hud
            .quality_select
            .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let checkbox = hud.shadows.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().shadows_request = Some(checkbox.checked());
        });
        let _ = hud
            .shadows
            .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let select = hud.edit_mode.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(index) = select.value().parse::<u8>() {
                input.borrow_mut().edit_mode_request = Some(index);
            }
        });
        let _ = hud
            .edit_mode
            .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let range = hud.brush.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(radius) = range.value().parse::<f64>() {
                input.borrow_mut().brush_request = Some(radius);
            }
        });
        let _ = hud
            .brush
            .add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let range = hud.smoothness.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(percent) = range.value().parse::<f64>() {
                input.borrow_mut().smoothness_request = Some(percent / 100.0);
            }
        });
        let _ = hud
            .smoothness
            .add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().undo = true;
        });
        let _ = hud
            .undo
            .add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().reset_camera = true;
        });
        let _ = hud
            .reset
            .add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().frame_scene = true;
        });
        let _ = hud
            .frame
            .add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let canvas = hud.canvas.clone();
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(promise) = canvas.request_fullscreen() {
                let _ = promise;
            }
        });
        let _ = hud
            .fullscreen
            .add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
}

struct Hud {
    title: HtmlElement,
    fps: HtmlElement,
    stats: HtmlElement,
    stream: HtmlElement,
    status: HtmlElement,
    overlay: HtmlElement,
    overlay_text: HtmlElement,
    spinner: HtmlElement,
    start_button: HtmlElement,
    viewer_ui: HtmlElement,
    adapter: Option<HtmlElement>,
    scene_select: HtmlSelectElement,
    quality_select: HtmlSelectElement,
    shadows: HtmlInputElement,
    edit_mode: HtmlSelectElement,
    brush: HtmlInputElement,
    brush_value: HtmlElement,
    smoothness: HtmlInputElement,
    smooth_value: HtmlElement,
    undo: HtmlElement,
    reset: HtmlElement,
    frame: HtmlElement,
    fullscreen: HtmlElement,
    canvas: HtmlCanvasElement,
}

impl Hud {
    fn new(document: &Document) -> Result<Self, JsValue> {
        Ok(Self {
            title: element(document, "hud-title")?,
            fps: element(document, "hud-fps")?,
            stats: element(document, "hud-stats")?,
            stream: element(document, "hud-stream")?,
            status: element(document, "hud-status")?,
            overlay: element(document, "overlay")?,
            overlay_text: element(document, "overlay-text")?,
            spinner: element(document, "spinner")?,
            start_button: element(document, "start")?,
            viewer_ui: element(document, "viewer-ui")?,
            adapter: document
                .get_element_by_id("adapter")
                .map(|el| el.unchecked_into()),
            scene_select: element(document, "scene")?,
            quality_select: element(document, "quality")?,
            shadows: element(document, "shadows")?,
            edit_mode: element(document, "edit-mode")?,
            brush: element(document, "brush")?,
            brush_value: element(document, "brush-value")?,
            smoothness: element(document, "smoothness")?,
            smooth_value: element(document, "smooth-value")?,
            undo: element(document, "undo")?,
            reset: element(document, "reset")?,
            frame: element(document, "frame")?,
            fullscreen: element(document, "fullscreen")?,
            canvas: element(document, "view")?,
        })
    }

    fn set_overlay(&self, visible: bool, text: &str) {
        self.overlay
            .style()
            .set_property("display", if visible { "flex" } else { "none" })
            .ok();
        self.overlay_text.set_inner_text(text);
        self.spinner.set_hidden(!visible);
        self.start_button.set_hidden(true);
    }

    fn show_start(&self, message: &str) {
        self.set_overlay(true, message);
        self.spinner.set_hidden(true);
        self.start_button.set_hidden(false);
        let _ = self.start_button.focus();
    }

    fn adapter(&self) -> Option<&HtmlElement> {
        self.adapter.as_ref()
    }
}

fn element<T: JsCast>(document: &Document, id: &str) -> Result<T, JsValue> {
    document
        .get_element_by_id(id)
        .ok_or_else(|| JsValue::from_str(&format!("missing #{id}")))?
        .dyn_into::<T>()
        .map_err(|_| JsValue::from_str(&format!("#{id} has the wrong element type")))
}

/// A timer-driven frame loop.
///
/// `requestAnimationFrame` is the usual choice, but headless Chrome (needed for
/// screenshots in CI) does not reliably drive it for a WebGPU canvas. A 16 ms
/// timer still yields to the compositor between frames, and the swap chain's
/// FIFO present mode paces it to the display.
fn start_loop(state: Rc<RefCell<App>>) {
    let frame_slot: Rc<RefCell<Option<Closure<dyn FnMut()>>>> = Rc::new(RefCell::new(None));
    let loop_slot = Rc::clone(&frame_slot);
    *frame_slot.borrow_mut() = Some(Closure::wrap(Box::new(move || {
        let keep_going = match state.try_borrow_mut() {
            Ok(mut app) => app.frame(),
            Err(_) => true,
        };
        if keep_going {
            schedule(&loop_slot);
        }
    }) as Box<dyn FnMut()>));
    schedule(&frame_slot);
    // The loop owns itself for the lifetime of the page.
    std::mem::forget(frame_slot);
}

fn schedule(slot: &Rc<RefCell<Option<Closure<dyn FnMut()>>>>) {
    if let Some(window) = web_sys::window() {
        if let Some(closure) = slot.borrow().as_ref() {
            let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(
                closure.as_ref().unchecked_ref(),
                16,
            );
        }
    }
}

fn set_global(key: &str, value: &JsValue) {
    if let Some(window) = web_sys::window() {
        let _ = js_sys::Reflect::set(&window, &JsValue::from_str(key), value);
    }
}

/// Resolve after the browser has had a chance to paint the current DOM.
///
/// A macrotask (timer) rather than a microtask: paint happens between tasks.
async fn next_frame() {
    let Some(window) = web_sys::window() else {
        return;
    };
    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        let callback = Closure::once_into_js(move || {
            let _ = resolve.call0(&JsValue::NULL);
        });
        let _ = window
            .set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), 0);
    });
    let _ = JsFuture::from(promise).await;
}
