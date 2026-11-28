//! Pointer, wheel, and keyboard input for the canvas viewer.
//!
//! Handlers only record intent into [`Input`]; the frame loop applies it. That
//! keeps event callbacks off the renderer borrow and makes a frame's camera
//! update one coherent step.

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::rc::Rc;

use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use web_sys::{
    AddEventListenerOptions, HtmlCanvasElement, KeyboardEvent, MouseEvent, PointerEvent, WheelEvent,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DragMode {
    Orbit,
    Pan,
}

#[derive(Default)]
pub struct Input {
    keys: HashSet<String>,
    drag: Option<DragMode>,
    last_x: f64,
    last_y: f64,
    drag_dx: f64,
    drag_dy: f64,
    press_button: Option<i16>,
    press_moved: f64,
    scroll: f64,
    viewport_height: f64,
    clicks: VecDeque<(f64, f64)>,
    pointer_locked: bool,
    pointer_lock_error: bool,
    look_dx: f64,
    look_dy: f64,
    pub edit_mode_request: Option<u8>,
    pub brush_request: Option<f64>,
    pub smoothness_request: Option<f64>,
    pub edit_toggle: bool,
    pub edit_swap: bool,
    pub undo: bool,
    pub brush_minus: bool,
    pub brush_plus: bool,
    pub scene_request: Option<usize>,
    pub quality_request: Option<usize>,
    pub shadows_request: Option<bool>,
    pub reset_camera: bool,
    pub frame_scene: bool,
    pub cycle_debug: bool,
    pub toggle_help: bool,
}

impl Input {
    pub fn begin_drag(&mut self, mode: DragMode, button: i16, x: f64, y: f64) {
        self.drag = Some(mode);
        self.press_button = Some(button);
        self.press_moved = 0.0;
        self.last_x = x;
        self.last_y = y;
        self.drag_dx = 0.0;
        self.drag_dy = 0.0;
    }

    pub fn drag_to(&mut self, x: f64, y: f64) {
        if self.drag.is_some() {
            let dx = x - self.last_x;
            let dy = y - self.last_y;
            self.drag_dx += dx;
            self.drag_dy += dy;
            self.press_moved += dx.abs() + dy.abs();
            self.last_x = x;
            self.last_y = y;
        }
    }

    pub fn set_pointer_locked(&mut self, locked: bool) {
        self.pointer_locked = locked;
        self.look_dx = 0.0;
        self.look_dy = 0.0;
    }

    pub fn add_look(&mut self, dx: f64, dy: f64) {
        if self.pointer_locked {
            self.look_dx += dx;
            self.look_dy += dy;
        }
    }

    /// Finish a drag; a left press that barely moved becomes a click.
    pub fn end_drag(&mut self, button: i16, x: f64, y: f64) {
        if button == 0 && self.press_moved < 5.0 {
            self.clicks.push_back((x, y));
        }
        self.drag = None;
        self.press_button = None;
    }

    /// Finish a drag without producing a click (`pointercancel`,
    /// `lostpointercapture`, which the browser fires after `pointerup`).
    pub fn cancel_drag(&mut self) {
        self.drag = None;
        self.press_button = None;
    }

    pub fn dragging(&self) -> bool {
        self.drag.is_some()
    }

    pub fn take_drag(&mut self) -> Option<(DragMode, f64, f64)> {
        let mode = self.drag?;
        let delta = (self.drag_dx, self.drag_dy);
        self.drag_dx = 0.0;
        self.drag_dy = 0.0;
        Some((mode, delta.0, delta.1))
    }

    pub fn add_scroll(&mut self, delta: f64) {
        self.scroll += delta;
    }

    pub fn take_scroll(&mut self) -> f64 {
        std::mem::take(&mut self.scroll)
    }

    pub fn set_viewport_height(&mut self, height: f64) {
        self.viewport_height = height;
    }

    pub fn key_down(&self, code: &str) -> bool {
        self.keys.contains(code)
    }

    pub fn axis(&self, negative: &str, positive: &str) -> f64 {
        f64::from(self.key_down(positive)) - f64::from(self.key_down(negative))
    }

    /// Take this frame's one-shot actions and held-key state.
    pub fn take_frame(&mut self) -> FrameInput {
        FrameInput {
            scene_request: self.scene_request.take(),
            quality_request: self.quality_request.take(),
            shadows_request: self.shadows_request.take(),
            reset_camera: std::mem::take(&mut self.reset_camera),
            frame_scene: std::mem::take(&mut self.frame_scene),
            cycle_debug: std::mem::take(&mut self.cycle_debug),
            toggle_help: std::mem::take(&mut self.toggle_help),
            drag: self.take_drag(),
            scroll: self.take_scroll(),
            forward: self.axis("KeyS", "KeyW"),
            right: self.axis("KeyA", "KeyD"),
            up: self.axis("KeyQ", "KeyE"),
            fast: self.keys.contains("ShiftLeft") || self.keys.contains("ShiftRight"),
            slow: self.keys.contains("ControlLeft") || self.keys.contains("ControlRight"),
            viewport_height: self.viewport_height,
            click: self.clicks.pop_front(),
            look: if self.pointer_locked && (self.look_dx != 0.0 || self.look_dy != 0.0) {
                let look = (self.look_dx, self.look_dy);
                self.look_dx = 0.0;
                self.look_dy = 0.0;
                Some(look)
            } else {
                None
            },
            pointer_locked: self.pointer_locked,
            pointer_lock_error: std::mem::take(&mut self.pointer_lock_error),
            edit_mode_request: self.edit_mode_request.take(),
            brush_request: self.brush_request.take(),
            smoothness_request: self.smoothness_request.take(),
            edit_toggle: std::mem::take(&mut self.edit_toggle),
            edit_swap: std::mem::take(&mut self.edit_swap),
            undo: std::mem::take(&mut self.undo),
            brush_minus: std::mem::take(&mut self.brush_minus),
            brush_plus: std::mem::take(&mut self.brush_plus),
        }
    }
}

/// The input state a single frame consumes.
pub struct FrameInput {
    pub scene_request: Option<usize>,
    pub quality_request: Option<usize>,
    pub shadows_request: Option<bool>,
    pub reset_camera: bool,
    pub frame_scene: bool,
    pub cycle_debug: bool,
    pub toggle_help: bool,
    pub drag: Option<(DragMode, f64, f64)>,
    pub scroll: f64,
    pub forward: f64,
    pub right: f64,
    pub up: f64,
    pub fast: bool,
    pub slow: bool,
    pub viewport_height: f64,
    pub click: Option<(f64, f64)>,
    pub look: Option<(f64, f64)>,
    pub pointer_locked: bool,
    pub pointer_lock_error: bool,
    pub edit_mode_request: Option<u8>,
    pub brush_request: Option<f64>,
    pub smoothness_request: Option<f64>,
    pub edit_toggle: bool,
    pub edit_swap: bool,
    pub undo: bool,
    pub brush_minus: bool,
    pub brush_plus: bool,
}

/// Keeps the event closures alive for the page's lifetime.
pub struct InputHandlers {
    _closures: Vec<Closure<dyn FnMut(web_sys::Event)>>,
}

pub fn install(canvas: &HtmlCanvasElement, input: Rc<RefCell<Input>>) -> InputHandlers {
    let mut closures: Vec<Closure<dyn FnMut(web_sys::Event)>> = Vec::new();

    // Pointer down: choose orbit vs pan and capture the pointer.
    {
        let input = Rc::clone(&input);
        let canvas_for_capture = canvas.clone();
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                return;
            };
            let button = pointer.button();
            let mode = if button == 0 && !pointer.shift_key() {
                DragMode::Orbit
            } else if button == 0 || button == 1 || button == 2 {
                DragMode::Pan
            } else {
                return;
            };
            let mut state = input.borrow_mut();
            state.begin_drag(
                mode,
                button,
                pointer.client_x() as f64,
                pointer.client_y() as f64,
            );
            let _ = canvas_for_capture.set_pointer_capture(pointer.pointer_id());
            pointer.prevent_default();
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("pointerdown", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // Pointer move: accumulate drag deltas.
    {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                return;
            };
            let mut state = input.borrow_mut();
            if state.pointer_locked {
                return;
            }
            if state.dragging() {
                state.drag_to(pointer.client_x() as f64, pointer.client_y() as f64);
            }
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("pointermove", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // Pointer up: end the drag. A left press that barely moved is a click (the
    // edit tool uses it to pick a surface).
    {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let (button, x, y) = event
                .dyn_into::<PointerEvent>()
                .map(|pointer| {
                    (
                        pointer.button(),
                        pointer.client_x() as f64,
                        pointer.client_y() as f64,
                    )
                })
                .unwrap_or((-1, 0.0, 0.0));
            input.borrow_mut().end_drag(button, x, y);
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("pointerup", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }
    // Cancel and capture loss only end the drag; counting them as clicks would
    // stamp twice for one press.
    for name in ["pointercancel", "lostpointercapture"] {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
            input.borrow_mut().cancel_drag();
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback(name, closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // Right-drag is a pan, not a context menu.
    {
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            event.prevent_default();
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("contextmenu", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // Wheel zoom. Non-passive so the page does not scroll behind the viewer.
    {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(wheel) = event.dyn_into::<WheelEvent>() else {
                return;
            };
            wheel.prevent_default();
            let scale = match wheel.delta_mode() {
                1 => 16.0,
                2 => 400.0,
                _ => 1.0,
            };
            input.borrow_mut().add_scroll(wheel.delta_y() * scale);
        }) as Box<dyn FnMut(web_sys::Event)>);
        let options = AddEventListenerOptions::new();
        options.set_passive(false);
        canvas
            .add_event_listener_with_callback_and_add_event_listener_options(
                "wheel",
                closure.as_ref().unchecked_ref(),
                &options,
            )
            .ok();
        closures.push(closure);
    }

    // Keyboard on the window so keys work before the canvas is focused.
    if let Some(window) = web_sys::window() {
        let lock_canvas = canvas.clone();
        {
            let input = Rc::clone(&input);
            let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                let Ok(key) = event.dyn_into::<KeyboardEvent>() else {
                    return;
                };
                let code = key.code();
                let mut state = input.borrow_mut();
                if key.type_() == "keydown" {
                    state.keys.insert(code.clone());
                    // One-shot actions ignore auto-repeat; holding F must not
                    // bounce pointer lock on and off.
                    if !key.repeat() {
                        match code.as_str() {
                            "KeyR" => state.reset_camera = true,
                            "KeyG" => state.frame_scene = true,
                            "KeyV" => state.cycle_debug = true,
                            "KeyH" => state.toggle_help = true,
                            "KeyT" => state.edit_toggle = true,
                            "KeyX" => state.edit_swap = true,
                            "KeyZ" => state.undo = true,
                            "BracketLeft" => state.brush_minus = true,
                            "BracketRight" => state.brush_plus = true,
                            "KeyF" => {
                                if let Some(document) =
                                    web_sys::window().and_then(|window| window.document())
                                {
                                    if document.pointer_lock_element().is_some() {
                                        document.exit_pointer_lock();
                                    } else {
                                        lock_canvas.request_pointer_lock();
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                } else {
                    state.keys.remove(&code);
                }
            }) as Box<dyn FnMut(web_sys::Event)>);
            window
                .add_event_listener_with_callback("keydown", closure.as_ref().unchecked_ref())
                .ok();
            closures.push(closure);
        }
        {
            let input = Rc::clone(&input);
            let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                let Ok(key) = event.dyn_into::<KeyboardEvent>() else {
                    return;
                };
                input.borrow_mut().keys.remove(&key.code());
            }) as Box<dyn FnMut(web_sys::Event)>);
            window
                .add_event_listener_with_callback("keyup", closure.as_ref().unchecked_ref())
                .ok();
            closures.push(closure);
        }
        if let Some(document) = window.document() {
            {
                let input = Rc::clone(&input);
                let locked_document = document.clone();
                let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
                    let locked = locked_document.pointer_lock_element().is_some();
                    input.borrow_mut().set_pointer_locked(locked);
                }) as Box<dyn FnMut(web_sys::Event)>);
                document
                    .add_event_listener_with_callback(
                        "pointerlockchange",
                        closure.as_ref().unchecked_ref(),
                    )
                    .ok();
                closures.push(closure);
            }
            {
                let input = Rc::clone(&input);
                let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
                    input.borrow_mut().pointer_lock_error = true;
                }) as Box<dyn FnMut(web_sys::Event)>);
                document
                    .add_event_listener_with_callback(
                        "pointerlockerror",
                        closure.as_ref().unchecked_ref(),
                    )
                    .ok();
                closures.push(closure);
            }
            // Pointer lock reports motion as mousemove. pointermove also fires
            // but is ignored above while locked, so movement is counted once.
            {
                let input = Rc::clone(&input);
                let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                    let Ok(mouse) = event.dyn_into::<MouseEvent>() else {
                        return;
                    };
                    input
                        .borrow_mut()
                        .add_look(mouse.movement_x() as f64, mouse.movement_y() as f64);
                }) as Box<dyn FnMut(web_sys::Event)>);
                document
                    .add_event_listener_with_callback("mousemove", closure.as_ref().unchecked_ref())
                    .ok();
                closures.push(closure);
            }
        }
    }

    InputHandlers {
        _closures: closures,
    }
}

/// Track the canvas' CSS height so pan sensitivity is in screen points.
pub fn watch_viewport(canvas: &HtmlCanvasElement, input: Rc<RefCell<Input>>) -> InputHandlers {
    let mut closures: Vec<Closure<dyn FnMut(web_sys::Event)>> = Vec::new();
    if let Some(window) = web_sys::window() {
        let canvas = canvas.clone();
        let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
            let height = canvas.client_height() as f64;
            input.borrow_mut().set_viewport_height(height);
        }) as Box<dyn FnMut(web_sys::Event)>);
        let options = AddEventListenerOptions::new();
        options.set_passive(true);
        window
            .add_event_listener_with_callback_and_add_event_listener_options(
                "resize",
                closure.as_ref().unchecked_ref(),
                &options,
            )
            .ok();
        closures.push(closure);
    }
    InputHandlers {
        _closures: closures,
    }
}

/// Read `?key=value` from the page URL.
pub fn query_param(key: &str) -> Option<String> {
    let window = web_sys::window()?;
    let search = window.location().search().ok()?;
    let query = search.strip_prefix('?')?;
    for pair in query.split('&') {
        let Some((name, value)) = pair.split_once('=') else {
            continue;
        };
        if name == key {
            return Some(js_sys::decode_uri_component(value).ok()?.as_string()?);
        }
    }
    None
}
