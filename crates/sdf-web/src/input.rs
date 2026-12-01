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
    AddEventListenerOptions, Element, HtmlCanvasElement, HtmlElement, KeyboardEvent, MouseEvent,
    PointerEvent, WheelEvent,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DragMode {
    Orbit,
    Pan,
}

/// Map `Digit1`..`Digit9` (and the numpad equivalents) to a brush preset.
fn brush_preset(code: &str) -> Option<u8> {
    let digit = code
        .strip_prefix("Digit")
        .or_else(|| code.strip_prefix("Numpad"))?
        .parse::<u8>()
        .ok()?;
    (1..=9).contains(&digit).then_some(digit)
}

enum PointerGesture {
    Drag(DragMode),
    Paint,
}

pub struct BrushPress {
    pub position: (f64, f64),
    pub timestamp: f64,
}

#[derive(Default)]
pub struct Input {
    keys: HashSet<String>,
    gesture: Option<PointerGesture>,
    pointer_id: Option<i32>,
    last_x: f64,
    last_y: f64,
    cursor: Option<(f64, f64)>,
    drag_dx: f64,
    drag_dy: f64,
    scroll: f64,
    viewport_height: f64,
    brush_enabled: bool,
    brush_presses: VecDeque<BrushPress>,
    started: bool,
    pointer_locked: bool,
    pointer_lock_error: bool,
    walking: bool,
    jump: bool,
    look_dx: f64,
    look_dy: f64,
    /// On-screen joystick deflection, each axis in -1..=1 (x right, y forward).
    touch_move: (f64, f64),
    pub edit_mode_request: Option<u8>,
    pub brush_request: Option<f64>,
    pub brush_preset: Option<u8>,
    pub smoothness_request: Option<f64>,
    pub edit_toggle: bool,
    pub edit_swap: bool,
    pub shoot: bool,
    pub cut_pipe_toggle: bool,
    pub smooth_union_toggle: bool,
    pub undo: bool,
    pub brush_minus: bool,
    pub brush_plus: bool,
    pub scene_request: Option<usize>,
    pub quality_request: Option<usize>,
    pub shadows_request: Option<bool>,
    pub reset_camera: bool,
    pub frame_scene: bool,
    pub cycle_debug: bool,
    pub toggle_ui: bool,
}

impl Input {
    pub fn new(walking: bool) -> Self {
        Self {
            walking,
            ..Self::default()
        }
    }

    pub fn set_brush_enabled(&mut self, enabled: bool) {
        self.brush_enabled = enabled;
        if !enabled {
            self.brush_presses.clear();
            if matches!(self.gesture, Some(PointerGesture::Paint)) {
                self.end_pointer();
            }
        }
    }

    fn begin_pointer(&mut self, pointer: &PointerEvent) -> bool {
        if !self.started || self.pointer_id.is_some() {
            return false;
        }
        let x = f64::from(pointer.client_x());
        let y = f64::from(pointer.client_y());
        let shift = pointer.shift_key();
        let gesture = match pointer.button() {
            0 if !shift && self.brush_enabled => {
                self.brush_presses.push_back(BrushPress {
                    position: (x, y),
                    timestamp: pointer.time_stamp(),
                });
                PointerGesture::Paint
            }
            0 if !shift => PointerGesture::Drag(DragMode::Orbit),
            0..=2 => PointerGesture::Drag(DragMode::Pan),
            _ => return false,
        };
        self.gesture = Some(gesture);
        self.pointer_id = Some(pointer.pointer_id());
        self.last_x = x;
        self.last_y = y;
        self.cursor = Some((x, y));
        self.drag_dx = 0.0;
        self.drag_dy = 0.0;
        true
    }

    fn move_pointer(&mut self, id: i32, buttons: u16, x: f64, y: f64) {
        if !self.pointer_locked {
            // Track hover as well as drags so B can fire at the cursor.
            self.cursor = Some((x, y));
        }
        if self.pointer_id != Some(id) {
            return;
        }
        if matches!(self.gesture, Some(PointerGesture::Paint)) && buttons & 1 == 0 {
            // A chorded mouse release can arrive as pointermove.
            self.end_pointer();
        } else if !self.pointer_locked {
            if matches!(self.gesture, Some(PointerGesture::Drag(_))) {
                self.drag_dx += x - self.last_x;
                self.drag_dy += y - self.last_y;
            }
            self.last_x = x;
            self.last_y = y;
        }
    }

    pub fn set_pointer_locked(&mut self, locked: bool) {
        if self.pointer_locked != locked {
            self.cancel_pointer();
        }
        self.started |= locked;
        self.pointer_locked = locked;
        self.cursor = None;
        self.look_dx = 0.0;
        self.look_dy = 0.0;
    }

    /// Starts the viewer without pointer lock, for touch devices that have none.
    pub fn start_without_lock(&mut self) {
        self.started = true;
    }

    pub fn add_look(&mut self, dx: f64, dy: f64) {
        if self.pointer_locked {
            self.look_dx += dx;
            self.look_dy += dy;
        }
    }

    fn end_pointer(&mut self) {
        self.gesture = None;
        self.pointer_id = None;
    }

    pub fn cancel_pointer(&mut self) {
        self.end_pointer();
        self.brush_presses.clear();
    }

    pub fn take_drag(&mut self) -> Option<(DragMode, f64, f64)> {
        let Some(PointerGesture::Drag(mode)) = self.gesture else {
            return None;
        };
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
            toggle_ui: std::mem::take(&mut self.toggle_ui),
            started: self.started,
            walking: self.walking,
            jump: std::mem::take(&mut self.jump),
            drag: self.take_drag(),
            scroll: self.take_scroll(),
            forward: (self.axis("KeyS", "KeyW") + self.touch_move.1).clamp(-1.0, 1.0),
            right: (self.axis("KeyA", "KeyD") + self.touch_move.0).clamp(-1.0, 1.0),
            up: self.axis("KeyQ", "KeyE"),
            fast: self.keys.contains("ShiftLeft") || self.keys.contains("ShiftRight"),
            slow: self.keys.contains("ControlLeft") || self.keys.contains("ControlRight"),
            viewport_height: self.viewport_height,
            brush_press: self.brush_presses.pop_front(),
            brush_held: matches!(self.gesture, Some(PointerGesture::Paint))
                .then_some((self.last_x, self.last_y)),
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
            brush_preset: self.brush_preset.take(),
            smoothness_request: self.smoothness_request.take(),
            edit_toggle: std::mem::take(&mut self.edit_toggle),
            edit_swap: std::mem::take(&mut self.edit_swap),
            shoot: std::mem::take(&mut self.shoot),
            cursor: self.cursor,
            cut_pipe_toggle: std::mem::take(&mut self.cut_pipe_toggle),
            smooth_union_toggle: std::mem::take(&mut self.smooth_union_toggle),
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
    pub toggle_ui: bool,
    pub started: bool,
    pub walking: bool,
    pub jump: bool,
    pub drag: Option<(DragMode, f64, f64)>,
    pub scroll: f64,
    pub forward: f64,
    pub right: f64,
    pub up: f64,
    pub fast: bool,
    pub slow: bool,
    pub viewport_height: f64,
    pub brush_press: Option<BrushPress>,
    pub brush_held: Option<(f64, f64)>,
    pub look: Option<(f64, f64)>,
    pub pointer_locked: bool,
    pub pointer_lock_error: bool,
    pub edit_mode_request: Option<u8>,
    pub brush_request: Option<f64>,
    pub brush_preset: Option<u8>,
    pub smoothness_request: Option<f64>,
    pub edit_toggle: bool,
    pub edit_swap: bool,
    pub shoot: bool,
    pub cursor: Option<(f64, f64)>,
    pub cut_pipe_toggle: bool,
    pub smooth_union_toggle: bool,
    pub undo: bool,
    pub brush_minus: bool,
    pub brush_plus: bool,
}

/// Keeps the event closures alive for the page's lifetime.
pub struct InputHandlers {
    _closures: Vec<Closure<dyn FnMut(web_sys::Event)>>,
}

/// True when the primary input is a touch screen, where pointer lock does not exist.
pub fn is_touch_primary() -> bool {
    web_sys::window()
        .and_then(|w| w.match_media("(pointer: coarse)").ok().flatten())
        .is_some_and(|m| m.matches())
}

pub fn install(
    canvas: &HtmlCanvasElement,
    start_button: &HtmlElement,
    input: Rc<RefCell<Input>>,
) -> InputHandlers {
    let mut closures: Vec<Closure<dyn FnMut(web_sys::Event)>> = Vec::new();

    {
        let canvas = canvas.clone();
        let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
            // Pointer lock needs the browser's click activation, so request it
            // here instead of deferring it to the frame loop.
            canvas.request_pointer_lock();
        }) as Box<dyn FnMut(web_sys::Event)>);
        start_button
            .add_event_listener_with_callback("click", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // A press starts either a camera gesture or a brush stroke.
    {
        let input = Rc::clone(&input);
        let canvas_for_capture = canvas.clone();
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                return;
            };
            let mut state = input.borrow_mut();
            if state.begin_pointer(&pointer) {
                if !state.pointer_locked {
                    let _ = canvas_for_capture.set_pointer_capture(pointer.pointer_id());
                }
                pointer.prevent_default();
            }
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("pointerdown", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // Pointer move: update the brush position or the camera drag.
    {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                return;
            };
            input.borrow_mut().move_pointer(
                pointer.pointer_id(),
                pointer.buttons(),
                pointer.client_x() as f64,
                pointer.client_y() as f64,
            );
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("pointermove", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // A release preserves the initial stamp even if it happened between frames.
    for name in ["pointerup", "pointercancel", "lostpointercapture"] {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                return;
            };
            let mut state = input.borrow_mut();
            if state.pointer_id == Some(pointer.pointer_id()) {
                if name == "pointerup" {
                    state.end_pointer();
                } else {
                    state.cancel_pointer();
                }
            }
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
        {
            let input = Rc::clone(&input);
            let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
                let mut state = input.borrow_mut();
                state.cancel_pointer();
                state.keys.clear();
            }) as Box<dyn FnMut(web_sys::Event)>);
            window
                .add_event_listener_with_callback("blur", closure.as_ref().unchecked_ref())
                .ok();
            closures.push(closure);
        }
        let lock_canvas = canvas.clone();
        {
            let input = Rc::clone(&input);
            let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                let Ok(key) = event.dyn_into::<KeyboardEvent>() else {
                    return;
                };
                let code = key.code();
                let mut state = input.borrow_mut();
                if !state.started {
                    return;
                }
                if key.type_() == "keydown" {
                    state.keys.insert(code.clone());
                    if code == "Space" && state.walking {
                        key.prevent_default();
                    }
                    // One-shot actions ignore auto-repeat; holding F must not
                    // bounce pointer lock on and off.
                    if !key.repeat() {
                        match code.as_str() {
                            "KeyR" => state.reset_camera = true,
                            "KeyG" => state.frame_scene = true,
                            "KeyV" => state.cycle_debug = true,
                            "KeyH" => state.toggle_ui = true,
                            "KeyC" if !key.ctrl_key() && !key.meta_key() && !key.alt_key() => {
                                state.walking = !state.walking;
                                state.jump = false;
                            }
                            "Space" if state.walking => state.jump = true,
                            "KeyT" => state.edit_toggle = true,
                            "KeyX" => state.edit_swap = true,
                            "KeyK"
                                if !key.ctrl_key()
                                    && !key.meta_key()
                                    && !key.alt_key()
                                    && !key.shift_key() =>
                            {
                                state.cut_pipe_toggle ^= true;
                            }
                            "KeyU" if !key.ctrl_key() && !key.meta_key() && !key.alt_key() => {
                                state.smooth_union_toggle ^= true;
                            }
                            "KeyZ" => state.undo = true,
                            "KeyB" if !key.ctrl_key() && !key.meta_key() && !key.alt_key() => {
                                state.shoot = true;
                            }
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
                        if !key.ctrl_key() && !key.meta_key() && !key.alt_key() {
                            if let Some(preset) = brush_preset(&code) {
                                state.brush_preset = Some(preset);
                            }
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
                let lock_target = canvas.unchecked_ref::<Element>().clone();
                let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
                    let locked =
                        locked_document.pointer_lock_element().as_ref() == Some(&lock_target);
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

/// Joystick travel, in CSS pixels, that reads as full deflection.
const JOYSTICK_RADIUS: f64 = 56.0;

/// Wire up the on-screen joystick and toolbar. Every element is optional, so
/// pages without the touch markup (and desktop, where it is hidden) are fine.
pub fn install_touch_controls(input: Rc<RefCell<Input>>) -> InputHandlers {
    let mut closures: Vec<Closure<dyn FnMut(web_sys::Event)>> = Vec::new();
    let Some(document) = web_sys::window().and_then(|window| window.document()) else {
        return InputHandlers {
            _closures: closures,
        };
    };

    if let Some(zone) = document
        .get_element_by_id("joystick")
        .and_then(|el| el.dyn_into::<HtmlElement>().ok())
    {
        let knob = document
            .get_element_by_id("joystick-knob")
            .and_then(|el| el.dyn_into::<HtmlElement>().ok());
        let base = document
            .get_element_by_id("joystick-base")
            .and_then(|el| el.dyn_into::<HtmlElement>().ok());
        // (pointer id, origin x, origin y) of the finger driving the stick.
        let active: Rc<RefCell<Option<(i32, f64, f64)>>> = Rc::new(RefCell::new(None));

        let show = {
            let base = base.clone();
            let knob = knob.clone();
            move |origin: Option<(f64, f64)>, dx: f64, dy: f64| {
                if let Some(base) = &base {
                    base.set_hidden(origin.is_none());
                    if let Some((x, y)) = origin {
                        let style = base.style();
                        let _ = style.set_property("left", &format!("{x}px"));
                        let _ = style.set_property("top", &format!("{y}px"));
                    }
                }
                if let Some(knob) = &knob {
                    let _ = knob
                        .style()
                        .set_property("transform", &format!("translate({dx}px, {dy}px)"));
                }
            }
        };
        let show = Rc::new(show);

        {
            let (input, active, show, zone_for_capture) = (
                Rc::clone(&input),
                Rc::clone(&active),
                Rc::clone(&show),
                zone.clone(),
            );
            let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                    return;
                };
                pointer.prevent_default();
                if active.borrow().is_some() {
                    return;
                }
                let origin = (f64::from(pointer.client_x()), f64::from(pointer.client_y()));
                *active.borrow_mut() = Some((pointer.pointer_id(), origin.0, origin.1));
                let _ = zone_for_capture.set_pointer_capture(pointer.pointer_id());
                input.borrow_mut().touch_move = (0.0, 0.0);
                show(Some(origin), 0.0, 0.0);
            }) as Box<dyn FnMut(web_sys::Event)>);
            zone.add_event_listener_with_callback("pointerdown", closure.as_ref().unchecked_ref())
                .ok();
            closures.push(closure);
        }
        {
            let (input, active, show) = (Rc::clone(&input), Rc::clone(&active), Rc::clone(&show));
            let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                    return;
                };
                let Some((id, ox, oy)) = *active.borrow() else {
                    return;
                };
                if id != pointer.pointer_id() {
                    return;
                }
                let mut dx = f64::from(pointer.client_x()) - ox;
                let mut dy = f64::from(pointer.client_y()) - oy;
                let length = dx.hypot(dy);
                if length > JOYSTICK_RADIUS {
                    dx *= JOYSTICK_RADIUS / length;
                    dy *= JOYSTICK_RADIUS / length;
                }
                // Screen y grows downward; pushing the stick up walks forward.
                input.borrow_mut().touch_move = (dx / JOYSTICK_RADIUS, -dy / JOYSTICK_RADIUS);
                show(Some((ox, oy)), dx, dy);
            }) as Box<dyn FnMut(web_sys::Event)>);
            zone.add_event_listener_with_callback("pointermove", closure.as_ref().unchecked_ref())
                .ok();
            closures.push(closure);
        }
        for name in ["pointerup", "pointercancel", "lostpointercapture"] {
            let (input, active, show) = (Rc::clone(&input), Rc::clone(&active), Rc::clone(&show));
            let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                    return;
                };
                if active
                    .borrow()
                    .is_some_and(|(id, ..)| id == pointer.pointer_id())
                {
                    *active.borrow_mut() = None;
                    input.borrow_mut().touch_move = (0.0, 0.0);
                    show(None, 0.0, 0.0);
                }
            }) as Box<dyn FnMut(web_sys::Event)>);
            zone.add_event_listener_with_callback(name, closure.as_ref().unchecked_ref())
                .ok();
            closures.push(closure);
        }
    }

    // Toolbar buttons fire on pointerdown for the lowest latency.
    type Action = fn(&mut Input);
    let buttons: [(&str, Action); 7] = [
        ("touch-edit", |i| i.edit_toggle = true),
        ("touch-swap", |i| i.edit_swap = true),
        ("touch-minus", |i| i.brush_minus = true),
        ("touch-plus", |i| i.brush_plus = true),
        ("touch-undo", |i| i.undo = true),
        ("touch-jump", |i| i.jump = i.walking),
        ("touch-shoot", |i| i.shoot = true),
    ];
    for (id, action) in buttons {
        let Some(button) = document.get_element_by_id(id) else {
            continue;
        };
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            event.prevent_default();
            let mut state = input.borrow_mut();
            if state.started {
                action(&mut state);
            }
        }) as Box<dyn FnMut(web_sys::Event)>);
        button
            .add_event_listener_with_callback("pointerdown", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    InputHandlers {
        _closures: closures,
    }
}
