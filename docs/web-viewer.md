# Browser viewer: wasm + WebGPU

`crates/sdf-web` is the browser shell for the field-only clipmap. It is the
product renderer without a window system: WebGPU through `wgpu`, a DOM HUD, and
a timer-driven frame loop. The native `sdf-app` keeps winit/egui and the debug
backends; this shell deliberately has one backend, the clipmap.

![Browser clipmap viewer on the 2 km world](../artifacts/web_large_world.png)

## Run it

Requirements: the `wasm32-unknown-unknown` target, `wasm-bindgen-cli` 0.2.100,
and a WebGPU browser (Chrome/Edge 113+, Safari 18+, Firefox Nightly).

```bash
# Build the wasm bundle into web/pkg, then serve web/ on http://127.0.0.1:8080/
./scripts/build_web.sh --serve
```

Or build and serve separately:

```bash
./scripts/build_web.sh
python3 -m http.server 8080 --directory web
```

Open <http://127.0.0.1:8080/>. The page must be served over HTTP(S); `file://`
will not load the wasm module. The viewer loads `fbm_world` by default. Click
**Start** after loading to capture the pointer and begin walking. The brush
starts in **Smooth subtract** mode with a **0.5 m** radius and **80%** smoothness.

`--dev` builds an unoptimized wasm binary (fast to compile, much slower to run).

## Controls

| Input | Action |
|---|---|
| Left drag with editing off | Orbit, or look around in walking mode |
| Right drag / Shift+left drag | Pan |
| Wheel | Zoom |
| W/A/S/D | Fly or walk forward/left/back/right |
| Q/E | Fly down/up |
| Shift / Ctrl | 4× / 0.25× fly speed |
| R / G | Reset camera / frame the scene |
| V | Cycle debug views (shaded, depth, normal, steps, hit, SDF, level, updates, shadow) |
| H | Show or hide the HUD, controls, and help |
| F | Capture the pointer for first-person look (press F again or Esc to release) |
| C | Toggle walking with gravity and distance-field footing |
| Space | Jump from a surface in walking mode |
| Edit select | Off · Add sphere · Cut sphere · Smooth union · Smooth subtract |
| Brush slider | Sphere radius, 0.1–4 m (the keyboard goes to 8 m) |
| Smooth slider | Blend width as a percentage of the radius (smooth modes only) |
| T | Toggle the brush off/on, restoring the last mode |
| Left press / hold with editing on | Stamp one sphere / paint repeated stamps |
| X | Swap add ↔ cut (or smooth union ↔ smooth subtract) |
| Z | Undo the last authored edit |
| `[` / `]` | Shrink / grow the brush radius (0.05–8 m) |

**Pointer lock.** Press **Esc** to release the pointer and **F** to capture it
again. While captured, the mouse turns the view and the brush aims at the
center of the view. With the pointer free, drag the brush over a surface to
paint. The HUD, controls, and help start hidden. The shortcuts at the bottom of
the screen stay visible during play.

The panel exposes the same controls as the native viewer: a five-mode `Edit`
select, brush radius, smoothness, and `Undo edit`. The smooth modes pass
`k = radius × smoothness` to `EditOp::SmoothUnion` / `SmoothSubtract`; at 0 %
they fall back to a hard union/subtract, matching the native behavior. A press
stamps immediately. Holding repeats up to 30 times per second as stream capacity
allows, and release ends the stroke.

The scene, output resolution (540p–1080p), and sun-shadow toggle are in the
panel at the top right.

## URL parameters

Useful for sharing a view and for captures:

```
?scene=large_world|fbm_world|csg|golden:menger|example:...   default: fbm_world
&quality=540|720|900|1080                                     default: 720
&pose=hero_eye|hero_air|mid_air|far_eye|edge_out|cave         world camera pose
&debug=shaded|depth|normal|steps|hit|sdf|level|updates|shadow
&shadows=0|1
&detail=0|1        near-field detail patches (off in the web build; see below)
&stream=0|1        disable/enable camera-following updates
&autopilot=8       fly forward at N m/s (demo/profiling)
&stream_budget=512 bricks planned per streaming step
```

## What it renders

- **Worlds**: the generated 2 km and 500 m worlds use a camera-following
  streaming clipmap with ring-region coverage. The 2 km world runs nine levels
  on a 512³ R8 atlas.
- **Compact scenes**: presets, golden scenes, and examples use a fitted static
  clipmap on a 384³ atlas. These are a few thousand bricks and build in tens of
  milliseconds.

The web build keeps the plain clipmap by default. The native viewer's selective
detail patches (near-field fence resolution) add roughly 80k bricks at 0.25 m;
on a browser's single thread their streaming rebakes cost one to two seconds per
step, so they are opt-in with `?detail=1`.

## Live click editing

Streaming world scenes support the same click-to-edit loop as the native viewer:
pick a mode (hard add/cut or a smooth union/subtract), set the brush radius and
smoothness, click or hold on a surface to stamp, and undo it. Edits go through the ordered
`EditSession`, freeze a revision, and publish through the clipmap stream, so they
bake only the bricks the sphere can touch.

![Smooth union stamp with the edit-mode panel](../artifacts/web_edit.png)

**Picking is CPU-side.** The native viewer reads the hit distance back from the
G-buffer, but a WebGPU buffer map needs an async round trip; in headless Chrome
the map callback arrived seconds after the click. Instead, the shell
sphere-traces the *authored* field with `Node::eval` for one ray (0–15 ms for the
2 km world's 1,503 edits; 0–6 ms once warm). That is also exactly the field an edit is applied to,
so picking cannot disagree with the bake.

**Publication** is where the cost is. A stamp at the default 0.5 m radius
touches a few dozen bricks (≤100 ms in the headless test); a 1.2 m brush touches
~800 bricks and has measured ~330 ms. The stream queues up to 16 revisions, so
rapid clicks are kept in order; if the queue is full the shell rolls the
authored edit back and reports it instead of letting the session drift from the
screen.

**Rebuilds keep the geometry.** Changing the output resolution rebuilds the
clipmap from the session's composed list, so edits stay on screen. That folds
the authored suffix into the new base: undo history does not span a rebuild, and
the HUD shows `N edits (M baked)` for the carried-over work. Compact preset
scenes are static builds and have no live edit path (the brush reports that
instead of silently doing nothing).

## Measured

Apple M4 Pro, Chrome 158 (headless `--headless=new` with WebGPU), Metal WebGPU
adapter, 720p output, HUD frame interval:

| Scene | Build | Bricks | Atlas | Memory | Static | Flying (8 m/s) |
|---|---|---|---|---|---|---|
| `large_world_2km` | 4.9 s | 100,731 | 38.4 % | 295 MiB | 57 fps | 45–49 fps |
| `fbm_world_500m` (540p) | 1.3 s | 112,088 | 42.8 % | 293 MiB | 57 fps | — |
| `csg` preset (720p) | 37 ms | 8,490 | 7.7 % | 137 MiB | 57 fps | — |

The 2 km world's streaming steps measure 1–6 ms with the default 512-brick
budget; the frame loop's 16 ms timer and FIFO present dominate the interval.
Build time is dominated by CPU planning and the 128 MiB atlas bake; the native
Metal build of the same scene builds in about 3 s.

Click picks measure 0–15 ms. A 0.5 m sphere stamp publishes in a frame or two
(few dozen bricks); the 1.22 m brush in the captured example touched 805 bricks
and cost one ~330 ms frame. Stress-clicking 24 stamps in ~0.4 s kept all 24
authored revisions and published them, with a single 1.5 s stall under that
artificial load.

## Port notes

- **Clock.** `sdf-gpu` used `std::time::Instant`, which panics on
  `wasm32-unknown-unknown`. Both the clipmap and brickmap renderers now import
  `web_time::Instant` (a `std::time` re-export off the web). The streaming
  planner therefore gets real deadlines on the web too.
- **Platform services.** `crates/sdf-platform-web` supplies a monotonic
  `performance.now()` clock and no executor. The core treats the missing
  executor as "plan on the calling thread"; everything else is the same path
  the native build uses.
- **Present.** The clipmap writes an `Rgba8Unorm` texture. A three-vertex pass
  samples it into the swap chain (chosen non-sRGB) and letterboxes to preserve
  the output aspect.
- **Frame loop.** `requestAnimationFrame` is not reliably driven for a WebGPU
  canvas in headless Chrome, so the shell uses a 16 ms `setTimeout` loop. FIFO
  present still paces it to the display; the swap chain is where the loop waits.
- **Synchronous build.** Scene generation, clipmap planning, and the atlas bake
  are synchronous. The shell paints a loading overlay by yielding two
  macrotasks before rebuilding, and defers a scene/quality switch by one frame
  so the overlay is visible before the work starts.
- **GPU waits.** `Device::poll(Wait)` is a no-op on WebGPU and returns
  `QueueEmpty`; the bake relies on submission ordering rather than a fence. The
  streaming classifier uses an async buffer map plus a per-frame `try_read`, not
  the blocking readback helpers the native snapshot/edit paths use.
- **Limits.** The device requests the WebGPU default limits. The atlas side is
  chosen from `maxTextureDimension3D` (512³ for worlds, 384³ for compact
  scenes), and the plan loop drops coarse levels if the adapter's atlas cannot
  hold the stack.

## Limitations

- One thread. Scene planning and atlas packing run on the main thread; the
  browser build has no worker pool (that needs wasm threads plus COOP/COEP
  headers).
- The brush is a sphere with flat or smooth union/subtract: no box/capsule
  brushes or clear-all yet. Undo is per stamp.
- Live editing exists only on streaming world scenes; compact presets build a
  static clipmap and have no revision pipeline.
- Changing the output resolution keeps the geometry but folds it into the new
  base, which clears the undo history (the HUD labels those edits as baked).
- Teacher/brickmap debug backends and snapshot capture remain native-only.
- `?detail=1` is functional but stalls while its patches rebake.
- Touch has drag-orbit but no pinch zoom yet.

## Verification

`scripts/web_smoke.mjs` attaches to a Chrome DevTools endpoint, waits for the
viewer's `window.__sdfReady` bridge, reads the HUD, and writes a screenshot:

```bash
# Chrome with DevTools + WebGPU (headless works on macOS)
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless=new --user-data-dir=/tmp/chrome-sdf --remote-debugging-port=9222 \
  --remote-allow-origins='*' --enable-unsafe-webgpu --enable-features=WebGPU \
  --window-size=1280,800 --disable-background-timer-throttling about:blank &

python3 -m http.server 8080 --directory web &

node scripts/web_smoke.mjs \
  --url "http://127.0.0.1:8080/?scene=large_world&quality=720&pose=hero_eye" \
  --fly --out artifacts/web_large_world.png
```

The same script exercises painting. It checks that holding produces multiple
stamps and that the edit count stops changing after release.

```bash
node scripts/web_smoke.mjs \
  --url "http://127.0.0.1:8080/?scene=large_world&quality=720&pose=hero_eye" \
  --fly --edit --click "640,600" --hold-ms 800 \
  --out artifacts/web_edit.png
```

The script exits non-zero on a timeout, a page error, or a missing render. The
viewer exposes `__sdfReady`, `__sdfBuildMs`, `__sdfScene`, `__sdfError`,
`__sdfPointerLocked`, and throttled `__sdfFrames`/`__sdfCamera`/`__sdfTiming`
values for probes.

The harness intercepts the Start button's `requestPointerLock` call and
simulates pointer capture and release for headless Chrome. It also checks that
**H** shows and hides the UI. Run it without a scene override to test the
default world and brush settings. Use `--fly` to keep gravity from changing a
camera pose for a capture.

## Next steps

- Move scene generation and clipmap planning off the main thread (worker pool or
  a chunked async planner) to remove the multi-second first-build freeze.
- Give the streaming planner a worker lane so selective detail can be on by
  default without the rebake stalls.
- Adaptive output resolution from measured frame time, and a pinch gesture.
- A brush lane that batches stamps into one revision and moves the rebake off
  the render frame.
