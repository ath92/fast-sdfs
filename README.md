# Fast dynamic-SDF game renderer — field-only brickmaps + clipmap LOD

A portable CSG signed-distance-field core, a field-only brickmap renderer, and a **GPU teacher** retained as an optional oracle. The project is moving to a game-world renderer: **1080p60**, **~2 km draw distance over a 2 × 2 km world**, **dynamic SDF edits**, **lossy field-based rendering**, and **multi-level clipmap LOD**. Phase 6 landed the clipmap core (nine nested levels over the generated 2 km world, one shared atlas, fine-to-coarse field-only render); Phase 7 makes it follow the camera with an atomic, budgeted edge update.

**Live web viewer:** <https://www.tomhutman.nl/sdf-world/> — needs a WebGPU browser (Chrome/Edge 113+, Safari 18+, Firefox Nightly).

> **Direction change (2026-11-16):** [`PLAN.md`](PLAN.md) has been rewritten around the Turitzin-video architecture. Exact refinement, full-image teacher parity, and modeling-grade precision are no longer product goals. The teacher, dense grid, and exact brickmap mode stay available as optional debug/oracle paths; the product path is field-only. The teacher is still used for **bake-value oracle tests** — decoded atlas distances versus the teacher SDF at the same brick coordinates — because that isolates bake/active-list/update bugs from traversal quality. The viewer already starts in lossy mode.

![Viewer on the 2 km clipmap](artifacts/clipmap_viewer.png)

*The viewer on the clipmap backend: nine levels at a 16 m base, 98,519 bricks, 37.6 % atlas occupancy, ~85 fps at 1280×720 in this capture. The 1080p60 target is Phase 9.*

## What works

- **Portable core** (`sdf-core`): primitives (incl. unbounded slabs), CSG, smooth ops, transforms, distance-preserving scale, finite and periodic (`RepeatMod`) repetition, offset/shell, conservative AABBs, Lipschitz bounds.
- **SSA tape compiler** with register reuse and a validating f64 evaluator.
- **Dense-grid v0** (`sdf-gpu`): 3D R32F bake, trilinear traversal, and optional exact tape refine.
- **Incremental brick planning and rebake** (`BrickProgram` + `BrickmapRenderer::rebake_cells`): lower the scene once, prune+compile only dirty bricks through a `(node, block)` cache, append their tapes, and bake only those slots. Measured end to end: 100 dirty bricks in 7.9 ms, 1,000 in 11.2 ms, against 148 ms for a full replan.
- **WGSL active-list bake** (`sdf-gpu`): the same fold in the bake shader, from per-brick edit lists and shared per-edit tapes; bit-identical atlas to the pruned-tape path. A/B on the world: 8x slower bake, 3x faster setup — see [`docs/brickmap-design.md`](docs/brickmap-design.md).
- **Active-list bake** (`sdf-core::bake`): CPU reference for the product bake path — folds a brick's active edits, quantizes to R8, and is checked per sample against the f64 oracle. Edits are culled by interval dominance ([`bounds.rs`](crates/sdf-core/src/bounds.rs)), which is exact for smooth blends where a box test is off by 182 quantization steps; 13–70 active edits of 1,503 in the world.
- **Edit index** (`sdf-core::edit_index`): AABB tree over the ordered edit list; answers "which edits can touch this brick" in ascending order, which is what active-list baking needs. Measured 1–7 active edits per brick against 1,503 in the world.
- **Atlas slot pool** (`sdf-core::atlas`): capacity gate, free list, retire list with an epoch delay, and occupancy counters — the mechanism shared levels and dirty rebakes will draw from.
- **Multi-level clipmap** (`sdf-core::clipmap` + `sdf-gpu::ClipmapRenderer`): nine nested `64³` grids (16 m base, ±2048 m draw) on one R8 atlas (512³ for the compact scenes; 768³ when a world takes a pinned floor). Level origins snap to whole bricks around a focus (compact scenes get a fitted, scene-centred stack); ring ownership drops bricks owned by the finer level (69,368 bricks at `hero_air`, 26.5 % of the atlas, versus 88,133 full-nested). One compiled edit corpus feeds per-brick active lists across all levels; traversal marches fine-to-coarse and always clips each level to its shell, so full-nested planning and ring planning render the same image. The compact [`fbm_world_500m`](docs/fbm-world-scene.md) sibling runs a 16 m base with eight levels plus a 5 m world-anchored patch set (0.71 m samples) as its pinned floor on a 500 m island whose terrain is one fBMSDF primitive. Torus holes are interval-bounded correctly, which keeps edits hidden inside a ring active (the `scaled_rings` gap fix). 1080p lossy renders are 6–33 ms on the M4 Pro (Phase 9 owns 60 fps). See [`docs/clipmap.md`](docs/clipmap.md).
- **Opt-in hard sun shadows** (`sdf-gpu`): one visibility ray per clipmap hit toward the directional sun, applied to the direct term only. It reuses the existing traversal and needs no extra pass or history. The viewer enables it for world scenes by default (`SDF_SHADOWS=0` disables it); `SDF_CLIPMAP_DEBUG=shadow` shows the mask. Measured +1.1 ms p50 at 720p on the M4 Pro; 1080p is not a 60 fps tier for this version. See [`docs/sun-shadows-plan.md`](docs/sun-shadows-plan.md).
- **Camera-following streaming** (`sdf-core::clipmap_stream` + `ClipmapRenderer::stream_step`): a whole-brick recenter keeps the published stack on screen until every entering edge brick is baked. Bricks keep their world-lattice identity and atlas slot, leaving slots go through the retire list, and the edge band is planned with a shared octree descent. Near levels publish first by default (`SDF_STREAM_SPLIT_RECENTER=0` opts out of the split), so outer origins can catch up on a later camera turn; a three-run 720p A/B raised camera publications from 120 to 166 per 300 frames and lowered frame p95 from 17.46 to 15.06 ms. A 60k-brick cap keeps fast flight on the coarse levels instead of starting an update that cannot publish; the viewer falls back to a full rebuild past 75 % of the draw distance. A 1200-frame 1080p flythrough measures p50 11.4 ms / p95 16.5 ms, and a slowed 4800-frame run exercises 167 recenters. Update priority is fine-to-coarse, in-frustum before offscreen, then nearest. See [`docs/clipmap-streaming.md`](docs/clipmap-streaming.md).
- **Brickmap** (`sdf-gpu`): exact tape refinement (library/CLI default) or a **field-only lossy mode** that renders straight from the interpolated R8 brick distances, following the Turitzin video. The viewer starts in lossy mode; press **M** to compare with exact.
- **New product path:** field-only brickmap rendering with multi-level clipmap LOD, shared atlas, dynamic edits, and a 1080p60 / ~2 km target. The teacher, dense grid, and exact brickmap are optional debug/oracle paths, not correctness gates. See [`PLAN.md`](PLAN.md).
- **G-buffer + metrics harness**: one-pass hit/depth/normal capture plus PSNR, SSIM, hit IoU, depth/normal percentiles, deterministic baselines, and a performance HUD.
- **CPU reference renderer**: f64 sphere tracing, tetrahedral normals, PPM output.
- **GPU teacher** (`sdf-gpu`): WGSL tape interpreter + compute-shader sphere tracer, matching the CPU renderer.
- **Debug views**: shaded, depth, normal, step count, hit/miss, SDF-at-hit, clipmap level colouring, and the sun-shadow mask.
- **Twenty-four golden scenes** used by CPU/GPU parity tests.
- **Interactive viewer** (`sdf-app`): load any preset/golden scene, orbit + WASD-fly the camera, switch between teacher/clipmap/brickmap/dense backends, A/B exact vs lossy brickmap, read live frame times, and **edit the world in place**: click a surface to add or cut a sphere, with undo and clear. Press **F** for a locked-pointer first-person camera where moving the mouse looks around (no drag), **T** to toggle edit mode, **N** to start or stop the continuous-animation demo (movable spheres with geometry-age and publication HUD and a regenerated-brick overlay), and **P** to show the performance panel (hidden by default). The large world opens on the clipmap and follows the camera with budgeted edge updates; normal flight is 8 m/s (`SDF_FLY_SPEED`), Shift is 4x, `SDF_FOCUS_BIAS` shifts the stack toward the gaze, `B` is an explicit full rebuild, and `SDF_CLIPMAP_STREAM=0` restores the static build. The HUD shows recenters, pending edge bricks, and recenters skipped because the camera outran the entering-band cap.
- **Browser viewer** (`sdf-web`): the clipmap product path in Chrome/Edge via wasm + WebGPU, with orbit/WASD flight, F pointer-lock look, scene and output pickers, sun shadows, debug views, the camera-following stream, and **click-to-add/cut/smooth sphere editing with undo**. The 2 km world builds in ~5 s and runs ~57 fps static / ~46 fps flying at 720p on the M4 Pro; the browser build is single-threaded and keeps selective detail off by default. See [`docs/web-viewer.md`](docs/web-viewer.md).
- **Clipmap verification**: a per-pose no-holes gate against the GPU teacher (160×90, block coverage), shell-face/corner/grazing tests, an occupancy panel in the viewer, and clipmap captures in `scripts/review.sh`; streaming adds core recenter-equivalence, GPU streamed-vs-fresh, and far-camera no-holes tests.
- **Portability guardrails**: wasm32 check for the core, naga WGSL validation, native-API scan; not a verification tier.

## Try it

```bash
# All tests (52 tests; GPU parity requires Metal)
cargo test --workspace

# CPU smoke gate (fmt/clippy/tests without GPU parity/wasm/reference render)
bash ci/gate.sh

# Metal verification (full tests plus a headless Metal render)
bash ci/metal_verify.sh

# Phase 8 edit gate at 720p on the 2 km world (Metal, AC power; --quick for a short pass)
python3 scripts/phase8_gate.py --quick

# CPU reference render
cargo run -p sdf-cli --release -- \
  --scene csg --backend cpu --width 640 --height 480 --out artifacts/cpu_csg.ppm

# GPU teacher render at 720p
cargo run -p sdf-cli --release -- \
  --scene csg --backend gpu --width 1280 --height 720 --out artifacts/gpu_csg.ppm

# Debug view
cargo run -p sdf-cli --release -- \
  --scene csg --backend gpu --debug normal --width 1280 --height 720 \
  --out artifacts/gpu_normal.ppm

# Golden scenes
cargo run -p sdf-cli --release -- --list-scenes
cargo run -p sdf-cli --release -- \
  --scene golden:menger --backend gpu --width 640 --height 480 \
  --out artifacts/menger.ppm

# Compact fBM terrain world: 500 m island, 16 m base + a 5 m pinned patch set.
# Terrain uses iq's fBM SDF construction; see docs/fbm-world-scene.md.
SDF_SCENE=fbm_world cargo run --release -p sdf-app

# Large world: nine-level clipmap (Phase 6). B rebuilds around the camera.
SDF_SCENE=large_world cargo run --release -p sdf-app
# Fine patches preserve fences through recenters; SDF_SELECTIVE_DETAIL=0 disables them.
#   SDF_WORLD_POSE names or indexes a committed camera pose (hero_eye, hero_air,
#   mid_air, far_eye, edge_out, cave); SDF_DEBUG=level colours the hit by owning
#   level and SDF_DEBUG=normal shows the hit normal itself. The single-cascade
#   crop is still available from the backend menu (Phase 5): Crop 384/512/1024/2048 m,
#   auto-rebake at 32 %. SDF_WORLD_CROP sets that crop headlessly.
#   Hit normals default to the analytic field gradient (see docs/clipmap.md "Hit
#   normals"); SDF_CLIPMAP_NORMALS=atlas opts into the baked per-corner atlas
#   (512 MiB more) for smoother coarse LODs, and `P` prints which source is live.

# Headless clipmap measurement: per-pose plan/bake/render, 1080p by default
cargo run --release -p sdf-gpu --example clipmap_measure -- \
  harness/perf/clipmap_seed0.json

# Clipmap no-holes gate (six poses, 160x90, ~1 min)
cargo run --release -p sdf-gpu --example clipmap_no_holes -- 160 90

# Camera-following flythrough (1200 frames on the 20 s path, perf JSON)
cargo run --release -p sdf-gpu --example clipmap_flythrough -- \
  harness/perf/clipmap_flythrough.json

# Clipmap GPU oracle + ring/full parity tests
cargo test -p sdf-gpu --test clipmap

# Opt-in hard sun shadows (clipmap path)
SDF_SHADOWS=1 cargo run --release -p sdf-app

# Browser viewer (wasm + WebGPU): build web/pkg and serve it on http://127.0.0.1:8080/
./scripts/build_web.sh --serve

# Interactive viewer (scene/backend/resolution pickers, orbit + WASD camera)
#   In Edit, choose Add sphere, Cut sphere, Smooth union, or Smooth subtract.
#   The Smoothness control sets the blend radius as a percentage of "r".
#   Press to place, hold to spray, or press Z to undo the last stamp.
#   SDF_EDITS="add:x,y,z,r;cut:x,y,z,r" scripts edits for captures.
cargo run -p sdf-app --release

# Dense-grid v0 render (teacher comparison remains the default)
cargo run -p sdf-cli --release -- \
  --scene golden:repeat_lattice --backend dense --grid 256 \
  --width 640 --height 480 --out artifacts/dense_repeat.ppm

# Phase 4 sparse brickmap render
cargo run -p sdf-cli --release -- \
  --scene golden:repeat_lattice --backend brickmap --bricks 64 \
  --width 640 --height 480 --out artifacts/brickmap_repeat.ppm

# Lossy field-only brickmap render (no exact tape refine)
cargo run -p sdf-cli --release -- \
  --scene golden:repeat_lattice --backend brickmap --brickmap-mode lossy \
  --bricks 64 --width 1280 --height 720 --out artifacts/brickmap_lossy_repeat.ppm

# Periodic-repeat Menger: 232 tape instructions instead of 16,306
cargo run -p sdf-cli --release -- \
  --scene example:menger_mod2 --backend gpu \
  --width 1280 --height 720 --out artifacts/menger_mod2.ppm

# 720p GPU benchmark
cargo run -p sdf-gpu --example bench_720p --release

# Arbitrary resolution/scene benchmark
cargo run -p sdf-gpu --example bench --release -- 1920 1080 golden:smooth_cut

# Portability
cargo check -p sdf-core --target wasm32-unknown-unknown
```

CLI options: `--scene <preset>|golden:<name>|example:<name>`, `--backend cpu|gpu|dense|brickmap`, `--grid <n>` (dense only), `--bricks <n>` (brickmap only; Phase 4 requires 64), `--brickmap-mode exact|lossy` (brickmap only), `--debug shaded|depth|normal|steps|hit|sdf`, `--width`, `--height`, `--out`, `--max-steps`, `--epsilon`, `--fov`, `--list-scenes`.

## Cake World

![Four cake houses on a sliced, multicoloured layer cake](artifacts/cake_world.png)

Four sponge-cake houses sit on a 94 m pistachio-frosted island, linked by
biscuit paths. The missing slice exposes eight shells that wrap around the
centre of the cake. The house façades, gables, and candy cross-sections
reveal smaller shells of sponge, jam, and icing. Shell materials also
cover the windows, trim, and sprinkles.

```bash
cargo run --release -p sdf-cli -- --scene example:cake_world --backend gpu \
  --width 1440 --height 1080 --out cake_world.ppm

SDF_SCENE=example:cake_world SDF_BACKEND=clipmap cargo run --release -p sdf-app
```

The scene is also in both viewers' scene menus. In the browser, open
`?scene=cake_world` to spawn above the frosting in walking mode. Both viewers
use a streaming clipmap with a 16 m finest level for close-up detail and live
brush edits. The CPU, teacher, dense, brickmap and clipmap renderers sample
the albedo at the shaded hit in world space, so the bands continue through
the solid and show on cut surfaces.

## Two Menger sponges

The level-2 Menger sponge is the project's stress case for primitive count, so
it is committed twice:

| Scene | How it is built | Tape | Lipschitz | Teacher @720p |
|---|---|---|---:|---:|
| `golden:menger2` | 400 literal cubes | 16,306 instr | 1.0 | ~4.7 s |
| `example:menger_mod2` | periodic repeat + one cross | 232 instr | 1.0 | ~73 ms |
| `example:menger_mod3` | one level deeper (8000 cubes' worth) | 340 instr | 1.0 | ~110 ms |

`menger_mod` (`sdf-core/src/examples.rs`) tiles the previous level on a 3³ lattice
with `Node::repeat_mod` and subtracts three orthogonal tunnels built from
`Primitive::slab`:

```text
M_n = cube ∩ (tile_{size/3}(M_{n-1} / 3) − cross)
```

`Node::scale_exact` does the 1/3 shrink *with* distance compensation
(`|s| · f(p/s)`), which is what keeps the Lipschitz bound at 1. With the plain
`Node::scale` transform the bound is 3ⁿ and every ray takes ~9× more steps at
level 2. The rendered image matches the 400-cube version to a mean absolute
difference of 0.002/255, and CPU/GPU parity on the example is exact.

![Level-2 Menger sponge from a periodic repeat](artifacts/menger_mod2_viewer.png)

*The same sponge as `golden:menger2`, at 73 ms/frame instead of 4.6 s on the teacher
(1280×720, 232 tape instructions, 15 primitives).*

The example is deliberately **not** in the golden set: golden scenes are pinned
by committed image and performance baselines.

Why the brickmap still prefers the other form: it culls *per brick*, so 400
cubes become a handful of primitives per brick (107 ms), while a periodic repeat
is one tape that cannot be split (199 ms). The mod form wins on the teacher (63×)
and loses on the brickmap — exactly the trade PLAN.md §5.3 predicts for
per-brick pruning.


## Golden scenes

![Golden scenes](artifacts/golden_scenes.png)

Twenty-four committed scenes: sphere, box, torus, CSG, smooth blob, smooth cut, smooth intersection, smooth gear, sculpted block, drilled block, Menger sponge at two levels, a cut-hole Menger, thin shell, blended lattice, finite repeat lattice, scalloped ring, non-uniform scale, trefoil knot, tunnel maze, orb cluster, shell cage, scaled rings, and a spiral tower. They are defined in `sdf-core/src/golden.rs` and exercised by CPU/GPU parity tests.

The complex cases stress long smooth-union chains (a 72-bead trefoil), a 400-cube Menger level 2 (16,306 tape instructions), a 20-tunnel perforated block, a 96-sphere orb, a thin shell with windows, composed non-uniform scale (Lipschitz 2.0), a 27-copy finite repeat lattice (84 tape instructions), and a spiral tower with smooth-min tread fillets. The simple primitives remain as baselines.

This contact sheet uses 426×320 thumbnails so it stays readable. It is not the verification resolution; individual scenes can be rendered at 1280×720, 1920×1080, or higher.

![1080p Menger sponge teacher render](artifacts/golden_menger2_1080p.png)

*Full 1920×1080 GPU teacher render of `menger2` (400 primitives, 16,306 tape instructions). Verification captures use this path, not the thumbnail sheet.*

## Debug views

![GPU debug views](artifacts/gpu_debug_views.png)

Top-left: depth. Top-right: normals. Bottom-left: step count. Bottom-right: hit/miss mask.

## Parity and performance

> **Legacy oracle measurements.** The numbers below are the single-cascade/teacher baseline. Under the new plan they are advisory oracle checks, not product gates. The product gates are 1080p60, update consistency, memory, and visual review; see [`PLAN.md`](PLAN.md) §9.

Verification runs on the reference Apple Silicon/Metal Mac. There is no CPU-only or software-rasterizer verification pipeline; the f64 CPU renderer is an oracle for pointwise checks, not a separate tier.

- Metal GPU vs CPU oracle at 160×120: **mean absolute difference 0.00/255** on all twenty-four golden scenes (same algorithm, f32 GPU vs f64 CPU, gamma-encoded RGBA8 output).
- 1280×720 CSG, 90 tape instructions, M1 Max: **~20.5 ms/frame (~49 fps)**.
- 1920×1080 CSG: **~50 ms/frame (~20 fps)**.
- 1920×1080 `smooth_cut`, 126 instructions: **~70 ms/frame (~14 fps)**.
- 1920×1080 `menger2`, 400 primitives and 16,306 instructions: **~7.7 s/frame**; the heaviest golden scenes are offline verification cases, not interactive presets.
- 1280×720 `example:menger_mod2` — the *same* level-2 sponge built with `RepeatMod` (232 instructions, Lipschitz 1.0): **~73 ms/frame**, 63× faster than the 400-cube form. See “Two Menger sponges” below.
- The teacher is a reference, not the 60 fps target; simple scenes spend 50–100 ms/frame at 1080p, while the stress scenes can take seconds.
- In the app, the GPU teacher runs at 1280×720; the CPU reference remains available at 480×360.

### Harness metrics

- `compare_images`: PSNR, SSIM, and bad-pixel fraction.
- `compare_gbuffers`: hit-mask IoU, depth p95, and normal p95 in degrees.
- `difference_image`: red/blue hit mismatches and green depth/RGB error visualization.
- Current teacher vs CPU oracle on the 24 scenes: **PSNR 78–96 dB, SSIM 1.00000, hit IoU 1.00000, depth p95 < 1e-4, normal p95 ≤ 0.02°**.

### Metal baseline

The deterministic baseline at 160×120 lives in [`harness/baselines/metal_160x120.json`](harness/baselines/metal_160x120.json). It stores the adapter/driver, settings, per-scene tape hash, RGB hash, depth hash, normal hash, and hit count.

```bash
cargo run -p sdf-gpu --example golden_baseline -- capture
cargo run -p sdf-gpu --example golden_baseline -- check
```

`check` is part of `ci/metal_verify.sh`. The baseline is tied to the reference Metal adapter; a different GPU/driver is expected to mismatch.

A second baseline records 1280×720 teacher timings for six representative scenes:

```bash
cargo run -p sdf-gpu --example golden_perf -- capture
cargo run -p sdf-gpu --example golden_perf -- check
```

The app shows a live performance HUD (last/avg ms, fps, sample count) in the bottom-right corner. It is hidden by default; press **P** or click **Performance** to toggle it.

### Verification gates

- `ci/gate.sh` — CPU smoke gate: fmt, clippy, tests with GPU parity skipped, wasm32 check, native-API scan, and a reference render.
- `ci/metal_verify.sh` — Metal verification: full workspace tests including CPU/GPU parity, plus a headless Metal render. A missing Metal adapter is a hard failure; there is no fallback.
- GitHub Actions runs the smoke gate on Linux and an opt-in `metal` job on a self-hosted macOS runner (`METAL_RUNNER=true`).

### Review bundle

```bash
bash scripts/review.sh
```

This runs the full test suite, checks both baselines, renders every golden scene on GPU, CPU, dense v0 (256³), and the Phase 4 brickmap (64³ bricks / 448³ effective), captures all debug views, copies the curated images, and writes a browser-viewable `review/index.html`. The dense/teacher, brickmap/teacher, and brickmap-exact/lossy pair galleries are the first sections.

The scene list is discovered from `sdf-cli --list-scenes`; new golden scenes are picked up automatically. When a new render backend lands, add it to the pair section in `scripts/review.sh` so the manual review stays current. The `review/` folder is git-ignored. Requires macOS `sips` and a Metal adapter.

### Verification resolution policy

> **New-plan policy:** the acceptance path is the 1080p60 / 2 km benchmark, update-consistency tests, and visual review. Exact/teacher **full-image** comparisons below are legacy oracle checks. The teacher is still a required oracle for **bake values** (decoded atlas samples versus teacher SDF at the same coordinates), not for full-frame parity.

- **Fast Metal parity:** 160×120. This is only a cheap teacher-equivalence check on Metal.
- **Default verification:** 1280×720.
- **Release/visual verification:** 1920×1080, with scene-specific camera framing where it matters.
- **CPU oracle:** pointwise samples for debugging; the Metal GPU teacher is the high-res reference.
- The student will be compared against the GPU teacher at the same resolution and camera; no UI and no thumbnails in the metric path.

Cake World uses world-space albedo regions. Each shell's colour comes from
the depth inside its uncut material shape. This keeps the layers aligned
when a cut exposes the inside. Later regions take precedence where shapes
overlap. Distance fields and debug views use the geometry data.

## Interactive viewer

`sdf-app` is a deliberately small shell around the three GPU backends: pick a scene, fly
around, and watch the frame time. Everything it displays comes from the same renderers
the harness verifies; only the camera controls and HUD are app-local.

- **Scene:** presets, golden scenes, examples, and the generated worlds.
- **Backend:** teacher (exact sphere trace, no acceleration), brickmap, or dense grid
  (64³–384³). Switching rebuilds and bakes; the build time is in the HUD.
- **Brickmap mode:** lossy (brickmap field only) or exact (tape refinement). The viewer
  starts in **lossy**; the library and CLI default to exact. Toggling the mode only
  changes a trace uniform, so it **does not rebake**; use it to A/B the two hit paths on
  the same camera and camera path.
- **Output:** 640×360 / 960×540 / 1280×720 / 1920×1080. The renderer is built for a fixed
  size and the image is scaled to the window, so timings stay comparable across window sizes.
- **Live:** render every frame (sustained timing). Turn it off to re-render only when the
  camera moves.

| Input | Action |
|---|---|
| Left drag with editing off | Orbit (first person: mouse look needs no drag) |
| Left press / hold with a sphere brush | Place one sphere / spray spheres |
| Right/middle drag, Shift+left drag | Pan |
| Wheel / pinch | Zoom |
| W / A / S / D | Fly or walk forward/left/back/right |
| Q / E | Fly down / up |
| Shift (held during flight) | 4× fly speed |
| F | Toggle first person (hidden, locked pointer; move the mouse to look) |
| C | Toggle walking with gravity and distance-field footing |
| G / R | Frame the scene / reset the camera |
| T | Toggle edit mode on/off (remembers the last brush) |
| X | Switch between add and cut within the current brush pair (enables editing) |
| K | Toggle the live Cut pipe, which extends 8 m ahead of the camera. |
| Space | Jump while walking, or pause/resume live rendering in flight mode |
| M | Toggle brickmap exact/lossy mode (no rebake) |
| P | Toggle the performance panel |
| O | Save a UI snapshot |
| Esc | Leave first person, or quit |

First person locks and hides the pointer: moving the mouse turns the view in place
(no button held), exactly like an FPS camera, and the eye never orbits. A centre
crosshair marks the aim point, so an edit click places the brush there rather than
under a cursor. **F** or **Esc** releases the pointer and returns to the orbit camera;
if the platform refuses the pointer lock, the mode falls back to drag-to-look.
While walking, WASD moves along the ground plane and Space jumps from a surface.
Use **F** for pointer-lock mouse look, or left-drag with editing off.

Cut pipe follows the camera as you move and look around. The rounded cutter
tilts up and down in walking mode while keeping clearance around your feet.
Aim steeply down to fall into the cut. Press **K** again to close the opening.

The performance panel is hidden by default; **P** or the **Performance** button shows
it. It reports last and rolling-average frame time (wall clock around submit +
`poll(Wait)`, so it measures completed GPU work), FPS, renderer build time, scene/tape
stats, and the acceleration-structure summary (brick count, plan/bake split, dense grid).

Scripted launches use `SDF_SCENE` (preset name or golden name, with or without `golden:`),
`SDF_BACKEND` (`teacher`, `brickmap`, `clipmap`, `dense`), `SDF_CLIPMAP_NORMALS`
(`field`, `atlas`), and `SDF_BRICKMAP_MODE`
(`exact`, `lossy`; brickmap only). `SDF_SHOW_PERF=1` starts with the performance panel
open and `SDF_FIRST_PERSON=1` starts with the first-person camera (both useful for
snapshots). `SDF_LOOK_SENSITIVITY` sets first-person radians per mouse point (default
`0.0032`). `SDF_EXIT_AFTER_FRAMES` renders N frames, prints a one-line summary, and
exits — useful as a smoke test:

```bash
SDF_SCENE=smooth_blob SDF_BACKEND=teacher \
SDF_EXIT_AFTER_FRAMES=120 cargo run -p sdf-app --release
```

## Brickmap exact vs lossy (field-only)

The brickmap has two hit-resolution modes:

- **Exact** (library/CLI default, parity path) is the Phase 4 path. The stored field finds
  a candidate, then the per-brick pruned tape bisects the hit and supplies the gradient
  normal.
- **Lossy** (viewer default) is the approach from the Turitzin video: the trilinearly
  interpolated R8 brick distances *are* the surface. There is no exact-tape bracket,
  bisection, coverage scan or tape normal on this path. Hit placement linearly interpolates
  the last outside sample to the hit epsilon, and normals are the analytic gradient of the
  same trilinear interpolant. A bounded field-only scan closes grazing/brick-boundary
  silhouettes.

The mode is exposed in the viewer as **Brickmap → Mode** (or **M**). Switching it only
changes the trace uniform; the atlas, brick map, tree and tapes are shared, so toggling
does **not** rebake. In the CLI it is `--brickmap-mode exact|lossy`; in scripted app
launches it is `SDF_BRICKMAP_MODE=exact|lossy`.

```bash
# Exact vs lossy on the same scene and camera
cargo run -p sdf-cli --release -- --scene golden:menger2 --backend brickmap \
  --brickmap-mode exact --width 1280 --height 720 --out /tmp/menger2_exact.ppm
cargo run -p sdf-cli --release -- --scene golden:menger2 --backend brickmap \
  --brickmap-mode lossy --width 1280 --height 720 --out /tmp/menger2_lossy.ppm

# Starts the viewer in lossy mode; press M to compare
SDF_SCENE=golden:trefoil_knot SDF_BACKEND=brickmap SDF_BRICKMAP_MODE=lossy \
  cargo run -p sdf-app --release
```

**What to look for.** At 64³ bricks (448³ effective cells) the two modes are close, but
lossy should show the video's expected failure modes: silhouette/corner wobble at the
voxel scale, faceting or banding in normals on smooth surfaces, small depth shifts on
thin features, and occasional one-pixel edge differences. It should not show holes or a
different object; `gpu_brickmap_lossy_mode_tracks_exact_geometry` gates IoU > 0.99 on
`thin_shell`, `smooth_maze` and `scaled_rings`. The `sdf` debug view reports the
interpolated field value at the hit (near the hit epsilon) rather than an exact-tape
zero. Lossy is a **preview/performance mode**, not a verification path: the exact mode
remains the quality baseline and the parity gate.

**Measured cost** (1280×720, Apple M4 Pro/Metal, same-session A/B with the mode order
reversed in a second round; p50 of three renders per scene; raw captures are the first
round in `harness/perf/brickmap_modes_*_v0.json`):

| Scene | Exact (ms) | Lossy (ms) | Speedup |
|---|---:|---:|---:|
| `csg` | 34.9 | 1.4 | ~25× |
| `smooth_blob` | 26.6 | 1.3 | ~20× |
| `smooth_maze` | 41.3 | 2.6 | ~16× |
| `menger2` | 73.0 | 1.5 | ~49× |
| `trefoil_knot` | 240.4 | 2.4 | ~100× |
| `orb_cluster` | 307.4 | 2.6 | ~118× |
| `helix_tower` | 72.9 | 2.6 | ~28× |
| `scaled_rings` | 22.8 | 3.9 | ~6× |

The win is largest where per-hit tape work dominates; compact scenes are already cheap in
exact mode, so the fixed brick traversal is most of lossy's cost there. Trace counters
show the mechanism directly: lossy reports zero bracket scans and zero near-hit scans per
ray, while exact mode spends ~13 tape evaluations per hit on the same scenes.

Reference quality against exact mode (160×120, same camera): `thin_shell` PSNR 56.1 dB,
IoU 1.0000, normal p95 2.2°; `smooth_maze` 52.5 dB, 1.0000, 3.6°; `scaled_rings` 47.0 dB,
0.9989, 4.7°.

![Brickmap exact vs lossy](artifacts/brickmap_lossy_compare.png)

*Exact (left), lossy (middle), and the amplified difference (right) for `trefoil_knot`,
`menger2`, and `scaled_rings` at 1280×720. Lossy keeps the object and silhouette but
exposes normal faceting and voxel-scale edge wobble — the trade the video accepts for the
removal of per-hit tape work.*

![Brickmap normals, exact vs lossy](artifacts/brickmap_lossy_normals.png)

*Normal debug view makes the mechanism visible: exact mode uses the tape gradient, lossy
mode the analytic trilinear field gradient, which facets at voxel boundaries.*

![Viewer in lossy mode](artifacts/app_brickmap_lossy.png)

*The viewer's `Mode` combo and performance panel, on `menger2` in lossy mode at 1280×720.
The in-app frame time is ~2.9 ms; pressing **M** switches back to exact mode without a
rebake (exact is ~73 ms for this scene on the same machine).*

## UI snapshots (documentation only)

Press **O** or click **Snapshot**. The app renders the current egui frame to an offscreen `wgpu` texture, copies it to a mapped readback buffer, converts padded BGRA/RGBA rows to RGB, and writes `artifacts/app_snapshot.ppm`.

No macOS screen-recording permission is involved. This readback path is native-shell code (`poll(Wait)` + `std::fs`); a future web shell would use async `map_async` and a download/OPFS sink, while `sdf-core` stays untouched.

For automated UI snapshots (`SDF_SHOW_PERF=1` includes the hidden-by-default performance panel):

```bash
SDF_SNAPSHOT_ON_START=1 \
SDF_SNAPSHOT_FRAME=35 \
SDF_SNAPSHOT_PATH="$PWD/artifacts/app_snapshot.ppm" \
SDF_SHOW_PERF=1 \
cargo run -p sdf-app --release
```

## Verification captures are UI-free

The UI snapshot is **documentation only**. Verification never compares UI frames.

- **CPU:** `sdf-cli` / `sdf_core::render` writes a pure RGB PPM. No egui, no window.
- **GPU:** `sdf-cli --backend gpu` renders to an offscreen `rgba8unorm` texture and reads it back. No UI.
- **Parity:** `sdf-gpu/tests/teacher.rs` compares CPU and Metal GPU RGB images and G-buffers across the twenty-four golden scenes; it hard-fails if no Metal adapter is available.
- The app’s snapshot path is deliberately separate and is not used by the harness.

## Layout

- `crates/sdf-core/` — portable core: math/AABBs, primitives, CSG graph, tape compiler/evaluator, golden scenes, CPU renderer.
- `crates/sdf-gpu/` — WGSL tape interpreter, compute-shader teacher, dense-grid v0, headless readback, benchmarks.
- `crates/sdf-cli/` — headless CPU/GPU/dense renderer and scene presets.
- `crates/sdf-harness/` — image/G-buffer metrics and deterministic baseline hashes.
- `crates/sdf-app/` — interactive `wgpu` + `egui` viewer: scene/backend pickers, orbit/first-person + fly camera, toggleable performance panel, UI snapshot readback.
- `ci/gate.sh` — CPU smoke gate; `ci/metal_verify.sh` — Metal verification; `scripts/review.sh` — visual review bundle.
- `PLAN.md` — target architecture and milestones.
- `WEB_PORTABILITY.md` — Apple/Metal v1 and later web-port contract and decision log.

## What Phase 1 implements

### GPU teacher

The tape is uploaded as an array of `{op, dst, a, b, imm}` records plus a constant pool. The WGSL compute shader interprets the tape per ray step, mirrors the CPU tape opcodes exactly, and writes an `rgba8unorm` storage texture. The host reads that texture back for CLI/tests or registers it directly as an egui texture for the app.

- Taught normals: tetrahedral gradient of the tape.
- Shading: same Lambert + sky + gamma as the CPU reference.
- Debug modes: shaded, depth, normal, steps, hit/miss, SDF-at-hit.
- Tape register limit: 128.

### Golden scenes

Twenty-four scenes in `sdf-core/src/golden.rs`; all validate, compile, and render on CPU. `sdf-gpu/tests/teacher.rs` renders each on CPU and GPU and compares RGB images and G-buffers.

### Portability guardrails

- `sdf-core` compiles for `wasm32-unknown-unknown` and contains no native-only APIs.
- `sdf-gpu` uses WGSL/wgpu only; its headless readback is native-shell code (logged as a web-portability watch item).
- The app shell is native-only by design; the GPU teacher does not depend on it.

## Phase status

The plan reset is in [`PLAN.md`](PLAN.md) v2. Phases 0–4 are the existing baseline; Phases 5–10 are the new direction.

| Phase | Status |
|---|---|
| 0 — core, CPU reference, app shell | ✅ |
| 1 — GPU teacher, debug views, 24 golden scenes, oracle parity | ✅ (now optional oracle) |
| 2 — harness (image/G-buffer diff, perf baselines) | ✅ |
| 3 — dense grid v0 | ✅ (now optional small-scene oracle) |
| 4 — single-cascade brickmap + field-only lossy mode | ✅ baseline |
| 5 — world-scale foundation: explicit domains, shared atlas, edit BVH, active lists | ✅ domains, edit list, world, crop view, atlas, edit BVH, CPU/WGSL active-list bake, and incremental streaming updates landed |
| 6 — multi-level clipmap LOD core | ✅ nine-level ring clipmap with shared atlas and no-holes gates |
| 7 — camera-following streaming/recenter | ✅ near-first publications, coverage-dependent camera lane, production region coverage; absolute 60 Hz remains Phase 9 |
| 8 — dynamic edits at 60 fps | ✅ gate passes: three-run cutter 98.5% of nominal 60 Hz, age p95 29.2 ms, frame p95 16.05 ms; held brush 10 Hz p95 18.6 ms / edit 24.8 ms; mixed commands 18.7 ms / 23.8 ms — see [docs/phase8-implementation-plan.md](docs/phase8-implementation-plan.md) |
| 9 — 1080p60 / 2 km acceptance and tuning | 🚧 static 1080p trace and animation cadence still miss the target |
| 10 — game presentation: simple sun shadows (AO/GI later) | implemented opt-in; review: [sun shadows](docs/sun-shadows-plan.md) |

## Sandbox note

This workspace uses a local `.cargo-home` because the agent sandbox cannot write to `~/.cargo`. It is **not** part of the project and is git-ignored. In a normal environment, use the default Cargo home:

```bash
cargo test --workspace
```

For this sandbox:

```bash
CARGO_HOME="$PWD/.cargo-home" CARGO_NET_OFFLINE=true cargo test --workspace
```

## Phase 3 — dense grid v0: complete (oracle baseline)

Core: 3D R32F bake, trilinear traversal, optional exact tape refine, CPU readback, a 1k-primitive benchmark scene, and a `--backend dense --grid <n>` CLI path.

```bash
cargo run -p sdf-gpu --example dense_sweep --release
```

Full sweep data: [`harness/perf/dense_v0.json`](harness/perf/dense_v0.json). Quality is measured against the Metal teacher at 160×120; render time is at 1280×720, exact refine on.

**Quality at 256³**

| Scene | PSNR | IoU | Depth p95 | Normal p95 |
|---|---:|---:|---:|---:|
| `csg` | 40.99 dB | 0.9956 | 0.0003 | 0.03° |
| `smooth_blob` | 48.51 dB | 0.9989 | 0.0003 | 0.03° |
| `thin_shell` | 41.46 dB | 1.0000 | 0.0003 | 0.05° |
| `smooth_cut` | 36.03 dB | 0.9866 | 0.0004 | 0.11° |
| `smooth_gear` | 43.00 dB | 0.9894 | 0.0002 | 0.09° |
| `repeat_lattice` | 34.08 dB | 0.9887 | 0.0004 | 0.07° |
| `smooth_maze` | 32.87 dB | 0.9833 | 0.0004 | 0.14° |
| `scaled_rings` | 34.18 dB | 0.9524 | 0.0005 | 0.19° |

**Where dense breaks**

- **Memory:** 512³ R32F is **537 MB**, already over the 512 MB budget. R16F is not a storage-texture format, so v0 cannot halve this without a different bake path.
- **Complex CSG:** `menger2` at 128³ is **3.97 s/frame**, PSNR 28.8 dB, normal p95 0.17°; `1k_spheres` at 64³ is **12.3 s/frame**, PSNR 22.0 dB, normal p95 92.2°. Without culling or a hierarchy, traversal and exact refine dominate.
- **Compact scenes:** dense is usable at 256³–384³ — bake 25–223 ms, render 13–118 ms at 1280×720. Refined hits now match the teacher to sub-millimeter depth and sub-degree normals on the compact scenes; `scaled_rings` remains the hardest thin-feature case (IoU 0.952 at 256³).

**Conclusion:** dense v0 is a useful baseline for compact scenes at 256³–384³, but it exceeds the memory budget at 512³ and collapses on complex CSG. That is the crossover point that motivates the Phase 4 brickmap.

**Correctness notes:** scene bounds expand once by the maximum blend radius, so nested smooth unions no longer accumulate `k`; dense traversal uses `1 / Lipschitz` step scaling and validates grid hits with a bisection refine. These are required to keep thin torus rings stable.

**Menger seam experiment:** `menger_cut` is the same level-2 pattern built as one large cube minus overshooting removed cells, instead of a union of 400 surviving cubes. It renders cleanly in both the teacher and brickmap; the union `menger2` scene still shows a faint 9×9 crease. This isolates the residual crease to the union-of-cubes SDF seam rather than the brickmap traversal.

## Phase 4 — single-cascade brickmap (baseline, complete)

> This section documents the single-cascade implementation that the new clipmap plan builds on. Exact refinement and teacher parity are retained as optional oracles; the product path is field-only. See [`PLAN.md`](PLAN.md).

Implemented: 8³ bricks / 7³ cells, a 512³ R8 atlas staged through a 128 MiB buffer, compact brick slots, a hierarchical interval-descent planner, per-brick **value-exact pruned tapes** (deduplicated, used by both the bake and the exact refinement), exact tape refinement, the `--backend brickmap` CLI path, golden-scene parity tests, trace counters, and teacher-vs-brickmap review pairs.

Implementation contract: [docs/brickmap-design.md](docs/brickmap-design.md) §5.3b. The current traversal is the documented DDA fallback: the fixed 4³ tree is built and tested, but its 64-way child tests measured slower than DDA.

**Pruning contract.** A brick gets a pruned tape only if the scene's interval over that cell encloses zero, and the tape is a value-exact rewrite of the scene over `brick ± 5 voxels` (`PRUNE_MARGIN_H = TRACE_SCAN_H + 1`). The scan window reaches the shader as a uniform, so the pruner and the tracer cannot drift; `crates/sdf-core/tests/brickmap_contract.rs` pins the contract, and `crates/sdf-gpu/tests/brickmap.rs` rejects a literal scan window in the shader. Because the tapes are value-exact, the **bake** uses them too — smooth CSG and hard differences no longer need the global tape.

**Parity (160×120, all 24 golden scenes):** PSNR 49.8–81.9 dB, hit IoU ≥ 0.9990, depth p95 ≤ 0.0004, normal p95 ≤ 0.17°. The GPU parity gate enforces PSNR > 45 dB and IoU > 0.995.

**Memory:** 151–210 MiB persistent, 285–344 MiB peak. The per-brick tape corpus is capped at 6M instructions (~120 MiB) with a global-tape fallback; no golden scene hits the cap.

**Performance capture conditions:** numbers are only comparable within one power state — Apple Silicon clocks down on battery by up to ~6% on these kernels. `brickmap_measure` records the conditions in `harness/perf/brickmap_v0.json` from `SDF_PERF_NOTES`; the committed run was captured on battery. The pre-fix comparison in [the research note](docs/brickmap-phase4-research.md) is a same-session A/B for that reason.

**1280×720 build / render:** `csg` 35 / 35 ms, `smooth_blob` 25 / 33 ms, `smooth_maze` 47 / 44 ms, `helix_tower` 33 / 79 ms, `trefoil_knot` 125 / 255 ms, `orb_cluster` 364 / 340 ms, `menger2` 258 / 74 ms, `menger_cut` 276 / 69 ms. Compare the pre-fix checkpoint: `menger2` build was 1.63 s and `menger_cut` was 13.3 s build / 8.6 s render.

**Trace counters.** `read_counters()` reports bricks, bracket scans, near-hit scans and coverage scans per ray. For `menger2` that is ~14 exact-tape scan samples per ray against ~13 exact-tape evaluations per hit, so the remaining render cost is split between the correction nets and the hit refinement; the counters themselves cost < 3%. In lossy mode both exact scan counters are zero by construction; the fourth counter then counts bounded field-only coverage scans.

**Lossy mode.** `BrickmapConfig::render_mode` selects `BrickmapRenderMode::{Exact, Lossy}`. Lossy skips the exact bracket/bisection/coverage scans and tape normals and shades the interpolated field instead, following the field-only rendering approach in the Turitzin video (see [research notes](research/notes.md#10-mike-turitzin--dynamic-sdf-game-engine-video-2026)). It is a preview/performance mode, not part of the parity gate. At 1280×720 it is ~6–118× faster than exact mode on the scenes measured in the section above; exact remains the library/CLI default and the parity gate, while the viewer starts in lossy.

The camera-level exact fallback stays **removed**: the brickmap resolves hits through its own candidate/refinement path.

**Known deferred issue — union-seam normals:** `menger2` still has sparse bright/dark pixels at the 9×9 union seams. The harness compares normal maps, but its p95 and RGB PSNR hide sub-5% outliers. `menger_cut` (single cube minus holes) is the diagnostic that isolates the union seam.

**Remaining performance gap:** compact scenes are still ~2.5× slower to render than dense-256, and value-exact tapes cost `menger2`/`smooth_maze` roughly 40% more render time than the old sign-culled tapes. Next levers: gate or cheapen the surface-brick coverage scan, then evaluate a dual tape (sign-pruned for the trace, value-exact for the bake).

## Compact fBM terrain world (`fbm_world_500m`)

![fBM terrain world poses](artifacts/fbm_world_poses.png)

A 500 × 500 m island built with Inigo Quilez's [fBM SDF construction](https://iquilezles.org/articles/fbmsdf/): each octave is a real SDF (eight random-radius lattice spheres), clipped to an inflated host and unioned with `smooth_min`/`smooth_max` instead of added to a distance. The terrain is one primitive and one tape opcode, so the CPU tree, brickmap bake, clipmap bake, dense grid, and teacher all evaluate the same field.

The scene keeps the 512³ atlas and nine clipmap levels but starts at a 4 m extent instead of 16 m. Level-0 cells drop from 3.57 cm to **0.89 cm**, all LOD levels are four times finer in world space, and the draw distance is 512 m. Planning every committed pose peaks at 52 % of the atlas (`detail_eye`); the world is 387 edits. Because the near-field bricks are so small, the viewer regionizes **both** L0 and L1 (L2 is the fallback): four 1 m recenters cost ~19.8 ms instead of ~116 ms (about 5 ms per metre), at 1.4 extra atlas points. Authored spheres stay local too: a 0.5 m add bakes 32 bricks and presents in under 100 ms, versus 114k bricks and ~1 s before the edit-proof fix. Content, the exact reconstruction, capacity tables, and the acceptance tests are in [`docs/fbm-world-scene.md`](docs/fbm-world-scene.md).

```bash
# Viewer, every committed pose, and the capacity probe
SDF_SCENE=fbm_world SDF_WORLD_POSE=detail_eye cargo run --release -p sdf-app
SDF_FBM_CAPTURE_DIR=artifacts/fbm_world \
  cargo run --release -p sdf-gpu --example fbm_world_capture -- all
cargo run --release --example fbm_world_counts -p sdf-core

# Recenter cost (ring-l1-regions by default; SDF_PROFILE_COVERAGE=r1 for the old path)
cargo run --release -p sdf-gpu --example fbm_world_stream_profile -- 1.0
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT License](LICENSE-MIT), at your option.

Selective thin-feature detail is enabled for the large world. See [design, costs and verification](docs/selective-detail.md).
