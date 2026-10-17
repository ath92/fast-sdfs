# Fast SDF / CSG renderer — Phase 0

Phase 0 is a working vertical slice of the plan in [PLAN.md](PLAN.md):

- a portable f64 CSG core in Rust (`sdf-core`),
- an SSA **tape compiler** with register reuse and a validating evaluator,
- a CPU **reference sphere tracer** (the first “teacher”),
- a headless CLI that writes PPM images,
- a native **wgpu + egui** shell that displays the CPU reference, camera controls, and **UI snapshots** for documentation (offscreen GPU readback, no OS screen recording),
- tests for primitive values, tape/tree parity, transform composition, AABBs, Lipschitz bounds, fuzz CSG trees, WGSL validation, and rendering,
- a **wasm32 portability gate** and a forbidden-native-API scan.

The fast brickmap renderer and the GPU WGSL teacher are Phase 1+; this slice exists so those can be checked against something trustworthy.

![Phase 0 app](artifacts/app_snapshot.png)

*Documentation-only UI snapshot: the egui frame is rendered to an offscreen wgpu texture and read back. This image is not used for verification. Release build; the 480×360 CPU render takes ~180 ms.*

![CPU reference render](artifacts/phase0_csg.png)

*UI-free CPU reference render (the Phase 0 verification path): sphere ∪ rounded box − cylinder, 640×480, ~310 ms in release.*

## UI snapshots (documentation only)

Press **S** or click **Save UI snapshot**. The app:

1. renders the current egui frame to an offscreen `wgpu` texture,
2. copies it to a mapped readback buffer,
3. converts the padded BGRA/RGBA rows to tightly packed RGB,
4. writes `artifacts/app_snapshot.ppm`.

No macOS screen-recording permission is involved; the app reads its own render buffer. This readback path is native-shell code (`poll(Wait)` + `std::fs`); a future web shell would use async `map_async` and a download/OPFS sink, while `sdf-core` stays untouched.

For automated UI snapshots:

```bash
SDF_SNAPSHOT_ON_START=1 \
SDF_SNAPSHOT_PATH="$PWD/artifacts/app_snapshot.ppm" \
cargo run -p sdf-app --release
```

## Verification captures are UI-free

The UI snapshot above is **documentation only**. Verification never compares UI frames.

- **Phase 0:** `sdf-cli` calls `sdf_core::render` and writes a pure RGB PPM (`artifacts/phase0_csg.ppm`). No egui, no window, no UI.
- **Phase 1:** the teacher/fast harness renders to offscreen textures and reads back G-buffers (hit mask, depth, normal, material ID) for numeric comparison. No UI is rendered in that path.
- The app’s `Save UI snapshot` path is deliberately separate and is not used by the harness.

If a test ever needs an image from the app, render the scene with the UI disabled to the offscreen path; do not reuse the UI snapshot.

## Layout

- `crates/sdf-core/` — portable core: math/AABBs, primitives, CSG graph, tape compiler/evaluator, presets, CPU renderer.
- `crates/sdf-cli/` — headless PPM renderer and scene presets.
- `crates/sdf-app/` — native `wgpu` surface + `egui` shell around the CPU renderer, including offscreen **UI** snapshot readback (documentation only).
- `ci/phase0.sh` — fmt/clippy/tests/wasm32/forbidden-API/render gate.
- `PLAN.md` — target architecture and milestones.
- `WEB_PORTABILITY.md` — native-first/web-later contract and decision log.

## Try it

```bash
# All tests
cargo test --workspace

# CPU reference render (headless)
cargo run -p sdf-cli --release -- \
  --scene csg --width 640 --height 480 --out artifacts/phase0_csg.ppm

# Native app shell (wgpu surface + egui controls)
cargo run -p sdf-app --release

# Portability gate
cargo check -p sdf-core --target wasm32-unknown-unknown
```

Scene presets: `sphere`, `box`, `torus`, `csg`, `smooth`.

CLI options: `--scene`, `--width`, `--height`, `--out`, `--max-steps`, `--epsilon`, `--fov`.

## What Phase 0 actually implements

### Core data model

- Primitives: sphere, rounded box, cylinder, torus, plane.
- CSG: union, intersection, difference, smooth union/intersection/difference, offset, shell.
- Transforms: translation, rotation, non-uniform scale, nesting.
- Every node exposes:
  - `eval(p) -> f64` (the f64 reference),
  - `aabb()` (conservative),
  - `lipschitz()` (conservative step bound),
  - `validate()` (finite values, positive radii, valid blend radii, valid transforms, empty-CSG checks).

### Tape compiler

`Node` → math DAG → SSA tape → a small register allocator → `Tape`.

The tape is a straight-line scalar program. A validating evaluator checks register bounds, constant indices, read-before-write, and the output register. The compiler reuses registers after their last use; the CSG preset is **90 instructions / 11 registers**, so the reuse is doing real work.

Both the tree evaluator and the tape evaluator call the same `smooth_min` / `smooth_max` helpers, and the tests compare them at thousands of random points.

### CPU reference renderer

Sphere tracing against the tape with a Lipschitz-scaled step, tetrahedral normal estimation, simple Lambert + sky shading, and PPM output. 640×480 of the CSG preset takes ~300 ms in release and is the current correctness reference.

### Native shell

`wgpu` surface + `egui` panel. The panel has a scene picker, Render button, Save snapshot button, yaw/pitch/distance sliders, and a status line. The image is uploaded as an egui texture. Snapshots render the egui frame to an offscreen texture and read it back through a mapped buffer. The app is intentionally CPU-rendered for Phase 0; the WGSL teacher will replace it in Phase 1.

## Phase 0 acceptance

| Item | Status |
|---|---|
| Cargo workspace + app shell | ✅ |
| Primitives, CSG graph, AABBs, Lipschitz bounds | ✅ |
| SSA tape compiler + register reuse | ✅ |
| f64 tree/tape parity tests | ✅ (16 tests: 10 integration + 3 core unit + 2 app unit + 1 WGSL) |
| Deterministic fuzz CSG trees | ✅ |
| CPU reference renderer + PPM | ✅ |
| Native wgpu/egui shell | ✅ |
| In-app snapshot via offscreen texture readback | ✅ (2 unit tests) |
| wasm32 `cargo check` for `sdf-core` | ✅ |
| WGSL validation gate | ✅ (`naga`, placeholder shader) |
| CI script + GitHub Actions workflow | ✅ |

## Sandbox note

This workspace uses a local `.cargo-home` because the agent sandbox cannot write to `~/.cargo`. It is **not** part of the project and is git-ignored. In a normal environment, use the default Cargo home:

```bash
cargo test --workspace
```

For this sandbox:

```bash
CARGO_HOME="$PWD/.cargo-home" CARGO_NET_OFFLINE=true cargo test --workspace
```

## Next: Phase 1

1. WGSL tape interpreter + compute-shader teacher renderer.
2. Shared shading module and debug views (steps, depth, normals, material IDs, hit/miss).
3. Golden-scene harness with image/depth/normal comparison against the CPU oracle.
4. Only then start the dense-grid v0 and brickmap v1.

See [PLAN.md](PLAN.md) for the full architecture and [WEB_PORTABILITY.md](WEB_PORTABILITY.md) for the native-first/web-later guardrails.
