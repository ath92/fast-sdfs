# Fast SDF renderer for a CSG modeling app

**Status:** draft v1 · **Target:** interactive modeling of complex CSG scenes with semi-frequent edits

**Companion notes:** [`research/notes.md`](research/notes.md) (sources, numbers, quotes)

**Platform:** Apple Silicon/Metal for v1; the later web port is guarded by [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md) (contract, feature whitelist, decision log).

---

## 0. TL;DR

Build the system in three layers that share one geometry description:

1. **A tiny CSG IR ("tape")** — an SSA straight-line program plus a scene graph with AABBs, Lipschitz bounds, and material IDs. The tape is the single source of truth for geometry.
2. **A deliberately simple teacher renderer** — sphere-traces the tape directly, no acceleration, reduced resolution, exact semantics. It is the reference for images, depth, normals, and pointwise distance queries.
3. **A fast renderer** — bakes the tape into an **8³ sparse brickmap** with a brick AABB tree, marches rays through bricks, and switches to **exact tape evaluation near hits** for crisp geometry and normals.

**Recommended stack:** Rust + `wgpu` on Apple Silicon/Metal, with `egui` for the app. The same core can be compiled to WebAssembly later as a portability guardrail. Dense 3D grid is the v0 baseline; sparse brickmap is the likely long-term winner for your constraints. Build both behind one interface and let a benchmark decide, rather than choosing on intuition.

**The one non-obvious requirement:** a brickmap alone does not make *complex CSG* fast. You also need **build-time CSG culling** (per-brick active-primitive lists, ideally per-brick pruned tapes) so you never evaluate 100k primitives at every voxel. Dreams is the proof: 54k primitives in 0.227 s, using octree culling + interval arithmetic, then 8³ bricks for rendering.

**The other non-obvious requirement:** point samples can miss thin features. Mark bricks that *could* contain a surface from conservative primitive AABBs, and exact-evaluate the tape inside those bricks even if all stored samples are positive. Do not free a brick just because its samples are all positive.

---

### Decision summary

| Decision | Choice | Confidence | Revisit if |
|---|---|---|---|
| Language/GPU | Rust + `wgpu` on Apple Silicon/Metal (**confirmed**) | High | Product moves beyond Apple hardware |
| Verification | Apple Silicon/Metal only; no NVIDIA/AMD or CPU-only/software-rasterizer tier | High | Cross-platform or non-Metal verification is required |
| Scene scale | 10k primitives v1; 100k v2 | High | 10k proves too slow, or 100k becomes a hard v1 requirement |
| Update rate | 30 Hz interactive drag; full-quality settle on mouse-up | High | Device/bake budget cannot sustain 30 Hz |
| Repeat | Finite `Repeat` node plus a bounded-use `RepeatMod` (periodic, clipped by an intersection) | High | A concrete product case requires unbounded geometry without a clip |
| Shading | Deferred to Phase 7; clay teacher until then | High | Shading parity moves earlier |
| Web portability | Contract + wasm CI + feature whitelist; long-term guardrail, not a v1 verification target (see [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md)) | High | A blocker is accepted without a fallback |
| Primary accelerator | Sparse brickmap (8³ bricks, AABB tree) | Medium–high | Bake-off shows dense wins at your real resolution |
| v0 baseline | Dense 3D grid | High | — (it is the baseline by definition) |
| Brick layout | 8³ values covering 7³ cells | High | Memory or sampling overhead says otherwise |
| Teacher | GPU tape interpreter, exact sphere trace | High | It is too slow even at 480p for look-dev |
| Quality strategy | Exact tape refine near hits | High | Refine dominates frame time (then prune/2-stage) |
| Materials | Not baked; evaluated at hit | High | Material eval is too expensive at scale |
| Thin features | Conservative candidates + exact eval | High | Over-marking makes bake too slow |
| Updates | Dirty bricks + double-buffered indirection | Medium | Edit rate is low enough for full rebakes |

The rest of this document explains and qualifies these choices.

### Portability guardrails

Apple Silicon/Metal is confirmed for v1; a web port is a long-term guardrail. To keep that port cheap, the core stays **wasm/WebGPU-clean from day one**. The full contract, feature whitelist, review checklist, and running decision log are in [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md). The short version:

- Core crates compile for `wasm32-unknown-unknown`; the wasm check runs in CI from Phase 0.
- No native-only APIs in core (`std::thread`, `std::fs`, `std::time::Instant`, `std::process`); use platform traits.
- WGSL only; no CUDA, HLSL, or Metal Shading Language in the primary path.
- Baseline WebGPU features only: no push constants, bindless/descriptor indexing, subgroups, f16 arithmetic, 64-bit atomics, or hardware ray tracing in the primary path.
- Budget to WebGPU defaults: 512³ R8/R16F atlas, ≤128 MiB per storage-buffer binding, ≤8 storage buffers/stage, workgroup ≤256, 3D texture ≤2048.
- Any exception goes in the decision log with a fallback and a removal/port plan.

| Plan area | Status | Guardrail |
|---|---|---|
| 8³ brickmap, 448³ effective, 512³ R8 atlas | `[WEB-SAFE]` | Fits WebGPU defaults |
| 1024³ single atlas (future) | `[WEB-WATCH]` | Use cascades; never allocate a single 1 GB atlas |
| 3D texture atlas | `[WEB-SAFE]` with fallback | 3D *sampled* textures are core; bake via storage buffer/2D-array if 3D storage is unavailable |
| Tape interpreter | `[WEB-SAFE]` | WGSL; no native bytecode dependency |
| Optional WGSL codegen | `[WEB-WATCH]` | Async pipeline creation; interpreter fallback; cache by tape hash |
| Native JIT / SIMD oracle | `[WEB-BLOCKER]` in core | Keep optional and native-only; the portable oracle is the reference |
| Threads / `rayon` | `[WEB-WATCH]` | `Parallel` trait; web worker pool or single-thread; no `std::thread` in core |
| File I/O / native dialogs | `[WEB-WATCH]` | `SceneIo` trait; OPFS/File System Access/upload-download |
| Hardware RT / SVS | `[WEB-BLOCKER]` in primary | Software brickmap is primary; Metal RT is an optional native backend |
| Timestamp queries | `[WEB-WATCH]` | CPU timers are the baseline; timestamps are feature-gated |
| Large tape / storage buffers | `[WEB-WATCH]` | Split at 128 MiB; pruned tapes; ≤8 storage buffers/stage |

If you are about to add something not in this table, add it to the decision log first.

---

## 1. Goals, constraints, assumptions

### Goals

- Render complex CSG scenes (many primitives, deep trees, smooth blends, repeats, shells) at interactive rates.
- Support editing: move/scale/rotate a primitive, change parameters, add/remove a boolean, change blend radius, change material.
- Use a simple reference renderer as the semantic and visual ground truth.
- Scale the fast path to high effective resolution (≥512³-class, ideally 1024³-equivalent) without dense-grid memory costs.
- Keep the code understandable enough that new CSG/lighting/material ideas can be expressed quickly in the teacher and then ported to the fast path.

### Non-goals (for the first version)

- A production-grade mesh exporter / B-rep conversion.
- A full path tracer or spectral renderer.
- A complete node-based UI. A script + property panel is enough to drive the renderer work.
- Animation of deforming geometry every frame. Rigid transforms are a later optimization; deformed/animated geometry is a “rebake” case.
- Mobile/web performance parity in v1.

### Assumptions (flag these if wrong)

| Assumption | Default | Why it matters |
|---|---|---|
| Platform | Apple Silicon Mac (MacBook today), native Metal; web/wasm is out of scope for v1 verification | One platform, one API, one set of baselines |
| GPU | Apple Silicon (M-series), Metal only; no NVIDIA/AMD testing | One driver stack; no cross-vendor shader or perf variance |
| Verification | Apple Silicon + Metal; no CPU-only or software-rasterizer pipeline | Golden images and perf numbers must be reproducible on the reference Mac |
| Scene scale | 10k primitives v1; 100k v2; 1–100 m world | Drives per-brick culling and cascades |
| Effective resolution | 512³-class v1 (≈448³ per cascade), 1024³ later | Brick count, memory, bake cost |
| Update rate | 30 Hz while dragging; full-quality settle on mouse-up | Drives incremental update and LOD |
| Materials | PBR-ish, direct lighting + AO; no path tracing | Shading parity scope |
| Geometry features | Primitives, booleans, smooth ops, transforms, repeats, shells; displacement optional | Which ops must be bakeable |
| Memory budget | ≤ 512 MB for acceleration structures | Atlas size, brick format |

Web/wasm portability remains a long-term guardrail, not a v1 verification target. If a web port later becomes the primary target, the architecture still works, but: WebGPU baseline limits (2048 max 3D texture dimension, 128 MiB default storage-buffer binding) constrain the atlas and build buffers. A 512³ R8 atlas (128 MB) and a 64³ brick grid fit; 1024³ needs cascades or a bigger native limit. Rust→wasm + WebGPU is proven by Halfspace, but Apple/Metal-first is the lower-risk path.

---

## 2. Recommended target architecture

### 2.1 Stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Rust (2024 edition) | Shared core; wasm-clean as a guardrail, not a v1 target |
| GPU | `wgpu` (Metal backend) | Apple Silicon/Metal is the only verified backend in v1; Vulkan/DX12/WebGPU are not verification targets |
| Window/UI | `winit` + `egui`/`egui-wgpu` | Same stack as Halfspace; fast iteration |
| Math | `glam` | f32 vectors/matrices; f64 on CPU oracle |
| Serialization | `serde` + `ron`/JSON | Scene files, golden manifests |
| Scripting (optional) | `rhai` | Scene DSL for the teacher environment |
| Shader codegen (optional) | `naga` validation | If we specialize WGSL per tape |
| Testing | `criterion`, `image` | Metal image/perf harness, plus the CPU oracle for pointwise debugging |
| Profiling | `wgpu` timestamp queries + `tracing` | Per-pass timings |

Do **not** start with Bevy. The app is a renderer with a small UI, not a game; `egui` + `wgpu` keeps the render graph explicit and the compile times low.

`[WEB-SAFE]` The core stays wasm-compatible as a long-term guardrail, but web is not a verification target in v1. Keep `rayon` and timestamp queries out of the core render path: `rayon` is a CPU/test dependency, and timestamps are optional on WebGPU. Check every new crate against [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md) §2 before adding it.

### 2.2 Pipeline

```
Scene DSL / Rust builder / UI edits
            │
            ▼
   CSG scene graph  ──►  AABBs, Lipschitz bounds, material IDs
            │
            ▼
   Tape compiler (SSA, dedup, register allocation)
            │
            ├──────────────────────────────┐
            ▼                              ▼
   Teacher renderer                 Bake planner
   (WGSL interpreter,               (dirty regions, candidate bricks,
    exact sphere trace)              per-brick primitive culling)
            │                              │
            │                              ▼
            │                       GPU bake (dense grid or brickmap)
            │                              │
            │                              ▼
            │                       Brickmap + AABB tree
            │                              │
            ▼                              ▼
   Reference buffers  ◄──── compare ────  Fast traversal + exact refine + shading
   (depth/normal/albedo/ID)               (same shading code)
```

The shared contract is the **tape** + **material table** + **camera/lighting uniforms**. Anything the teacher can express, the fast renderer should either bake, exact-evaluate at hit, or explicitly mark as “fallback to teacher.”

### 2.3 Why this architecture

- **The teacher stays simple.** No acceleration structures, no caching, no cleverness. Its only job is to be obviously correct and easy to modify.
- **The fast path has two accelerations, not one.** Build-time CSG culling makes baking tractable; the brickmap makes ray traversal tractable. Skipping either one collapses at scale.
- **Materials are not baked.** Bricks store distance only. Material edits never trigger a rebake; shading evaluates the material tape at the hit. This is a major workflow win for a modeling app.
- **Exact refinement is the quality escape hatch.** The brickmap only needs to get the ray *near* the surface. The tape supplies the final hit point and normal. This hides most interpolation error and preserves sharp CSG edges.
- **Portable.** No hardware-RT/OptiX dependency. If Metal RT is available later, a per-voxel BVH (SVS-style) can be added as an alternative traversal backend.

### 2.4 Why not the alternatives

| Alternative | Why not as the primary path |
|---|---|
| **Dense 3D grid only** | Simple and fast per ray, but memory is O(N³); full rebake per edit; thin features at low res. Keep as v0 baseline and small-scene fallback. |
| **BVH of primitives + exact sphere tracing (no bake)** | No memory, trivial updates, but per-step cost is O(log P + active tape); at 1080p and 100k primitives it is too slow. Good fallback for small scenes and as a “mid-tier” renderer. |
| **SVO / VDB** | Memory-efficient and adaptive, but pointer chasing and update complexity are higher; GPU traversal is less cache-friendly than bricks. Bricks are the better default. |
| **SVS + Metal hardware ray tracing (M3+)** | Fastest in the JCGT 2022 path-tracing study, but requires native RT and a BVH rebuild; not portable to WebGPU and only available on newer Apple GPUs. Future option. |
| **Path tracing only** | Too slow for interactive modeling; noise/denoising complicates parity. Use direct lighting + AO for v1; add a reference path tracer later if needed. |
| **Meshing + rasterization** | Loses the CSG/editing advantages, produces meshing artifacts, and adds a whole second problem. Not the point of this project. |

`[WEB-BLOCKER]` SVS + Metal RT and CUDA/OptiX are native-only. They may exist as optional backends with a WGSL fallback, but they cannot become the primary path. The primary path stays software brickmap traversal in WGSL.

---

## 3. Research synthesis

### 3.1 What production systems do

**AMD FidelityFX Brixelizer** is the closest production match to the intended fast path:

- Cascades of **64³ voxels** around a center; each voxel that intersects geometry gets a **brick of 8³ distance values**.
- Bricks live in a shared **3D atlas, R8_UNORM** (128 MB in the GDC 2024 configuration), with a **brick map** (voxel → brick ID) and a **3-level AABB tree** per cascade for ray traversal.
- Ray marching goes cascade-by-cascade, finest to coarsest; inside a brick it marches the local distance field and reports a hit below a traversal epsilon.
- Updates are job-based: **invalidation jobs** mark regions dirty, then only affected bricks are rebuilt. Static and dynamic cascades are supported. This is exactly the “semi-often edit” model.
- The GDC 2024 slides report the Brixelizer **GI passes** at ~2 ms at 4K on an RX 7900 XTX (not the full frame), and ~128 MB for the SDF atlas.

**Media Molecule’s Dreams** (Alex Evans, “Learning from Failure”, 2015) is the strongest precedent for CSG→bricks:

- The SDF evaluator converts a functional SDF with **54,000 primitives** into voxel data in **0.227 s** using compute-shader octree culling and interval arithmetic.
- Bricks are **8×8×8 voxels**, each voxel storing **RGB color and distance**.
- Bricks form a **sparse octree / 3D sparse mipmap**, keeping only leaf bricks near the surface (the “crust”). Memory is measured in gigabytes.
- The “brick engine” renders by **sphere tracing** the bricks; it was declared abandoned in 2015 but used in production for performance.
- Soft blend breaks culling: the blend radius must expand the region in which primitives can influence the surface.

**Unreal Engine 5** uses **mesh distance fields** (max 128³ per mesh, 8 MB) composited into a low-resolution **global distance field** made of camera-centered clipmaps. Only newly visible or modified areas are updated. This is the dense-grid/clipmap alternative, and it validates local updates and cascades.

### 3.2 What the papers say

**JCGT 2022, “Ray Tracing of Signed Distance Function Grids”** (Hansson-Söderlund, Evans, Akenine-Möller) evaluates traversal/intersection combinations for SDF grids:

- **GST** (dense grid + hierarchy + sphere tracing), **SVS** (sparse voxel set + BVH, hardware ray tracing), **SBS** (sparse brick set, 8³ bricks stored as 2D texture slices, DDA inside bricks), and **SVO** (sparse voxel octree).
- On an RTX 3090 at 1080p path tracing (3 bounces), **SVS + hardware BVH is fastest on every test scene**. SBS is consistently slower but remains competitive; SVO can beat SBS on small scenes but falls behind on detailed ones.
- **Analytic cubic intersection** of the trilinear surface inside a voxel is substantially faster than sphere tracing inside the voxel (e.g., SVS analytic 9.7 ms vs SVS sphere tracing 16.6 ms on one scene; SBS analytic 17.8 ms vs SBS sphere tracing 30.3 ms).

| Scene (1080p path tracing, ms) | GST (sphere trace) | SVS (analytic) | SBS (analytic) | SVO (analytic) |
|---|---:|---:|---:|---:|
| Cheese | 15.4 | **9.7** | 17.8 | 16.7 |
| Goblin | 16.6 | **9.7** | 17.3 | 16.3 |
| Heads | 50.8 | **17.3** | 32.8 | 40.7 |
| Ladies | 79.7 | **16.1** | 30.9 | 54.8 |

(Values from the paper’s Table 1; variants differ slightly, so treat this as a ranking, not a like-for-like benchmark. Path tracing includes secondary rays, which flatters SVS/hardware RT; a primary-ray modeling renderer will weight these differently.)
- Bricks are **7³ voxels with 8³ values**; the extra layer lets a shader fetch all eight corners of a voxel with two gathers. This is the same layout Dreams uses.
- Continuous normals across voxels need special handling if you shade from the grid; we avoid that by evaluating the exact tape gradient at the hit.

**Eurographics 2023 short paper, “Tight Bounding Boxes for Voxels and Bricks in an SDF Ray Tracer”**:

- Computing a tight AABB around the trilinearly interpolated surface inside each voxel, and around each brick, reduces total frame time by **20–31%** in a real-time path tracer.
- The construction uses edge sign changes and the trilinear surface extents; it is cheap enough to do at bake time.

**Knoll et al., “Fast and Robust Ray Tracing of General Implicits on the GPU”**:

- Interval arithmetic (IA) and affine arithmetic (AA) give robust, conservative bounds for arbitrary implicits, at the cost of extra evaluation work.
- This is the right tool for **proving a brick empty** or handling “uncertain” bricks, not for the inner ray-march loop.

**Fidget / Halfspace** (Matt Keeter):

- Fidget compiles math graphs to an **SSA tape**, supports interval evaluation, tape simplification (pruning min/max branches), and a native JIT. It reports 1024³ rasterization in ~23.6 ms on an M1 Max for a specific model.
- Halfspace is a full modeling IDE built on Fidget with **Rust + egui + wgpu + Rhai**, targeting native and web. It validates the stack.
- Fidget’s experimental GPU bytecode interpreter was **not compelling** on an M1 Max (“incredibly inefficient”), which is a warning: do not assume a GPU tape interpreter will be fast. The brickmap reduces the number of full-tape evaluations, and a WGSL codegen path is the fallback if profiling demands it.

### 3.3 Brickmap vs dense grid: the honest comparison

| Criterion | Dense grid + mip hierarchy | Sparse brickmap + AABB tree | BVH of primitives (no bake) |
|---|---|---|---|
| Memory | O(N³); 512³ R16F = 256 MB, 1024³ = 2 GB | O(surface area); ~128 MB atlas for ≈448³ effective per cascade | O(P) |
| Primary-ray speed | Excellent (one 3D texture sample, simple mip skip) | Very good (brick lookup + DDA/AABB tree; more overhead) | Poor at high P |
| Build/rebuild | Full N³ bake every edit | Local dirty bricks; incremental | None |
| Update latency | High for high res | Low for local edits | Zero |
| Thin features | Limited by resolution | Better, but needs conservative candidates | Exact |
| Large/empty worlds | Wasteful | Good; cascades/clipmaps | Good |
| Implementation complexity | Low | Medium–high | Low–medium |
| Portability | Excellent | Excellent | Excellent |
| Evidence | JCGT GST, Claybook, UE5 global DF | Brixelizer, Dreams, JCGT SBS | Common baseline |

**Conclusion:** dense grid wins on raw per-ray simplicity and is the right **v0**; sparse brickmap wins on high-resolution/large-world memory, update locality, and scaling to complex scenes, and is the right **v1/target**. The JCGT result that SVS/hardware RT is fastest is real but not portable to WebGPU; if Metal RT becomes central, revisit SVS later.

**Memory nuance:** the 128 MB atlas is a fixed reservation; the brickmap wins because only surface bricks are populated and updates are local, not because it packs more samples per byte. A dense 448³ R8 grid is ~90 MB, so at that resolution dense can be competitive on memory. The decisive brickmap advantages are 1024³-class scaling, local updates, and empty-space skipping — not raw bytes at 448³. This is exactly why the plan keeps a dense v0 and a measured bake-off.

### 3.4 Implications for this project

1. **Bake only distance.** Do not bake color; shade with the exact material tape at the hit. This keeps material edits cheap and avoids Dreams’ RGB-in-brick memory cost.
2. **Bricks are 8³ values covering 7³ cells.** Follow JCGT/Dreams: duplicate boundary values so a voxel’s eight corners are local to one brick.
3. **Use a brick AABB tree + tight brick AABBs.** The tight boxes are a measured 20–31% win and are cheap at bake time.
4. **Use exact refinement near the hit.** It hides interpolation error, fixes normals, and lets the brick resolution be lower than the visual detail requires.
5. **Plan for per-brick CSG culling from day one.** It is the difference between “brickmap demo” and “complex scene renderer.”
6. **Treat ≈450–520³ effective as v1, 1024³ as a cascade/LOD problem.** Do not try to solve 1024³ with a single 1 GB atlas.

---

## 4. Core design

### 4.1 Scene graph and CSG semantics

A small, explicit node set is enough to start:

**Primitives:** sphere, box (rounded), cylinder, cone, torus, half-space/plane, capsule, ellipsoid, custom SDF.

**Operators:** union, intersection, difference, smooth union, smooth intersection, smooth difference, offset/round, shell, onion, repeat (domain repetition), twist/bend (bounded), displacement (optional).

**Transforms:** translate, rotate, uniform scale, non-uniform scale (with a Lipschitz penalty), mirror.

**Materials:** per-primitive material index; CSG policy for material selection; smooth blends blend material weights.

Each node stores:

- `aabb_local` and `aabb_world` (conservative, expanded by blend/displacement/shell margins).
- `lipschitz` bound `L` in world space (see §4.3).
- `dirty_epoch` / version.
- `bakeable` flag (false for ops the brick baker cannot represent, e.g., unbounded noise displacement).

**Material semantics must be defined explicitly** because the teacher and fast path must agree:

- `union(a,b)`: material of the nearer surface; ties go to `a` (deterministic).
- `intersection(a,b)`: material of the surface that owns the boundary; use the same tie rule.
- `difference(a,b)`: material of `a` on the remaining surface; the cutter’s material never appears.
- `smooth_union(a,b,k)`: blend material weights by the same weight used for the distance blend.
- `shell/offset`: material of the parent.

If materials are evaluated by a separate material tape, it must mirror these rules. Simplest v1: the geometry tape outputs `(distance, material_id, blend_weight)`; the bake compiles a distance-only variant for speed.

#### Geometry ops: v1 scope

The v1 question is not only which ops are useful, but which ops can supply a **conservative AABB and Lipschitz bound** so the baker can accelerate them. An op that cannot provide both is teacher-only (`exact_only`), not part of the fast path.

| Category | v1 | Later | Constraint / note |
|---|---|---|---|
| Primitives | sphere, rounded box, cylinder, torus, plane, axis-aligned slab | cone, capsule, ellipsoid, custom SDF | `plane` and `slab` are unbounded; clip them to a finite domain before baking. Custom SDFs need declared bounds or `exact_only`. |
| Hard CSG | union, intersection, difference | — | `min`/`max`; exact and 1-Lipschitz. |
| Smooth CSG | smooth union/intersection/difference | — | `k > 0`; bounds expand by `k`. |
| Transforms | translate, rotate, uniform/non-uniform scale, distance-preserving `ScaleExact` | mirror, twist/bend | Scaling down raises `L` by `1 / min(|s|)`; `ScaleExact` (uniform, `|s|·f(p/s)`) keeps `L` and is what composed scaled CSG needs; twist/bend need a declared bound. |
| Offset / shell | offset, shell | onion | Bounds expand by offset/thickness. |
| Repetition | finite `Repeat` (cell/count) and unbounded `RepeatMod` (periodic `mod`) | — | `RepeatMod` has an infinite AABB, so clip it with an intersection before baking. |
| Displacement / noise | not in v1 | bounded displacement with a declared `L`; unbounded = `exact_only` | Displacement breaks the 1-Lipschitz assumption and can defeat conservative baking. |

**Repeat decision.** Use a finite `Repeat` node with cell size/count and a clip region: one tape, finite bounds, needs `floor`/clamp instructions. Author-time unrolling is rejected because tape length grows with copy count and does not scale to 10k.

**Periodic repeat (`RepeatMod`).** A `mod`-based tiling is the authoring idiom for self-similar structure — the Menger sponge is 20 cubes per level as a literal union (16,306 tape instructions at level 2) but ~230 instructions as `repeat_mod(scale_exact(1/3, M), cross)`. It is safe for baking when it is clipped by an intersection (finite scene AABB), and the child must fit inside `±cell/2` so the nearest-copy lookup stays exact. Its cost profile is the mirror image of the literal form: much shorter tape, but the pruner cannot split a repeat, so a brick carries the whole tiled body. See "Two Menger sponges" in [`README.md`](README.md).

The finite `Repeat` node is implemented in `sdf-core`; `repeat_lattice` exercises it, while `lattice_smooth` remains an unrolled comparison case.

**Displacement options.** (1) Defer until after the brickmap (recommended). (2) Bounded displacement with a declared maximum gradient: bakeable only at higher resolution and with exact refine. (3) Unbounded noise: teacher-only (`exact_only`), no brickmap acceleration.

**Recommendation:** freeze v1 to the implemented ops plus a finite `Repeat` node; defer displacement/noise and leave infinite repeat out. Add new closed-form primitives freely, but require every new op to state both its AABB and its Lipschitz bound.

### 4.2 Tape IR

The tape is a straight-line SSA program:

```
enum Op {
    InputX, InputY, InputZ,
    Const(u32),           // index into constant pool
    Add, Sub, Mul, Div, Neg,
    Abs, Sqrt, Square, Floor, Exp, Log,
    Sin, Cos, Atan2,
    Min, Max,
    SmoothMin(u32),       // blend radius in constant pool
    SmoothMax(u32),
    Select,               // for material IDs / branches
    Lt, Le, Eq,
    // optional: texture lookup, noise, custom primitive
}
struct Instr { op: u16, dst: u16, a: u16, b: u16 } // 8 bytes
```

Pipeline: scene graph → math DAG → dedup → topological sort → SSA tape → register allocation (reuse registers) → GPU buffer. Keep a **global tape** for the teacher and a **per-brick pruned tape** for the baker later.

Why a tape rather than a per-point tree interpreter:

- Straight-line code is cache-friendly and branch-light.
- It is easy to generate WGSL from it (optional specialization).
- It is easy to evaluate in f64 on the CPU for the oracle.
- It matches the proven Fidget/MPR design.

**Important:** the tape is not the editable scene. The scene graph is. Recompile the tape after edits; for 10k nodes this is milliseconds.

`[WEB-WATCH]` Keep the WGSL interpreter as the semantic baseline. A native JIT/SIMD evaluator is an optional optimization only; it must live behind a platform feature, must not become required for correctness, and the portable oracle must remain the reference. See [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md) #8.

### 4.3 Bounds, Lipschitz constants, and safety

Sphere tracing is only safe if the function is a lower bound on the true distance. CSG min/max of 1-Lipschitz fields is 1-Lipschitz (a conservative lower bound), but transforms and displacements can change the constant.

Track a conservative `L` per node:

| Node | Lipschitz bound |
|---|---|
| Primitive (exact SDF) | 1 |
| Rigid transform | child `L` |
| Uniform scale `s` (plain transform) | `child L / |s|` |
| Distance-preserving uniform scale (`ScaleExact`) | `child L` |
| Non-uniform scale `(sx,sy,sz)` | `child L / min(|sx|,|sy|,|sz|)` |
| Union / intersection / difference | `max(L_a, L_b)` |
| Smooth min/max with radius `k` | `max(L_a, L_b)` (the standard soft-min is 1-Lipschitz; verify per implementation) |
| Finite repeat (translations) | child `L` (a translation is an isometry) |
| Periodic repeat (`RepeatMod`) | child `L` (wrapping is an isometry inside a cell; the child must fit the cell) |
| Twist/bend | `1 + max_angle × radius` bound |
| Displacement `d + a·noise` | `1 + a × max(abs(∇noise))` (or mark unbakeable) |

The scale rule follows from the transform convention: the evaluator maps a
world point into local space with `p_local = (p - t) / s`, so the world-space
gradient is `grad f = diag(1/s) · Rᵀ · grad f_local`. The bound is therefore
`L_local / min(|s|)` — scaling *down* is what makes the field steeper. A
uniform `0.5` scale has `L = 2`, not `0.5`.

Step size in exact tracing: `t += d / L`. For baked bricks, distances are conservative samples; use a safety factor (0.8–0.9) and exact refinement near hits.

If `L` is unknown or very large, mark the subtree `exact_only`; the fast renderer falls back to the teacher path for rays that enter its AABB. This is a robust escape hatch, not a failure.

AABBs must be conservative:

- Primitives: exact bounds.
- Union: union of child AABBs.
- Intersection: intersection of child AABBs.
- Difference: AABB of the left child (the cutter can only remove material).
- Smooth ops: expand by the blend radius (and a small epsilon).
- Shell/offset: expand by the shell thickness/offset distance.
- Repeat: the finite repeated domain (explicit cell/count); `RepeatMod` is unbounded, so clip it with an intersection (or mark the scene teacher-only).
- Displacement: expand by amplitude.

**The surface is contained in the union of all primitive AABBs expanded by blend/displacement/shell margins.** This is the basis for conservative candidate bricks (§5.6).

**Smooth-max caveat.** Smooth min subtracts a positive blend term, so it stays a lower bound on the union distance. Smooth max/difference *adds* a term and can exceed the true distance near the blend. Use a conservative step scale (or a lower-bound smooth-max variant) for smooth intersection/difference, and add an explicit test that steps never overshoot the true distance. This is the one operation where “1-Lipschitz” alone is not enough for safe sphere tracing.

### 4.4 Teacher renderer

**Purpose:** semantic and visual ground truth; a place to prototype CSG/lighting/material ideas in simple code.

**Phase 1 status:** the committed teacher uses a single clay material. The material tape, PBR shading, AO, and shadows described below are deferred to Phase 7; geometry parity does not depend on them.

**Implementation:**

- Fullscreen triangle or compute shader.
- Per pixel: generate a ray; sphere-trace the **global tape** with `L`-scaled steps; no spatial acceleration.
- On hit: exact normal via 4-tap tetrahedron (or forward-mode AD if the tape supports it); evaluate the **material tape** at the hit; shade with the shared shading module.
- Shading: simple PBR-ish direct lighting (1–3 lights), ambient/environment, optional SDF AO and hard shadows. No stochastic sampling in the parity path (or fixed seeds).
- Resolution scale control (0.25×–1×) and progressive accumulation for stills.
- Debug views: step count, hit/miss, depth, normal, material ID, SDF value, `L`, “would the brickmap have found this?” overlay.

**Performance expectation:** interactive at 480p–720p for scenes with hundreds to ~1k primitives; seconds per frame (or worse) for 100k primitives at 1080p. That is acceptable: the teacher is a reference, not the product. For look-dev on heavy scenes, use the fast renderer’s preview mode and reserve the teacher for validation.

**If you want to validate semantics before writing WGSL:** implement the teacher as a CPU renderer first (same tape, scalar f32, 320×180, `rayon`). It will be slow, but it removes the GPU from the correctness loop for a week. Port to WGSL once the scene set and shading are stable.

**CPU oracle (separate, not the teacher):** a scalar f64 evaluator over the same tape used by unit tests and pointwise queries. It is slow and not a renderer. This gives an independent implementation to catch f32/shader bugs.

### 4.5 Correctness harness

This is a first-class deliverable, not an afterthought. Build it immediately after the teacher.

**UI-free rule.** Every verification capture is raw renderer output: RGB and G-buffers rendered by `sdf-core` or the GPU teacher/fast path, with no egui, no window chrome, and no UI overlays. The app’s `Save UI snapshot` is documentation only and must never feed the harness. Phase 0 uses `sdf-cli`; Phase 1 uses offscreen texture readback with the UI disabled.

**Pointwise geometry tests**

- Sample 1M points: uniform in the scene AABB, near surfaces (offset along normals), and along camera rays.
- Compare tape f32 vs f64 oracle: max/mean absolute error, sign flips, NaN/Inf.
- Verify AABB containment: for random surface points (found by bisection along rays), the point is inside the claimed AABB.
- Verify Lipschitz: finite-difference gradient norm ≤ `L + eps` at random points.
- Verify bake reconstruction: trilinear brick sample vs exact, distribution of error and overshoot (does `sample > true distance`? by how much?).
- Verify the safe-step property: for random rays/steps, `step ≤ true distance × safety` (no tunneling).

**Image tests**

- Fixed camera, fixed lighting, 1 spp, deterministic.
- Compare G-buffers, not just RGB: hit mask, depth, normal, material ID, albedo.
- Metrics: PSNR, SSIM, silhouette IoU, bad-pixel %, 95th-percentile depth error (in voxels), 95th-percentile normal angle error.
- Difference visualization: red = fast hit / teacher miss, blue = teacher hit / fast miss, green = depth error.

**Update tests**

- Apply a random sequence of edits (translate, scale, change radius, add/remove boolean, change blend, change material).
- After each edit, compare **incremental update** vs **full rebuild**: brick data hash/diff, image diff, pointwise SDF diff.
- Test undo/redo, overlapping edits, edit-then-revert, and edits that move a primitive completely out of its old AABB.

**Performance tests**

- Fixed scenes and camera paths; warm-up 30 frames; measure 300; report p50/p95.
- Counters: ms/frame, ms/bake, rays/s, steps/ray, bricks visited/ray, empty-brick skip rate, avg step length, memory.
- Store results in a JSON baseline; fail the Metal verification job on >10% regression for key scenes.

**Verification strategy (Metal-only)**

- The reference and verification machine is an Apple Silicon Mac with Metal. V1 has **no CPU-only or software-rasterizer image-verification pipeline**; a machine without a Metal adapter is a configuration error, not a supported fallback.
- Metal image tests run on the reference Mac; golden images and perf JSON are tagged with macOS/Metal/driver version and scene/tape hash.
- Tape/AABB/Lipschitz/fuzz tests run in the same Metal job as correctness checks; they are not a separate CPU CI tier.
- The f64 CPU oracle stays available for debugging and pointwise checks, but it is not a standalone verification pipeline.
- Fuzz random CSG trees (depth 5–8, 50–500 primitives) for crashes/NaNs and for hit-mask disagreement.
- The `wasm32`/`naga` compile check remains a long-term portability guardrail, not a rendering verification tier.
- `ci/gate.sh` is the CPU smoke gate: fmt, clippy, tests with GPU parity skipped, wasm32/naga checks, native-API scan, and a reference render. It is not verification.
- `ci/metal_verify.sh` is the Metal verification job: full workspace tests including CPU/GPU parity, plus a headless Metal render. It hard-fails without a Metal adapter.

### 4.6 Authoring layer (the “teacher environment”)

The teacher is only useful if expressing a new idea is fast. Provide a thin authoring layer, not a full node editor:

- **Rust builder API** for tests and internal scenes.
- **Optional Rhai DSL** for interactive experiments, with primitives, transforms, CSG ops, and material assignment:

```rhai
let body = sphere(1.0).mat(0);
let bump = box(vec3(1.2, 0.8, 0.6)).mat(1).translate(vec3(0.8, 0.2, 0.0));
let cut  = cylinder(0.35, 2.0).mat(2).rotate_x(90.0);

draw(body.union(bump).smooth(0.15).sub(cut));
```

- **Materials** are a small struct (albedo, roughness, metallic, emission) plus optional expression fields (e.g., albedo as a function of position) compiled to a material tape.
- **Lighting** is a fixed, parameterized shading function initially (1–3 lights + environment), not a node graph. Add new lobes/BRDFs as code in the shared shading module.
- **Scene files** are RON/JSON with stable node IDs for golden tests; the Rhai script is a front-end that builds the same graph.
- **Determinism:** fixed camera, lights, and sample sequences; no time-dependent noise in parity tests.

This keeps the “simple code to express ideas” promise while leaving the fast path free to bake only what it needs.

---

## 5. Fast renderer

### 5.1 v0: dense 3D grid (baseline, ~2 weeks)

**Why build it:** it is the simplest possible bake/traversal, it validates the tape→grid→march pipeline, and it gives a performance floor. If dense at 256³–512³ already meets the target for your scenes, you may not need the brickmap for v1.

**Design:**

- Scene AABB (or a user-defined bake bounds) → `N³` grid, `N = 256` or `512`.
- Format: `R16F` (2 bytes) or `R8_UNORM` with a bias and a global scale. Start with R16F for precision; optimize later.
- Bake: one thread per voxel (or 4×4×4 blocks per workgroup), evaluate the tape, write.
- Optional min-mip hierarchy: level `l+1` stores a conservative lower bound, e.g. `min(children) - parent_cell_diagonal`, for empty-space skipping. (A plain average is not conservative; don't use it for stepping. The bound is loose; tighten it only if profiling shows it matters.)
- Traversal: ray-AABB; sphere trace with trilinear samples from the finest level; use the mip to take larger steps in empty regions; clamp to the scene bounds.
- Near hit: optional exact tape refine (same as §5.5).
- Memory: 256³×2B = 32 MB; 512³×2B = 256 MB; 1024³×2B = 2 GB (too much).

**Acceptance:** parity with teacher on the golden scenes at 256³/512³; measure the resolution at which thin features fail; measure bake time. This gives the data for the brickmap vs dense decision.

### 5.2 v1: sparse brickmap

**Geometry of a brick:**

- Brick = **8³ stored samples**, covering **7³ cells** (cell size `h`), following JCGT/Dreams. Boundary values are duplicated between neighboring bricks.
- World size of a brick = `7h`. The top-level brick grid has `G³` cells (e.g., `G = 64`), giving an effective resolution of `7G` cells (64 → 448³). Call 448³ “512³-class”; `G = 74` gives 518³ but needs more than the 64³ brick slots in a 512³ atlas, so use cascades or a larger atlas for that.
- A brick is allocated only if it is a **surface candidate** (see §5.6) or if needed for conservative coverage.

**Data structures (single cascade, v1):**

| Resource | Format | Size (example) | Purpose |
|---|---|---|---|
| `brick_map` | `Texture3D<u32>` `G³` | 64³×4B = 1 MB | cell → brick ID or `0xFFFFFFFF` |
| `brick_atlas` | `Texture3D<r8unorm>` `512³` | 128 MB | 64³ bricks × 8³ samples |
| `brick_meta` | storage buffer, 32 B/brick | 262k × 32B = 8 MB | tight AABB, scale, flags |
| `brick_tree` | storage buffer, ~32 B/node | ~3–12 MB depending on occupancy | AABB tree over allocated bricks (surface + uncertain) |
| `tape` | storage buffer | KB–MB | global tape (bake + exact refine) |
| `scene` | storage buffer | KB–MB | constants, materials, lights |

Total ≈ 140 MB for a full 64³-brick (448³-effective) cascade, well within budget. Use `R8_UNORM` with a per-brick scale and a 0.5 bias (0.5 = zero), Brixelizer-style; quantization step is ~`scale/127`, and exact refine absorbs it. Keep an `R16F` option for debugging/precision.

**Capacity limit:** a 512³ atlas holds exactly 64³ = 262,144 bricks. If candidate marking exceeds that (large primitives, over-marked AABBs, a dense scene), **do not silently drop bricks** — that produces holes. Track allocation failures and fall back in this order: (1) reduce resolution or free proven-empty bricks, (2) add a second cascade, (3) use the dense grid/teacher for the overflow region, (4) grow the atlas if the GPU allows. Add a debug counter for allocation failures and fail the build if it is non-zero.

**Why a 3D atlas and not a 2D slice array:** simpler addressing and hardware cache behavior; Brixelizer uses it. If WebGPU 3D limits or atlas waste become a problem, switch to the JCGT 2D-slice layout (8 slices per brick + a lookup buffer, two gathers per voxel).

`[WEB-SAFE]` The 512³ R8 atlas fits WebGPU defaults (3D sampled texture limit 2048; 128 MB texture). `[WEB-WATCH]` A 1024³ single atlas does not fit the memory budget — use cascades. 3D **sampled** textures are core; if 3D **storage** textures are unavailable or awkward, bake via a storage buffer/2D-array atlas and sample through the 3D texture. See [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md) #2–#4.

**Top-level addressing:**

- `brick_map` is a 3D texture for fast lookup; a storage-buffer alternative is fine.
- A brick ID encodes its atlas slot; `0xFFFFFFFF` is empty.
- Per-brick metadata includes the tight AABB used by the tree and traversal.

### 5.3 Build pipeline

**Full build (v1):**

1. **Candidate marking.** For each primitive/subtree AABB (expanded by blend/displacement/shell margin), mark overlapping brick cells as candidates. This is conservative for union/intersection/difference because the surface is contained in the union of operand AABBs. Large primitives (e.g., a ground plane) can over-mark; use tighter per-node bounds or interval evaluation when that happens.
2. **Allocation.** Allocate a brick ID for each candidate cell (atomic counter or a two-pass scan). Free cells get `0xFFFFFFFF`.
3. **Sampling.** One workgroup per brick; evaluate the tape at the 8³ corner positions; write to the atlas. Use vectorized/f32 math; avoid dynamic register arrays if possible.
4. **Metadata.** Compute min/max, per-brick scale, tight AABB from sign changes/non-empty voxels, flags (`EMPTY`, `SURFACE`, `UNCERTAIN`, `EXACT_ONLY`).
5. **Tree build.** Bottom-up AABB tree over allocated bricks (surface + uncertain). Fixed branching (e.g., 4³ or 8³) for a simple 2–4 level tree; a BVH is an alternative if the scene is very sparse.
6. **Publish.** Swap the indirection/tree buffers; keep the old atlas slots until the new tree is live.

**Complex CSG scaling (v2):**

- Build a BVH over primitive AABBs (CPU or GPU) whenever the scene changes.
- For each brick, query the BVH and build a compact **active primitive list**. The bake shader evaluates only active primitives; inactive subtrees contribute their identity (`+∞` for union, `−∞` for intersection).
- Better: generate a **per-brick pruned tape** by walking the CSG DAG and pruning subtrees whose AABB is disjoint from the brick, plus simplifying min/max when one side is provably inactive. Store per-brick tape offsets/active-list offsets in an **auxiliary buffer indexed by brick ID** (not in the 32-byte metadata). This is Dreams’ octree culling + Fidget’s tape simplification, and it is the key to 10k–100k primitives.
- Use interval arithmetic on a brick’s AABB to prove emptiness or full occupancy before sampling. If `f`’s interval is strictly positive, the brick is empty; if strictly negative, the brick is full (no surface). This avoids wasted samples and helps thin-feature classification.

**Bake cost model:**

```
T_bake ≈ N_bricks × 512 × T_eval(brick) / throughput
```

For 100k bricks and a 200-op pruned tape, 100k×512×200 ≈ 10 G ops; at ~1–5 Tops/s effective, that is tens of milliseconds. For a 10k-op full tape, it is seconds. This is why per-brick culling is not optional at scale.

`[WEB-WATCH]` Bake kernels must stay within baseline WebGPU: `u32` atomics, ≤256 threads per workgroup, ≤8 storage buffers per stage, ≤128 MiB per binding. Avoid 64-bit atomics and push constants (not baseline). If the tape or active-list buffers exceed the binding budget, split them into multiple buffers/bindings.

### 5.4 Traversal

```
ray → cascade local space
t = t_min
while t < t_max:
    node = next AABB-tree node along ray (front-to-back)
    if none: break
    if node is leaf brick:
        if ray misses tight brick AABB: continue
        march inside brick:
            d = sample_brick_trilinear(p)
            if |d| < eps: return refine_exact(p, t)
            step = max(|d| * safety, eps_step)
            t += step
            if t > brick exit: break
```

Details:

- **AABB tree vs top-level DDA.** A tree handles sparse scenes better; a DDA over `brick_map` is simpler and cache-friendly for dense scenes. Start with the tree (Brixelizer-style); keep a DDA fallback.
- **Inside a brick:** sphere trace on the trilinear field, clamped to the brick exit. For v1, this is enough. For v2, use **analytic cubic intersection per voxel** with a DDA over the 7³ cells (JCGT shows this is ~1.7× faster than sphere tracing inside voxels).
- **Step safety:** trilinear interpolation is not guaranteed 1-Lipschitz. Use `safety = 0.8–0.9`; validate overshoot with fuzzing. If artifacts persist, use a conservative reconstruction (min of the 8 corners) for the step, or analytic cubic intersection (no stepping).
- **Cracks:** clamp to brick/voxel boundaries and avoid stepping past the current cell without a hit test. The exact refine also masks small cracks, but silhouette cracks are visible; test them explicitly.
- **Empty-space skipping:** the AABB tree gives large skips; the tight brick AABBs make the leaves small. This is where the 20–31% win comes from.

`[WEB-SAFE]` This is software traversal in WGSL; it does not need hardware ray tracing. `[WEB-BLOCKER]` Any hardware-RT/OptiX path is an optional native backend only, never the primary path.

### 5.5 Exact refinement

After the brickmap reports a near-hit:

1. Back up along the ray by ~2 voxels (or to the brick entry).
2. Sphere-trace the **exact tape** (or the per-brick pruned tape) with `L`-scaled steps for 8–16 iterations.
3. If it converges, use the exact hit point and the exact gradient normal.
4. If it misses (thin feature / brick false positive), continue brick traversal instead of shading a false hit.
5. If the start point is inside (`d < 0`), march with `|d|` until the sign changes (or bisect) before resuming normal sphere tracing.

This provides:

- Sub-voxel hit precision.
- Sharp CSG edges (the brick grid can round them).
- Stable normals (no dual-voxel normal machinery).
- A way to tolerate lower brick resolution without visible quality loss.

Cost: a handful of tape evaluations per hit pixel; acceptable, especially if the per-brick pruned tape is short. Budget it: cap iterations, use the pruned tape, and consider a two-stage refine (brick gradient for the first hit, exact only near silhouettes/edges) if profiling shows it dominates.

**Field-only lossy alternative.** The Turitzin video skips this step entirely: the trilinear brick field is the surface, and depth/normals come from the interpolated distances. That is implemented as `BrickmapRenderMode::Lossy` (`--brickmap-mode lossy` in the CLI, **M** in the viewer) as a performance/preview escape hatch. It removes all per-hit tape work at the cost of voxel-scale silhouette wobble and normal faceting. Exact refinement stays the library/CLI default and the verification path (the viewer starts in lossy); do not use lossy renders in parity gates or baselines.

### 5.6 Thin features and conservative candidates

This is the most important robustness design decision.

A point-sampled SDF can miss a surface that lies entirely between samples (a thin shell, a narrow cut, a small feature). No sampling resolution guarantees otherwise. Mitigations:

1. **Conservative candidate marking.** A brick is a candidate if any primitive AABB (expanded by blend/displacement/shell margin) overlaps it. The surface is contained in the union of these AABBs, so no surface can exist in a non-candidate brick.
2. **Do not free candidate bricks just because all samples are positive.** Mark them `UNCERTAIN` and keep them in the tree.
3. **In an `UNCERTAIN` brick, exact-evaluate.** When a ray enters an uncertain brick, run a short exact sphere trace (or a few exact samples) instead of trusting the stored field. This is slower per brick but rare and bounded.
4. **Use interval arithmetic to prove emptiness.** If the tape’s interval over the brick AABB is strictly positive, the brick is truly empty and can be freed. If the interval straddles zero, keep it uncertain.
5. **Resolution policy.** Target at least 2 voxels across the thinnest feature the user cares about. Document the limit; expose a “thin feature” warning in the UI.

This gives a correctness guarantee that pure brick sampling lacks, at the cost of extra exact work only in ambiguous regions. It is a major advantage of having the tape available; Brixelizer (mesh input) cannot do this.

### 5.7 Scaling to complex CSG

Three independent scaling axes:

1. **Primitive count** → per-brick active lists / pruned tapes / interval simplification / CSG BVH.
2. **Spatial extent** → cascades/clipmaps (fine near focus, coarse far away), like Brixelizer and UE5.
3. **Detail** → higher effective resolution, smaller bricks, or more cascades; not a bigger single atlas.

Recommended order:

- v1: single cascade, full tape, ≤5k primitives.
- v2: per-brick culling, 10k–100k primitives.
- v3: 2–3 cascades for large worlds; LOD for editing.
- v4: adaptive brick size / octree refinement if needed (only if measurements justify it).

---

## 6. Incremental updates

### 6.1 Dirty tracking

Each scene node has a version and a world AABB. On edit:

```
old_aabb = node.aabb_world(previous_version)
new_aabb = node.aabb_world(current_version)
dirty_region = expand(old_aabb ∪ new_aabb, blend_radius + displacement_margin + shell_thickness)
dirty_bricks = all bricks intersecting dirty_region
```

For a boolean edit, dirty the affected subtree’s AABB, not the whole scene. For a material edit, dirty nothing (materials are not baked).

### 6.2 Rebuild strategy

The interaction target is **~30 Hz while dragging (≤33 ms per frame)**, with a full-quality settle on mouse-up. v1's full-cascade rebuild is only a correctness baseline; the 30 Hz path uses budgeted incremental rebuilds and a coarse preview.

- **v1 (simple):** rebuild the whole cascade on any edit. Measure it; for a 448³ cascade and moderate scenes it may be fast enough (<100 ms), but it is not the 30 Hz path. This is the baseline for correctness tests.
- **v2 (incremental):**
  - Invalidate dirty bricks (mark free, clear `brick_map` entries).
  - Allocate/rebuild only dirty bricks.
  - Rebuild the AABB tree (full rebuild is cheap at 262k bricks; optimize later).
  - Publish the new tree/indirection atomically.
- **Brick pool lifetime:** do not reuse a freed brick slot until the indirection table no longer references it. Use a two-frame retire list or double-buffer the indirection/tree. Double-buffering the *entire atlas* costs 2× memory; prefer one atlas + a retire list.
- **Frame budget:** if a rebuild exceeds ~5 ms, split it across frames (budgeted brick batches) and keep rendering with the previous structure. Show a subtle “rebuilding” indicator; never block the UI.
- **Drag mode:** while dragging, rebuild only the fine cascade around the edited object at reduced resolution (or use the teacher/BVH preview); on mouse-up, do the full-quality rebuild.

`[WEB-WATCH]` Do not call `std::thread` from the editor/core. Route tape compilation and brick planning through a `Parallel` trait: native uses rayon, web uses a worker pool or single-thread fallback. Bake/publish must be async on both platforms; the web path cannot block the event loop.

### 6.3 Edit-type-specific optimizations

| Edit | Cost | Optimization |
|---|---|---|
| Material change | 0 | No rebake; material tape only |
| Rigid transform of a subtree | Region rebake | If per-object brickmaps are added, transform the ray instead of rebaking |
| Uniform scale | Region rebake | Same; scale `h` if the object is isolated |
| Primitive parameter | Region rebake | Local; dirty AABB only |
| Add/remove boolean | Region rebake | Dirty the subtree AABB + blend margin |
| Blend radius change | Region rebake | Dirty both operands’ overlap region |
| Displacement/noise amplitude | Large region | Mark `exact_only` or rebake at lower LOD; do not pretend it is local |

### 6.4 Update correctness tests

- **Incremental vs full rebuild** after every edit: compare brick hashes and rendered G-buffers. This is the single most important test for the update path.
- **Edit-then-revert**: the result must match the original bit-for-bit (or within quantization).
- **Overlapping edits**: two nodes edited in the same frame; dirty region is the union.
- **Move-out-of-old-AABB**: the old region must be invalidated, not just the new one. This is a classic bug.
- **Undo/redo**: same as edit-then-revert, with history.

---

## 7. Lighting and materials parity

### 7.1 Shading model

**Status: deferred to Phase 7.** Phase 1 keeps the single clay material; geometry verification does not depend on the final BRDF. The default when Phase 7 starts is direct lighting + AO, with a path-traced reference only if needed.

Start simple and shared:

- Albedo, roughness, metallic, emission.
- 1–3 directional/point lights; ambient/environment term.
- Direct lighting: Lambert diffuse + GGX specular (or a simpler Blinn-Phong for v1).
- Shadows: hard SDF shadow rays initially; soft shadows via cone tracing or a few samples later.
- AO: SDF-based AO (5–8 hemisphere samples) at the hit; optional screen-space AO later.
- Tone mapping: ACES/AgX; same in both renderers.
- Anti-aliasing: 1 spp for parity; 2–4 spp or TAA for display.

`[WEB-WATCH]` Keep the primary shader f32-only: no f16 arithmetic, subgroups, bindless material textures, or dual-source blending. Use fixed bind groups and workgroup shared memory for reductions. These are baseline WebGPU constraints; see [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md) §2.

### 7.2 Sharing code

- Put the shading function in a WGSL module included by both the teacher and fast shaders.
- Put the material evaluation in the tape; both renderers evaluate the same material tape at the hit.
- Share camera, light, and tone-mapping uniforms.
- Provide debug modes that isolate geometry (clay override) and lighting (flat/albedo override) so parity failures are attributable.

### 7.3 Material semantics

Because materials are evaluated at the hit (not baked), the fast renderer can match the teacher exactly if the material tape is the same. The only source of difference is the hit point/normal. That is exactly what the geometry harness measures.

For smooth blends, define the material blend weight identically to the distance blend weight. For CSG difference, the cutter’s material is never visible on the remaining surface. Document the tie rules; test them with adjacent materials.

### 7.4 What not to do

- Do not bake RGB into bricks in v1. It doubles memory and makes material edits expensive.
- Do not implement a stochastic path tracer before the geometry parity is solid. Noise makes it hard to tell whether a difference is geometry or sampling.
- Do not let the teacher and fast path diverge in shading “just for now.” Shared code from day one.

---

## 8. Performance plan and targets

### 8.1 What to measure

| Metric | How | Why |
|---|---|---|
| Frame time (p50/p95) | GPU timestamps + CPU frame timer | The headline number |
| Bake time (full/incremental) | GPU timestamps | Edit responsiveness |
| Rays/s | Derived | Compare traversal variants |
| Steps/ray, bricks/ray | Counters in shader | Diagnose traversal inefficiency |
| Empty-brick skip rate | Counter | Quality of AABBs/candidates |
| Avg step length | Counter | Quality of distance field/Lipschitz |
| Memory | Atlas + buffers + scene | Scaling limit |
| Compile time (tape, shader) | CPU timer | Edit latency |

`[WEB-WATCH]` GPU timestamp queries are an optional WebGPU feature. Keep CPU frame timers and shader counters as the baseline; use timestamps only behind a capability check.

### 8.2 Targets (to validate, not promises)

- **1080p, 60 fps** on the reference Apple Silicon Mac (M1 Max-class baseline) for 10k primitives at ≈448³ effective (512³-class), 1 spp, direct lighting + AO.
- **4K, 30 fps** for the same scene on a current high-end Apple GPU (M3/M4 Max-class).
- **Incremental edit** (move one primitive): ≤33 ms per interactive frame at 30 Hz, ideally <16 ms; settle to full quality on mouse-up.
- **Full rebake** of a 448³ cascade: <200 ms for 10k primitives, <1 s for 100k with culling.
- **Memory**: <512 MB for the acceleration structure at 512³ effective.
- **Parity**: ≥99.5% hit-mask agreement, 95th-percentile depth error ≤1 voxel, 95th-percentile normal error ≤5°, PSNR ≥35 dB, SSIM ≥0.98 vs teacher.

### 8.3 Benchmarks

Scenes (also used as golden tests):

| Scene | What it stresses |
|---|---|
| `csg_basic` | Sphere ∪ box − cylinder; hard edges, material IDs |
| `smooth_blob` | Smooth union of 3–5 spheres; blend weights, AABB expansion |
| `menger3` | Recursive sponge; many primitives, high surface area |
| `lattice` | Domain repetition; unbounded/periodic handling |
| `drilled` | Box with 100–1000 holes; difference, thin walls |
| `thin_shell` | Hollow sphere with a 0.5–1 voxel wall; thin-feature robustness |
| `scale` | Non-uniform scaled torus; Lipschitz and AABB correctness |
| `large_world` | 10 m scene with 2 mm detail; cascades/clipmaps |
| `fuzz` | Random CSG trees; crashes, NaNs, parity |

### 8.4 Decision matrix: which backend to ship

Run the same scenes through:

1. Dense grid (256³, 512³).
2. Brickmap (≈448³ effective, 512³-class).
3. BVH-of-primitives exact tracing (small scenes only).

Pick per scene class:

- Small scene / low res: dense grid or BVH may win; use it.
- Large scene / high res: brickmap.
- Very sparse / huge world: brickmap + cascades.
- Metal hardware ray tracing (M3+): optional native backend; keep it out of the primary path.

Do not ship four backends. Ship **one primary** (brickmap) and keep dense/BVH as test/reference modes. The benchmark decides whether the primary changes.

### 8.5 Bake-off protocol (deciding brickmap vs dense)

The first-order model:

```
T_dense ≈ T_bake(N³) + R · (S · T_sample + T_shade)
T_brick ≈ T_bake(N_bricks) + R · (T_tree + S · T_brick_sample + T_shade)
```

- `R` = rays, `S` = steps/ray, `N` = dense resolution, `N_bricks` = allocated bricks.
- Dense wins when `N³` is small enough that bake/memory are cheap and `T_tree` is pure overhead.
- Brick wins when `N³` bake/memory dominate, or when local updates avoid a full rebake.

Protocol:

1. Fix the scene, camera, shading, and output resolution; vary only the acceleration structure.
2. Sweep dense at 256³/384³/512³, brickmap at 448³/640³-equivalent (or 2 cascades).
3. Measure p50/p95 frame time, full/incremental bake time, peak memory, and the quality metrics from §4.5.
4. Find the crossover resolution for your actual scenes; record it.
5. Choose the primary backend at the resolution you intend to ship, not at a toy resolution.

Expect the crossover to depend on scene sparsity: a compact, high-detail object favors brick; a small, mostly-solid object favors dense; a huge mostly-empty world favors brick + cascades.

### 8.6 Phase 3 measurement protocol (dense grid)

Phase 3 is a measurement phase. It should answer "where does dense break?" with numbers, not impressions. The Metal teacher is the quality oracle; dense is the student.

**Inputs**

- Golden scenes that isolate failure modes: `csg` (hard edges), `smooth_blob` (smooth blends), `thin_shell` (sub-voxel features), `smooth_maze` (many holes), `menger2` (high surface area, 400 primitives), `lattice_smooth` and `repeat_lattice` (repeated structure), `scaled_rings` (non-uniform Lipschitz).
- A 1k-primitive scaling scene (e.g., a compact lattice or cluster) to expose O(P) bake cost. Dense v0 has no per-brick culling, so 10k/100k belong in Phase 6; measuring them here would only measure tape cost, not the grid.
- Fixed camera, lighting, and shading from the Metal harness. No UI and no thumbnails in the metric path.

**Sweep**

| Axis | Values | Notes |
|---|---|---|
| Dense resolution | 128³, 256³, 384³, 512³ | R32F, trilinear; 512³ is 512 MiB of raw samples (R16F is not a storage format) |
| Exact refine | off / on | Separates grid quality from hit refinement |
| Output | 1280×720, 1920×1080 (dense); 640×360 teacher reference for larger scenes | 160×120 is parity-only |
| Scenes | the list above + the 1k scene | 10k/100k are Phase 6 |

**Measure per run**

- **Bake:** wall time split into allocation, upload, bake kernel; GPU timestamps plus CPU timer.
- **Memory:** grid, staging, temporary buffers; peak host and GPU.
- **Frame:** p50/p95 at 720p/1080p, steps/ray, grid samples/ray, hit rate.
- **Quality vs Metal teacher:** PSNR, SSIM, hit-mask IoU, depth p95 (voxels), normal p95 (degrees), silhouette error, difference images.
- **Determinism:** repeat the run and compare the image hash.
- **Failures:** NaNs, cracks, missed thin features, visible stepping.

**Decision outputs**

- Does 256³ meet parity, and at what quality thresholds?
- At what resolution does dense exceed 512 MiB or miss a 16.7/33 ms frame budget (60/30 fps) at 720p/1080p?
- Does exact refine recover quality at 512³, and what does it cost?
- Does the 1k scene already show bake-time saturation? If so, 10k requires Phase 6 culling, not a larger grid.
- What is the measured crossover versus the teacher/exact path (and the projected brickmap point from §8.5)?
- Recommended Phase 4 target resolution (≈448³/512³) and memory budget.

**Acceptance**

- 256³ vs teacher: PSNR ≥35 dB, SSIM ≥0.98, hit IoU ≥99.5%, depth p95 ≤1 voxel, normal p95 ≤5°.
- 512³: record, do not gate; it is the first point where dense is expected to strain memory or frame time.
- Store JSON results and plots; run twice to confirm determinism.

---

## 9. Milestones

Estimates assume one experienced graphics engineer; ranges account for debugging.

### 9.1 Recommended first slice (10 working days)

If you want the shortest path to something you can look at and compare:

| Days | Task | Output |
|---|---|---|
| 1–2 | Cargo workspace, `wgpu` surface, camera, `egui` panel, math types | A shaded triangle and an orbit camera |
| 3–4 | Primitives, CSG nodes, tape compiler, f64 CPU evaluator | `sphere ∪ box − cylinder` evaluated correctly on the CPU |
| 5–6 | GPU tape interpreter + sphere tracer + normals | 640×360 interactive raymarch of the same scene |
| 7–8 | Material tape, simple lighting, debug views | Clay render, normals, hit/miss, step-count heatmap |
| 9–10 | Golden scenes + Metal baseline captures (CPU oracle for spot checks) | A repeatable teacher baseline and the first parity report |

Do **not** start the brickmap until this slice is green. The brickmap is only worth building once the teacher and the comparison harness are trustworthy.

### Phase 0 — Skeleton and oracle (1 week)

**Status: complete (2026-10-17).** The workspace contains `sdf-core` (scene graph, tape compiler, f64 evaluator, CPU reference renderer), `sdf-cli`, and the `wgpu`/`egui` app shell (including offscreen snapshot readback). Tests, the wasm32 check, the naga WGSL gate, and the forbidden-native-API scan are in `ci/gate.sh`. See [`README.md`](README.md) for commands and results.

- Cargo workspace, `wgpu` surface, camera, `egui` panel.
- `sdf-core`: primitives, CSG nodes, tape compiler, f64 CPU evaluator.
- Unit tests for primitives/CSG/tape; render a few shapes to PPM on CPU.
- **Portability gate:** `cargo check --target wasm32-unknown-unknown` for `sdf-core`; wire it into CI. Add `naga` WGSL validation and the limits test from [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md) §5.
- **Done:** `cargo test` green; wasm check green; a sphere/box/difference renders correctly on CPU.

### Phase 1 — Teacher renderer (2–3 weeks)

**Status: complete (2026-10-18; golden set expanded to 24 scenes on 2026-11-14), except material IDs/material tape (deferred to Phase 7).** Implemented in `sdf-gpu` and wired into the app: WGSL tape interpreter, compute-shader sphere tracing, tetrahedral normals, clay lighting, CPU/GPU parity, twenty-four committed golden scenes, debug views, and a 1280×720 benchmark.

- WGSL tape interpreter; sphere tracing; normals; clay lighting. *(Material tape deferred to Phase 7.)*
- Debug views (steps, depth, normal, hit/miss, SDF). *(Material ID deferred to Phase 7.)*
- Rust builder + 24 golden scenes (nested smooth unions, smooth intersections, smooth subtraction, sculpted/drilled/lattice/ring cases, a finite `Repeat` lattice, 96-sphere clusters, a 400-cube Menger level 2, a single-cube Menger with cut holes, deep CSG, and non-uniform scale).
- **Done:** 720p ~49 fps on M1 Max for the CSG preset; GPU vs CPU mean absolute difference 0.00/255 on all 24 golden scenes; 24 golden scenes committed.

### Phase 2 — Harness (1 week)

**Status: complete (2026-11-14).** The one-pass G-buffer (hit/depth/normal), CPU G-buffer reference, PSNR/SSIM/IoU/depth/normal metrics, difference visualization, deterministic 160×120 Metal baseline, 1280×720 performance baseline, and the app performance HUD are implemented. Both baselines are checked by `ci/metal_verify.sh`.

- Image diff (PSNR/SSIM/IoU), G-buffer comparison, difference visualization.
- Pointwise SDF/AABB/Lipschitz tests; fuzz scenes.
- Performance HUD and JSON baselines.
- **Resolution policy:** fast Metal parity at 160×120; default verification at 1280×720; release/visual verification at 1920×1080 (scene-specific camera framing). Contact-sheet thumbnails are never metric inputs.
- **Done:** Metal goldens and performance baselines are reproducible; metric failures or >10% performance regressions fail the Metal verification job.

### Phase 3 — Dense grid v0 (2 weeks)

**Status: complete (2026-11-14).** Dense v0 is implemented in `sdf-gpu`: bake into a 3D R32F storage texture, trilinear traversal, optional exact tape refine, and CPU readback. A 1k-primitive scene (`sdf_core::thousand_spheres`) and the full quality/performance sweep are in place. The sweep data is in `harness/perf/dense_v0.json`.

- Bake 128³/256³/384³/512³; R32F (R16F is not a storage-texture format).
- Traversal + optional exact refine.
- 1k-primitive scaling scene; 10k/100k wait for Phase 6 culling. Compare quality to the teacher at 160×120 and measure dense at 1280×720.
- **Measurements:** bake time, memory, frame p50/p95, and quality metrics across the resolution sweep (see §8.6).

**Findings:** at 256³, compact scenes reach PSNR 32–49 dB and IoU 0.95–1.00, with depth p95≤0.001 and normal p95≤0.2°. Dense is usable at 256³–384³ for compact scenes (bake 25–223 ms, render 13–118 ms at 1280×720). It breaks at 512³ on memory (R32F is 537 MB, over the 512 MB budget; R16F is not a storage format), and on complex CSG: `menger2` at 128³ is 3.97 s/frame with normal p95 0.17°, and `1k_spheres` at 64³ is 12.3 s/frame with normal p95 92°. Culling and a hierarchy are required, which is the Phase 4 brickmap. Bounds expand once by the maximum blend radius (no per-level `k` accumulation), and dense steps use `1 / Lipschitz` with validated bisection refinement; both are required for stable CSG seams and thin features.

- **Done:** parity at 256³ on compact scenes; a measured crossover and a clear answer on where dense breaks (memory at 512³, complex CSG at 64³–128³).

### Phase 4 — Brickmap core (3–4 weeks)

**Status: complete (2026-11-15).** Design contract: [`docs/brickmap-design.md`](docs/brickmap-design.md). The investigation that unblocked it is in [`docs/brickmap-phase4-research.md`](docs/brickmap-phase4-research.md); the earlier record of failed approaches is [`docs/brickmap-phase4-findings.md`](docs/brickmap-phase4-findings.md).

- 8³ bricks / 7³ cells; 512³ R8 atlas; compact brick map; hierarchical interval-descent planner; fixed 4³ tree builder.
- GPU bake via a 128 MiB staging buffer; exact tape refinement; DDA traversal fallback (the 64-way tree measured slower).
- CLI `--backend brickmap --bricks 64`; teacher-vs-brickmap review pairs; 24-scene parity and determinism tests.
- **Pruning contract:** every brick stores a deduplicated **value-exact** pruned tape over `brick ± 5 voxels` (`PRUNE_MARGIN_H = TRACE_SCAN_H + 1`), shared by the bake and the trace. The scan window is a uniform, not a shader literal, and `crates/sdf-core/tests/brickmap_contract.rs` pins the whole contract.
- **Planner:** only cells whose interval encloses zero become bricks. No empty bricks, no global-tape fallback, no per-cell `scene.eval` sweep. `menger2` allocates 70,424 bricks (was 114,866).
- **Measured parity (720p, vs teacher):** PSNR 49.8–81.9 dB, hit IoU ≥ 0.9990, depth p95 ≤ 0.0004, normal p95 ≤ 0.17°. The GPU gate enforces PSNR > 45 / IoU > 0.995.
- **Measured build/render (1280×720, `harness/perf/brickmap_v0.json`):** `menger2` build 258 ms (plan 131 + bake 124) / render 74 ms; `menger_cut` build 276 ms / render 69 ms; `orb_cluster` 364 / 340 ms; `trefoil_knot` 125 / 255 ms; `helix_tower` 33 / 79 ms; `csg` 35 / 35 ms; `smooth_maze` 47 / 44 ms.
- **Measured memory:** 151–210 MiB persistent, 285–344 MiB peak. The per-brick tape corpus is bounded by `MAX_TAPE_INSTRUCTIONS` (6M instructions ≈ 120 MiB) with a global-tape fallback; no golden scene hits it.
- **Trace counters:** per-pixel bricks/scans recorded into a storage texture and summed by `BrickmapRenderer::read_counters`; cost < 3%. Current split for `menger2`: ~14 scan samples per ray vs ~13 exact-tape evaluations per hit.
- **Hard-difference scenes** (`csg`, `drilled`, `menger_cut`) now take the same pruned path as everything else; `menger_cut`'s build fell from 13.3 s to 276 ms and its render from 8.6 s to 69 ms.
- **Deferred — union-seam normals:** sparse bright/dark pixels at union seams remain, and the harness normal p95/RGB PSNR hide them. Revisit with a normal-tail metric and per-scene normal-map review.
- **Open performance gap:** compact scenes (`csg`, `smooth_blob`) are still ~2.5× slower to render than dense-256 (35 vs 13 ms), and value-exact tapes cost `menger2`/`smooth_maze` about 40% more render time than the old sign-culled tapes. Next levers, in order: gate or cheapen the surface-brick coverage scan, then consider a dual tape (sign-pruned for the trace, value-exact for the bake).
- **Done criteria met:** faster than dense on high-res/large scenes (`menger2` render 74 ms vs dense-64 2.4 s; `orb_cluster`, `trefoil_knot`, `helix_tower` all beat the exact teacher), memory < 512 MB, no visible cracks.

### Phase 5 — Incremental updates (2 weeks)

- Dirty-region tracking; invalidation; budgeted rebuild; retire list/double-buffered indirection.
- Full-rebuild comparison tests; edit sequences.
- **Done:** incremental == full rebuild; local edit ≤33 ms at 30 Hz preview with a full-quality settle on mouse-up; no artifacts when moving out of the old AABB.

### Phase 6 — Complex CSG scaling (3 weeks)

- Primitive BVH; per-brick active lists; per-brick pruned tapes; interval-based emptiness.
- Add 10k-primitive mixed scenes (and a 100k variant) for culling/pruned-tape validation.
- Thin-feature candidate/exact-eval path.
- **Done:** 10k v1 (100k v2) primitives bake within budget; thin_shell/drilled pass; bake time scales sub-linearly with primitive count in local regions.

### Phase 7 — Lighting/materials/shadows/AO parity (2–3 weeks)

- Shared PBR shading; hard/soft shadows; AO; material blend semantics.
- Parity tests per feature; performance tuning.
- **Done:** image parity within thresholds; 1080p/60 fps target met on the reference Apple Silicon Mac.

### Phase 8 — Optimization and platform (2–3 weeks)

- Analytic cubic voxel intersection; tight-box tuning; codegen/WGSL specialization if profiling demands.
- Optional cascades/LOD.
- **Platform audit (optional):** keep the wasm32/naga guardrail and decision-log review green, but do not build a web verification pipeline. A web **viewer** spike is out of scope unless the web port becomes a goal.
- **Done:** performance targets met or documented deviations; Metal verification green; optional wasm checks still pass.

**Total:** ~16–19 weeks for the full prototype; a useful vertical slice (teacher + dense + basic brickmap) in ~8 weeks.

---

## 10. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| GPU tape interpreter is too slow | Medium | High | Brickmap reduces full-tape evals; per-brick pruned tapes; optional WGSL codegen; exact refine only near hits |
| Thin features missed by bricks | High | High | Conservative candidate bricks + exact eval; interval emptiness; thin-feature test; resolution warning |
| Trilinear overshoot causes tunneling | Medium | High | Safety factor; fuzz test the safe-step property; analytic cubic intersection; exact refine |
| Brick memory blow-up | Medium | Medium | R8 + per-brick scale; 512³ v1; cascades; free bricks proven empty; no RGB in bricks |
| Incremental update bugs/artifacts | High | High | Incremental-vs-full tests; retire lists; edit sequences; feature flag to fall back to full rebuild |
| Complex CSG bake too slow | High | High | Per-brick culling/pruned tapes; interval simplification; LOD; budgeted updates |
| Shader compile stalls (codegen) | Medium | Medium | Async compilation; cache by tape hash; interpreter fallback |
| Non-1-Lipschitz ops break tracing | Medium | Medium | Track `L`; mark `exact_only`; clamp step; test with non-uniform scale/twist |
| WebGPU limits (3D texture/buffers) | Medium | Medium | Apple/Metal v1; 512³ R8 fits; 2D-slice atlas fallback; feature detection |
| Web port drift (native-only decisions creep in) | Medium | High | [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md) contract; wasm check in CI; decision log; explicit `[WEB-BLOCKER]` tags |
| f32 precision at large coordinates | Low–Medium | Medium | Scene rebasing; local brick coordinates; f64 oracle |
| Scope creep (UI, meshing, path tracing) | High | High | Freeze non-goals; build the harness early; ship the vertical slice |

---

## 11. Decisions and deferred items

**Decided:**

- **Platform / verification:** Apple Silicon/Metal only (Rust + `wgpu`). Verification runs on a Metal-capable Mac; there is no CPU-only or software-rasterizer pipeline, and **no NVIDIA/AMD testing is required**. Cross-platform GPU testing and web verification are out of scope for v1. A web port remains a long-term guardrail, guarded by [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md).
- **Scene scale:** **10k primitives for v1**, with **100k as the v2 target**. Per-brick culling and pruned tapes stay on the roadmap. Phase 3 measures up to 1k; Phase 6 validates 10k.
- **Update rate:** **~30 Hz interactive editing while dragging**, with a full-quality settle on mouse-up. Budgeted incremental rebuilds plus a coarse preview are the mechanism; 30 Hz is the target, not a promise for every scene.
- **Geometry ops:** v1 uses the implemented ops plus a **finite `Repeat` node** (cell/count/clip). Author-time unrolling is rejected; infinite repetition is out of scope. See the geometry-ops scope in §4.1.
- **Shading:** **deferred to Phase 7**. The teacher keeps its single clay material for now; the default when Phase 7 starts is direct lighting + AO, with a path-traced reference only if needed.

**Deferred / out of scope for v1:**

- Infinite domain repetition and cascades-based tiling.
- Displacement/noise; if added later, it must declare `L` and may be `exact_only`.
- Path-traced shading reference.
- Cross-platform GPU and web verification.

No open decisions block Phase 4.

---

## 12. References

**Project documents:** [PLAN.md](PLAN.md) · [WEB_PORTABILITY.md](WEB_PORTABILITY.md) · [research notes](research/notes.md)

**Production / engineering**

- AMD FidelityFX Brixelizer documentation — sparse SDF bricks, cascades, AABB tree, invalidation jobs: <https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v1.1.0/docs/techniques/brixelizer.md>
- AMD GDC 2024, “Global Illumination with AMD FidelityFX Brixelizer” — 64³ cascades, 8³ bricks, 3-level AABB tree, R8 atlas 128 MB, ~2 ms GI at 4K on RX 7900 XTX: <https://gpuopen.com/gdc-presentations/2024/GDC2024_GI_with_AMD_FidelityFX_Brixelizer.pdf>
- AMD GPUOpen, “Getting the most out of FidelityFX Brixelizer”: <https://gpuopen.com/learn/getting-the-most-out-of-fidelityfx-brixelizer/>
- Alex Evans, “Learning from Failure” (Dreams), 2015 — 54k primitives in 0.227 s, 8³ bricks, sparse octree, brick engine: <https://www.realtimerendering.com/advances/s2015/AlexEvans_SIGGRAPH-2015-sml.pdf> (notes: <https://raw.githubusercontent.com/curv3d/curv/37724c1a768579cf59d393fc6d3c5c43a33a7ab7/ideas/v-rep/Dreams>)
- Unreal Engine 5, Mesh Distance Fields — 128³ max per mesh, global distance field clipmaps, local updates, non-uniform scale limitation: <https://dev.epicgames.com/documentation/en-us/unreal-engine/mesh-distance-fields-in-unreal-engine>
- Matt Keeter, Fidget — tape IR, interval arithmetic, tape simplification, JIT, benchmarks: <https://mattkeeter.com/projects/fidget> · <https://github.com/mkeeter/fidget>
- Matt Keeter, Halfspace — Rust + egui + wgpu + Rhai + wasm modeling IDE: <https://mattkeeter.com/projects/halfspace>
- Matt Keeter, “Massively Parallel Rendering of Complex Closed-Form Implicit Surfaces” (MPR): <https://www.mattkeeter.com/research/mpr/>
- Inigo Quilez, distance functions: <https://iquilezles.org/articles/distfunctions/>

**Papers**

- H. Hansson-Söderlund, A. Evans, T. Akenine-Möller, “Ray Tracing of Signed Distance Function Grids”, JCGT 11(3), 2022 — GST/SVS/SBS/SVO comparison, analytic cubic intersection, 8³ bricks, performance table: <https://jcgt.org/published/0011/03/06/>
- H. Hansson-Söderlund, T. Akenine-Möller, “Tight Bounding Boxes for Voxels and Bricks in a Signed Distance Field Ray Tracer”, Eurographics 2023 short paper — 20–31% frame-time reduction: <https://diglib.eg.org/server/api/core/bitstreams/8c12f464-edb1-426c-bb60-f740aca7d876/content>
- A. Knoll et al., “Fast and Robust Ray Tracing of General Implicits on the GPU” — interval/affine arithmetic, robust traversal: <http://www.sci.utah.edu/~knolla/cgrtia-tr.pdf>
- J. C. Hart, “Sphere Tracing: A Geometric Method for the Antialiased Ray Tracing of Implicit Surfaces”, 1996.
- B. Keinert et al., “Enhanced Sphere Tracing”, 2014 — over-relaxation; useful if exact tracing is step-bound.
- E. Galin et al., “Segment Tracing: A GPU-Based Approach for Fast Rendering of Implicit Surfaces”, 2020 — faster convergence than sphere tracing; an alternative for the teacher/exact refine.
- A. Aaltonen, “GPU-Based Clay Simulation and Ray-Tracing Tech in Claybook”, GDC 2018 — dense SDF grid + hierarchy, 8-bit snorm.
- K. Museth, OpenVDB — sparse voxel tree with 8³ leaf bricks; useful background for brick layouts.

**Terminology note**

“Brick map” also refers to RenderMan’s point-based 3D texture cache (Christensen & Batali, 2004), which is unrelated to SDF brick grids. In this document, “brickmap” means a sparse grid of 8³ signed-distance bricks, following Dreams/Brixelizer.

---

## Appendix A — Data layouts

### Brick metadata (32 B)

```rust
struct BrickMeta {
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    scale: f32,       // distance normalization for R8
    flags: u32,       // EMPTY | SURFACE | UNCERTAIN | EXACT_ONLY
}
```

### Brick sample addressing

```
brick_id -> atlas brick origin (bx, by, bz)
local sample (i,j,k) in [0,8)^3
atlas texel = (bx*8 + i, by*8 + j, bz*8 + k)
world position = brick_origin + (i,j,k) * h
```

A brick covers `7³` cells, so the valid interpolation domain is `[0,7]³` in cell units; the 8th sample is the boundary/duplicate.

### Tape instruction

```rust
#[repr(C)]
struct Instr {
    op: u16,
    dst: u16,
    a: u16,
    b: u16,
}
```

For WGSL, pack into a `u32` array or a `vec4<u32>` per instruction; keep a separate `f32` constant pool.

---

## Appendix B — Pseudocode

### B.1 Tape evaluation (WGSL interpreter, simplified)

```wgsl
fn eval_tape(tape: ptr<storage, array<u32>, read>, p: vec3<f32>) -> f32 {
    var regs: array<f32, 128>;
    for (var pc: u32 = 0u; pc < tape_len; pc++) {
        let ins = tape[pc];
        let op = ins & 0xFFu;
        let dst = (ins >> 8u) & 0xFFu;
        let a = (ins >> 16u) & 0xFFu;
        let b = (ins >> 24u) & 0xFFu;
        switch op {
            case OP_ADD: { regs[dst] = regs[a] + regs[b]; }
            case OP_MIN: { regs[dst] = min(regs[a], regs[b]); }
            // ...
            default: { }
        }
    }
    return regs[0];
}
```

This is intentionally simple. Optimize only after profiling; the brickmap means it runs at bake time and near hits, not at every empty-space step.

### B.2 Brick bake

```wgsl
@compute @workgroup_size(4,4,4)
fn bake_brick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let brick = gid.z; // or flatten
    if (brick >= brick_count) { return; }
    let meta = brick_meta[brick];
    let base = brick_origin(brick); // sample at corners: 0..7 along each axis
    var d: array<f32, 512>;
    for (var i: u32 = 0u; i < 512u; i++) {
        let c = corner_offset(i); // (i%8, (i/8)%8, i/64)
        let p = base + vec3<f32>(c) * h;
        d[i] = eval_tape(tape, p);
    }
    // write to atlas, compute min/max, tight AABB, flags
}
```

In practice, one workgroup per brick with 512 threads (or 4³ threads each handling 8 samples) is better than one thread per brick.

### B.3 Traversal

```wgsl
fn trace(ray: Ray) -> Hit {
    var t = ray.tmin;
    loop {
        let leaf = tree_next_leaf(ray, t);
        if (leaf == NONE) { return MISS; }
        let hit_t = march_brick(ray, t, leaf);
        if (hit_t >= 0.0) {
            let refined = refine_exact(ray, hit_t);
            if (refined.valid) { return refined; }
            // false positive: continue after the brick
            t = brick_exit(ray, leaf) + eps;
        } else {
            t = brick_exit(ray, leaf) + eps;
        }
    }
}
```

### B.4 Incremental update

```rust
fn on_edit(node: NodeId, old: Aabb, new: Aabb) {
    let region = old.union(new).expand(blend_margin(node));
    let bricks = brick_grid.query(region);
    invalidate(bricks);
    enqueue_bake(bricks);
    rebuild_tree_affected(region);
    // publish after bake completes; old slots retired after 2 frames
}
```

---

## Appendix C — Test scenes

| Name | Contents | Pass criteria |
|---|---|---|
| `csg_basic` | sphere ∪ box − cylinder; 4 materials | Hit mask ≥99.5%; depth p95 ≤1 voxel; no cracks |
| `smooth_blob` | 5 spheres, smooth union k=0.1–0.3 | Blend silhouette matches teacher; material weights match |
| `menger3` | 3-level Menger sponge | 10k+ primitives; bake <1 s; frame ≥30 fps at 1080p |
| `lattice` | 10×10×10 repeated shell | No seams; correct clipping at domain bounds |
| `drilled` | box with 100–1000 cylindrical holes | Thin walls survive; no missed holes |
| `thin_shell` | hollow sphere, wall 0.5–1 voxel | Survives via conservative candidates/exact eval |
| `scale` | torus with non-uniform scale (1, 3, 0.5) | No tunneling on the downscaled axis; normals correct; Lipschitz test passes |
| `large_world` | 10 m scene, 2 mm detail | Cascades/LOD keep memory and frame time bounded |
| `materials` | 10 adjacent materials, union/difference/blend | Material ID parity; no bleeding across hard edges |
| `fuzz` | Random CSG trees, random cameras | No NaNs/crashes; hit-mask agreement ≥99% |

---

## Appendix D — Web-native assessment

Short answer: if the core stays Rust + `wgpu`, web-native is a **platform port, not an algorithm rewrite**. The tape, brickmap, AABB tree, traversal, and exact refine are identical. Budget **+4–8 weeks** on top of the 16–19-week plan for a web *modeler* (edit + bake in the browser), or **+1–3 weeks** for a web *viewer* that loads pre-baked brickmaps. Porting after the fact without keeping the core wasm-clean can cost **+6–12 weeks**.

### D.1 Where the extra effort goes

| Area | Rough extra effort | Why |
|---|---|---|
| wasm build, canvas, event loop | 1–2 weeks | `wgpu` already targets wasm; `wasm-bindgen`/Trunk/bundler glue |
| Worker pool, async bake | 1–2 weeks | No native threads; Web Workers + message passing; `SharedArrayBuffer` needs COOP/COEP |
| File I/O, autosave, import/export | ~1 week | File System Access API/OPFS, drag-and-drop, download/upload fallbacks |
| Browser hardening | 2–4 weeks | Device/context loss, tab backgrounding, memory pressure, feature/limit detection |
| Cross-browser testing/CI | 1–2 weeks | Headless Chrome/Playwright; Safari/Firefox manual checks; golden images per browser |
| Packaging/startup | ~1 week | Bundle size, wasm compile time, caching, versioning |
| **Total** | **+4–8 weeks** | Some overlap with native UI/file work; +6–12 weeks if porting later |

Halfspace proves the stack works, but its author describes the web-editor integration as “a terrible nightmare” because of bundler/`wasm-bindgen-rayon` issues ([writeup](https://mattkeeter.com/projects/halfspace)). Tooling has improved since, but budget for this class of friction.

### D.2 Fundamental differences

| Difference | What it rules out / changes | Fatal for this plan? |
|---|---|---|
| **No standardized hardware ray tracing** | No SVS/hardware-RT path; Metal RT is native-only. Software brickmap traversal is unaffected. Path-traced GI at native speed is harder. | No, for the brickmap plan; yes if HW-RT GI becomes a core feature |
| **Memory ceiling** | wasm32 has a 4 GB address space (practically less); browsers/OS also cap GPU memory. Multi-GB Dreams-style brickmaps are not viable. | No at 448³/≤512 MB; yes at 1024³+ with multi-GB bricks |
| **No native threads** | CPU-side tape compilation/brick planning must use a worker pool; `SharedArrayBuffer` needs cross-origin isolation. GPU compute is unaffected. | No, but it changes the architecture and adds latency |
| **WebGPU-only audience** | Users on older browsers/GPUs are excluded. A WebGL2 fallback cannot do compute-based brick baking; it would be a separate reduced renderer. | Product risk, not a technical blocker |
| **Browser lifecycle** | Device/context loss, tab backgrounding, memory eviction; you need recovery and persistence. | No, but it is real engineering |
| **Weaker GPU debugging/profiling** | No native RenderDoc/Xcode/Nsight workflow parity; timestamp queries are an optional feature. | No, but iteration is slower |
| **File system / offline / streaming** | No memory-mapped files; large scene assets must be fetched and kept in memory; local file access is constrained. | No for ≤1 GB scenes; yes for huge asset libraries |
| **Distribution / collaboration (positive)** | URL, no install, easy sharing, potential multi-user editing. | — |
| **Performance** | GPU-bound compute is often close to native; CPU-side wasm is typically slower (~1.5–2×); browser/driver overhead varies. | No, but measure per browser/GPU |

### D.3 What fits WebGPU baseline

The core plan is compatible with baseline WebGPU:

- Compute shaders, storage buffers, `u32` atomics, indirect dispatch.
- 3D sampled textures (512³ R8/R16F atlas), `textureLoad`/manual trilinear.
- R8_UNORM/R16F/R32_UINT formats; multiple storage-buffer bindings.
- The tape interpreter, brick bake, AABB tree traversal, exact refine, and shading.
- 512³ R8 atlas (128 MB) and a 64³ brick grid fit the default 3D texture limit (2048) and storage-buffer budget (128 MiB per binding); split large buffers if needed.

Caveat: if 3D **storage** textures are unavailable or awkward, bake into a storage buffer or a 2D-array atlas and copy/sample from there. Both are portable; the plan does not depend on 3D storage textures.

### D.4 What does not fit (or is painful)

- Multi-GB brickmaps / Dreams-scale memory.
- Hardware ray tracing, mesh shaders, work graphs, sparse resources.
- Native-thread CPU parallelism without COOP/COEP.
- Memory-mapped multi-GB asset streaming.
- Vendor-specific shader optimizations and native GPU profilers.

### D.5 If web-first, change these plan details

1. **Worker pool from day one.** Tape compilation, scene import, and brick planning on workers; GPU bake on the main device or an `OffscreenCanvas` worker. Avoid `std::thread` in the core.
2. **Async bake and incremental publish.** Do not block the main thread; budget brick batches across frames; use `createComputePipelineAsync` for optional codegen.
3. **Atlas fallback.** Keep the 3D-texture path, but implement a storage-buffer/2D-array atlas behind the same interface.
4. **Limits and feature detection at startup.** Query `adapter.limits`/`features`; choose 448³ vs 512³, R8 vs R16F, and fall back gracefully.
5. **Context/device-loss recovery.** Recreate resources from the scene graph/tape; persist the scene to OPFS/IndexedDB.
6. **Memory budget.** Cap brick count/atlas size; expose a quality setting; avoid readbacks.
7. **Drop SVS/hardware RT.** Keep the software brickmap as the primary; revisit only if Metal RT becomes central or WebGPU gains portable ray tracing.
8. **Browser test matrix.** Chrome/Edge first, Safari/Firefox second; golden images per browser.

### D.6 Decision

**Confirmed: Apple Silicon/Metal for v1.** Keep the core wasm/WebGPU-clean per [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md) as a guardrail. Ship the native modeler first; add a **web viewer** later if distribution/sharing demands it (+1–3 weeks), and only build a full web modeler if web becomes the primary product (+4–8 weeks). The hybrid — native editor for heavy scenes, web viewer/light editor for sharing — is the default path.

Do not rewrite the core in TypeScript. The Rust tape/oracle/teacher reuse is a large part of the plan’s leverage, and a second implementation would double the parity burden.

---

*End of plan.*
