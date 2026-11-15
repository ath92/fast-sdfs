# Research notes — fast SDF / CSG renderer

These are the primary sources behind [`../PLAN.md`](../PLAN.md), with the numbers and design details that mattered. Links are to the original sources; PDFs were used for extraction only and are not required to read the plan.

---

## 1. AMD FidelityFX Brixelizer (production sparse SDF)

Sources:

- Docs: <https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v1.1.0/docs/techniques/brixelizer.md>
- GDC 2024 slides: <https://gpuopen.com/gdc-presentations/2024/GDC2024_GI_with_AMD_FidelityFX_Brixelizer.pdf>
- GPUOpen article: <https://gpuopen.com/learn/getting-the-most-out-of-fidelityfx-brixelizer/>

What it is: a compute-based sparse distance-field builder and ray-marching library for GI. Input is triangle geometry, but the acceleration structure is exactly the kind we want.

Key details:

- Cascades of **64³ voxels** around a center (typically the camera).
- If a voxel intersects geometry, it gets a **brick of 8³ distance values**.
- All cascades share one **3D brick atlas**, format **R8_UNORM**.
- A **3-level AABB tree** per cascade is built bottom-up over bricks and used for ray traversal.
- Ray marching: iterate cascades finest → coarsest, traverse the AABB tree, march inside bricks; a hit is an SDF value below the traversal epsilon.
- Updates are **job-based**: invalidation jobs mark regions dirty; static cascades rebuild only invalidated areas. The docs explicitly discuss “if an instance is removed … the area where the instance used to be must be invalidated.” This is the semi-often edit model.
- There is an **eikonal fill** pass for uninitialized values inside a brick.
- Bricks are compressed into the atlas; empty bricks are deallocated.

GDC 2024 numbers:

- SDF atlas: **128 MB**.
- Internal buffers: **16 MB**.
- Cascade buffers: **1 MB** per cascade.
- Brixelizer **GI passes**: ~2 ms at 4K on RX 7900 XTX, ~2.2 ms on RTX 4080, ~1.7 ms at 1080p on RX 7600 XT. (These are GI passes, not the full frame.)

Why it matters: it validates the exact target data structure (8³ bricks, R8 atlas, brick map, AABB tree, cascades, invalidation) at production quality, and gives realistic memory numbers. For a modeling app we can replace the mesh voxelizer with tape evaluation and add exact refinement.

---

## 2. Dreams / Media Molecule (CSG → bricks at scale)

Sources:

- Alex Evans, “Learning from Failure”, SIGGRAPH 2015: <https://www.realtimerendering.com/advances/s2015/AlexEvans_SIGGRAPH-2015-sml.pdf>
- Detailed notes/summary: <https://raw.githubusercontent.com/curv3d/curv/37724c1a768579cf59d393fc6d3c5c43a33a7ab7/ideas/v-rep/Dreams>
- “Under the Hood” 2019 videos linked from the notes.

Key details from the talk/notes:

- The SDF evaluator converts a functional SDF with **54,000 primitives** into voxel SDF data in **0.227 s**, using a compute shader, **octree culling**, and **interval arithmetic**.
- Bricks are **8×8×8 voxels**; each voxel stores **RGB color and distance**.
- Bricks form a **sparse octree / 3D sparse mipmap**; only leaf bricks near the surface (the “crust”) are kept. Memory is gigabytes of GPU memory.
- The “brick engine” renders by **sphere tracing** the bricks. It was declared abandoned in 2015 but used in production for performance.
- Soft blend breaks culling: `soft_min(a,b,r)` has an effect only while `|a-b| < r`, so culling must expand by the blend radius.
- The evaluator hierarchically refines lists of primitives; the last pass works on 4×4×4 blocks to match GCN wavefronts.

Why it matters: it is the strongest evidence that (a) 8³ bricks + sphere tracing is production-viable, and (b) the hard part is the **CSG evaluator**, not the brick renderer. The plan’s per-brick culling/pruned tapes are directly modeled on this.

Caveat: Dreams bakes RGB into bricks. We deliberately do not; materials are evaluated at the hit so material edits don’t rebake.

---

## 3. JCGT 2022 — “Ray Tracing of Signed Distance Function Grids”

Source: <https://jcgt.org/published/0011/03/06/> (PDF: `paper-lowres.pdf`)

Authors: Herman Hansson-Söderlund, Alex Evans, Tomas Akenine-Möller (NVIDIA).

What it evaluates: traversal + voxel intersection combinations for SDF grids in a path tracer.

Algorithms:

- **GST** — grid sphere tracing: dense grid of SDF values, 8-bit snorm, values clamped so 1 encodes 2.5 interior voxel diagonals; a hierarchy of SDF grids accelerates empty-space traversal; a shader adaptively selects a grid level to maximize step size. Similar to Claybook.
- **SVS** — sparse voxel set: an AABB per surface-intersecting voxel, BVH built for DXR; custom intersection shader. Stores 4³ values around a voxel for neighbor access.
- **SBS** — sparse brick set: AABB per **7³ voxels (8³ values)** brick, BVH + DDA inside the brick. Bricks stored as 8³ slices in a 2D texture + lookup buffer, so eight corners can be fetched with two gathers. Most similar to Dreams and OpenVDB.
- **SVO** — sparse voxel octree, shader traversal.

Intersection methods: grid sphere tracing, sphere tracing inside a voxel, analytic cubic, Marmitt et al., Newton–Raphson.

Results (RTX 3090, 1080p, path tracing, ms):

| Scene | GST | SVS (best) | SBS (best) | SVO (best) |
|---|---|---|---|---|
| Cheese | 15.4 | 9.7 | 17.8 | 16.7 |
| Goblin | 16.6 | 9.7 | 17.3 | 16.3 |
| Heads | 50.8 | 17.1 | 32.8 | 40.7 |
| Ladies | 79.7 | 16.1 | 30.9 | 54.8 |

(Values are the fastest variants per row; see the paper’s Table 1 for all combos.)

Other findings:

- The fastest method uses **hardware ray tracing against a BVH of non-empty voxels** (SVS), then analytic cubic or repeated linear interpolation for the voxel hit.
- Analytic cubic intersection is substantially faster than sphere tracing within a voxel: e.g. SVS analytic 9.7 ms vs SVS sphere tracing 16.6 ms (Cheese); SBS analytic 17.8 ms vs SBS sphere tracing 30.3 ms.
- Continuous normals across voxel boundaries need a “dual voxel” interpolation trick if shading from the grid. We avoid it by using the exact tape gradient at the hit.
- The paper notes sphere tracing slows near surfaces/silhouettes and for secondary rays; acceleration techniques only pay off with many iterations.

Why it matters: it gives the honest comparison. SVS+DXR is fastest, but not portable to WebGPU/Metal. SBS (the brickmap) is competitive and portable. GST (dense grid) is surprisingly strong, which is why the plan keeps a dense v0 and a benchmark bake-off.

---

## 4. Tight bounding boxes (Eurographics 2023)

Source: <https://diglib.eg.org/server/api/core/bitstreams/8c12f464-edb1-426c-bb60-f740aca7d876/content>

Authors: H. Hansson-Söderlund, T. Akenine-Möller.

Idea: compute a tight AABB around the trilinearly interpolated surface inside each voxel, and around each brick, instead of using the full cell/brick bounds. The surface within a voxel is a cubic; edge intersections and face curves bound it. For a brick, take the union of the tight voxel boxes (or the tight box of non-empty voxels).

Result: **20–31% total frame-time reduction** in a real-time path tracer (RTX 3090/4090), across three scenes. A tight brick box can be much smaller than the full brick when the surface only grazes a corner.

Why it matters: cheap at bake time, directly applicable to the brick AABB tree, and a measured win. Include it in v2 (after the basic brickmap works).

---

## 5. Unreal Engine 5 distance fields

Source: <https://dev.epicgames.com/documentation/en-us/unreal-engine/mesh-distance-fields-in-unreal-engine>

Key details:

- Per-mesh SDFs, max **128³**, 8 MB per mesh.
- A **global distance field** composites per-object SDFs into a few volume textures centered on the camera, called **clipmaps**. Only newly visible or modified areas are updated.
- Mesh SDF generation is offline (triangle ray tracing), not runtime.
- Limitations include non-uniform scaling (not handled correctly), thin surfaces, and resolution-dependent rounding.
- Uses cone tracing for soft shadows/AO; tracks the closest distance along a ray for free.

Why it matters: it validates clipmaps + local updates for large worlds, and warns about thin features and non-uniform scale — both are in our risk table. It also shows the dense-grid/clipmap branch is production-viable, so the dense v0 is not wasted work.

---

## 6. Fidget and Halfspace (tape IR, interval arithmetic, stack)

Sources:

- Fidget: <https://mattkeeter.com/projects/fidget> · <https://github.com/mkeeter/fidget>
- Halfspace: <https://mattkeeter.com/projects/halfspace>
- MPR paper: <https://www.mattkeeter.com/research/mpr/>

Fidget:

- Compiles math trees/graphs to an **SSA tape** (bytecode), with deduplication and register allocation.
- Supports point, SIMD, forward-mode AD (value + 3 derivatives), and **interval arithmetic**.
- **Tape simplification** uses interval evaluation to prove which side of a `min`/`max` matters and prunes the other branch. This is “the One Weird Trick” that makes large expressions tractable.
- The trace/interval approach is described as analogous to a spatial acceleration structure built dynamically during evaluation.
- Native JIT (hand-written aarch64/x86_64 routines) is very fast; benchmark table: 1024³ rasterization in 23.6 ms on an M1 Max for a specific model (vs 66.8 ms libfive, 22.6 ms MPR on a GTX 1080 Ti).
- The experimental GPU bytecode interpreter (`wgpu-bytecode` branch) was **not compelling** on an M1 Max — “incredibly inefficient.” This is a warning for our teacher/bake interpreter.
- Fidget is MPL-2.0 and explicitly experimental; APIs may break.

Halfspace:

- A modeling IDE built on Fidget, using **Rust + egui + egui_dock + wgpu + Rhai + rayon/wasm-bindgen-rayon**.
- Targets both native and web; renders rasterization and post-processing on the GPU via `fidget-wgpu`.
- Confirms the stack is workable and that a GPU-only rendering path avoids CPU→GPU round trips.

Implications for our plan:

- Use the tape + interval simplification ideas; consider a WGSL codegen path if the interpreter is the bottleneck.
- Do not depend on Fidget as the fast renderer; borrow ideas, keep the core small.
- The teacher can stay an interpreter; the bake/refine path is where performance matters.

---

## 7. Interval/affine arithmetic for general implicits (Knoll et al.)

Source: <http://www.sci.utah.edu/~knolla/cgrtia-tr.pdf>

- Ray tracing arbitrary implicits with interval arithmetic (IA) or affine arithmetic (AA) gives conservative bounds and robust rendering.
- Reduced affine arithmetic (RAA) is typically 1.5–2× faster than IA, and 3–4× faster for high-overestimation cases.
- Robust, but slower than specialized SDF tracing; the paper targets general implicits.

Why it matters: IA is the right tool for **proving a brick empty** or handling “uncertain” bricks, not for the inner loop. It also supports the thin-feature strategy: if IA cannot prove emptiness, exact-evaluate.

---

## 8. Other references worth keeping

- **Claybook** (Aaltonen, GDC 2018): dense SDF grid + hierarchy + sphere tracing, 8-bit snorm values, similar to GST. Cited by JCGT.
- **OpenVDB** (Museth): sparse voxel tree with 8³ leaf bricks; the brick layout is similar, but OpenVDB is CPU-oriented and doesn’t need duplicated border values.
- **Sphere tracing** (Hart 1996): the foundational algorithm; step by the distance value.
- **Enhanced sphere tracing** (Keinert et al. 2014): over-relaxation; useful when exact tracing is step-bound.
- **Segment tracing** (Galin et al. 2020): faster convergence than sphere tracing for general implicits; not yet extended to SDF grids in the JCGT paper, but relevant for the teacher/exact refine.
- **Brixelizer GI** (AMD): a two-level radiance/irradiance cache on top of Brixelizer; not needed for a modeling app’s direct lighting, but a good reference if GI is added later.

---

## 9. Terminology

- **SDF brickmap** (this project): a sparse 3D grid of bricks, each holding 8³ signed-distance samples; a brick map (indirection texture) maps grid cells to brick IDs; an AABB tree accelerates traversal.
- **RenderMan brick map**: a point-based 3D texture cache (Christensen & Batali, 2004), unrelated to SDF bricks. Avoid confusing the two in code/comments.
- **Brick / brixel**: a brick is the 8³ block; a brixel is one stored distance sample (Brixelizer terminology).
- **Cascade / clipmap**: nested grids with increasing voxel size, centered on the camera/focus, used to cover large worlds with bounded memory. The geometry-clipmap form (Losasso & Hoppe 2004, cited but not named in the Turitzin video) doubles each level in all dimensions and follows the focus, keeping on-screen cell size constant; §10.

---

## 10. Mike Turitzin — dynamic SDF game engine (video, 2026)

Sources:

- Video, "I'm making a game engine based on dynamic signed distance fields (SDFs)", 19:00, 2026-01-06: <https://www.youtube.com/watch?v=il-TXbn5iMA>
- Full transcript captured in this repo: [`turitzin-dynamic-sdf-engine-video.md`](turitzin-dynamic-sdf-engine-video.md) (auto-captions, timestamped, ASR glossary included)
- Written coverage: <https://80.lv/articles/custom-dynamic-sdf-based-game-engine> · HN thread: <https://news.ycombinator.com/item?id=46539478>

What it is: a solo game engine whose entire world is a dynamically editable SDF, running with clipmap LOD and incremental brick updates. It reaches the same target architecture as this plan, but from the Dreams lineage rather than from Brixelizer.

Key details:

- **Bricks are 8³** ("inspired by Dreams, works well"), allocated only for cells containing the surface, and stored in a large **texture atlas**. He describes the brick map's pointer grid as a trivial cost next to the atlas — the same qualitative point as §5.2 here, where a 1 MB pointer grid sits next to a 128 MB atlas.
- **One byte per distance**, clamped to ±half the cell diagonal, on the explicit argument that only the surface matters.
- **Clipmap LOD** replaces the single brick grid: nested grids where each level is **2× the previous in all dimensions**, all centered on the player and following movement, so a brick's on-screen size stays roughly constant regardless of distance. Measured pitch: a ~2.5 km draw distance at near-player resolution would need **>2×10¹³ cells** dense versus **~2×10⁷** with clipmaps, roughly 10⁷× less memory.
- **No mesh for rendering.** He optimizes for the cost of *regenerating* geometry, not drawing it: a mesh is cheap to draw but expensive to rebuild at fidelity, and the trilinear brick field reconstructs curved, complex-topology surfaces, which lets the grid resolution stay low.
- **Marching cubes is used, but only for physics**: collision meshes generated on CPU threads, chunked into Jolt, deliberately coarse. SDF-native collision was rejected as too hard without engine support.
- **One AABB tree over SDF edits**, shared between CPU and GPU, does three jobs: raycast candidate narrowing, per-point evaluation culling, and deciding which bricks to re-evaluate after an edit. A debug mode colors the bricks regenerated each frame; he notes the vast majority of the world is reused.
- Incremental regeneration is, in his words, **not mathematically correct** for reasons he declines to go into, but "works well enough" for the interactions his engine allows.
- Terrain is a sequence of SDF edits rather than a heightfield, built progressively from noise octaves (attributed to Inigo Quilez), and fully 3D.
- Edits can **volumetrically stamp material** (digging reveals ore deposits). The video does not say whether that is per-voxel material IDs or per-brick attribution, but either way it is the Dreams-style volume material cost that §3.4 item 1 deliberately avoids by shading material from the tape at the hit.

Why it matters: independent, shipping confirmation that 8³ bricks + R8 atlas + clipmaps + incremental brick rebuild + a shared edit BVH compose into a working engine — essentially §5.2–§5.7 and §6.1–§6.2 of the plan, plus the v3 cascade step. It is also the one source in these notes with an **order-of-magnitude figure for why cascades are necessary** (10⁷× at 2.5 km), where §3.3 currently asserts the need without a magnitude. "Mesh for physics, never for rendering" is a sharper statement of §2.4 than the plan makes today.

Caveat — what he does *not* have, and why this is not a benchmark:

- **No exact refinement at the hit.** He shades the interpolated field, which is why the video shows corner wobble on a coarse grid and calls it expected. The plan's §5.5 exists precisely to remove that class of artifact.
- **No thin-feature story**: no conservative candidate marking, no `UNCERTAIN` bricks, no interval proofs. This is §5.6 here, and it is the largest correctness gap in his system.
- **No traversal or frame-time numbers**, no fast-path-vs-dense comparison. The video is an architecture witness, not a performance reference, so it does not settle the tree-vs-DDA question (`docs/brickmap-design.md` §7.0, open decision #2).
- **No per-brick pruned tapes or active primitive lists** are described, so his primitive ceiling in the 10k–100k range is unstated (the plan's §5.3 v2).
- He **accepts** the incremental-update approximation; this plan tests it instead (§6.4).
- **Scope differs**: a game with open-world draw distance, physics, terrain, and gameplay versus a 1–100 m object-scale modeling renderer. Only the rendering architecture transfers.

---

## 11. Numbers to keep in mind

| Quantity | Value | Source |
|---|---|---|
| Brixelizer cascade | 64³ voxels, 8³ bricks | GDC 2024 |
| Brixelizer SDF atlas | 128 MB R8 | GDC 2024 |
| Brixelizer GI cost | ~2 ms at 4K, RX 7900 XTX | GDC 2024 |
| Dreams primitives → voxels | 54k in 0.227 s | Evans 2015 |
| Dreams brick | 8³ voxels, RGB + distance | Evans 2015 |
| JCGT SBS brick | 7³ voxels, 8³ values | JCGT 2022 |
| JCGT fastest | SVS + DXR + analytic | JCGT 2022 |
| Tight-box win | 20–31% frame time | EG 2023 |
| UE5 per-mesh SDF | 128³, 8 MB | UE5 docs |
| Fidget 1024³ raster | 23.6 ms, M1 Max | Fidget README |
| Turitzin brick | 8³, one byte per distance, ±half cell diagonal | video 08:00–10:06 |
| Turitzin clipmap cells at 2.5 km | ~2×10⁷ used vs >2×10¹³ dense (~10⁷×) | video 12:43 |

These are context, not targets. The plan’s targets are in §8.2.
