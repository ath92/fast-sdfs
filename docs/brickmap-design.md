# Brickmap design — Phase 4

**Status:** proposed, 2026-11-14

**Scope:** single-cascade sparse brickmap for the Phase 4 renderer

**Baseline:** dense v0 in [`crates/sdf-gpu/src/dense.rs`](../crates/sdf-gpu/src/dense.rs)

**Plan note:** this is the single-cascade baseline. The new game-world direction adds multi-level clipmaps, a shared atlas, active edit lists, and incremental updates; see [`PLAN.md`](../PLAN.md).

This document turns the Phase 4 outline in [`PLAN.md`](../PLAN.md) into an implementation-ready design. It covers the chosen data layout, memory budget, build path, traversal, exact refinement, failure behaviour, and acceptance tests.

## 0. Decision summary

| Decision | Phase 4 choice |
|---|---|
| Cascade | One cascade |
| Brick grid `G` | **64** (fixed for Phase 4; effective 448³) |
| Brick samples / cells | **8³ samples / 7³ cells** |
| Atlas | **512³ `r8unorm`**, 64³ brick slots |
| Atlas write path | 128 MiB packed storage buffer → `copy_buffer_to_texture` |
| Brick format | Per-brick R8 scale/bias, exact refine |
| Cell → brick | `brick_map`, 64³ `r32uint` sampled texture, `0xFFFF_FFFF` empty |
| Brick metadata | 32 B: tight AABB, scale, flags |
| Hierarchy | Fixed 4³ tree built; DDA traversal selected after measurement |
| Rebuild | Full rebuild, synchronous publish |
| Refinement | Tape bisection, outside-biased, false hits rejected (exact mode); field-only lossy mode |

The main open choices are the fixed 4³ tree vs a binary BVH, the atlas staging path vs direct buffer sampling, and the tight-AABB policy. Their defaults and fallbacks are in §14.

---

## 1. Goals

- Replace the dense 3D texture with a sparse **8³-sample brickmap**.
- Hit **≈448³ effective resolution** with a single cascade:
  - 8³ samples per brick
  - 7³ cells per brick
  - 64³ brick cells
  - `7 × 64 = 448` cells per axis
- Keep **peak acceleration-structure memory under 512 MB**.
- Be **faster than dense** on high-resolution or large scenes by skipping empty bricks.
- Reuse the exact tape refinement already validated in dense v0.
- Produce teacher-comparable G-buffers and add brickmap images to the manual review bundle.

## 2. Non-goals for Phase 4

- Incremental rebuilds and dirty-region updates — Phase 5.
- ~~Per-brick active primitive lists or pruned tapes~~ — **in Phase 4 now**: every brick carries a value-exact pruned tape (see §5.5).
- Per-path blend margins — Phase 6.
- 10k/100k-primitive scenes — Phase 6.
- Multiple cascades / large-world LOD.
- Material baking or new shading models — Phase 7.
- Hardware ray tracing.

Phase 4 is a **correctness and baseline** milestone, not the final complex-CSG renderer.

---

## 3. Chosen layout

### 3.1 Terms

| Term | Meaning |
|---|---|
| `G` | Top-level brick-grid size per axis; default **64** |
| cell | One top-level brick slot, world size `7h` |
| brick | 8³ stored samples covering 7³ cells |
| `h` | World-space cell size; `h = side / (7G)` |
| slot | Compact brick allocation index; also the atlas slot |
| atlas | 512³ `r8unorm` 3D texture holding 64³ bricks |

With `G = 64`:

- Effective resolution: `7G = 448`
- Brick cells: `G³ = 262,144`
- Samples per brick: `8³ = 512`
- Sample capacity: `64³ × 8³ = 512³`

### 3.2 World-space mapping

The bake domain is a cube with the same convention as dense v0:

```text
side   = max(scene_aabb.size()) * 1.05
center = scene_aabb.center()
grid_min = center - side / 2
h      = side / (7 * G)
```

For a top-level cell `(cx, cy, cz)`:

```text
cell_origin = grid_min + (cx, cy, cz) * 7h
brick_aabb  = [cell_origin, cell_origin + 7h]
sample(i,j,k) = cell_origin + (i,j,k) * h     // i,j,k in 0..8
```

Brick samples include both boundaries. Adjacent bricks **duplicate** the shared boundary samples, so a sample lookup never needs values from another brick.

### 3.3 Why this shape

- 8³ samples / 7³ cells is the JCGT/Dreams pattern used in the plan.
- A single 512³ atlas fits WebGPU’s default 2048 maximum 3D texture dimension.
- 448³ is “512³-class” without requiring a larger atlas.
- The cube domain keeps the traversal math identical to dense v0 and simplifies the first implementation.
- `G = 64` is the largest power-of-four brick grid that fits one 64³-slot atlas. `G = 74` would give 518³ effective, but needs 405,224 slots, more than the 262,144 available.

**Phase 5 update:** the grid is now an explicit `BrickmapDomain { origin, cells, brick_size }` rather than a constant plus scene-derived fields, so a level can be planned at any origin and extent. `cells` stays pinned at 64 for the reasons above — the fixed 4³ tree, the atlas slicing, and the WGSL traversal all assume it. `tests/brickmap_domain.rs` pins the single-cascade fit byte-for-byte and covers arbitrary domains.

**Memory nuance:** a dense 448³ R8 grid is only ~90 MB. At this resolution the brickmap is not primarily a memory win; the 128 MB atlas is a fixed reservation. Its advantages are **empty-space skipping, tight leaf boxes, local updates in Phase 5, and scaling to cascades in Phase 6**. That is why dense v0 remains the baseline and the brickmap must prove itself on performance, not just bytes.

### 3.4 Alternatives considered

| Option | Decision |
|---|---|
| Dense 448³ R8 | ~90 MB and simpler, but no empty-space skip or update locality; keep as the measured baseline |
| R32F atlas | 512 MiB before metadata; over budget |
| R16F atlas | Not a storage format; staged path would peak above 512 MiB |
| 2D-slice atlas | Viable fallback if 3D binding/copy limits bite; more complex addressing |
| Binary BVH | Fallback if the fixed 4³ tree’s child tests dominate; same atlas/metadata |
| Hardware ray tracing | Out of scope and not portable |

---

## 4. GPU resources

| Resource | Format / size | Persistent size | Purpose |
|---|---|---:|---|
| `brick_map` | 3D `r32uint` sampled texture, `G³` = 64³ | **1 MiB** | cell → slot, or `0xFFFF_FFFF` |
| `brick_atlas` | 3D `r8unorm`, 512³ | **128 MiB** | 64³ bricks × 8³ samples |
| `brick_meta` | storage buffer, 32 B/slot | **8 MiB** | tight AABB, scale, flags |
| `brick_cells` | storage buffer, `u32`/slot | **1 MiB** | slot → cell, for bake/debug |
| `brick_tree` | storage buffer, 48 B/node | **≈0.2 MiB** | fixed 4³ hierarchy |
| tape / scene | existing buffers | KB–MB | bake + exact refine |

**Persistent total:** ≈ **138 MiB** plus tape/scene.

**Transient bake buffer:** a packed R8 staging buffer of **128 MiB**. Peak during bake is therefore ≈ **266 MiB**, still under 512 MB.

### 4.1 Why R8 needs a staging buffer

`r8unorm` is a valid **sampled** texture format but is **not a storage texture format** in WebGPU. The alternatives are worse:

- `r32float` storage atlas: 512³ × 4 B = **512 MiB**, before metadata — over budget.
- `rgba8unorm` storage atlas: also **512 MiB**.
- `r16float` is not a storage format either.
- `rgba16float` storage atlas: **1 GiB**.

Therefore Phase 4 bakes into a **128 MiB packed storage buffer**, then copies it into the sampled `r8unorm` 3D texture. The staging buffer is dropped after the copy.

```text
bake shader ──> atlas_staging (128 MiB, u32-packed R8)
                     │ copy_buffer_to_texture
                     ▼
              brick_atlas (512³ r8unorm)
```

**Risk:** 128 MiB is exactly the default `maxStorageBufferBindingSize`. If a device rejects the binding, split it into two 64 MiB buffers or fall back to sampling directly from the packed buffer. Record which path ran in the build report.

### 4.2 R8 quantization

Each brick stores its own scale, so quantization adapts to the local SDF range:

```text
scale = max(2 * max(|min|, |max|), 1e-4)
q     = clamp(d / scale + 0.5, 0, 1)
d'    = (q - 0.5) * scale
```

- 0.5 represents zero.
- Quantization step is `scale / 255`.
- Exact tape refinement absorbs the quantization error near hits.
- `brick_meta.scale` is written from the bake workgroup's shared min/max reduction.

R16F remains a debug/precision option only. It would need the same staging path at 256 MiB, making the peak 512+ MiB; it is not part of the Phase 4 acceptance configuration.

### 4.3 Atlas layout

A compact slot `s` maps to atlas coordinates:

```text
slice_x = (s      ) % 64
slice_y = (s /  64) % 64
slice_z = (s / 4096)
```

Brick sample `(i,j,k)` lives at:

```text
atlas(sample) = (slice_x*8 + i, slice_y*8 + j, slice_z*8 + k)
```

Empty cells have no slot and are not sampled. Empty atlas slots may contain 0.5 (zero) and are never referenced.

---

## 5. Metadata and tree

### 5.1 `brick_meta`

```wgsl
struct BrickMeta {
    aabb_min: vec3<f32>,   // offset  0, 12 B
    scale: f32,            // offset 12,  4 B
    aabb_max: vec3<f32>,   // offset 16, 12 B
    flags: u32,            // offset 28,  4 B
}                           // 32 B, align 16
```

The scalar is placed between the two `vec3` fields deliberately: this gives a 32-byte WGSL struct. Do not reorder these fields without updating the Rust `#[repr(C)]` mirror and the array stride.

The slot is the brick ID; no separate atlas-offset field is needed.

Flags:

| Flag | Meaning |
|---|---|
| `SURFACE` | Samples contain a sign change |
| `UNCERTAIN` | No sign change, but the brick is a conservative candidate |
| `EXACT_ONLY` | Reserved for future non-bakeable operations |

A brick is **never freed just because all samples are positive**. Thin features can sit between samples; that is exactly the `UNCERTAIN` case from PLAN §5.6.

### 5.2 Tight AABBs

- Start with the full `7h` brick AABB for tree construction.
- After sampling, compute the AABB of cells with a sign change (or `|d| < h`).
- Expand that box by one cell `h`.
- If the brick is `UNCERTAIN`, keep the full brick AABB.
- Leaf traversal tests the tight AABB; tree-internal AABBs may stay conservative in Phase 4.

A later tree rebuild can consume the tight boxes for the 20–31% traversal win noted in the plan.

### 5.3 Fixed 4³ AABB tree

The tree builder remains in the CPU planner, but the first GPU traversal uses the DDA fallback in §7.0. The 64-way child test was slower than DDA on the compact golden scenes; the tree is retained for a future binary-BVH/tree experiment.

Built for Phase 4:

- 3 internal levels over a 64³ brick grid.
- Root covers 64³ cells.
- Level 1: 64 nodes, each covering 16³ cells.
- Level 2: 4,096 nodes, each covering 4³ cells; its 64 children are brick cells.
- Total internal nodes: `1 + 64 + 4096 = 4,161`.
- Node size: 48 B → **≈200 KiB**.

```wgsl
struct BrickNode {
    aabb_min: vec4<f32>,   // 16 B; w is unused
    aabb_max: vec4<f32>,   // 16 B; w is unused
    child_or_cell: u32,    //  4 B: first child node, or base cell at level 2
    flags: u32,            //  4 B
    mask_lo: u32,          //  4 B: leaf occupancy bits 0..31
    mask_hi: u32,          //  4 B: leaf occupancy bits 32..63
}                           // 48 B, align 16
```

The AABBs use `vec4` here so the WGSL and Rust layouts match without hidden padding. The extra 8 bytes per node are negligible at 4,161 nodes.

- At levels 0/1, `child_or_cell` is the first child node index.
- At level 2, it is the base linear cell index; `cell_mask` marks which of the 64 cells have slots.
- A leaf child lookup is `brick_map[base + bit]`.

The fixed tree is cheap to build and has a tiny memory footprint. If traversal counters show too many child tests, the fallback is a binary BVH over allocated bricks; that can be swapped without changing the atlas or metadata.

### 5.3b Per-brick pruned tapes and the pruning contract

Every allocated brick stores a pointer to a pruned tape, compiled once per unique
pruned CSG tree and shared between bricks (`build_brickmap` →
`DeduplicatedPrunedTapes`). The bake and the trace both use it, so the contract has
to hold for both:

```
E = brick_aabb.expand(PRUNE_MARGIN_H * h)
PRUNE_MARGIN_H = TRACE_SCAN_H + 1 = 5 voxels
for all p in E:  pruned(p) == global(p)          (value-exact)
```

* `TRACE_SCAN_H` (4) is how far the tracer scans outside a brick for a surface the
  R8 field under-resolved. It is passed to the shader as `params.step_scale.y`;
  `brickmap_trace.wgsl` must not contain a literal scan window (there is a test).
* The extra voxel covers f32 drift between the planner's f64 intervals and the
  shader's f32 evaluation.
* Value exactness (rather than the weaker sign preservation the tracer needs) is what
  makes the **pruned bake** legal: the 8³ lattice samples of a pruned tape are
  identical to the global tape's.

Pruning removes a `min`/`max` operand only when interval dominance proves it can
never be selected over `E` (`a.lo - b.hi >= k` for a smooth union, `a.lo + b.lo >= k`
for a smooth difference, and the hard min/max duals). It never removes an operand
merely because it is positive, and it recurses through `Offset`/`Shell` by value
(not by sign: `offset(f, d)` has a surface wherever `f == d`).

The planner walks the 64³ grid hierarchically, classifies each block by interval,
and descends only into blocks whose interval encloses zero, carrying the pruned tree
down. A cell becomes a brick only that way, so empty bricks are never allocated and
never handed a tape. `MAX_TAPE_INSTRUCTIONS` (6M instructions ≈ 120 MiB) bounds the
corpus; past it the scene falls back to one global tape (`BrickPlan::tape_budget_exceeded`).

`crates/sdf-core/tests/brickmap_contract.rs` is the acceptance test for this section.

### 5.4 Traversal stack

A 64-way node can produce up to 64 child hits. With three levels, a fixed stack of **256** entries is sufficient. Children are sorted by ray-entry distance before traversal so the nearest brick is tested first.

---

## 6. Build pipeline

Phase 4 does a **full rebuild** on every scene change.

### 6.1 Candidate marking (CPU)

1. Collect world-space AABBs for primitives/subtrees.
2. Expand each by the global maximum blend radius (plus shell/offset margins already included in `Node::aabb()`).
3. Convert each AABB to an inclusive cell range:
   ```text
   c0 = floor((aabb.min - grid_min) / 7h)
   c1 = ceil ((aabb.max - grid_min) / 7h)
   ```
4. Clamp to `0..G-1` and set bits in a `G³` bitset (32 KiB).
5. Count candidates.

**Surface filter:** the AABB pass is only a prefilter. Each rough cell evaluates the scene at its center and is kept if `|d| <= cell_size * max(1, scene.lipschitz())`. This removes the interior of large primitives; the AABB pass alone would make a sphere allocate almost the whole grid. Thin features remain covered by the conservative margin and `UNCERTAIN` handling.

**Conservative rule:** marking every primitive AABB, including difference cutters, can over-mark. That is allowed. Under-marking produces holes and is not allowed.

Phase 4 uses a single global blend margin. Per-path margins (only the blends on the path to a primitive) are a Phase 6 refinement.

### 6.2 Allocation

Walk cells in `z, y, x` order; assign compact slots in that order:

```text
slot = next_slot++
brick_map[cell] = slot
brick_cells[slot] = cell
```

- `0xFFFF_FFFF` means empty in `brick_map`.
- Deterministic order makes hashes and baselines stable.
- Capacity is **262,144 slots**.
- If candidates exceed capacity, **fail the build** with `BrickCapacityExceeded`; do not silently drop bricks. The UI/debug report must show the candidate count and the shortfall.

**Phase 5 update — the bake path from active edit lists (`sdf-core::bake`).**
The product bake folds a brick's *active* edits instead of a pruned tape, and the
active list is chosen by **interval dominance**, not by box overlap.

The difference is not academic. A box test is sound for hard operators: the
surface of a brick is formed by an edit whose own box contains it. A **smooth**
operator breaks that, because `smooth_min(a, b, k)` pulls the field down by up to
`k/4` wherever `|a − b| < k`, and the region where two fields are within `k` of
each other reaches far outside either box — two lobes 0.3 apart with a 0.22 blend
still cancel along their midline. Measured on `smooth_blob`:

| Selection | Worst near-surface error |
|---|---|
| Box overlap | **182 quantization steps** |
| Interval dominance | **0.00 steps** (exact) |

So `SlotAllocator`-style policy now lives in `bake.rs`:

```text
acc = +inf
for edit in order:
    drop unless its interval can win:  lower >= acc.hi (+k)   for unions
                                       lower >= -acc.lo (+k)  for subtracts
                                       upper <= acc.lo (-k)   for intersects
    keep:  acc = interval fold(acc, op, edit.interval(brick))
```

`Node::interval` ([`bounds.rs`](../crates/sdf-core/src/bounds.rs)) supplies the
bounds, conservatively and therefore soundly: exact for spheres, box-distance
based for the other primitives, corner-bounding for transforms, and the infinite
interval for unbounded repetitions. `tests/active_bake.rs` checks every scene
against the §9.5 acceptance rules per sample and pins both halves of the table
above, so a regression in either direction fails.

Cost, measured on the world (1,503 edits):

| Policy | Mean active edits, 256 m level | 4096 m level | Query time per level |
|---|---:|---:|---:|
| Interval (sound, default) | 13.6 | 70.4 | 67 ms |
| Box (fast, unsound for blends) | 1.4 | 27.8 | 26 ms |

The bounds are the plain interval fold. Seeding them with one evaluation at the
brick centre is much tighter (measured 13.6 → 2.2 active edits at 4 m bricks) but
needs a Lipschitz constant for the accumulated field, and smooth operators push
that above 1 (`smooth_min`'s `h²k/4` term can add a unit of gradient). That
tightening needs an `L`-aware fold bound and is the next optimisation, not a
safe assumption.

**Phase 5 update — the WGSL port, and what the A/B says.**
The active-list fold is in the bake shader (`bake_tape_eval.wgsl: eval_active_fold`)
and produces the same atlas as the pruned-tape path to the last R8 bit
(`tests/bake_source.rs` compares 400 bricks sample by sample). Packing lives in
`sdf-gpu::edit_bake`: instructions `[refs][per-edit tapes]`, constants
`[tapes + blend radii]`, info `[per-slot list range][per-edit tape info]`, so the
shader stays at the eight storage buffers the bake already used.

Bake A/B, `cargo run --release --example brickmap_bake_ab -p sdf-gpu -- 3`,
generated world, 256 m level, 20,189 bricks:

| | pruned tapes | active edits |
|---|---:|---:|
| plan + pruned tapes (CPU) | 85 ms | 86 ms |
| corpus | 1.14M instructions | 2,446 edit tapes |
| renderer setup (upload) | 339 ms | **104 ms** |
| GPU bake | **64 ms** | 492 ms |
| bake per brick | 3.2 µs | 24.4 µs |

**So the active-list bake is ~8× slower on the GPU, and the interpreter is the
reason.** The fold itself is cheap (13.6 edits × ~9 instructions per sample); the
cost is 13 separate interpreter invocations per sample, each with its own loop
setup, register file, and pointer chasing through `info`/`consts`, versus one
contiguous loop over a pruned tape. Shrinking the register file to 16 floats —
edit tapes use at most 12 — changed nothing measurable, which rules out local
memory as the cause.

That does not make the port wasted, but it moves where the value is:

- **Full builds**: the pruned tape wins on GPU time, and the tape corpus is
  cached across rebuilds, so its 339 ms setup is a one-off.
- **Incremental updates** (PLAN §7): a dirty brick needs an active list, not a
  pruned tape. The CPU pruning pass that produces tapes is what makes per-brick
  updates expensive; a list is O(1) to build once the edit index exists. This is
  the case the active-list path should be measured on next, not full builds.
- **If bake throughput matters**, the fix is not a faster interpreter: it is
  replacing per-edit tapes with fixed-size edit records evaluated analytically
  (a switch on primitive kind with no register file), which removes the
  invocation overhead entirely.

**Phase 5 update — dirty-brick rebake A/B (the update path).**
`cargo run --release --example brickmap_rebake -p sdf-gpu`, same level-3 plan
(20,189 bricks), K slots re-baked after an edit dirties them:

| dirty | list CPU | edit GPU | **edit total** | tape CPU | tape GPU | **tape total** |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.55 ms | 7.74 ms | 8.30 ms | 0.47 ms | 1.36 ms | **1.83 ms** |
| 1,000 | 4.85 ms | 35.2 ms | 40.0 ms | 4.71 ms | 2.62 ms | **7.33 ms** |
| 10,000 | 43.7 ms | 231 ms | 275 ms | 47.1 ms | 16.6 ms | **63.7 ms** |

Two things this settles:

- **The CPU sides are the same.** Building a brick's active list by interval
  dominance (4.7 µs/brick marginal) costs what pruning and compiling its tape
  costs (4.7 µs/brick). Both are O(scene) per brick, and neither is free.
- **The GPU side decides it, and it favours tapes 5–13×.** The interpreter-per-edit
  fold is the whole difference (see the full-build A/B above), and it does not
  shrink when the dirty set is small.

So the active-list path loses on *speed* for both full builds and dirty rebakes on
this GPU. It keeps two real advantages, neither of which is bake throughput:

- **Tape memory.** The pruned corpus is 1.14M instructions for the level (~9 MB);
  the per-edit corpus is 1,503 tapes (~45k instructions, 0.4 MB). Across eight
  levels that is tens of MB of atlas budget the list path does not spend.
- **No per-brick compilation.** A list is data; a tape is compiled code. If a
  scene's topology changes often enough that tapes cannot be cached, the list
  path has no analogue of tape compilation.

The decision that follows: keep **pruned tapes as the bake path** for now, and
keep the edit list as the authoring and dirty-set representation. Revisit when
either (a) an analytic edit-record evaluator removes the interpreter overhead, or
(b) atlas memory pressure makes the 9 MB/level tape corpus matter.

**Phase 5 update — incremental tape planning, and the prune cache.**
The measurement above also showed the real blocker: `plan_bricks_in_domain` has no
dirty-subset mode, so a tape-path update replanned the whole level (84 ms + a full
bake, ~148 ms). `BrickProgram` fixes that: lower the scene once, then prune and
compile one brick at a time.

The first version was **300 µs/brick**, not the 4.5 µs the full plan implies, and
the reason matters: `descend` prunes the *root* once per top-level octant and
reuses the pruned child for every brick beneath it, while a single-brick update
re-prunes the root from scratch — 1,500 child intervals for one brick.

Caching pruned subtrees per `(node, block)` fixes it, which is also what a
clipmap tree stores per level:

| dirty | prune+compile | GPU rebake | total | per brick |
|---:|---:|---:|---:|---:|
| 100 | 0.79 ms | 1.37 ms | **2.16 ms** | 21.6 µs |
| 1,000 | 1.82 ms | 2.59 ms | **4.41 ms** | 4.4 µs |
| 10,000 | 20.8 ms | 16.6 ms | **37.4 ms** | 3.7 µs |
| *today (no partial planner)* | *84 ms* | *64 ms* | *148 ms* | — |

So the tape path with a warm program is the fastest update path measured:
**2.2 ms for 100 dirty bricks against 8.3 ms for active lists and 148 ms for the
current full replan.** The first cells in a region pay the ancestor prunes
(21.6 µs/brick at K=100), and later ones amortise it (3.7 µs at K=10,000).

Both follow-ups are now closed:

- **Warm builds.** `build_brickmap_with_program` returns the `BrickmapBuild` *and*
  the program, and `BrickProgram::plan` fills the cache while it descends
  (`descend` routes every prune through `prune_block`). A level-3 build leaves
  ~30k cached prunes, so the first update starts warm instead of re-deriving
  ancestors. The build is byte-identical to the plain one — slots, cells, tape
  indices, tree — which `tests/dirty_plan.rs` checks field by field.
- **Incremental upload.** The tape instruction and constant buffers are allocated
  with a quarter headroom (at least 64 KiB) and track their used lengths;
  `BrickmapRenderer::rebake_cells` prunes the dirty cells, appends their tapes,
  rewrites each slot's `GpuTapeInfo`, and bakes the affected slots as runs of
  consecutive slots. It refuses when the headroom is exhausted rather than
  corrupting the corpus, and only the pruned-tape source supports it.

End to end on the level-3 world (`cargo run --release --example brickmap_rebake
-p sdf-gpu`), including the atlas publish:

| dirty | `rebake_cells` | publish | total |
|---:|---:|---:|---:|
| 100 | 5.30 ms | 2.61 ms | **7.9 ms** |
| 1,000 | 8.56 ms | 2.62 ms | **11.2 ms** |

Against 148 ms for a full replan, and inside a 16 ms frame. The publish is now
the largest single component for small dirty sets, which is why the earlier
section argues partial publishing only matters once the atlas grows.

**Phase 5 update — publishing a dirty update is cheap, and per-brick copying is not.**
`publish_slots` copies only the dirty 8³ regions; `copy_atlas` copies the whole
staging buffer. On a 512³ atlas the whole thing is *fast*, and per-brick copying
loses badly to command overhead (8 `copy_buffer_to_texture` calls per brick):

| dirty | full copy | per-brick publish |
|---:|---:|---:|
| 100 | 2.75 ms | 6.66 ms |
| 1,000 | 2.76 ms | 12.4 ms |
| 5,000 | 2.51 ms | 2.62 ms (falls back) |

So the end-to-end dirty update is: **prune+compile 0.8–2 ms + bake 1.4–2.6 ms +
publish 2.75 ms ≈ 5–7 ms for 100–1,000 bricks**, comfortably inside a 16 ms
frame. The publish is a fixed 2.75 ms, which is the price of the 128 MiB
staging→texture copy, and at that size it is not worth optimising.

This changes when `publish_slots` earns its place: at a 1024³ atlas (1 GB) the
full copy would be ~8× that, and *then* partial publishing matters — with sorted
dirty slots and contiguous runs rather than 8 copies per brick, since command
overhead is what makes the naive version lose.

**Phase 5 update — the pool is a type (`sdf-core::atlas::SlotAllocator`).**
Phase 4 could treat the atlas as `0..n` because one grid used the whole thing.
The clipmap changes that: several levels, dirty rebakes and eviction all draw
slots from one pool, and a rebake must not reuse a slot a frame in flight is
still sampling. The allocator adds three things the index arithmetic could not
express:

| Concern | Mechanism |
|---|---|
| Capacity gate | `allocate_many(n)` is all-or-nothing and reports `Full { requested, available, retired }`; a failed build claims nothing and the pool is unchanged |
| Safe reuse | `retire(slot)` parks a slot for `retire_delay` epochs; `advance_epoch()` (once per submitted frame) releases it into the free list |
| Pressure reporting | `stats()` gives capacity, in-use, free, retired, high-water, allocations and reuses; the renderer surfaces occupancy in the HUD |

Allocation is lowest-slot-first across both never-used and freed slots, so a
fresh pool still hands out `0..n` and a drained pool starts again at zero. The
plan's slot indices therefore stay dense, which is what the GPU buffers are
sized from. `build_brickmap_in_atlas` checks the range it actually got and hands
the claim back if it is not dense — the case where other levels already hold
bricks. Sparse, shared placement across levels is Phase 6 work and is the one
place this dense contract has to change.

### 6.3 GPU bake

One workgroup per allocated brick.

- Workgroup: `2 × 8 × 8 = 128` threads.
- Shared memory: `array<f32, 512>` (2 KiB) for the brick's samples.
- Each thread evaluates **4 samples along x**, one `u32` word after quantization.
- Thread `(tx, ty, tz)` handles atlas sample coordinates:
  ```text
  x = slice_x*8 + tx*4 + 0..3
  y = slice_y*8 + ty
  z = slice_z*8 + tz
  ```
- Workgroup barrier; reduce min/max; compute `scale`.
- Quantize the four samples and write one packed `u32` word to the staging buffer.
- Thread 0 writes `brick_meta[slot]`: tight AABB (from the shared values), scale, flags.

This avoids a 128 MB readback and a second full bake pass.

### 6.4 Atlas upload

```text
copy_buffer_to_texture(
  buffer = atlas_staging,
  bytes_per_row = 512,
  rows_per_image = 512,
  depth = 512,
  texture = brick_atlas
)
```

512 is already 256-aligned, so no row padding is required. Drop `atlas_staging` after the copy and wait for the copy to complete before rendering.

### 6.5 Tree build (CPU)

The tree can be built from candidate cells and full brick AABBs without reading `brick_meta` back:

1. Fill leaf masks from `brick_map != EMPTY`.
2. Compute bottom-up node AABBs.
3. Upload `brick_tree`.

Tight leaf AABBs are already in `brick_meta`; the internal tree AABBs stay conservative. A later optimization can rebuild the tree from tight meta.

### 6.6 Publish

Phase 4 may do a full synchronous build:

```text
build → wait → swap resources → render
```

The resource swap must be atomic from the renderer's point of view. Phase 5 replaces this with double-buffered indirection and incremental updates.

---

## 7. Traversal

### 7.0 Current traversal: DDA fallback

The first Phase 4 renderer walks the 64³ `brick_map` with a standard Amanatides–Woo DDA, front-to-back:

```text
ray enters scene AABB
cell = floor((p - grid_min) / cell_size)
while cell is inside and t <= t_exit:
    slot = brick_map[cell]
    if slot != EMPTY:
        meta = brick_meta[slot]
        march the brick if its AABB is hit
    advance to the next cell boundary
```

This was selected after measuring the fixed 4³ tree: the 64-way child tests cost more than the DDA on the compact golden scenes. The tree remains built and available for the binary-BVH experiment; the DDA path is the current correctness baseline.

**No camera-level exact fallback:** an exact retrace from the camera was implemented temporarily to close seam misses, then removed. It turned the renderer into a two-path system whose worst case was the exact teacher trace. The production brickmap must resolve hits through its own candidate/refinement path; seam-normal and hit-placement fixes belong in that path.

### 7.1 Top level (tree path, not currently selected)

```text
ray in world space
root AABB test
stack = [root]
while stack not empty:
    node = pop nearest
    if node is leaf:
        for each set bit in cell_mask:
            cell = base + bit
            slot = brick_map[cell]
            if slot != EMPTY and ray hits brick_meta[slot].aabb:
                march inside brick
    else:
        test 64 child AABBs; push hits sorted by entry distance
```

A ray can hit a brick without hitting the true surface; the brick march and exact refine decide.

### 7.2 Inside a brick

```text
t = max(entry, t_min)
while t < min(exit, t_max):
    p = ray.origin + ray.dir * t
    d = sample_brick_trilinear(p)
    if abs(d) < eps:
        hit = refine_exact(p, t)
        if hit.valid: return hit
        // false positive: continue
    step = max(abs(d) * step_scale * 0.9, h * 0.25)
    t += step
```

- `step_scale = 1 / scene.lipschitz()`.
- The `0.9` safety factor accounts for trilinear overshoot.
- Clamp to the brick exit; never interpolate across brick boundaries.
- If a brick is `UNCERTAIN`, run an exact tape march from the brick entry (bounded iterations) before trusting the stored field. This covers thin features between samples; do not free the brick because all samples are positive or negative. The stored-field march is the fallback if the exact march does not converge.
- Exact-tape scans outside the brick use `params.step_scale.y * h` (see §5.3b), never a literal.

### 7.3 Exact refinement

Reuse the dense-v0 bisection:

1. Bracket `t0 ± 2h` along the ray.
2. Evaluate the tape at both ends.
3. Require a sign change from outside to inside.
4. Bisect 8 times; return the outside-biased hit.
5. If no sign change: treat the grid hit as a false positive and continue traversal.

The exact tape remains the source of truth for depth and normals.

### 7.4 Brick-boundary cracks

- Adjacent bricks duplicate boundary samples.
- A ray never samples across a brick boundary.
- The march stops at the brick exit; the next brick restarts its own local field.
- Exact refine runs at every candidate hit.
- Explicitly test rays that cross brick faces at grazing angles.

If cracks remain, the fallback is a one-cell overlap/skirt between adjacent bricks, at the cost of extra samples and atlas space. Do not add the skirt until the boundary tests show it is needed.

### 7.5 Field-only lossy mode

`BrickmapRenderMode::Lossy` is the deliberate quality escape hatch described in the Turitzin video: render the stored distances themselves and skip the exact tape. It is a *mode*, not a replacement for the Phase 4 path; `Exact` remains the library/CLI default and the parity reference, while the interactive viewer starts in lossy.

The same traversal and brick march are used. Only the hit resolution changes:

1. A hit is the first interpolated sample below the hit epsilon, including samples inside the surface. There is no exact sign test and no false-positive rejection.
2. The hit point is placed between the previous outside sample and this sample by linearly interpolating the epsilon crossing. This is still purely the stored field; it just removes half-voxel stair-stepping in depth and silhouettes.
3. The normal is the analytic gradient of the trilinear interpolant in the cell containing the hit, not a tape gradient or a finite difference. It is discontinuous at voxel boundaries, which is visible as faceting/banding and is the expected trade.
4. A bounded field-only scan over the brick interval closes grazing and brick-boundary silhouettes that never produce a sample below epsilon. It uses `sample_brick` only; the fourth trace counter records how often it runs.
5. No bracket scan, near-hit scan, bisection, coverage tape scan, or tape normal is allowed on this path. `gpu_brickmap_lossy_mode_is_field_only` pins that contract by asserting both exact-scan counters are zero.

Why it is fast: exact mode pays a handful of tape evaluations per hit, and the cost scales with the pruned tape length. At 1280×720 on the reference M4 Pro, exact mode is 22.8–307.4 ms on the measured scenes while lossy is 1.4–3.9 ms — the fixed brick traversal dominates lossy. The price is visible interpolation error, not a different object: lossy-vs-exact at 160×120 is PSNR 47–56 dB and IoU 0.9989–1.0000 on `thin_shell`, `smooth_maze` and `scaled_rings`, with normal p95 2.2–4.7°.

The mode is selected at construction and can be changed with `BrickmapRenderer::set_render_mode`; only the trace uniform changes, so the viewer can A/B modes without rebaking. The CLI exposes `--brickmap-mode exact|lossy` and the app exposes a mode combo, the **M** key, and `SDF_BRICKMAP_MODE`.

---

## 8. API and CLI

Suggested API, parallel to `DenseRenderer`:

```rust
pub enum BrickmapRenderMode {
    Exact, // tape bisection + tape normal (Phase 4 quality path)
    Lossy, // trilinear field hit + field gradient (video-style preview)
}

pub struct BrickmapConfig {
    pub brick_grid: u32,      // Phase 4: must be 64
    pub width: u32,
    pub height: u32,
    pub render_mode: BrickmapRenderMode,
}

// Phase 4 rejects other brick_grid values with UnsupportedBrickGrid.
// The fixed 4³ tree assumes G = 64; other values need cascades/adaptive trees.

pub struct BrickmapRenderer { /* ... */ }

impl BrickmapRenderer {
    pub fn new(device, queue, tape, aabb, config) -> Result<Self, String>;
    pub fn build(&self) -> Result<(), String>;
    pub fn render(&self, camera, settings, debug) -> Result<(), String>;
    pub fn read_frame(&self) -> Result<GpuFrame, String>;
    pub fn stats(&self) -> BrickmapStats;
}

impl GpuContext {
    pub fn brickmap_renderer(&self, scene: &Node, config: BrickmapConfig)
        -> Result<BrickmapRenderer, String>;
}
```

CLI:

```bash
sdf-cli --scene golden:menger2 --backend brickmap --bricks 64 \
  --width 960 --height 720 --out artifacts/menger2_brickmap.ppm

# field-only preview (same brickmap, no exact tape at the hit)
sdf-cli --scene golden:menger2 --backend brickmap --bricks 64 \
  --brickmap-mode lossy --width 960 --height 720 --out artifacts/menger2_lossy.ppm
```

- `--bricks 64` is the top-level `G`; effective resolution is `7G`.
- `--grid` remains the dense-v0 resolution option.
- `--debug` gains `brick_id`, `occupancy`, `brick_aabb`, and `brick_steps`.
- `BrickmapStats` reports: candidates, allocated bricks, capacity, atlas occupancy, build ms, bake ms, tree ms, and allocation failures.

---

## 9. Debug and review

### 9.1 Debug views

Add backend-specific debug modes:

- `brick_id`: hash the slot into a stable colour.
- `occupancy`: `SURFACE`, `UNCERTAIN`, `EXACT_ONLY`, `EMPTY`.
- `brick_aabb`: brick bounds / tree depth.
- `brick_steps`: steps and bricks visited.

The existing `depth`, `hit`, `normal`, `steps`, and `sdf` views remain useful.

### 9.2 Review bundle

Extend [`scripts/review.sh`](../scripts/review.sh) when the backend lands:

- Render every golden scene with `--backend brickmap --bricks 64`.
- Render every golden scene in both `--brickmap-mode exact` and `--brickmap-mode lossy`.
- Add a teacher/dense/brickmap trio section, or a brickmap-vs-teacher pair section plus an exact-vs-lossy pair section.
- Keep the scene list discovered from `sdf-cli --list-scenes`.
- Fail the review run if any scene is missing a brickmap image.

The review bundle is the manual acceptance path for seams, cracks, and thin features.

---

## 10. Memory and performance accounting

### 10.1 Persistent memory at `G = 64`

| Item | Size |
|---|---:|
| `brick_atlas` 512³ R8 | 128.0 MiB |
| `brick_meta` 262,144 × 32 B | 8.0 MiB |
| `brick_map` 64³ × 4 B | 1.0 MiB |
| `brick_cells` 262,144 × 4 B | 1.0 MiB |
| `brick_tree` 4,161 × 48 B | 0.19 MiB |
| **Total** | **≈138.2 MiB** |

Transient `atlas_staging` adds 128 MiB during bake; peak ≈266 MiB. Tape, scene constants, and G-buffer targets are already part of the renderer budget.

This leaves headroom for Phase 5's second indirection buffer/tree and Phase 6's per-brick metadata.

### 10.2 Counters

Record per build:

- candidate bricks
- allocated bricks
- capacity / allocation failures
- atlas occupancy %
- `SURFACE` / `UNCERTAIN` / `EXACT_ONLY` counts
- bake ms, tree ms, total build ms
- atlas staging peak

Record per frame:

- frame p50/p95
- bricks visited/ray (`TraceCounters::bricks_per_ray`)
- exact bracket scans/ray and near-hit scans/ray (`brackets_per_ray`, `near_scans_per_ray`)
- surface-brick coverage scans/ray (`coverage_scans_per_ray`; in lossy mode this becomes field-only coverage scans and the exact-scan counters must be zero)
- DDA steps/ray (G-buffer `steps`)
- tape corpus size (`BrickmapStats::tape_bytes`) and whether the budget fell back

These counters decide whether the fixed 4³ tree is good enough or a binary BVH is needed.

---

## 11. Tests and acceptance

### 11.1 CPU tests

- Candidate marking includes thin primitives and does not under-mark.
- Empty cells have no slot.
- Slot allocation is deterministic.
- `brick_map` and `brick_cells` round-trip.
- Tree node AABBs contain all descendant bricks.
- Leaf masks match `brick_map`.
- Capacity overflow returns an error, not a partial atlas.

### 11.2 GPU correctness

Compare against the Metal teacher at 160×120:

- `sphere`, `box`, `torus`
- `csg`, `smooth_blob`, `smooth_cut`
- `thin_shell`, `repeat_lattice`
- `menger2`, `orb_cluster`, `trefoil_knot`, `scaled_rings`

Acceptance thresholds for compact scenes:

| Metric | Target |
|---|---|
| PSNR | ≥ 35 dB |
| SSIM | ≥ 0.98 |
| Hit IoU | ≥ 0.98 |
| Depth p95 | ≤ 0.005 |
| Normal p95 | ≤ 3° |

Menger/rings and other high-curvature scenes are judged for **visible seams and gaps**, not only aggregate metrics. Exact depth/normal should be close to the dense-v0 refined results.

Also test:

- deterministic image and G-buffer hashes across two builds,
- DDA and tree traversal parity if both are retained,
- rays crossing brick boundaries at grazing angles,
- `UNCERTAIN` bricks with all-positive samples,
- false-positive grid hits that must be rejected by exact refine,
- lossy mode runs no exact-tape scans (`gpu_brickmap_lossy_mode_is_field_only`) and still tracks exact silhouettes/depth on `thin_shell`, `smooth_maze` and `scaled_rings` (`gpu_brickmap_lossy_mode_tracks_exact_geometry`).

### 11.3 Performance acceptance

At 1280×720, compare brickmap vs dense on:

- `csg`
- `smooth_blob`
- `repeat_lattice`
- `helix_tower`
- `menger2`

Report bake ms, frame p50/p95, memory, bricks/ray, and atlas occupancy.

**Done criterion:** brickmap is faster than dense on the high-resolution/large scenes (especially `menger2` and `helix_tower`), while remaining within 512 MB. Simple compact scenes may be slower; that is acceptable if the crossover is documented.

### 11.4 Baselines

Add:

- `harness/baselines/metal_brickmap_160x120.json`
- `harness/perf/metal_brickmap_1280x720.json`

Use the existing FNV hash and metrics format. Keep dense baselines for comparison.

### 11.5 Definition of done

Status as of 2026-11-15 (`feature/brickmap`):

- [x] CPU planner and tree tests pass. - `brickmap_plan` (7) + `brickmap_contract` (7).
- [x] GPU bake is deterministic. - `gpu_brickmap_is_deterministic_and_within_budget`.
- [x] Exact refine rejects false positives. - `gpu_exact_refine_rejects_false_positive_hits`
  checks every hit twice: the SDF the shader recorded at the hit, and the **global**
  tape evaluated at the reconstructed hit point. Worst observed error is 5.0e-4 on
  `smooth_maze`, against a 1e-3 threshold and a ~5e-3 voxel size. Before this test the
  property was only implied by the parity percentiles.
- [x] Parity at 160x120 on the golden set. - PSNR 49.8-81.9 dB, IoU >= 0.9990,
  depth p95 <= 0.0004, normal p95 <= 0.17 deg; the gate enforces PSNR > 45 / IoU > 0.995.
- [~] No visible seams/cracks on `menger2`, `orb_cluster`, `trefoil_knot`, `scaled_rings`.
  - No cracks or holes (IoU 1.0000 on all four), but `menger2` keeps sparse bright/dark
  pixels at the 9x9 union seams. That is a shading-tail issue the harness's p95 hides;
  it needs a normal-tail metric and per-scene normal maps, and is deferred to a quality
  pass rather than fixed here.
- [x] Memory under 512 MB, with counters. - 151-210 MiB persistent, 285-344 MiB peak
  including staging; per-brick tape corpus capped by `MAX_TAPE_INSTRUCTIONS`
  (`BrickPlan::tape_budget_exceeded` reports a fallback).
- [x] Faster than dense on the agreed high-resolution scenes. - Render only: `menger2`
  74 ms vs dense-64 ~2.4 s, and `orb_cluster`/`trefoil_knot`/`helix_tower` now beat even
  the exact teacher. Dense still wins the *bake* (70 ms vs 258 ms on `menger2`) and the
  compact scenes (11.3 allows this; document the crossover, do not hide it).
- [x] CLI `--backend brickmap --bricks 64`. - Also reports plan/bake split, tape corpus
  size and per-ray trace counters.
- [x] Review bundle includes brickmap pairs. - `scripts/review.sh`: 110 images, pairs
  verified for `menger_cut`, `trefoil_knot` and others.
- [x] Baselines and docs updated. - `harness/perf/brickmap_v0.json` now records capture
  conditions (`SDF_PERF_NOTES`) because battery versus mains is worth ~0-6% here.
- [x] Field-only lossy mode. - `BrickmapRenderMode::Lossy`, `--brickmap-mode`,
  `SDF_BRICKMAP_MODE`, the viewer mode combo/**M**, exact/lossy review pairs, and a
  zero-exact-scan counter gate. See §7.5; exact mode remains the default and the parity gate.

The two non-green items are deliberately scoped, not forgotten: the seam-normal tail is a
quality pass, and "faster than dense" holds for render, not build.

---

## 12. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| R8 atlas cannot be a storage texture | Must add staging copy | Bake into a 128 MiB packed buffer; copy to `r8unorm`; split if binding limit |
| 128 MiB staging buffer exactly at limit | Build fails on some devices | Two 64 MiB buffers or direct buffer sampling fallback |
| 64-way tree traversal too costly | Brickmap slower than dense | Counters; fallback to binary BVH |
| Candidate over-mark from global blend margin | Capacity overflow | Track candidates; per-path margins in Phase 6 |
| 262,144-slot capacity exceeded | Holes / build failure | Fail build explicitly; reduce G or add cascades |
| Thin features missed between samples | Gaps | Conservative candidates; `UNCERTAIN` bricks; exact refine |
| Brick-boundary cracks | Visible seams | Duplicate borders; clamp to brick exit; grazing-angle tests; skirt only if needed |
| Exact refine too expensive | Lower frame rate | Bisection only near hits; pruned tapes in Phase 6; profile |
| Full tape at 10k–100k primitives | Bake too slow | Phase 6 culling; do not pretend Phase 4 solves it |
| Quantization error | Slight depth/normal error | Per-brick scale; exact refine; R16 debug option |

---

## 13. Milestones

| Milestone | Deliverable |
|---|---|
| M1 — CPU planner | Candidate bitset, slot allocation, `brick_map`, tree, capacity tests |
| M2 — GPU bake | Workgroup bake, R8 staging, atlas copy, metadata, deterministic hash |
| M3 — Traversal | Tree walk, brick march, exact refine, teacher parity |
| M4 — Integration | CLI backend, debug views, review pairs, stats |
| M5 — Acceptance | 448³ parity, memory report, brickmap vs dense performance, baselines |

Estimated Phase 4 duration: **3–4 weeks**, matching the plan.

---

## 14. Open decisions

These are intentionally left open until profiling or a spike answers them:

1. **Atlas path:** staged R8 texture vs direct packed-buffer sampling. Recommendation: staged texture first; keep the buffer-sampling path as a fallback when the 128 MiB binding is rejected.
2. **Tree:** fixed 4³ vs binary BVH. The fixed tree is built, but its 64-way child tests measured slower than DDA; the current renderer uses DDA. Next experiment: binary BVH or a hybrid tree/DDA selection. Note the brick count dropped ~40% with the interval planner, which changes this trade again.
3. **Tight AABB policy:** full brick first, tight leaf boxes after the first parity pass. Recommendation: implement tight metadata from the first bake, but allow the full box as a debug fallback.
4. **Candidate margin:** global max blend radius vs path-aware. Recommendation: global for Phase 4; path-aware when capacity or bake time becomes a problem.
5. **Atlas capacity overflow:** fail build vs reduce resolution. Recommendation: fail explicitly; a visible build error is better than silent holes.
6. **Boundary cracks:** duplicated samples vs overlap. Recommendation: duplicated samples first; add overlap only after explicit crack tests.

---

## 15. References in this repo

- Plan v2 (game-world/clipmap direction): [`PLAN.md`](../PLAN.md)
- Brickmap and shared atlas: [`PLAN.md`](../PLAN.md#5-brickmap-and-shared-atlas)
- Field-only traversal: [`PLAN.md`](../PLAN.md#55-traversal-inside-a-brick)
- Thin features: [`PLAN.md`](../PLAN.md#45-thin-features)
- Clipmap LOD: [`PLAN.md`](../PLAN.md#6-multi-level-clipmap-lod)
- Dense baseline implementation: [`crates/sdf-gpu/src/dense.rs`](../crates/sdf-gpu/src/dense.rs)
- Dense shaders: [`dense_bake.wgsl`](../crates/sdf-gpu/src/dense_bake.wgsl), [`dense_trace.wgsl`](../crates/sdf-gpu/src/dense_trace.wgsl)
- Shared tape interpreter: [`tape_eval.wgsl`](../crates/sdf-gpu/src/tape_eval.wgsl)
- Review workflow: [`scripts/review.sh`](../scripts/review.sh)
