# GPU brick classification

**Status:** implemented on `feat/gpu-brick-classification`, 2026-11-24.
`SDF_GPU_CLASSIFY` defaults to `off` until the Phase E sprint gate; §13 records
what landed, the deliberate deviations from this proposal, and the measurements
taken on the implementation.

**Scope:** move the per-update brick plan — occupancy, active edit lists, field
bounds, atlas slot choice, and pointer-grid writes — into GPU compute passes
that run in the same submission as the bake. The CPU keeps dirty-region
projection, revision/admission policy, publication, and retirement.

**Depends on:** [PLAN](../PLAN.md) §4.3 (active lists), §5.4 (bake pipeline),
§7 (updates). **Companion measurements:**
[clipmap streaming](clipmap-streaming.md),
[clipmap edit performance](clipmap-edit-performance-findings.md),
[interactive-world performance](interactive-world-performance-plan.md),
[PERF](../PERF.md).

---

## 0. Summary

This is an accelerator for the Phase 8/9 update path, not a new rendering
model. It assumes the active-list bake (PLAN §4.3) and the streaming
transaction (Phase 7) are in place. Selective detail's fine patches keep their
existing CPU planner in v1: they share the atlas and the run-set allocator, but
they are a separate, smaller dirty set.

Today a CPU worker answers three questions for every dirty brick before the GPU
can bake it:

1. **Is there a surface?** An octree descent over the composed scene, with a
   conservative interval test at each block.
2. **Which edits can change it?** An interval-dominance fold over the ordered
   edit list.
3. **Where does it go?** An atlas slot, a bake-job record, and a pointer-grid
   entry.

That worker is the dominant latency term on the edit path: **117 ms of the
193 ms** spent on an 847-brick Add Sphere was the occupancy descent alone, and
eight worker threads only brought the whole worker to 55 ms
([measured breakdown](clipmap-edit-performance-findings.md#1-the-edit-frame-measured)).
The GPU then spends 110 ms baking the same bricks. A transaction therefore
serialises CPU plan → upload → bake → publish, and the camera cannot move far
per published revision.

This document proposes deleting that serialisation:

```text
old:  CPU dirty boxes → CPU occupancy → CPU active lists → CPU slots/jobs
      → upload jobs+refs → GPU bake → CPU copies → publish

new:  CPU dirty boxes → GPU classify (blocks → cells) → GPU compact
      → GPU slots (within a CPU-reserved run set) → GPU map writes
      → GPU bake → GPU row-run copies → publish on fence
```

The pipeline in six steps:

1. The CPU projects the dirty boxes, enumerates candidate cells, and reserves
   the slot run set. No per-brick planning.
2. The GPU refines `8³ → 2³ → 1³` blocks with the interval-dominance fold,
   producing occupancy and each brick's active edit list.
3. The GPU compacts occupied cells into a global ordinal, maps ordinals to
   slots, and writes bake jobs, pending pointer maps, and the occupancy summary.
4. The GPU bakes those jobs into the staging atlas, using the existing
   active-list fold and the existing per-edit tapes.
5. The CPU encodes row-run copies for the reserved runs; the GPU copies staging
   into the atlas in the same submission.
6. On the fence, the CPU publishes origins/maps and retires the old slots; the
   summary and result tables are consumed afterwards.

**What "no CPU round trip" means here.** No per-brick decision, active-list
construction, or slot choice is read back. The GPU makes the decisions and
writes the bake inputs; the CPU sees only a deferred compact result (summary,
job list, bounds) after the frame. The CPU still chooses *which cells are
dirty* and *when to publish* — those are transaction-level inputs, not
per-brick planning.

The two CPU-managed resources that make this non-trivial are the atlas slot
allocator and the pointer grids. The design handles both without a per-brick
decision round trip: the CPU reserves **a small set of contiguous slot runs per
transaction**, the GPU assigns slots inside them in compacted candidate order,
and the CPU encodes atlas copies for each run from the run table it just built.
The only return traffic is a small summary (used count, overflow, counts), the
compact `(slot, cell)` job table for the CPU's residency bookkeeping, and the
published bounds, all consumed after the frame rather than on the critical
path.

### Decision summary

| Question | Choice | Why | Revisit if |
|---|---|---|---|
| Classification predicate | Interval dominance over the **ordered edit list**, at block and cell granularity | The product world is an ordered list; the dominance fold is already the sound definition of "active" for hard and smooth ops | A scene-tree interval port is measurably tighter and cheaper |
| Hierarchy | Aligned `8³ → 2³ → 1³` brick blocks | A block's active list is a sound superset for every descendant, so children fold a short list | Block sizes after measurement |
| Arithmetic | `f32` intervals with outward rounding, level-local coordinates | WGSL has no `f64`; directed rounding makes the classifier conservative | A wider arithmetic backend becomes available |
| Slot allocation | CPU reserves a small run set; GPU assigns by compact ordinal across the run table | Runs plus a deterministic ordinal make the atlas copy need no per-brick list, even in a fragmented atlas | A GPU free-list with epoch-tagged reuse |
| Atlas write | Existing staging buffer + **row-run `copy_buffer_to_texture`** | `r8unorm` is not a portable WebGPU storage format | Write-only `r8unorm` storage becomes available and portable |
| Pointer grids | GPU writes the pending level maps; CPU publishes on fence | Removes per-cell publication decisions from the CPU | A fully GPU-side commit |
| Reuse proof / alias copy | Stay on the CPU in v1 | Already cheap per dirty brick; needs published bounds | The bounds readback dominates publication |
| Rollback | CPU path behind `SDF_GPU_CLASSIFY` | This path must never be the only way to get a correct frame | After the sprint gate passes |

### What this does and does not fix

It removes the planning latency. It does **not** by itself make 32 m/s
comfortable, because bake throughput, pointer-map publication, revision
admission, and the trace all remain. §8 does that arithmetic honestly: the
change is what makes a *same-frame, no-round-trip* update possible, and the
sprint gate is a measurement of the whole budget, not a corollary.

---

## 1. What "classification" is today

The streaming path is deliberately GPU-free
([module docs](../crates/sdf-core/src/clipmap_stream.rs#L1)); it owns the
transaction and asks a `CellPlanner` for occupancy, then builds active lists
with [`active_edits_with`](../crates/sdf-core/src/bake.rs#L201).

For one edit revision:

```text
EditChange old/new AABB
  └─ project into each level's cell range (+ PRUNE_MARGIN_H = 5 voxels)
      └─ CellPlanner::occupied_in_box
           ├─ octree descent over the interned scene
           ├─ interval of the scene subtree over each block
           └─ on survival: Planner::prune + cache (fed back into the descent)
      └─ per surviving brick:
           ├─ dominance_active_edits (interval fold over the ordered list)
           ├─ field_bounds (27-probe conservative bound for the reuse proof)
           └─ SlotAllocator::allocate + StreamJob
```

Measured on the 1,503-edit large world, one Add Sphere, nine levels
([full table](clipmap-edit-performance-findings.md#1-the-edit-frame-measured)):

| Worker phase | Time | Share | What it really is |
|---|---:|---:|---|
| Occupancy descent (847 dirty cells) | 117.1 ms | 73 % | scene-tree interval evaluation + a `prune` per survived block |
| Per-brick field bounds | 16.6 ms | 10 % | 27-probe fold per brick, for the conservative reuse bounds |
| Per-brick active edit list | 12.3 ms | 8 % | ordered dominance fold |
| Planner rebind and reseats | 5.3 ms | 3 % | interning the revised scene |

Two observations matter for the design:

- **The expensive part is not the edit-BVH query.** It is the scene-tree
  interval descent: every survived block is pruned again, and its leaves'
  tapes are compiled to tighten the intervals handed to the children
  ([`classify_box_child`](../crates/sdf-core/src/brickmap.rs#L1193)). The
  active-list bake consumes only the resulting cells, not those pruned tapes.
  The GPU path replaces the whole descent rather than tuning it.
- **The cost is per cell, and it is serial enough that threads only buy ~3.5×.**
  The worker cannot share a planner (the descent mutates a memo cache), so
  eight threads each carry a cold planner and base cache.

A GPU classifier replaces both with a predicate that is a few dozen
floating-point operations per edit per block and is embarrassingly parallel
across cells.

The same measurement also bounds the prize: after planning, the GPU bake for
those 847 bricks was 110 ms, 84 % of it in levels 7–9. Classification can make
the *plan* nearly free; it cannot make a 64 m brick cheap to bake. That is why
§8 treats bake throughput as the next wall.

### 1.1 The claim being tested

The proposal is not "the CPU is slow at arithmetic". It is:

> The update path's end-to-end latency is dominated by the CPU deciding what to
> bake and then handing that decision to the GPU. If the decision is made on the
> GPU, the whole update can be encoded and submitted in one frame, so camera
> speed is limited by GPU throughput instead of a CPU worker plus a publication
> handshake.

The design should be judged on that claim, not on classifier microseconds in
isolation.

---

## 2. The classifier

### 2.1 Soundness contract

The classifier is an oracle-negative: it may keep extra bricks, never drop a
real surface. Precisely, for every candidate brick `B`:

1. **No missed surface.** If the CPU planner would mark `B` occupied, the GPU
   marks it occupied. False positives (extra bricks) are allowed and counted.
2. **No missed edit.** Every edit that can change the fold at a sample of `B` is
   in the GPU's active list. The GPU selects that list over the same
   `prune_domain(B)` box the CPU uses, so its list is a superset of the CPU's
   under conservative arithmetic.
3. **Fold order.** Active ids are ascending. The fold is order-sensitive
   (`subtract` after `union` is not commutative), so the list is built in
   authoring order and never sorted after the fact.
4. **Directed arithmetic.** Every interval operation rounds `lo` down and `hi`
   up. There is no "fast but usually right" mode in the acceptance path.
5. **Loud failure.** Arena overflow, slot-run overflow, or atlas exhaustion
   fails the transaction. Extra candidates are acceptable; silent truncation
   is not.

Property 2 is worth stating carefully because it is the one that distinguishes
this design from a spatial AABB query: a smooth operator can influence a brick
from outside its own box, so "which edits' boxes overlap the brick?" is not a
sound active list. The dominance fold already answers the right question, and
the GPU reuses it.

### 2.2 Two boxes: occupancy and active selection

The CPU uses **different boxes for the two questions**, and the classifier must
mirror that:

| Question | Box | Definition |
|---|---|---|
| Is there a surface? | exact brick/block AABB | `BrickmapDomain::brick_aabb` / `Planner::block_aabb`, plus the `1e-3 h` zero slack |
| Which edits affect the samples? | `prune_domain` | brick AABB expanded by `PRUNE_MARGIN_H = 5` voxels |

If the classifier used the expanded box for occupancy, it would keep a
five-voxel shell of extra bricks around every surface — a large bake
regression. If it used the exact box for the active list, the list would diverge
from the CPU's policy even though the samples would still be sound. Neither is
acceptable: the first costs throughput, the second makes the differential tests
unable to distinguish a policy difference from a bug. The classifier therefore
runs two folds per block (occupancy over the exact box, active selection over
the expanded box) and keeps two lists. The accumulators are local to the fold;
only an occupied cell keeps its exact-box accumulator, because that interval is
the published conservative bound. The active fold only runs for blocks that
survive occupancy, so most of the extra work is skipped.

### 2.3 The fold, and why not the scene tree

For a query box `Q` and accumulator interval `acc`, an edit is dropped when
[`undominated_interval`](../crates/sdf-core/src/bake.rs#L318) proves it cannot
win at any point of `Q`:

- `union`/`smooth_union`: drop when the edit's box distance exceeds
  `acc.hi + blend`;
- `subtract`/`smooth_subtract`: drop when it exceeds `blend - acc.lo`;
- `intersect`: drop when the operand's upper interval cannot reach
  `acc.lo - blend`.

The distance test is conservative and the tape interval covers the rest, so a
dropped edit changes the fold nowhere in `Q`. The CPU already uses this for the
active list; the GPU uses the same rule with `f32` intervals.

Why not port the scene-tree interned planner instead?

- It requires hash-consed scene topology, a growable arena, and per-block
  pruning state on the GPU — a much larger and more stateful port.
- The product world is already flattened to an ordered list; the fold over that
  list is the direct definition of the baked field.
- The block hierarchy below supplies the same coarse-to-fine pruning the scene
  tree supplies, without the tree.

The flat fold is not guaranteed to be as *tight* as the scene-tree interval:
a deeply nested difference can widen the accumulator in a way the tree would
not. That only ever adds candidate bricks, and §7 measures the waste ratio
against the existing planner. If it exceeds the gate on a real scene, the
fallback is to keep occupancy on the CPU for that scene, not to loosen the
contract.

The tape corpus stays shared: the classifier evaluates intervals over the
**same instruction stream** the bake interprets, with a second interpreter (see
§3.3). No per-edit interval program is compiled separately.

One deliberate departure from the one-line pitch — "test each candidate cell
against the edit index" — is that the classifier does not use the AABB BVH as
the predicate. A box-overlap query is unsound for smooth operators (§2.1), and
per-cell BVH traversal plus a sort would still have to run the dominance fold.
The "index" the classifier uses is the **ordered edit table**, and the block
hierarchy is what replaces the BVH's pruning. The CPU BVH remains useful for
dirty-box projection and for the CPU fallback path; it is not on the GPU
classifier's critical path.

### 2.4 Block hierarchy and the parent-superset lemma

Naively, each candidate cell folds all `N` edits. At 35k cells and 10k edits
that is 350M distance tests per frame — possible but wasteful. Instead the
classifier refines, exactly as the CPU octree does:

```text
8³-brick block        fold full list                (64³ level = 512 blocks)
  └─ 2³-brick block   fold parent list              (64 children each)
      └─ 1³ brick     fold parent list              (8 children each)
```

**Lemma (parent superset).** Let `C ⊆ B` be aligned descendant blocks. Let
`A_B` be the active list and `acc_B` the accumulator produced by the dominance
fold over a query box `Q_B` (either the exact box or the `5h`-expanded box).
Then `A_B` contains every edit that can change the fold over the corresponding
child box `Q_C`, and folding `A_B` over `Q_C` yields a sound enclosure of the
field on `Q_C`.

*Sketch.* An edit can be dropped at `B` in two ways. If the distance test drops
it, its distance to `Q_B` exceeds the threshold built from `acc_B`; inside `Q_C`
the relevant accumulated bound can only be tighter (`acc_C.hi ≤ acc_B.hi` for a
union, `acc_C.lo ≥ acc_B.lo` for a subtract), and the edit's distance to `Q_C` is
at least its distance to `Q_B`, so the drop remains valid. If the edit's own
interval drops it, then `interval_B.lo` already exceeds `B`'s threshold; the
child's interval is contained in the block's (`interval_C ⊆ interval_B`) and the
child's threshold is no larger, so the inequality still holds. The interval
`acc_C` folded from `A_B` therefore excludes only edits that were already inert
on all of `Q_B`, so it still encloses the true field on `Q_C`.

The lemma is applied twice: once with exact boxes for occupancy, once with
`5h`-expanded boxes for the bake's active list. Expanding both by the same `5h`
preserves `Q_C ⊆ Q_B`, so the argument holds for both hierarchies.

This is the GPU analogue of the CPU's descent and is what keeps the cost
sub-linear in practice:

| Stage | Invocations (a full 64³ level) | Edits folded per invocation |
|---|---:|---:|
| 8³ blocks | 512 | `N` (1,503 today) |
| 2³ blocks | ≤ 32,768 (only under survived parents) | tens of edits |
| 1³ bricks | ≤ 262,144 (only under survived parents) | single-digit edits |
| Edit-sized transaction (847 cells) | a handful of 8³ blocks | `N` at the top, then short |

The hierarchy is fixed at three levels and needs no dynamic recursion or
worklist. Each level is one dispatch, so the cost is bounded and the shader is
simple.

### 2.5 Per-brick dispositions

v1 emits two dispositions:

| Disposition | Meaning | GPU action |
|---|---|---|
| `EMPTY` | The cell's interval cannot reach zero | Write `EMPTY_SLOT` to the pending map; retire the published slot on the CPU |
| `BAKE` | Occupied | Assign a slot, write a bake job, write the map |

`REUSE` (the sign-only proof that keeps an unchanged brick) remains a CPU
decision in v1: it operates on the already-dirty set and is cheap relative to
occupancy. `COPY` (the coincident-lattice fallback alias) is **disabled in the
GPU path** for v1 because it needs another level's GPU-assigned slot; those
fallback cells are baked redundantly instead. The CPU alias path remains when
classification is off. Restoring it needs a cross-level GPU pass; §8.3 tracks
the cost. See §6.3.

### 2.6 Pass list

All passes are encoded into **one** command encoder and submitted once per
transaction (or per budgeted chunk). The order below is the dependency order.

| Pass | Dispatch | Reads | Writes |
|---|---|---|---|
| **P0 seed** | CPU (no GPU) | Dirty boxes | Per-level candidate cell list |
| **P1 coarse** | count then write, per 8³ block | Edit table, tape corpus | Occupancy/active counts, survivals, refs |
| **P2 refine** | count then write, per 2³ block and cell | Parent occupancy and active refs | Child counts/refs, survivals |
| **P3 cell** | count then write, per candidate | Parent occupancy and active refs | Cell occupied flag, exact-box bound, active refs |
| **P4 compact** | offsets + one invocation / candidate | Counts, cell records | Global ordinal, slot, job, per-level job ranges, map |
| **P5 bake** | existing workgroup-per-brick | Job, refs, tapes | Staging atlas, meta |
| **P6 copy** | CPU-encoded row runs | Staging | Atlas texture |
| **P7 publish** | CPU, after fence | Summary, job list, bounds | Origins, maps, allocator, residency |

P2 first tests each child's aligned box against the dirty box; children that
cannot contain a candidate are skipped before any fold. A camera entering slab
is thin, so this is the difference between refining a slab and refining the
whole 8³ block around it.

P4's scan is the only cross-invocation dependency inside the classifier. It is
a standard exclusive scan over both the ref counts and the `occupied` flags in
**global** candidate order;
a single workgroup handles the edit-sized case (≤ 8,192 candidates), and a
decoupled look-back scan handles the camera case if needed. The scan's total is
`job_count`, and each occupied cell's prefix is its global slot ordinal, so
brick order is deterministic and needs no atomic. Because candidates are
level-major, the compact pass also writes each level's `{job_start, job_count}`
header; the per-level bake dispatch reads that range instead of assuming its
jobs start at zero.

The bake dispatch is sized to the candidate count (an upper bound), and each
workgroup early-outs on `workgroup_id >= job_count`, where the level's
`job_count` is written by P4. wgpu 25 exposes indirect dispatch, but an
upper-bound dispatch with an early-out is portable, needs no readback, and
wastes only the rejected lanes.

---

## 3. Interval arithmetic on the GPU

### 3.1 Representation and rounding

An interval is `vec2<f32>` `(lo, hi)`. Registers are
`array<vec2<f32>, MAX_REGS>`, mirroring the value interpreter's register file.
Every operation applies directed rounding:

```wgsl
fn next_up(v: f32) -> f32 {
    if (v != v || v == INF) { return v; }
    if (v == 0.0) { return bitcast<f32>(1u); }
    let u = bitcast<u32>(v);
    return bitcast<f32>(select(u - 1u, u + 1u, v > 0.0));
}
fn next_down(v: f32) -> f32 { return -next_up(-v); }
```

`lo` is rounded with `next_down`, `hi` with `next_up`, after each operation
that is not exact. `-0.0` maps to the smallest positive subnormal on `next_up`;
the sign is restored by `next_down`'s negation. NaN is only possible from
operations the interpreter special-cases (see §3.4) and is treated as
`[-inf, +inf]`.

Coordinates are **level-local**: the bake already works from an origin, and the
largest level-local coordinate is the 4,096 m extent of level 8. That keeps the
f32 ulp at about 5×10⁻⁴ m, far below the 5-voxel query margin at that level.
World-absolute coordinates at 2 km would be needlessly coarse.

Both query boxes are converted outward: `min` rounded down, `max` rounded up,
and the exact occupancy box additionally inflated by one ulp of its largest
coordinate before the zero test. The active box is the occupancy box expanded
by `PRUNE_MARGIN_H * h` after the outward conversion, so the expansion never
shrinks the conservative enclosure.

The same rule applies to every value narrowed from the CPU's `f64` world:

- edit `aabb_min`/`aabb_max`: round outward;
- edit `blend`: round up (a smaller blend makes the drop threshold smaller and
  could drop a live edit);
- tape `Const`: a point interval `[prev_f32(c), next_f32(c)]`, because the
  corpus stores the `f32` value and the exact `f64` constant is gone;
- level origin, extent and brick size: outward, then compute block AABBs in
  `f32` with the box inflation above.

An inward rounding anywhere in that list turns a conservative test into a
possible hole, which is why the packing is part of the correctness contract
rather than an implementation detail.

### 3.2 Operation table

| Op | `lo` | `hi` | Notes |
|---|---|---|---|
| `add` | `down(a.lo + b.lo)` | `up(a.hi + b.hi)` | |
| `sub` | `down(a.lo - b.hi)` | `up(a.hi - b.lo)` | |
| `neg` | `-a.hi` | `-a.lo` | exact |
| `mul` | `down(min of 4 products)` | `up(max of 4 products)` | if either operand is infinite, return `[-inf, inf]` |
| `div` | `a * [1/b.hi, 1/b.lo]` | | if `b` contains zero, `[-inf, inf]` |
| `abs` | `0` if contains zero else `down(min(abs(lo), abs(hi)))` | `up(max(abs(lo), abs(hi)))` | |
| `sqrt` | `down(sqrt(max(lo, 0)))` | `up(sqrt(max(hi, 0)))` | |
| `square` | `0` if contains zero else `down(min(lo², hi²))` | `up(max(lo², hi²))` | |
| `min` | `min(a.lo, b.lo)` | `min(a.hi, b.hi)` | |
| `max` | `max(a.lo, b.lo)` | `max(a.hi, b.hi)` | |
| `smooth_min` | `down(smooth_min(a.lo, b.lo, k))` | `up(smooth_min(a.hi, b.hi, k))` | monotone in both args for `k ≥ 0` |
| `smooth_max` | `down(smooth_max(a.lo, b.lo, k))` | `up(smooth_max(a.hi, b.hi, k))` | |
| `floor` | `floor(a.lo)` | `floor(a.hi)` | monotone, exact |
| `copy` | `a` | `a` | |

These match [`Tape::eval_interval_into`](../crates/sdf-core/src/tape.rs#L171)
operation for operation, so the CPU reference and the shader can be compared
directly.

### 3.3 One instruction stream, two interpreters

The value bake reads its per-brick refs and per-edit tapes from one instruction
arena ([`bake_tape_eval.wgsl`](../crates/sdf-gpu/src/bake_tape_eval.wgsl)); the
streaming corpus places the tapes first and the refs at `ref_base` after them.
The classifier reads the **same** per-edit tape at the same offsets and runs an
interval interpreter over it. The opcodes are identical; only the register
type and the per-op rule differ. That gives:

- no second compilation pass per revision;
- no divergence between the interval and value semantics of an edit;
- the per-edit `GpuTapeInfo` offsets work unchanged.

The interpreter is a separate WGSL module (`tape_interval.wgsl`) prepended to
the classify shader, mirroring how `tape_eval.wgsl` is prepended to the bake.

### 3.4 Infinity, NaN, and terrain

- Union/subtract folds intentionally use infinities: the empty accumulator is
  `+inf`. The interval ops must propagate infinities rather than produce NaN
  (`inf - inf`, `0 * inf`). The multiply and divide rules above collapse any
  infinite operand to the whole line, which is conservative but costs
  tightness only in the first few fold steps.
- `FbmTerrain` has a closed-form interval on the CPU
  ([`FbmTerrain::interval`](../crates/sdf-core/src/primitive.rs#L135)): a host
  box bound intersected with a centre probe plus the domain radius, using the
  measured 1-Lipschitz property of the committed terrain. The GPU version uses
  the existing `fbm_terrain` evaluator and the same formula. This inherits the
  CPU path's assumption; it is not a new risk, but it should be stated in the
  lint/anomaly report.
- A primitive with no interval rule is a classification failure, not a
  conservative fallback: the fold cannot proceed without an enclosure, and
  replacing it with `[-inf, +inf]` would keep every brick in the world. The
  classifier sets a `bad_edit` flag and the transaction fails with the edit id
  and opcode; the CPU path remains available. The game path already forbids
  unbounded operators (PLAN §4.4), so this is a guard against a future
  primitive, not a supported mode.

### 3.5 Error budget

At the coarsest level, `h ≈ 9.14 m`, the zero-test margin is `h·10⁻³ ≈ 9 mm`;
the query margin is `5h ≈ 46 m`. At level 0, `h ≈ 0.0357 m`, the zero margin
is `3.6×10⁻⁵ m` and the 16 m level-local coordinate has an f32 ulp of
`1.9×10⁻⁶ m`. Fifty rounding steps can widen an interval by roughly `10⁻⁴ m`,
which at level 0 is a few times the zero-test slack.

That is acceptable because the consequence of widening is one-sided: the test
is `lo ≤ margin && hi ≥ -margin`, so a true zero inside the interval always
passes. Outward rounding guarantees enclosure; the widened interval can only
add bricks near a surface. The acceptance tests measure that waste ratio (§7)
rather than assuming it is negligible.

---

## 4. Data layout

All offsets are element indices unless stated. Sizes are for the current large
world (1,503 edits, 9 levels, 512³ atlas); the 10k-edit capacity target is
noted where it changes the picture.

### 4.1 Edit table (per revision, ~64 B/edit)

```rust
struct GpuEdit {
    aabb_min: [f32; 3],   // world AABB, blend-expanded, rounded outward
    flags: u32,           // has_distance_bound | interval_supported | op_kind
    aabb_max: [f32; 3],   // rounded outward
    blend: f32,           // rounded up
    instr_offset: u32,    // into the shared tape arena
    instr_count: u32,
    const_offset: u32,
    output_reg: u32,
    _pad: u32,            // rounds the record to 64 B for indexed access
}
```

1,503 edits ≈ 96 KB; 10k ≈ 640 KB. This is the per-edit box and operator data
the CPU edit list already has, plus the tape offsets the corpus already
computes; the GPU does not need the BVH. `blend` is duplicated here so the fold's
distance test never touches the constant pool.

### 4.2 Candidate cells (CPU → GPU, per transaction)

```rust
struct Candidate {
    cell: u32,        // window-local cell index on the level
    level: u32,       // one global candidate array, level-major
    pad: [u32; 2],
}
```

16 B × 35k = 560 KB. Candidates are concatenated level-major in **one** array,
so the global compact ordinal is unique across levels and each level's jobs are
a contiguous range. The CPU enumerates candidate cells by expanding the dirty
boxes; that is already done today and costs well under a millisecond.
Generating the cells on the GPU is a later optimization, not a prerequisite.

### 4.3 Block and cell records (GPU scratch)

```rust
struct BlockOut {
    ref_first: u32,   // occupancy list for children
    ref_count: u32,
    active_first: u32, // active list for children; valid when occupies != 0
    active_count: u32,
    occupies: u32,
}
struct CellOut {
    occ_acc: vec2<f32>, // exact-box enclosure, reused as the published bound
    ref_first: u32,     // active refs for the bake
    ref_count: u32,
    occupied: u32,
}
```

A block stores the two lists (occupancy for the child occupancy fold, active for
the child active fold); the accumulators are local. A cell stores only the
active list and its exact-box interval. Records are 12–24 B, so the few hundred
thousand of them are a rounding error next to the ref arena. A block that does
not occupy skips the active fold and stores `active_count = 0`.

`CellOut::occ_acc` is also the **published conservative bound** the next
revision's reuse proof needs: it encloses the field over the exact brick, which
is the box `field_bounds` is called with today. The classifier writes it to the slot's
metadata, so the 27-probe CPU pass disappears as a side effect. It may be
looser than the probe-tightened bound, which shows up as less reuse; §7.3
measures that trade rather than assuming it is free.

### 4.4 Active-ref scratch (GPU-written, bake-read)

Refs are two words each (`[edit id, op | k_index << 8]`), exactly as the bake
already consumes them. A candidate's list is written as a contiguous range in a
shared arena; the bake job carries `ref_first` and `ref_count`.

A single-pass fold cannot know a list's length until it finishes, and a
per-candidate fixed cap is not safe at the top of the hierarchy: an 8³ block in
a dense edited region can easily touch hundreds of edits, while a fine brick
touches a few. The classifier therefore uses **count, scan, write**:

1. **Count pass.** Fold the parent lists and record the occupancy and active
   list lengths (plus `survives` and, for cells, `occ_acc`). No refs are
   written.
2. **Scan.** Exclusive-scan the two count arrays to assign each candidate's
   occupancy and active `ref_first`, and the level totals.
3. **Write pass.** Re-run the same deterministic fold and write the refs at the
   assigned offsets.

Each level takes its arena base from a GPU counter after its count scan (one
`atomicAdd` of the level total), so levels divide the shared arena without a
CPU readback. The write pass uses `level_base + local_offset`.

The second fold is cheap relative to the bake: the top level is dominated by
one distance test per edit, and refinement levels fold a short parent list. It
buys exact offsets, no per-list overflow, and one capacity check per level (the
scan total against the arena's remaining space) before that level's write pass.
A failure aborts the transaction before publication, so a partial arena is
never rendered.

Capacity is `Σ refs` over all candidates, both lists included. The 35k
candidate case is about 17 MB at a 64-ref average; the existing 16 MB
`STREAM_REFS` arena is *not* enough at the sprint worst case, so size the
classifier's arena at 8M words. Block levels hold the occupancy list for their
children as well as the active list; cells hold only the active list. If the
scan total exceeds the arena, the transaction fails loudly before the write
pass; there is no silent truncation.

The refs are ascending by construction because each write pass folds the parent
list in order. Candidates rejected in the count pass write no refs and are not
scanned into offsets.

### 4.5 Job buffer (GPU-written)

```rust
struct BakeJob {
    slot: u32,
    cell: u32,
    ref_first: u32,   // ref index into the arena
    ref_count: u32,
}
struct LevelJobs {
    job_start: u32,   // global ordinal of this level's first job
    job_count: u32,
}
// global header: [job_count, overflow, used_slots, bad_edit]
// level table:   [LevelJobs; 9]
```

The existing `bake_cells` buffer becomes this format under a new mode. The bake
shader already reads `[slot, cell, first, count]` per job; the only change is
that it reads `job_start`/`job_count` from the level table instead of
`bake_info.z`, and the workgroup id maps to `job_start + wid`. `slot` is the
run-table lookup of the compact ordinal, so slot assignment is deterministic
and needs no atomic; see §5.1.

The CPU knows each level's candidate range (the array is level-major), so the
compact pass stamps `LevelJobs` from the scan: a level's `job_start` is the
scan value at its first candidate and its `job_count` is the difference to the
next level's start.

The job buffer is sized to the transaction's candidate cap (65,536 entries =
1 MB), not to the old 8,192-job streaming chunk. The transaction bakes in one
dispatch per level and one copy pass over the run set, all in the same
submission; a candidate set larger than the cap is chunked before
classification, with the same run-set mechanism per chunk. Each level's bake
dispatch uses its `LevelJobs` range, so the per-level jobs need not start at
ordinal zero.

### 4.6 Summary buffer (GPU → CPU, deferred)

```rust
struct ClassifySummary {
    job_count: u32,
    used_slots: u32,      // == job_count; separate for the allocator ledger
    overflow: u32,        // 1 = arena, run set, or internal overflow
    bad_edit: u32,        // != u32::MAX names an edit with no interval rule
}
```

16 B per transaction, mapped asynchronously after submission. It is the only
scalar readback, and publication does not block on it: the CPU can publish the
maps on the fence and reconcile the slot ledger when the map completes.

### 4.7 Memory

| Buffer | 1,503 edits | 10k edits |
|---|---:|---:|
| Edit table | 96 KB | 640 KB |
| Candidate cells (35k worst case) | 560 KB | 560 KB |
| Block/cell records | ~1 MB | ~1 MB |
| Ref arena | 17–32 MB | 32–64 MB |
| Jobs (65,536 cap) | 1 MB | 1 MB |
| Summary | 32 B | 32 B |
| **New total** | **< 35 MB** | **< 70 MB** |

The atlas, staging mirror, corpus, and trace resources are unchanged. The
existing 1.5 GB acceleration budget absorbs this easily.

---

## 5. Slots, copies, and publication

This is where "no CPU round trip" is usually lost. A compute pass can decide
that brick 912 is occupied, but the atlas needs a slot number, and
`copy_buffer_to_texture` is encoded on the CPU. The design solves both with one
structural choice: **a transaction's slots are a small set of contiguous
runs, known before classification.**

### 5.1 Run-set reservation

A single contiguous run of 35k slots is not something a 40 %-occupied atlas can
promise. Add `SlotAllocator::reserve_runs(count, max_runs) -> Option<RunSet>`:
scan the 262,144 slot states, take maximal free runs until their sum covers
`count`, and mark the taken prefix in use. A `RunSet` is at most `max_runs`
(say 8) `(base, len)` pairs. The allocator keeps one state byte per slot today;
the scan is 256 KB and needs no new structure. The existing retire delay is
preserved: a retired slot is not free until its epoch elapses, so a run never
includes a slot the tracer may still sample.

The run table is uploaded with the candidate buffer. Ordinals are global across
levels (level-major candidates), so the same lookup gives every level a
disjoint slot range without per-level bases. The GPU maps an ordinal to a slot
by walking the table:

```wgsl
var o = ordinal;
for (var r = 0u; r < run_count; r++) {
    if (o < runs[r].len) { return runs[r].base + o; }
    o -= runs[r].len;
}
```

With eight runs that is a handful of compares, and the assignment is still
deterministic. The used prefix fills runs in table order, so the CPU can later
compute each run's usage from `job_count` alone.

`count` is the number of candidate cells, the worst-case occupancy. At 847
candidates the set is 847 slots (434 KB of atlas); at 35k it is 35k slots
(18 MB), and only the occupied subset is baked. The unused tails are copied
harmlessly (§5.2) and released when the summary reports `used_slots`. Bound the
number of in-flight reserved run sets (one or two frames) so a delayed summary
cannot pin the atlas; the retire epoch already bounds the published side.

If the free runs cannot cover `count`, the transaction fails with the same
diagnostic policy as atlas exhaustion: drop a level, evict, enlarge the atlas,
or fail the build. It does not silently fall back to a per-brick path.

### 5.2 Run-set atlas copy

The staging buffer is a full 512³ mirror laid out in slot tiles
([`copy_bricks`](../crates/sdf-gpu/src/clipmap.rs#L2148)). A contiguous slot run
maps to contiguous 8-texel-wide strips:

```text
slot s  -> tile (s % 64, (s / 64) % 64, s / 4096)
a run of k slots -> one copy per contiguous x-segment,
                    i.e. about ceil(k / 64) copies plus row wraps
```

The copies are issued per run segment; the extra cost over one run is at most
one segment per run:

| Reserved slots | Runs | Row-run copies (worst case) |
|---:|---:|---:|
| 847 | 1–8 | ~20–27 |
| 8,192 | 1–8 | ~128–135 |
| 35,000 | 1–8 | ~550–557 |

The CPU knows every run base and length at encode time, so the copies are
encoded without reading a per-brick list. Copying unused tails is safe: they
have no bake, so their stale staging tile lands in an atlas tile that no
pending map references. The alternative — a per-brick slot list — would need a
readback and 35k copy calls per sprint frame; that is the design this replaces.

The current per-brick copy path stays for the CPU fallback and the pruned-tape
oracle.

### 5.3 Pointer grids

The classifier's compact pass writes the pending level map directly:

- occupied candidate: `map[cell] = slot`
- rejected candidate: `map[cell] = EMPTY_SLOT`

The CPU prepares the pending map exactly as today (the recenter remap and the
unchanged cells), and the GPU overwrites only the dirty cells. The compact pass
also updates the 4³ occupancy summary for the dirty blocks (set on occupied;
a stale set bit is conservative and safe, a cleared bit must be proven empty).
On publication the renderer swaps the pending map buffer; the tracer never sees
a partially written map because it still reads the published one.

This also means a brick that becomes empty clears its pointer entry in the same
pass that rejects it. There is no separate "delete" path to get wrong.

### 5.4 Publication and retirement

The CPU remains the publication authority:

1. Encode P1–P6 into one command buffer (the bake and copies are part of it).
2. Submit.
3. On the submission fence, publish: swap origins/maps, commit the reserved
   runs, retire the published slots of every dirty cell, advance the epoch.
4. When the summary map completes, reconcile `used_slots` (free each run's
   unused tail) and record counters.

Retirement needs no GPU information: for every dirty cell, if the *published*
map had a slot, that slot is retired when the pending map replaces it. The CPU
already owns the published map and the dirty set. The GPU's new slot is
irrelevant to the retirement decision.

The deferred readbacks are the honest caveat to "no CPU round trip":

- **used-slot count and flags**: 16 B total, consumed after publication,
  affects only the allocator ledger;
- **published bounds**: the classifier's `occ_acc` per baked slot (written
  GPU-side, read with the summary), used by the next revision's reuse proof and
  by the bake-value oracle harness;
- **residency table**: the compact `(slot, cell)` job list, used to refresh the
  CPU's world-cell → slot map that recenter reuse and `slot_interval` consult.
  The job list is already the compact result; reading it back is 16 B per baked
  brick (13 KB at 847 bricks, 560 KB at 35k), and it happens after the fence.

None of these is on the encode path, and none can stall a frame. If they later
dominate, the reuse proof and the world-keyed residency table move to the GPU
and the CPU stops reading them at all.

### 5.5 Failure modes

| Failure | Detection | Behaviour |
|---|---|---|
| Ref arena exhausted | Level scan total vs remaining arena, before that level's write pass | Set `overflow`, fail transaction with level, fall back to CPU for this transaction |
| Run set cannot cover the candidates | `reserve_runs` returns `None` | Existing atlas-full policy; no partial publication |
| Run set exhausted by classifiers | `lookup_run` returns `INVALID_SLOT` | Set `overflow`; no map write for the tail |
| Device timeout / huge transaction | Chunking by candidate count | Split across transactions as today; publish per chunk |

---

## 6. Integration

### 6.1 New and changed code

| Where | Change |
|---|---|
| `crates/sdf-core/src/classify.rs` (new) | CPU reference classifier: fold a block/cell over the ordered list with `f64` intervals, return `acc` + active ids + occupancy. Shares `undominated_interval`/`fold_interval` with the bake (make them `pub(crate)` or expose a small fold-step API). |
| `crates/sdf-core/src/atlas.rs` | `reserve_runs(count, max_runs)` and `commit_runs(&RunSet, used)` |
| `crates/sdf-gpu/src/classify.rs` (new) | Pipelines, bind groups, candidate upload, pass encoding, summary mapping |
| `crates/sdf-gpu/src/classify.wgsl` (new) | Coarse/refine/cell/compact passes |
| `crates/sdf-gpu/src/tape_interval.wgsl` (new) | Interval interpreter over the existing instruction stream |
| `crates/sdf-gpu/src/clipmap_bake.wgsl` | New mode 4: read `LevelJobs` instead of `bake_info.z`, take `[slot, cell, first, count]` from the GPU job buffer |
| `crates/sdf-gpu/src/clipmap.rs` | `stream_step` gains a classifier branch; pending map buffers become GPU-writable; copy encoding switches to the run path; publication consumes the fence |
| `crates/sdf-core/src/clipmap_stream.rs` | A `PlanRequest`/`PlanResult` seam so the stream can delegate a transaction without owning GPU code; the GPU backend is supplied by the renderer |

The stream deliberately stays GPU-free. The seam is a request struct (dirty
boxes, target revision, per-level descriptors, reserved run set) and a completion
token; the renderer fills in the GPU commands. That keeps the existing
recenter-equivalence and publication tests meaningful.

### 6.2 Configuration

| Env | Values | Meaning |
|---|---|---|
| `SDF_GPU_CLASSIFY` | `off` (default until the gate), `on`, `shadow` | `shadow` runs CPU and GPU and compares without publishing the GPU result |
| `SDF_GPU_CLASSIFY_DEBUG` | `0`, `1` | Copy back per-cell occupancy/ref counts for tests and the anomaly report |
| `SDF_GPU_CLASSIFY_CAP` | integer | Candidate cap per submission; overflow chunks the transaction |

### 6.3 What stays on the CPU, and why

| CPU work | Why it stays in v1 | When to move |
|---|---|---|
| Dirty-box projection | Cheap, level-aligned, and it is the transaction's semantic input | Never (it is the edit's definition) |
| Revision scope and proof | Policy, not arithmetic; already per dirty brick | Phase D, if the bounds readback shows up |
| Reuse (`REUSE` disposition) | Needs the published bounds; a per-dirty-brick test | Phase D |
| Field bounds (27-probe) | Replaced by the classifier's `occ_acc`; no CPU pass | Removed in Phase C |
| Coincident-lattice alias copy | Disabled in the GPU path in v1: needs another level's GPU-assigned slot; fallback cells bake redundantly | Phase C/D, as a cross-level GPU pass |
| Publication, retirement, epoch | Correctness boundary; no per-brick decisions | Not in scope |
| Traversal tree nodes (if enabled) | Need tight per-brick AABBs; the product path uses DDA, not the tree | Separate tree work |
| Selective-detail patches | Separate planner and dirty set; small enough to leave alone | After the main path passes |
| Corpus packing (tapes) | Revision-scoped, cached, 1.3 ms measured | Separate work |

### 6.4 Portability

Every construct is WebGPU core: compute passes, storage buffers, atomics,
`copy_buffer_to_texture`, and bit-level float manipulation. The classifier
needs no `f64`, no subgroups, no indirect dispatch, and no `r8unorm` storage
texture. Each classify/compact pipeline stays within the eight-storage-buffer
baseline; the scratch buffers are reused across passes, and the bake's binding
layout is unchanged. Backends may differ in `f32` results, but directed rounding keeps
the classification sound on any of them; only the waste ratio varies. This
keeps the native Metal path and the compile-only WebGPU guardrail on the same
source.

---

## 7. Correctness plan

The classifier is only useful if its conservatism is measured, not assumed.

### 7.1 Invariant tests

1. **No false negatives (CPU vs GPU).** On a suite of scenes and random
   candidate cells, assert `cpu_occupied ⇒ gpu_occupied` and
   `cpu_active ⊆ gpu_active` (as sets, after mapping the GPU's candidate-indexed
   refs back to ids). The active comparison uses the same `prune_domain` box as
   the CPU. Run over the golden scenes plus a large-world sample at multiple
   levels.
2. **Exact agreement where arithmetic allows.** On compact scenes whose
   coordinates keep `f64` and `f32` intervals well separated, assert equality
   of occupancy and active lists. This catches a wrong opcode, not a rounding
   difference.
3. **Two-box separation.** Assert that an edit dropped by the exact-box fold but
   retained by the expanded-box fold appears in the active list and not in the
   occupancy decision; this is the regression test for collapsing the two boxes
   into one.
4. **Permutation / block-shape invariance.** Classifying a cell directly and
   classifying it through `8³ → 2³ → 1³` must return the same occupancy; the
   cell's active list may be a subset of the block's, never the reverse.
5. **Order.** Every active list is strictly ascending; the GPU bake equals the
   CPU fold with the same list.
6. **Determinism.** Re-running the same transaction with the same revision,
   candidate order, and run set produces identical atlas bytes and identical
   slot numbers: slots come from a deterministic compact-ordinal run-table
   lookup, and the ordinal comes from the candidate-order scan rather than an
   atomic race.
7. **Directed-rounding stress.** Construct scenes with large offsets (level 8
   coordinates), thin shells, tangent spheres, and smooth blends; run a dense
   candidate sweep and assert no false negative against the `f64` reference.

### 7.2 End-to-end tests

- **Bake-value oracle.** For every dirty brick, compare decoded R8 samples to
  the teacher at the same world positions, as PLAN §9.5 requires. Run with
  `SDF_GPU_CLASSIFY=on` and compare against the CPU-planned build at the same
  revision; the decoded fields must agree within R8 quantization, and every
  surface brick the CPU planned must be covered.
- **Streaming equivalence.** Existing
  `a_recenter_reuses_bricks_and_matches_a_fresh_stack` and
  `gpu_streaming_recenter_matches_a_fresh_stack_and_reuses_slots` run with the
  GPU classifier; a recentered stack must match a fresh plan (IoU / depth), not
  merely look plausible.
- **No holes at sprint.** The far-camera and flythrough no-holes gates at the
  32 m/s route; a false negative in the classifier shows up as a coherent hole,
  which is exactly what these gates are built to catch.
- **Atlas and allocator.** A transaction that exhausts the run set or the
  atlas fails loudly, retries correctly, and never publishes a partial map.
- **Shadow mode soak.** Ten minutes of moving camera plus brush edits with
  `shadow`, asserting zero occupancy disagreements that are not GPU-superset,
  and a recorded waste ratio.

### 7.3 What "pass" means for the classifier

| Metric | Gate |
|---|---|
| False negatives (CPU occupied, GPU empty) | 0 across all suites and the shadow soak |
| Lost active edits (in CPU list, not GPU) | 0 |
| Extra candidates vs CPU | ≤ 5 % of dirty cells on the large world (the wasted-bake budget) |
| Classifier GPU time, 847-cell edit | ≤ 0.5 ms |
| Classifier GPU time, 35k-cell camera step | ≤ 3 ms |
| Atlas bytes written per transaction | ≤ 1.1× the CPU-planned bricks |

§13.4 records the measured status of these rows: correctness rows pass; the
timing rows are bounded, not yet measured as GPU time.

---

## 8. Performance model and the sprint question

### 8.1 Why the hierarchy is cheap

Per block of size `S` bricks, the fold costs `N` distance tests at the top and
`|A_parent|` interval evaluations below. With 1,503 edits and a full 64³ level:

| Level of the hierarchy | Invocations | Work per invocation | Total edit-touches |
|---|---:|---:|---:|
| 8³ blocks | 512 | 1,503 distance tests | 769k |
| 2³ blocks | up to 32,768, only under survived parents | 20–60 folds | 0.6–2M |
| 1³ bricks | up to 262,144, only under survived parents | 5–15 folds | 1–3M |

Each level runs its fold twice (count, then write), so double the table's
arithmetic. That is still a few tenths of a millisecond to low milliseconds on
an M4 Pro class GPU before memory effects, because most refinements are never
reached. The gate is measured, not inferred. For an
edit-shaped transaction (847 cells) there are only a handful of 8³ blocks, so
the classifier should be dominated by dispatch latency, not work.

At 10k edits the top level is 512 × 10k = 5.1M distance tests for a full
level, which is still in the low-millisecond range; the block cache in §12 is
how that would be amortized across revisions if it shows up.

The estimate is conservative on the top level: 512 blocks × 1,503 edits is the
worst case for one level, and a transaction touches the dirty boxes rather than
all 512 blocks. The second (active) fold only runs for blocks that survive
occupancy, so it adds work roughly in proportion to the surface, not the grid.
The measured gate is in §7.3.

### 8.2 The 32 m/s arithmetic

At 60 Hz, 32 m/s is **0.533 m/frame**, or **2.13 level-0 bricks**
(0.25 m). Each level shifts when the focus crosses one of its bricks, so a
worst-case diagonal step enters roughly:

```text
per level L: 2 axes × (2.13 / 2^L) × 64² cells
sum over 9 levels ≈ 17k cells (axis-aligned) to 35k (diagonal)
```

The old path pays the CPU planning cost for that band — the measured
0.25 m recenter was 11–15 ms of planning plus 5.7–6.3 ms of GPU work
([PERF](../PERF.md)). One 0.25 m step already costs roughly a frame
(17–21 ms), so needing one per frame cannot hold 15 m/s, let alone 32. The GPU
classifier removes the 11–15 ms term and the worker handshake; the remaining
terms are:

| Term | Measured today | 32 m/s implication |
|---|---|---|
| Classify | CPU 11–15 ms per 0.25 m recenter | ≤ 3 ms GPU for 35k cells |
| Bake | GPU 5.7–6.3 ms per recenter; 84 % in levels 7–9 | Scales with occupied cells, not candidates; coarse levels dominate |
| Atlas copies | ~3.6 ms GPU across the nine levels (per-level table in the findings) | ~550 row-run copies worst case; < 1 ms CPU encode |
| Map publication | Whole 64³ level uploads, 1 MiB/level | Still the largest CPU-side term; needs dirty rows or GPU-side maps |
| Trace | 10.2 ms p50 at 720p, 20.2 ms at 1080p | Unchanged |

Scaling the 0.25 m bake and copy figures by the 2.13-brick step gives roughly
20–25 ms per frame before planning is even considered. That is the wall the
classifier does not remove.

The honest conclusion:

- **Classification is necessary but not sufficient.** At 32 m/s the bake of the
  entering band and the pointer-map publication can still exceed a frame even
  with planning at zero. The design removes the term that currently serialises
  plan and bake, and it removes the per-brick copy list that would otherwise
  force a readback at sprint rates. The sprint gate then measures the whole
  pipeline.
- **720p sprinting is the plausible first target**, with a coarse fallback and
  bounded lag; 1080p sprinting also needs the trace and publication work
  already listed as P0 in the
  [interactive-world plan](interactive-world-performance-plan.md#2-findings-in-the-current-runtime).
- **The claim to accept or reject is latency, not throughput**: can a camera
  step be encoded and submitted in the same frame it is decided, with the
  previous stack still rendering? If yes, the scheduler can batch larger steps
  and stop paying the plan→publish handshake per small step.

### 8.3 Where the next wall is

If the classifier lands and the sprint gate still fails, the measured order is:

1. **Coarse-level bake.** 54 bricks on level 8/fallback cost 34 ms in the
   Add Sphere case. Options: better coarse active lists, ancestor reuse,
   computing the fallback as an alias of the coarsest moving level, or a
   cheaper coarse representation.
2. **Map publication.** A dirty level uploads its whole 1 MiB pointer grid.
   Dirty rows/blocks and GPU-side maps are the obvious fixes.
3. **Revision admission.** One in-flight revision and a completion barrier per
   transaction; the 2026-11-23 trace shows the transaction occupying about
   three display frames even when planning is 0.02 ms.

The classifier is designed to make (1) and (2) measurable in isolation rather
than hidden behind a 193 ms worker.

---

## 9. Risks

| Risk | Likelihood | Impact | Mitigation | Detection |
|---|---|---|---|---|
| `f32` rounding causes a false negative | Low if directed rounding is used, medium if shortcuts creep in | Holes in the surface | `next_up`/`next_down` on every inexact op; outward box conversion; CPU shadow mode | No-false-negative sweep + sprint no-holes gate |
| Superset waste bakes too many bricks | Medium | Bake time regresses | Measure waste ratio; tighten the block hierarchy; fall back to the `f64` CPU plan for outlier scenes | Waste-ratio gate (§7.3) |
| Flat-list interval is looser than the scene tree on nested CSG | Medium | More candidate bricks on complex scenes | Measure per scene; keep the CPU planner for a scene whose waste exceeds the gate | Per-scene waste report |
| `occ_acc` bounds are looser than the 27-probe bounds | Medium | More bricks rebaked instead of reused | Compare reuse rate on the brush routes; if it regresses, keep the CPU probe or add a GPU probe pass | Reuse/pubs A-B against `SDF_GPU_CLASSIFY=off` |
| Losing the coincident-lattice alias | High (it is on by default) | ~34 ms of duplicate fallback bake returns | Measure the fallback share; restore with a cross-level GPU copy pass before the sprint gate | Bake-time A-B with `SDF_EDIT_ALIAS` |
| Fragmented atlas cannot supply enough runs | Medium at high occupancy | Transaction fails | Run-set reservation (up to 8 runs) + existing atlas policy; defragment/evict later | Allocator tests with fragmented pools |
| Ref arena too small on a dense edited patch | Low | Transaction fails | Size from the count scan; a retry can allocate a larger arena; the failure is caught before any write | 10k-edit dense-patch test |
| Atlas copy of unused tail costs bandwidth | Low | ~18 MB/frame at sprint worst case | Reserve a tighter run set sized to expected occupancy and retry on overflow; or accept the tail copy | GPU timestamp on the copy span |
| `r8unorm` storage-texture support changes the plan | Low | Would remove copies entirely | Capability-gate a tier-2 direct-write path; keep staging as the baseline | Adapter feature check |
| GPU work starves the trace | Medium | Frame p95 regresses | Budget the classify/bake work per frame; coarse-first scheduling; no per-frame full-band rebake | Frame trace with `SDF_GPU_TIMESTAMPS=1` |
| Terrain interval assumption is wrong | Very low (inherited) | Over/under-culling near terrain | Same formula as CPU; lint check; terrain probes in the oracle suite | Terrain no-holes tests |
| Debuggability drops | Medium | A hole is hard to localise | `shadow` mode with per-cell readback, candidate/cell counters, per-pass GPU timestamps | Anomaly report in the harness |

---

## 10. Phasing

Each phase has a gate; nothing is default-on until the gate passes.

### Phase A — CPU reference and cost model (1 week)

- `sdf-core::classify`: block/cell fold with `f64` intervals, exposed for
  tests.
- Property tests for the parent-superset lemma and no-false-negative behaviour.
- A model check of the per-level work counts against the measured 847/35k
  cases.
- **Gate:** the reference agrees with the existing `CellPlanner` occupancy and
  `active_edits_with` on all golden scenes (superset allowed), and the modelled
  work is within the §7.3 budget.

### Phase B — GPU classifier, CPU slots/copies (2 weeks)

- Implement `classify.wgsl` and the interval interpreter.
- Upload candidates and edits; produce `CellOut` + jobs.
- Keep the existing CPU slot allocation and per-brick copies; read back the
  compact job list for the bake and copies (a deliberate temporary round trip).
- Run `shadow` against the CPU on the large world and the animation routes.
- **Gate:** zero false negatives; bake bytes within R8 quantization of the CPU
  plan; classifier ≤ 0.5 ms for the 847-cell edit; no frame regression when
  disabled.

### Phase C — Slots, maps, and copies without a round trip (2 weeks)

- `reserve_runs`/`commit_runs`; deterministic ordinal slot assignment.
- GPU map writes; row-run copy encoding.
- Fence-based publication; deferred summary readback.
- Remove the job-list readback from the encode path; the only remaining
  transfer is the deferred result table for residency and bounds.
- **Gate:** the isolated edit's stamp→present drops by ≥ 40 % versus the Phase B
  baseline; the copy encode stays under 1 ms at 8k bricks; allocator stress and
  publication tests green.

### Phase D — Camera path and reuse (2–3 weeks)

- Candidate generation for entering slabs/ownership shells at sprint scale.
- Move the reuse proof to the GPU (needs published bounds) or keep and measure.
- Base/block cache for repeated cells, if the measurements justify it.
- **Gate:** 8 m/s and 32 m/s routes publish continuously with bounded lag and no
  holes; p95 frame within the §8 budget; shadow soak clean.

### Phase E — Sprint acceptance (1–2 weeks)

- 32 m/s straight, strafe, stop/start, 180° turn, and brush-while-sprinting.
- Compare with `SDF_GPU_CLASSIFY=off` on the same routes.
- Publish the measurement in PERF.md and update the decision table.
- **Gate:** the sprint and recovery criteria in the
  [interactive-world plan](interactive-world-performance-plan.md#5-acceptance-gates),
  or a documented reduced-scope result (for example 720p) with the measured
  limiter.

---

## 11. Rejected alternatives

| Alternative | Why not |
|---|---|
| **Move only the occupancy descent to the GPU, keep CPU active lists** | Removes 117 of 193 ms but leaves the 12 ms active-list pass, the 16.6 ms field bounds, and the plan→bake handshake. It does not meet the latency claim. |
| **Port the interned scene tree (`Planner::prune`) to the GPU** | Large stateful port (hash-consing, arena growth, prune cache) for a predicate the ordered-list fold already answers. The ordered list is the product representation. |
| **GPU BVH traversal per cell, then sort hits** | The BVH answers "which boxes overlap", which is unsound for smooth blends, and the sorted result still needs the dominance fold. The linear block fold is simpler and the hierarchy supplies the pruning. |
| **Compute indirect dispatch for every pass** | Available but unnecessary: an upper-bound dispatch plus an early-out avoids a readback and is portable. Use indirect dispatch only if profiling shows the wasted lanes matter. |
| **Per-brick copy list read back for atlas copies** | 35k copies per sprint frame and a mandatory round trip; the run set removes both. |
| **`r8unorm` as a storage texture** | Not portable in WebGPU core; the atlas would need `rgba8` or `r32uint` (4× memory). Keep staging; revisit if a write-only `r8unorm` feature is available on the target. |
| **GPU free-list with epoch-tagged reuse** | Correct but much more state; the CPU-reserved run set gives the copy property we need with a tiny allocator change. Revisit only if fragmentation blocks publication. |
| **Classify every cell of a level, no hierarchy** | 262k × 1,503 = 394M distance tests per level, per transaction. The hierarchy is what makes the sprint band affordable. |

---

## 12. Open questions

1. **Block sizes.** `8³ → 2³ → 1³` is chosen for alignment with the brick grid
   and two refinement steps. Is `16³ → 4³ → 1³` better at 1,503 edits? The
   model says the top level dominates; measure both.
2. **Ref arena size.** It is now exact from the count scan, but the arena
   allocation is a per-transaction guess. Measure the 10k-edit dense-patch
   worst case and size the persistent arena from it.
3. **Run-set size.** Reserving all candidates is simple but copies up to 4×
   the used tiles. Is a tighter reservation plus a one-retry overflow policy
   better at sprint rates?
4. **Reuse proof placement.** The next revision needs published bounds. If the
   readback is cheap, leave the proof on the CPU (simpler, already tested). If
   not, the proof is a per-brick GPU test over the published meta buffer.
5. **Base/block cache.** The hierarchy makes a cache less valuable than it was
   for the CPU planner, but repeated brush revisions revisit the same blocks.
   Measure before adding GPU hash-table complexity.
6. **Camera candidate generation.** The CPU enumerates entering cells today;
   at 35k cells that is a few tenths of a millisecond, but moving the box
   expansion to the GPU would remove it and let the classifier work from slab
   descriptors. Measure before adding the extra pass.
7. **Terrain interval.** Keep the CPU's measured-Lipschitz probe, or keep
   terrain edits uncullable and rely on the host-box bound? The former is
   tighter and already product code; document the assumption either way.

---

## 13. Implementation notes

### 13.1 What landed

| Plan item | Where |
|---|---|
| CPU reference classifier, two boxes, `8³ → 2³ → 1³`, work counts | [`crates/sdf-core/src/classify.rs`](../crates/sdf-core/src/classify.rs) |
| Run-set reservation and commit | [`SlotAllocator::reserve_runs` / `commit_runs`](../crates/sdf-core/src/atlas.rs) |
| Interval interpreter over the existing instruction stream | [`tape_interval.wgsl`](../crates/sdf-gpu/src/tape_interval.wgsl) |
| Coarse / refinement / brick passes (P1–P3) | [`classify.wgsl`](../crates/sdf-gpu/src/classify.wgsl) |
| Deterministic scans, compact pass, level headers | [`classify_scan.wgsl`](../crates/sdf-gpu/src/classify_scan.wgsl), [`classify_compact.wgsl`](../crates/sdf-gpu/src/classify_compact.wgsl), [`classify_levels.wgsl`](../crates/sdf-gpu/src/classify_levels.wgsl) |
| Host pipelines, uploads, pass encoding, deferred readback | [`crates/sdf-gpu/src/classify.rs`](../crates/sdf-gpu/src/classify.rs) |
| Bake mode 4 (GPU jobs + GPU refs) | [`clipmap_bake.wgsl`](../crates/sdf-gpu/src/clipmap_bake.wgsl) `gpu_main`, plus the mode-4 pipeline and bind groups in [`clipmap.rs`](../crates/sdf-gpu/src/clipmap.rs) |
| Stream seam (P0 candidates, commit, abort, shadow) | [`ClassifyBatch`, `take_classify_batch`, `commit_classified`](../crates/sdf-core/src/clipmap_stream.rs) |
| Selection: `off` / `on` / `shadow` | `SDF_GPU_CLASSIFY` or `ClipmapRenderer::set_classify_mode` |

The implementation lands Phase A, B, and C together (the Phase B temporary
job-list round trip was skipped), runs the camera path through the same
classifier, and leaves GPU candidate generation, the GPU-side map swap, and the
Phase E sprint acceptance for later.

`on` encodes classify → compact → mode-4 bake → row-run copies into **one**
command buffer. The only readback on the critical path is the compact result
table after the fence (summary, per-candidate occupancy/slot/bounds/ref range);
the CPU still owns dirty-box projection, revision admission, map upload,
publication, and retirement.

### 13.2 Deliberate deviations from this proposal

1. **World-space arithmetic, not level-local.** The bake evaluates each edit's
   tape at world positions; translating only the classifier's AABBs to a level
   frame would be unsound for transforms and terrain. The classifier therefore
   builds world boxes and rounds them outward by one f32 ulp. At level 0 the
   world-coordinate ulp is well below the 5-voxel query margin; the cost is a
   slightly wider enclosure, never a hole.
2. **Scan strategy.** The three scans (coarse, refinement, candidates) each use
   one workgroup with a chunked two-phase exclusive scan, not a decoupled
   look-back. That is deterministic and adequate at the current 65,536-candidate
   cap; the look-back is only needed if the camera case grows.
3. **Map publication.** The compact pass writes a candidate-indexed map patch
   and the job arena on the GPU, but the stream's published grid is still the
   CPU's residency table. The renderer therefore reads the compact table after
   the fence, applies it to `next_cells`, and uploads the pointer maps as
   before. The GPU-side map swap in §8.3 is still the next step; this
   implementation does not claim it.
4. **Occupancy summary.** The 4³ summary is derived CPU-side from the deferred
   patch. The information is the same; a dedicated GPU write is not yet worth a
   pass.
5. **Reuse and coincident-lattice aliasing.** Unchanged from v1: `REUSE` stays on
   the CPU, `COPY` is disabled in the GPU path, and fallback cells bake
   redundantly.
6. **Commit timing.** The reserved run prefix is committed at the fence rather
   than after publication, because the CPU's published grid needs the slots.
   Unused tails are released in the same call.
7. **Run selection.** The cap is 32 runs (the shader walk is a handful of
   compares), and the allocator selects the **largest** free runs first. A
   fragmented atlas otherwise spends the cap on one-slot holes while a large
   never-used tail covers the request. Reservation is still sized to the
   candidate count (open question 3), so a nearly full atlas can refuse a
   transaction whose occupied set would have fit; the existing atlas-full policy
   (retry after an epoch, drop a level, evict, or enlarge) applies.
8. **Diagnostic counters.** Per-drop atomics were removed from the hot fold; the
   summary carries the loud failure flags only.
9. **Portability.** Every new pipeline stays within the eight-storage-buffer
   core baseline (classify exactly 8, mode-4 bake 7), uses no f64, subgroups, or
   indirect dispatch, and keeps the value bake's binding layout unchanged. The
   classifier's private interval register file is at most 1 KiB per thread
   (16-entry fast path for the ~all edits here).

### 13.3 Test coverage

| §7.1 invariant | Test |
|---|---|
| No false negatives vs the planner / true field | `gpu_classification_is_sound_and_deterministic`, `gpu_golden_scenes_have_no_false_negatives` |
| GPU interval encloses the f64 tape interval | `gpu_interval_interpreter_matches_the_cpu_tape` (golden scenes + terrain) |
| Two-box separation | `the_two_boxes_select_different_edit_sets` (CPU), `gpu_two_boxes_keep_an_edit_the_exact_box_drops` (GPU) |
| Order / determinism | `gpu_classification_is_sound_and_deterministic` (ascending refs, repeat runs) |
| Loud failure | `gpu_classifier_fails_loudly_when_the_run_set_is_short` |
| End-to-end bake-value oracle | `gpu_classifier_publishes_dirty_bricks_that_match_the_field` |
| Streaming equivalence | `gpu_classifier_recenter_matches_a_fresh_stack` |
| Shadow agreement | `gpu_classifier_shadow_agrees_with_the_cpu_plan` |

The timing gate is `classifier_gate_timings` (ignored by default).

### 13.4 Measurements

Measured on an M4 Pro with wgpu 25 and the 1,503-edit large world:

| Case | Candidates | Median wall time |
|---|---:|---:|
| Edit-shaped transaction | 847 | 9.9–11.4 ms |
| Camera-shaped transaction | 35,000 | 15.7–17.3 ms |

These are **wall-clock upper bounds** around encode + submit + fence; they
include command-buffer submission and the fence, not just kernel time. An empty
submission costs about 2 ms here, and the transaction's ~13 dispatches dominate
the remaining fixed cost (1 candidate and 847 candidates measure within 2 ms of
each other). The hierarchical pruning itself works: the 847-cell case evaluated
1,698 tape intervals and took 54k distance fast-path drops, i.e. it is not
folding the full list per brick.

So the §7.3 GPU-time targets (0.5 ms / 3 ms) are **not yet demonstrated** on
this backend: they need on-device timestamps to separate kernel time from
submission overhead, and probably fewer dispatch boundaries. What is
demonstrated end-to-end is the latency claim's precondition: a 31k-candidate
camera recenter encodes, classifies, bakes, copies, and publishes in a single
`stream_step`, and the published stack matches a fresh build.

### 13.5 Remaining work

- Phase E: the sprint routes (32 m/s straight, strafe, stop/start, 180° turn,
  brush-while-sprinting) against `SDF_GPU_CLASSIFY=off`, on real hardware.
- Classifier GPU timestamps (`SDF_GPU_TIMESTAMPS`-style) to turn §13.4 into
  kernel measurements.
- GPU-side pointer-map swap, the 4³ occupancy write, the cross-level alias
  copy, GPU camera candidate generation, and chunking beyond 65,536 candidates.
- The shadow soak over minutes of motion plus brush edits (the compiled tests
  cover a single edit transaction).

### 13.6 FBM sprint comparison on the regular path

Two native Metal runs per classifier mode used the seed-0 `fbm_world`, four
regional levels, a 1280×720 trace, hard shadows, and GPU timestamps. The
viewer advanced 0.533 m per moving redraw for 120 frames, then turned and
held. World pages and LOD fade were disabled. These are p95 ranges across
the two runs during motion, excluding the first six redraws.

| Measurement | CPU planner | GPU classifier |
| --- | ---: | ---: |
| Redraw interval | 25.9–28.0 ms | 25.5 ms |
| GPU trace pass | 24.6–26.0 ms | 23.9–24.6 ms |
| Host streaming step | 7.3–7.5 ms | 2.6–2.8 ms |
| Classifier submission to host readback observation | — | 48.5–48.6 ms |

In the 320×180 `fbm_world_coverage -- sprint-return` diagnostic, both modes
used coarse coverage for every reference L0/L1 pixel at the first sprint
endpoint. The GPU path resolved those near pixels sooner during the first
stop. The CPU path covered more near pixels immediately after reversing
and during the final stop. Both settled to their fresh-build controls on
their published lattices without missing hits. The coverage diagnostic is
serial and its checkpoints measure frames, separate from native pacing.

A single unshadowed CPU control gave 21.3 ms redraw p95 and 17.8 ms GPU
trace p95. The CPU planner remains the default. Further changes should be
judged on the shadowed native trace and visible recovery on matched routes.
The trace pass already exceeds the 16.7 ms frame budget by itself, so its
cost is the next performance target. The world-page and fade prototypes
remain opt-in. [Prototype coverage and pacing results](clipmap-streaming.md#world-page-sprint-and-teleport-prototype)

## Appendix A — Classify shader skeleton

Pseudocode; the loop below is the heart of every level of the hierarchy. Only
the block size, the parent-ref range, and the output record differ.

```wgsl
fn classify_box(
    occ_box: Aabb,        // exact block AABB
    act_box: Aabb,        // occ_box expanded by PRUNE_MARGIN_H * h
    occ_refs: ParentList, // parent occupancy list (full list at the top)
    act_refs: ParentList, // parent active list (full list at the top)
    out_refs: Ptr<u32>,
) -> BoxResult {
    // 1. Occupancy: exact box, exact-box intervals.
    var occ_acc = Interval(INF, INF);
    for (var i = 0u; i < occ_refs.count; i++) {
        let id = occ_refs[i * 2u];
        let e = edits[id];
        let dist = aabb_distance(e.aabb_min, e.aabb_max, occ_box);
        if (edit_can_be_dropped(e, occ_acc, dist)) { continue; }
        let iv = eval_edit_interval(e, occ_box);
        if (edit_is_inert(e, occ_acc, iv)) { continue; }
        occ_acc = fold_interval(occ_acc, e.op, iv);
    }
    let occupies = interval_touches_zero(occ_acc, h);
    if (!occupies) { return BoxResult::empty(); }

    // 2. Active list: expanded box, expanded-box intervals. Only reached by
    //    blocks that can contain a surface.
    var act_acc = Interval(INF, INF);
    var count = 0u;
    for (var i = 0u; i < act_refs.count; i++) {
        let id = act_refs[i * 2u];
        let e = edits[id];
        let dist = aabb_distance(e.aabb_min, e.aabb_max, act_box);
        if (edit_can_be_dropped(e, act_acc, dist)) { continue; }
        let iv = eval_edit_interval(e, act_box);
        if (edit_is_inert(e, act_acc, iv)) { continue; }

        out_refs[count * 2u] = id;
        out_refs[count * 2u + 1u] = e.opk;
        count++;
        act_acc = fold_interval(act_acc, e.op, iv);
    }

    return BoxResult(occ_acc, act_acc, count, occupies);  // count == the count pass's length
}
```

Notes:

- The two `ParentList`s are the candidate-indexed regions of the parent level;
  the top level passes the full ordered edit table through the same interface
  (a synthetic ref array of `0..N`).
- `interval_touches_zero` is `occ_acc.lo <= margin && occ_acc.hi >= -margin`
  with `margin = h * 1e-3` (plus the one-ulp box inflation).
- The distance fast path is the same `undominated_interval` budget; the tape
  interval is only evaluated for edits that pass it. This is why the top level
  is cheap even at 1,503 edits.
- The active fold re-scans the parent active list rather than reusing
  `occ_acc`; a dropped edit was proven inert only on the exact box, not on the
  expanded one.
- The sketch is the write pass; the count pass runs the same loops and records
  lengths and survivals, and the scan turns those lengths into `ref_first`
  offsets.

## Appendix B — Compact pass sketch

```wgsl
@compute @workgroup_size(256)
fn compact_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.candidate_count) { return; }
    let cell = cells[i];

    // `ordinals[i]` is the exclusive scan of the occupied flags, written by the
    // separate scan pass; the compact pass itself is a pure map. The scan also
    // writes `job_count`, so no atomic is needed here.
    if (cell.occupied == 0u) {
        map[cell.cell] = EMPTY_SLOT;
        return;
    }

    let slot = lookup_run(ordinals[i]);   // walk params.runs; INVALID on overflow
    if (slot == INVALID_SLOT) {
        atomicStore(&params.overflow, 1u);
        return;
    }

    jobs[ordinals[i]] = BakeJob(slot, cell.cell, cell.ref_first, cell.ref_count);
    map[cell.cell] = slot;
}
```

The scan is split out so the compact pass is a pure map. For the edit-sized
case one workgroup does both; the camera case uses a two-level scan.

The run lookup is the only extra indirection:

```wgsl
fn lookup_run(ordinal: u32) -> u32 {
    var o = ordinal;
    for (var r = 0u; r < params.run_count; r++) {
        if (o < runs[r].len) { return runs[r].base + o; }
        o -= runs[r].len;
    }
    return INVALID_SLOT;
}
```

## Appendix C — Why the parent list is enough (worked example)

Two spheres: `A` at the origin with radius 1, `B` at `x = 10` with radius 1,
joined by `smooth_union` with `k = 20` (so the blend is live across the gap),
plus a hard subtracting sphere `C` at `x = 100` with radius 1.

- A pure AABB query over a block around `A` would keep `A`, drop `B` because its
  box is ~8 m away, and drop `C`. That is the failure mode this design avoids:
  with `k = 20` the blend is live wherever `|a - b| < 20`, so dropping `B`
  changes the field near `A` and leaves a seam.
- The dominance fold keeps `B`: after folding `A`, `acc.hi ≈ 1`, so the union
  threshold is `acc.hi + k ≈ 21` and `B`'s box distance is far below it. `C` is
  a subtract, and its box distance is far beyond `k - acc.lo`, so it is dropped.
- Over the cell containing `A`'s surface, the parent list is `[A, B]`. Folding
  it reproduces the blend; `C` was proven inert on the whole parent block, so
  omitting it changes nothing inside the cell.
- At a block that spans the gap, the block-level interval includes the blend
  region, `B` survives at the top, and the cell refinement decides where the
  blend is live.

The example is deliberately extreme: it shows why the classifier cannot use a
plain box-overlap index, and why the fold's blend-aware threshold is the
predicate that has to run, even at the top of the hierarchy.
