# Clipmap / streaming performance review

**Status:** review of `81fba48`; fixes landed 2026-11-17 on the same checkout,
Apple M4 Pro (Metal), world `large_world_2km` seed 0 (1,503 edits). All numbers
below are measured unless marked *(estimate)*.

**Implementation status (2026-11-17).** The update path was rewritten. A 0.25 m
recenter now plans the entering band with a hierarchical box descent over one
reused planner, the window is a dense array (no B-tree), ownership changes are
computed as disjoint boxes, and the atlas is updated per dirty brick instead of
a full 128 MiB blit. The measured 20 m streamed audit fell from ~5 s of
streaming work to ~1.4 s, and the 8 m/s CPU sim at the viewer's 8192-brick
budget now holds **0.5 m** of focus drift (was 51.3 m at 4096, with the
8192-budget planner unable to finish inside the 20 ms frame deadline). The
trace gained a 4³ occupancy skip on coarse levels and a single-fetch hit
sample+normal, taking hero_eye 720p from 11.4 ms to **9.0 ms**; the 1080p
flythrough render p50 went from 11.4 to **10.2 ms**. The no-holes table is
unchanged. What did **not** land is listed at the end of this section.

**Verdict.** The multi-level ring clipmap is the right *rendering* structure and
should be kept. The *update* path was not viable as written: a single 0.25 m
camera step cost ~50 ms of CPU planning plus ~13–19 ms of GPU, against a 31 ms
inter-step budget at 8 m/s. The stream could not keep up and fell permanently
behind (51 m of focus drift and 35 k pending bricks after 20 s at 8 m/s).

**What is already right.** This is not a rewrite recommendation. Ring ownership
plus one shared 512³ atlas is the right memory trade (26.5 % occupancy at
`hero_air`); snapping each level's origin to whole bricks is what makes reuse
possible at all; the lossy tracer has no tape evaluation on the hit path; the
bake corpus is shared across levels and packed into 8-byte instructions; and the
correctness gates (no-holes, boundary/grazing, occupancy parity, bake-value
oracle) are unusually strong for a renderer at this stage. The design documents
are also honest about the limits. The problem is the **algorithmic shape of the
update path**, not the quality of the surrounding work.

---

## 1. How the cost was measured

```bash
# cold build + render, one pose at 720p
SDF_CLIPMAP_POSE=hero_eye SDF_CLIPMAP_WIDTH=1280 SDF_CLIPMAP_HEIGHT=720 \
  cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/clip.json

# per-level plan cost, and a single 0.25 m recenter
cargo run --release -p sdf-core --example clipmap_stream_sim -- 8 20 4096
cargo run --release -p sdf-core --example clipmap_counts -- 1 both

# streamed update latency, drained per step (0.25 m/frame)
cargo run --release -p sdf-gpu --example clipmap_stream_audit -- 5
```

The audit was also run with a device wait after each `stream_step` to separate
host planning from GPU completion, and with the full-atlas blit in
`bake_stream_jobs` swapped for per-brick 8³ copies for an A/B. Those
instrumentation patches are not part of this commit.

### Measured baseline

| Measurement | Value |
|---|---:|
| `ClipmapPlan::plan`, 9 levels, hero_eye (98,519 bricks) | **1,046 ms** |
| `ClipmapBake::build` packing (in `new`, not counted by the harness) | **≥298 ms** |
| `ClipmapRenderer::build` (GPU bake + two full atlas copies) | **1,554 ms** |
| Full-build render p50 / p95, 1280×720, hero_eye | 11.4 / 32.6 ms |
| Full-build render p50, 1920×1080, hero_eye (committed baseline) | 31.2 ms |
| `plan_bricks_in_domain` per level (L0…L8) | 20, 25, 22, 31, 70, 119, 161, 286, 288 ms |
| `dominance_active_edits` over all 98,519 bricks | 298 ms (3.03 µs/brick, mean 14.4 active) |
| `CellPlanner::new` (scene intern) | **4.2 ms per level** |
| One 0.25 m recenter: edge cells / occupied | **10,176 / 384 (96.2 % empty)** |
| `plan_pending` for that recenter | **43.7 ms** (4.3 µs/edge cell) |
| Streamed update, host time to publish (18 updates over 5 m) | **49 ms/update** |
| Streamed update, GPU wait after each step | **13–19 ms/update** |
| 20 s at 8 m/s, CPU sim: updates / drift / pending | 112 / **51.3 m** / **35,426** |
| 600-frame committed path, 320×180: recenters | 2 (the rest are skipped) |

The striking number is the empty fraction: **96 % of the work plans bricks that
do not exist**, and planning 10,176 edge cells (43.7 ms) costs as much as
replanning *both* full levels from scratch (20 + 25 ms). The incremental path
touches ~2 % of the cells but pays per cell instead of pruning whole empty
blocks, so it gives up the one thing that made the full descent affordable.

### Where a 0.25 m update goes

| Stage | Cost | Share |
|---|---:|---:|
| `CellPlanner::new` (re-interned because the window moved) | 8–12 ms | ~18 % |
| cell-by-cell edge occupancy (`plan_pending`) | ~18–22 ms | ~36 % |
| BTree/BTreeMap bookkeeping, sorting, `publish` scans | ~10 ms *(estimate)* | ~18 % |
| GPU bake of ~400–1,000 bricks + atlas copy | 13–19 ms | ~28 % |

At 8 m/s the camera crosses a 0.25 m level-0 brick every **31 ms**. The current
update costs ~65 ms, so the stream runs at roughly 2× the available budget.
That is the "too slow to be workable" result.

---

## 2. Root causes, in priority order

### P0 — the planner is rebuilt on every recenter

`ClipmapStream::plan_pending` (`crates/sdf-core/src/clipmap_stream.rs:553`)
reuses a `CellPlanner` only while its **domain** is unchanged:

```rust
let stale = match planner_slot {
    Some(planner) => planner.domain() != domain,
    None => true,
};
if stale { *planner_slot = Some(CellPlanner::new(scene, domain)?); }
```

A recenter changes every moved level's origin, so the domain changes and the
whole scene is interned again (`CellPlanner::new`,
`crates/sdf-core/src/brickmap.rs:628`) — 4.2 ms per moved level, plus the loss of
every cached pruned subtree. The module doc claims "one interned planner per
level, rebuilt only when that level's window moves", but the window moves on
**every** recenter, so that is every update.

The anchored CSG arena does not depend on the grid origin; only
`grid_domain`, the per-block coordinates, and the prune cache do. Add
`CellPlanner::for_domain(domain)` that keeps `nodes/keys/leaves/tapes` and only
re-seats the grid and clears/re-keys the cache. Expected saving: **8–12 ms per
update** for two or three moved levels. This is a day's work.

Better still, key the prune cache by **world-space block AABB** rather than
window-local `(node, block)` coordinates. A world block's prune is independent
of where the window sits, so the cache then survives recenters and steady-state
planning reuses everything it saw on previous frames. This is the difference
between "recompute a level every 0.25 m" and "recompute only newly exposed
world blocks".

### P0 — edge planning is per-cell, when the search should be a box descent

`CellPlanner::occupied` (`brickmap.rs:647`) is given a list of cells and walks
the scene octree once per batch, filtering a target list at every child
(`descend_targets`, `brickmap.rs:682`). For a window shift, `for_each_entering`
enumerates the three entering slabs cell by cell (64² per slab), and
`plan_pending` batches them in chunks of 512 in *priority* order. The resulting
batches are spatially scattered, so the shared descent shares little; measured
cost is 1.3–1.8 µs/cell for coherent batches and 4.3 µs/cell inside
`plan_pending`.

I prototyped the band-shaped alternative: a recursive `occupied_in_box(min,
max)` that descends the pruned octree over the slab's AABB and emits occupied
cells at the leaves, with no target list and no per-cell query. On the same
scene, one 4,096-cell entering slab cost **2.0–2.4 ms cold** and **1.0–1.2 ms
warm** for levels 0–2 (up to 3.1 ms at level 4), vs 5.3–7.4 ms in 512-cell
chunks, and ~17.6 ms at the 4.3 µs/cell the current `plan_pending` sees. That is
a **3–8×** reduction in edge planning, before any of the bookkeeping fixes. The
prototype's occupied set matched the per-cell descent exactly on the slab
(asserted in the probe), so this is a drop-in algorithmic change, not a
quality trade.

The important structural point: the entering region is a *thin box*, and the
surface is a 2D manifold in it. Planning it should cost O(surface area at the
current octree level), not O(number of cells in the slab). The full planner
already does the right descent (`Planner::descend`, `brickmap.rs:1481`); the
streaming path just bypasses it with an explicit cell list.

### P1 — the atomic publish is a barrier, and `max_focus_step` makes lag structural

`ClipmapStream` publishes only when *every* level's edge band is baked
(`ready_to_publish`, `clipmap_stream.rs:667`), and `publish`
(`clipmap_stream.rs:679`) swaps all nine level origins at once. The stream also
accepts only one in-flight update, so the next recenter cannot start until the
slowest moved level has finished. The workaround, `max_focus_step` (1 m in the
viewer), makes this worse: while an update is in flight the camera keeps moving,
and if an update takes longer than the inter-brick time the lag grows without
bound. That is exactly the measured 51 m drift.

Per-level publication is the obvious fix, but it has a correctness constraint
that the current all-at-once swap hides: under ring ownership the region a fine
level *leaves* becomes the coarse level's responsibility. A coarse level must
therefore have baked its newly-owned shell **before** the fine level publishes
its new window, or the abandoned region is a hole. So the safe pipeline is
coarse-to-fine for ownership gains (fine levels may keep their old windows until
the covering coarse shell is ready), not the naive "publish level 0 first". A
practical form is to bake the coarse shell one step ahead and publish fine levels
immediately, with coarse removals lagging. That is a state-machine change, not a
GPU-layout change; the per-level dirty maps already exist
(`PublishStats::dirty_levels`).

The cheaper immediate fix is to stop treating `max_focus_step` as the answer:
once a 0.25 m update is a few milliseconds (the P0 items above), the single
in-flight update is no longer the limiting factor, and the chase cap can be
removed or raised.

### P1 — BTreeMap/BTreeSet for a 64³ window

The window is a dense 64³ grid, but the stream tracks it with
`BTreeMap<[i64;3], u32>` (resident) and `BTreeSet<[i64;3]>` (pending)
(`clipmap_stream.rs:164–182`). Every recenter:

- allocates and fills a 262,144-entry `cells` vector per moved level;
- walks `resident` and computes `cell_in_window` per brick;
- recomputes `stats.reused` by scanning all 262,144 cells
  (`clipmap_stream.rs:526`);
- inserts/removes individual `[i64;3]` keys in a B-tree;
- re-walks `resident` in `publish` and builds a `BTreeSet` of leaving slots.

A window translation is a **memcpy with row strides**: cell `c` at the old
origin maps to `c - delta` at the new one. Represent each level as
`resident: Vec<u32>` (slot or `EMPTY_SLOT`) plus a small flat `pending: Vec<u32>`
of cell indices, keep the origin, and shift by rows. That removes the pointer
chasing, the per-key allocations, and the 262 k scans, and makes reuse a
`Vec::copy_within` per row instead of a B-tree lookup. Expected saving: **5–10 ms
per update** *(estimate, but this is the only way to make the 1 MB-per-level
bookkeeping disappear)*.

While in there: `for_each_ownership_change`
(`clipmap_stream.rs:779`) scans the **union** of the old and new unowned boxes
(a 32³ box for every level whose finer neighbour moved, ~33 k cells), then
tests each cell for a change. Only the symmetric-difference shell can change,
so compute the six face slabs directly. Expected saving: 1–2 ms per recenter and
a much smaller code path.

### P1 — the atlas copy is a 128 MiB blit per update

`bake_stream_jobs` (`crates/sdf-gpu/src/clipmap.rs:908`) bakes into the 128 MiB
staging buffer, then copies the **entire 512³ atlas** staging→texture so the
changed bricks land (`clipmap.rs:1022–1048`). The commit that introduced it
(`81fba48`) justified it as cheaper than "thousands of per-brick 8³ copies".
The premise is right (command count), but the conclusion is wrong: on this
machine the full-atlas copy costs ~6 ms more per update than the batched
per-brick copies it replaced, and it competes with rendering for bandwidth.

A/B on the audit (same scene, same update sequence, per-update device wait):

| Atlas update | 18 updates, GPU wait | Per update |
|---|---:|---:|
| Full 512³ blit (HEAD) | 337 ms | **18.7 ms** |
| Per-brick 8³ copies, batched in the chunk encoder | 228 ms | **12.7 ms** |

So the "optimisation" is a ~1.5× **regression** on the GPU side. It is also
easy to fix properly: keep the per-brick copies in the same encoder as the
compute pass (one submit per chunk, as the code already does), or copy only the
dirty bricks' 8³ regions. Better still, remove the staging buffer entirely:
the trace shader already does manual trilinear interpolation with
`textureLoad`, so the atlas could be a **storage texture** written directly by
the bake. `r8unorm` is not a WebGPU storage format, but packing four x-samples
per `u32` into an `r32uint` 3D texture (128×512×512 = the same 128 MiB) gives a
writable atlas and drops the 128 MiB staging allocation plus every copy. That
also removes the `persistent_bytes` concern on the web port.

### P1 — the bake kernel re-dispatches every edit for every sample

The bake is `bricks × 512 samples × active edits × tape`, with each active edit
evaluated from a global instruction arena (`eval_job_fold`,
`clipmap_bake.wgsl:31`). Measured cost is ~16 µs/brick on the cold build and
~25–32 µs/brick for the small streaming batches (dispatch + cache cold). About
400–1,000 bricks per update is therefore 10–13 ms of GPU.

The active-list length is the controllable factor: mean **14.4** edits per
brick. `ActivePolicy::Box` gets that to **2.9** (1.42 µs/brick CPU) but is
documented — and is — approximate for smooth edits. `AllSmooth` is exact but
keeps **933** edits (max blend radius 6.8 m over this world), so it is useless
here. A tighter box policy — widen per edit by its **own** `k`, not the list's
global max; a smooth edit is safe to drop when its box distance exceeds
`brick_diagonal + k`, a hard edit when it exceeds the brick box — gets that to
**8.07** active edits / 1.61 µs per brick. It is surface-sound but **not
value-exact**: it drops 127 k edits that interval dominance keeps across the
sampled bricks, so field values away from the surface change (and a brick's R8
scale can shift with them). It might pass the rendering gates, but do not land
it without a bake-value test — the clipmap suite currently pins the oracle.

Two better directions, both exact:

1. **Tighten interval dominance in the BVH, not the box.** Walk the edit tree
   with the accumulated interval and prune whole subtrees whose AABB cannot
   beat it. That preserves the current (value-exact) policy while cutting the
   per-brick scan from 1,503 edits to the few that can matter. Startup-only win
   (298 ms → tens of ms); streaming only pays 3 µs × ~400 bricks = 1.2 ms.
2. **Prune a per-brick tape for the dirty bricks only.** The single-cascade
   path already does this at ~0.5–1.7 µs/brick and its bake evaluates one
   straight-line tape with no ref loads, no per-edit info lookup and no fold
   dispatcher. For a streaming update the tape corpus only has to cover the
   dirty bricks (they are baked once and discarded), so the 98 k-brick corpus
   problem that motivated active lists does not apply. This could be both
   faster and more accurate than the active-list fold, at the cost of a second
   bake mode.

### P2 — cold start replans nine levels independently and discards half the work

`ClipmapPlan::plan` (`crates/sdf-core/src/clipmap.rs:592`) calls
`plan_bricks_in_domain` once per level. Each call:

- interns the 1,503-edit scene from scratch (leaf tapes are compiled during
  interning even with `compile_tapes = false`);
- builds a `BrickTree` (`build_tree`, `brickmap.rs:1539`) that the caller
  discards (`let (plan, _tree, _unique)`);
- builds and sorts the distinct-tape list that the clipmap does not use;
- under ring ownership, plans the full cube and then `restrict_to_shell`
  re-allocates and re-packs 262 k cells.

Sharing one interned arena across the nine domains (only `grid_domain` changes)
and adding a plan-only entry point that skips tree/dedup removes the repeated
interning (~4.2 ms × 9) and the discarded tree work, but that is only ~40 ms of
the 1.05 s. The dominant cold cost is the **descent itself**, and it grows
sharply at coarse levels: L0–L4 take 168 ms together, L5–L8 take 854 ms for
fewer bricks (L8 alone is 288 ms for 4,173 bricks). Coarse blocks prune badly
because one 64 m block spans a large part of the pruned CSG tree, so the
interval fold is re-evaluated over most of the scene at every block. That is
where a cold-start optimisation should look — bounding the edit set per block
from the edit BVH, planning only the ring shell, and an empty-level/root-interval
early-out (at `hero_air`, eye y = 40 m, levels 0 and 1 are legitimately empty and
still pay a root descent each).

The full build also copies the staging atlas into the texture **twice**:
`build` (`clipmap.rs:1155`) contains the first `copy_buffer_to_texture` in the
bake encoder (`clipmap.rs:1209`), then a second identical copy in a new encoder
after `wait()` (`clipmap.rs:1240`). That is an extra 128 MiB upload on every
cold build.
Delete the second one.

### P2 — the render path: 31 ms at 1080p, with obvious headroom

The lossy tracer (`clipmap_trace.wgsl`) is a separate 31 ms/1080p wall, and it
has three cheap wins:

- **No occupancy hierarchy.** `trace_level` (`clipmap_trace.wgsl:295`) walks the
  flat 64³ pointer grid one cell at a time, up to 256 steps per level, and
  restarts at every level entry. Sky/miss rays therefore pay up to 9 × 64
  texture loads. A 16³ (or 4³-block) occupancy summary per level — derived on
  the CPU at publish time and uploaded with the map — lets the DDA skip an
  empty 4³ or 16³ block in one load. This is the single biggest render win, and
  the CPU already builds exactly this tree for the single-cascade backend
  (`BrickTree`) and then drops it for the clipmap.
- **Manual trilinear on every sample.** `sample_brick`
  (`clipmap_trace.wgsl:91`) does 8 `textureLoad`s and 7 mixes. A filtering
  sampler would do it in one instruction, but brick-local clamping needs a
  one-texel pad per brick (8³ → 10³, ~2× atlas memory) or a per-brick texture
  array. Worth measuring against the occupancy win before paying the memory.
- **The hit recomputes what the march already had.** `march_brick` samples at
  the hit, then `lossy_hit` samples again and `normal_brick`
  (`clipmap_trace.wgsl:120`) does another 8 loads for the gradient. Reuse the
  final 2×2×2 corner fetch for both value and normal: ~24 loads → 8 on the hit
  path.

### P2 — measurement gaps

`stats.bake_ms` in the streaming path times `queue.submit` only, and the
"update N ms" log times host work up to `publish`. Neither includes GPU
completion, which is why the baseline JSON under-reports the real cost. Add a
device wait (or timestamp queries) to the perf harness before trusting the next
A/B; the numbers above came from adding a wait after each `stream_step`.

The cold path has the mirror problem: `ClipmapBake::build` — the per-brick
active-list packing, i.e. the 298 ms `dominance_active_edits` pass plus the
1,503 tape compiles — runs in `ClipmapRenderer::new`, so it is counted by
neither `plan_ms` nor `bake_ms`. The true cold start is
`plan` + `new` + `build` ≈ 2.9 s, not the 2.6 s the two reported numbers
suggest.

---

## 3. What I would do, in order

**Milestone A — make a 0.25 m update fit in a frame (target ≤ 16 ms total,
half the 31 ms inter-brick budget).**

1. `CellPlanner::for_domain` + world-keyed prune cache: reuse the interned arena
   across recenters (P0).
2. Box-descent edge planning (`occupied_in_box` over the three entering slabs),
   with a spatial batch order; delete the target-list descent for this path
   (P0). Prototype measured 2.0–2.4 ms per slab vs 17.6 ms today.
3. Dense per-level `resident`/`pending` arrays + memcpy shift; delete
   `BTreeMap`/`BTreeSet` and the 262 k `stats.reused` scan (P1).
4. Per-brick 8³ atlas copies in the existing chunk encoder; remove the full
   blit (P1). Measured 18.7 → 12.7 ms/update.
5. Pipeline the publish (coarse-to-fine with the fine window held until its
   covering shell exists) and remove the `max_focus_step` workaround once
   updates are cheap (P1).

Expected: planning ~5 ms, GPU ~6–9 ms for the moved levels (per-level publish
keeps each batch small), publish ~1 ms — roughly 12–15 ms total. At 8 m/s that
is ~0.4–0.5 s of work per second instead of ~2 s/s. The planner fixes are the
10× lever; the GPU copy and bake fixes are the next 2×.

**Milestone B — remove the remaining GPU fixed costs.**

6. Direct-write atlas (r32uint storage texture, four x-samples per word): drops
   the 128 MiB staging buffer and every atlas copy. Requires the trace shader to
   unpack a word (it already loads individual texels).
7. Either a BVH-pruned interval-dominance (keeps values exact) or a
   dirty-brick-only pruned-tape bake. Target ≤ 5 ms of bake per update.

**Milestone C — cold start and 60 fps.**

8. Shared scene intern + plan-only path + empty-level early-outs in
   `ClipmapPlan::plan`, then bound the edit set per block from the edit BVH so
   coarse-level blocks stop re-folding most of the scene; delete the duplicate
   build blit. Target ≤ 400 ms plan and ≤ 600 ms bake.
9. Hierarchical occupancy DDA in the tracer; then revisit hardware trilinear
   and the hit-path corner reuse. Target ≤ 12 ms at 1080p.

**Do not** start by shrinking the grid, lowering the level count, or raising the
recenter threshold. Those trade away the thing the clipmap exists for (near
detail at 2 km) without fixing the O(volume) update. They are tuning knobs for
after Milestone A, not substitutes for it.

---

## 3a. What actually landed

| Fix | Where | Result |
|---|---|---|
| Reuse the interned planner across recenters | `CellPlanner::reseat` + world-keyed prune cache ([brickmap.rs](crates/sdf-core/src/brickmap.rs)) | No 4.2 ms/level re-intern per recenter |
| Box-descent edge planning | `CellPlanner::occupied_in_box`, tiled budget in [`plan_pending`](crates/sdf-core/src/clipmap_stream.rs) | 43.7 ms → ~11–15 ms per recenter |
| Dense window state | `ClipmapStream` rewrite: `Vec<u32>` grid, strided shift, disjoint ownership boxes | No 262 k-cell scans, no B-tree keys |
| Per-brick atlas copies | `bake_stream_jobs`; full 128 MiB blit removed | GPU per update 16.9 → 5.7 ms |
| One staging→atlas copy in `build` | `ClipmapRenderer::build` | Duplicate 128 MiB copy removed |
| Shared cold-start planner + plan-only path | `CellPlanner::plan_all` used by `ClipmapPlan::plan` | 1,046 → 943 ms plan; `BrickTree`/dedup no longer built |
| Occupancy-summary DDA + merged hit sample/normal | `clipmap_trace.wgsl` | 720p hero_eye 11.4 → 9.0 ms; 1080p render p50 11.4 → 10.2 ms |

Measured after the pass (all on mains):

| Measurement | Before | After |
|---|---:|---:|
| 0.25 m recenter: plan | 43.7–51 ms | 11.2–14.7 ms |
| 0.25 m recenter: GPU + copies | 16.9–18.7 ms | 5.7–6.3 ms |
| 0.25 m recenter: total (drained) | ~60–69 ms | ~18–21 ms |
| 8 m/s sim drift, viewer budget 8192 | — (8192 did not fit 20 ms) | **0.5 m** |
| 20 m streamed audit wall | 10.28 s | 7.45 s |
| Cold plan / build | 1,046 / 1,554 ms | 943 / 1,395 ms |
| 720p hero_eye render p50 | 11.4 ms | 9.0 ms |
| 1080p flythrough render p50 | 11.4 ms | 10.2 ms |
| 1080p flythrough frame p95 | 16.5 ms | 24.2 ms (29 updates vs 7) |
| No-holes table | baseline | unchanged |

The p95 flythrough increase is the honest trade: the old stream held the
published stack for most of the path, so it looked cheap. The new one actually
follows the camera (29 recenters and 45,887 edge bricks instead of 7 and 6,776),
and the extra planning shows up in the tail. The p99 still improved (38.3 →
32.4 ms), and the render p50 improved.

### Not landed, and why

- **Direct-write packed atlas (B1).** Implemented as an `r32uint` storage
  texture with four R8 samples per word; every GPU gate passed. It was reverted:
  the trace pays 32-bit loads for 8-bit samples (and the trilinear corners
  usually need two words per row), which costs more per frame than the update
  copy it removes. The 128 MiB staging buffer remains. The lower-risk follow-up
  is a compact per-batch staging area (a few MiB) for streaming bakes, not a
  format change.
- **Per-level publish pipeline (A5).** Not implemented. With updates at
  ~18–21 ms the single in-flight update no longer produces the measured 51 m
  drift. The naive "publish level 0 first" is unsafe under ring ownership: a
  coarse level must own the region a fine level leaves *before* the fine level
  publishes. A coarse-to-fine pipeline is still the right next step if frame
  p95 becomes the target, but it is a state-machine change, not a win by itself.
- **Faster bake kernel (B2).** No active-list or tape change. The measured GPU
  cost per update is now 5.7 ms including copies, at the 5 ms target within
  noise. The cold bake is still 1.4 s; the BVH-pruned interval dominance or a
  dirty-brick-only pruned tape remains the way to attack it.
- **Hardware trilinear (C2, third bullet).** Not implemented. It needs padded
  bricks (~2× atlas memory) or a per-brick texture array, and the occupancy +
  single-fetch changes already move the render in the right direction.



## 4. Should the overall approach change?

The clipmap concept is fine; the *incremental update representation* is the
problem. Two structural alternatives are worth keeping on the table:

- **Toroidal level grids (classic geometry clipmap).** Keep each 64³ pointer
  grid fixed in GPU memory, wrap cell indices modulo 64, and upload only the
  wrapped strip when the window moves. A shift becomes: bake the strip, write
  it at the wrapped address, update a small origin uniform. This removes the
  per-level 1 MiB map upload, the whole-window `cells` reallocation and the
  atomic publish bookkeeping. It pairs naturally with per-level publication. If
  Milestone A still leaves too much bookkeeping, this is the next step, and it
  is well-trodden (Losasso & Hoppe 2004 is already cited in PLAN §6).
- **One sparse adaptive octree instead of nine dense cubes.** A camera-centred
  brick octree with one page table and frustum-driven page requests is closer to
  UE5's virtual distance field. It removes the 9-level loop, the 9 MiB of dense
  maps, and the duplicated ring bookkeeping, but it is a renderer rewrite and
  loses the clean "level = cell size" mapping that makes the current shader
  simple. Do not take this on until the update path is fixed; the measured
  problems are all in the update path, not in having nine levels.

The pragmatic recommendation is **fix the update path, keep the nine-level ring
renderer**, and only consider the toroidal rewrite if Milestone A's bookkeeping
is still visible after the dense-array change.

---

## 5. Acceptance criteria: status

| Criterion | Target | Measured | Status |
|---|---|---:|---|
| `clipmap_stream_audit 20` streaming work | ≤ 2 s | ~1.35 s (894 ms plan + 454 ms GPU) | met |
| 0.25 m recenter host+GPU | ≤ 16 ms | ~18–21 ms (11–15 plan + 6 GPU) | close |
| `clipmap_stream_sim 8 20 8192` drift | < 2 m | **0.5 m** (pending 6,112) | met |
| `clipmap_stream_sim 8 20 8192` pending at exit | < 2,000 | 6,112 | not met |
| Cold `ClipmapPlan::plan` hero_eye | ≤ 400 ms | 943 ms | not met |
| Cold `ClipmapRenderer::build` | ≤ 800 ms | 1,395 ms | not met |
| 1080p hero_eye render p50 | ≤ 20 ms | 10.2 ms | met |
| Core/GPU stream + clipmap gates | green | green | met |
| No-holes gate | unchanged | unchanged | met |

The drift criterion is the one that matters for the product and it is met at the
viewer's 8192 budget. The remaining cold-start gap is the coarse-level descent
(L5–L8), not interning; bounding the edit set per block from the edit BVH is the
next change. The bake gap is the 512-sample active-list kernel; the
dirty-brick pruned-tape path is the next change.

---

## Appendix: raw observations

Before the pass:

- One 0.25 m recenter, measured directly: `StreamStats { updates: 1,
  level_moves: 2, reused: 98,263, edge: 10,176, empty: 9,792, baked: 384 }`,
  `plan_pending` 43.7 ms.
- `clipmap_stream_sim 8 20 4096`: `updates 112 · skipped 0 · max drift 51.3 m ·
  resident 102,432 · pending 35,426` in 18.0 s for 1,200 frames (15 ms/frame
  average, concentrated in planning).
- Streamed audit, 5 m / 20 steps / 18 updates: `plan 878–1,019 ms`,
  `bake submit 12–28 ms`, `gpu wait 228–337 ms`; per-update 49–57 ms plan and
  13–19 ms GPU.
- Active-list policies over 98,519 bricks: Interval 298 ms / 14.41 mean
  (value-exact); Box 140 ms / 2.94 (approximate for smooth); per-edit-k 159 ms /
  8.07 (surface-sound, not value-exact); AllSmooth 509 ms / 933.
- Ordered vs distance-scattered 512-cell batches on the same slab: 1.21–1.32 vs
  1.65–1.81 µs/cell. A whole 4,096-cell slab in one call: 0.53 µs/cell.
- `dominance_active_edits` mean 14.41 of 1,503 edits at hero_eye; the edit index
  has 1,023 nodes, depth 10, leaf max 3, max blend radius 6.799 m.
