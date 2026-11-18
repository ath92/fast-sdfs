# Phase 8 implementation plan

An edit must publish a coherent field while the camera keeps moving. Add, cut,
remove, move, and change parameters through the same ordered edit API. The
viewer should use that API for its existing add, cut, and undo actions. A
scripted workload should exercise moving and changing edits at repeatable
rates. Preserve the field-only render path, ring and full coverage, and the
world-anchored fine patches enabled by default for the large world.

[PLAN.md §§7–10](../PLAN.md) defines the update and acceptance targets.
[Phase 7 streaming](clipmap-streaming.md) and
[selective detail](selective-detail.md) describe the current behavior.

## Where the current paths diverge

- `ClipmapStream` remaps its published pointer grids by world brick coordinate,
  with one pending recenter. It inserts into empty entering cells and caches
  `CellPlanner` instances whose CSG arena belongs to the scene that created
  them. Exhausting the atlas in the current planning loop can leave previously
  allocated slots in a batch whose jobs were never returned. Publication
  currently checks that planning drained and relies on the caller to have
  submitted every bake. [Core stream](../crates/sdf-core/src/clipmap_stream.rs)
- `ClipmapRenderer::stream_step` accepts a scene for CPU planning, while jobs
  use the renderer's startup list, BVH, fold words, and packed GPU tapes. The
  GPU dispatch already accepts an arbitrary bake domain and produces one
  brick and its metadata per job. [GPU stream](../crates/sdf-gpu/src/clipmap.rs),
  [packed bake](../crates/sdf-gpu/src/clipmap_bake.rs)
- `DetailPlan` stores authoritative patch maps, including empty entries.
  Overlapping patches alias the same fine world cell. Refined startup bakes
  into a tail reserved for the exact initial fine count. The runtime lacks the
  retained CPU patch state and writable GPU map handle needed to grow, clear,
  or replace entries. [Detail planner](../crates/sdf-core/src/detail.rs)
- The viewer composes brush edits into a new node, recompiles the tape, and
  rebuilds the renderer. Its frame pump must keep advancing live edits even
  when the camera is idle and the viewer is in on-demand mode. [Viewer state](../crates/sdf-app/src/main.rs),
  [renderer adapter](../crates/sdf-app/src/renderer.rs)

## Edit revisions and invalidation

1. Keep an immutable base and an ordered list of authored edits with stable
   handles. Add appends, remove deletes a handle, and move or parameter
   replacement keeps that edit's fold position. Undo applies the inverse
   change. Keep handles distinct from dense `EditId` values, which index one
   `EditList` and its GPU corpus. Resolve each change from the last published
   edit state to its pending target. Coalesce repeated moves to the same
   handle before freezing a batch. Keep commands arriving during a frozen
   batch for the next revision.
2. Prepare one immutable revision containing the scene, ordered `EditList`,
   `EditIndex`, and corresponding GPU bake corpus. Flatten the authored base
   once and append its ordered user suffix per revision. Re-flattening the
   composed scene can turn a cut nested under a later union into an opaque
   subtree, which repackages base tapes and defeats local updates. Test the
   composed scene against the edit fold. Keep CPU
   preparation off the viewer thread when it can exceed the budget.
   `CellPlanner::reseat` is for a domain change within a revision. Start a
   fresh planner arena and prune cache for an edited scene, including shape or
   operator changes that leave the AABB unchanged. Avoid using
   `EditList::fingerprint` as a cache identity since it omits geometry.
   Measure cold preparation and share a planner across levels or patch tiles
   when reseating supports it.
3. Capture both expanded world boxes using the old and new edit records.
   `Edit::new` already includes the node bounds and the operator's blend
   radius. Keep distant boxes disjoint so moving an edit does not queue the
   space between them. Project each box into each level's target window,
   including empty cells, then clip and deduplicate the inclusive brick
   ranges. Use the existing prune support margin and include both sides at
   exact duplicated-sample faces. Apply the existing ring ownership rule,
   including overlap. Apply the same projection to fixed fine patch domains
   with the fine voxel spacing. The level and patch coordinate conversions
   must handle negative positions, exact faces, and boxes wholly outside the
   domain before clamping.
4. Treat these ranges as the starting set for invalidation. An edit's AABB
   bounds its geometry. The distance field can change outside that box,
   including at samples of retained bricks, and both bakers derive each
   brick's R8 scale from its extrema. Smooth folds can also act outside a
   geometric box. Before enabling local publication, prove reuse outside the
   starting set. Start with bounded hard add/cut edits to the authored suffix.
   Use interval dominance over old and new folds to prove that changed
   operands cannot win on an omitted block or resident brick over the
   sampling/prune domain. A shared unchanged prefix and hierarchical boxes
   are opportunities to amortize those proofs. Replan blocks where occupancy
   can change and rebake retained bricks where the stored field can change.
   For non-local operators, changed base, unbounded nodes, or insufficient
   proofs, use conservative wider staged invalidation when it fits. Report an
   explicit edit failure with the published view intact when it cannot fit.
   Add a full-build differential fixture with a change outside the geometric
   seed to establish the proof requirement before optimizing its cost.
5. Use the revision's ordered `EditList` and `EditIndex` for active-set
   preparation. Today `ActivePolicy::Interval` checks interval dominance in
   order and bypasses BVH candidate culling. Keep it as the bake reference.
   Any BVH shortcut must preserve fold order, global operands, and the value
   proof for excluded candidates. Benchmark original and accelerated
   selection against the same teacher sample set before adopting the shortcut.

## One publication for edit and camera work

Start with one in-flight transaction. At its start freeze the current
publication, the target scene revision, and the target snapped camera window.
If a recenter already has work in flight, let it finish on its original
revision, then start the queued edit against the current published window. A
new transaction can combine an edit batch with a bounded recenter. If focus
lag would produce an excessive combined batch, publish an edit at the current
focus and catch up with a later recenter. Time the delay caused by a prior
recenter before considering abort and restart. While an edit is preparing on a
worker, allow same-revision camera work and project its dirty regions only after
the target window is selected.

- Remap retained, still-owned cells to the target window as Phase 7 does.
  Plan the union of dirty windows, newly entering cells, and cells newly
  owned because of a ring shift. Schedule each target cell once. The
  pending window's local indices and the frozen revision travel with each
  job. Edits outside the target window remain in the published scene so
  future edge bakes see them.
- Use `CellPlanner::occupied_in_box` or `occupied` against the target scene.
  Empty-to-empty stays empty. Empty-to-occupied and occupied-to-occupied
  allocate a new slot and bake the complete current field into it.
  Occupied-to-empty clears its pointer. Leaving and replaced published
  slots stay live through publication. Unaffected cells retain their slots.
  The pending grids never point a published slot at new samples or metadata.
- Track unplanned, planned, allocated, and submitted work separately.
  Make each slot reservation all-or-nothing. Validate job sizes and GPU
  limits before staging. A cancellation or failure must restore retryable
  work or abandon the entire pending transaction and reclaim its unpublished
  allocations after any relevant submissions complete. Verify all levels,
  slots, and patch aliases before mutating any published state.
- Commit only when every required bake and copy is submitted ahead of the
  publication on the same queue, all map uploads are validated, and the next
  trace is ordered after the commit. Publish the new level origins, pointer
  grids, occupancy summary, fine maps, and scene revision together. Keep
  reused atlas metadata consistent with its world position and update any
  scene-derived trace parameters, including the Lipschitz step bound when
  applicable. The render loop keeps tracing the previous publication during
  preparation and budget overruns.
- Retire old slots exactly once after their final published reference.
  Phase 7 advances the allocator epoch on publication. Phase 8 should
  associate reclamation with completed frame/submission progress so pressure
  can drain while publication is waiting. Keep the two-frame delay in
  [PLAN §7.3](../PLAN.md#73-update-scheduling-and-budget) and gate reuse on
  actual completion when more work can be in flight. Use queue ordering for
  submission and nonblocking completion for reclamation. Rejection leaves
  the viewer on the last valid revision.

## Refreshing the GPU corpus

Factor the per-edit tape, constants, info, and fold-word packing out of
`ClipmapBake::build`. Preserve its static per-slot range build and use the
factored packer to prepare a revision-specific streaming payload. First pack
the complete ordered corpus off the render thread. Measure it on the 10k-edit
fixture before adding stable-handle tape reuse. If needed, cache compiled
tapes by immutable edit content or base identity and repack offsets per
revision.

Own the streaming buffer handles and binding layout so a grown corpus can
create new bake bind groups without rebuilding the atlas or trace pipeline.
Keep bounded reusable capacity when practical. Validate tape counts, register
limits, offsets, packed blend indices, device binding limits, and sizes before
use. Pack streaming refs in the existing aligned instruction tail to avoid a
new binding unless profiling supports one. Derive the ref base and info
offset from the selected corpus. Split submissions by both job and reference
capacity and reject a single non-fitting job before publication. Version the
bindings with the jobs and retain resources through their final submission.
Keep the existing four-word dispatch format and brick-sized atlas copies.

## Fine patch publication

Keep pinned layouts and their traversal BVH fixed for a loaded scene. Retain
the layout and a mapping from tile and world cell to patch map entries,
including entries currently empty. Use the same scene revision and active-set
selection for detail jobs. Plan and bake a changed fine lattice cell once,
then update every overlapping map entry with the same global slot or
`EMPTY_SLOT` at commit. Retain and update the existing GPU map buffer.
The patch BVH layout and offsets can stay stable during field edits.

Use one slot allocator across levels and fine patches. Seed it with the
existing dense clipmap slots and the fine slots at startup, preferably by
placing the latter immediately after the initial clipmap slots so the
allocator adopts one dense prefix. Keep initial detail admission limits and
account for combined replacement and recenter headroom at runtime. Keep the
current patch intervals authoritative even when a changed cell becomes empty.
Publish their maps with the ordinary level maps so a cut crossing a patch
boundary cannot render two scene revisions.

## Budgets and failure behavior

- Start at **1–2 ms CPU** and **3–4 ms GPU** of update work per frame from
  [PLAN §7.3](../PLAN.md#73-update-scheduling-and-budget). The existing 20 ms
  stream planning loop and cell-only cap cannot enforce those targets. Time
  preparation, remap, dirty selection, active lists, packing, uploads and
  publication separately. Check the CPU deadline between bounded chunks and
  move cold lowering and large CPU preparation off-thread. Budget GPU work
  by jobs and reference count using measured dispatch and copy rates. Sample
  timestamps asynchronously where supported, and label submission time and
  frame completion time distinctly.
- Prioritize visible edit boxes, fine entering edges, coarse entering edges,
  then offscreen work. Preserve an age limit or reserved progress share for
  offscreen work and recenters. A transaction publishes only when its
  offscreen work also completes. Record pending age and camera lag to expose
  cases where scheduling priority fails to improve perceived latency.
- Initially stage complete dirty level maps for recentering. For edit-only
  updates, begin with whole-level uploads for correctness, measure their
  frame cost, then implement bounded spans/bricked subregions and update
  touched occupancy blocks if publication spikes. Pack and stage CPU upload
  data across frames and issue it before the first render of the new state.
  A full atlas copy or update-time synchronous readback would defeat the
  budget. Measure the existing viewer render wait separately.
- Count published, pending, retired and available slots, fine and level
  demand, rejected jobs, and steady and peak resource bytes. Include
  temporary CPU plans, GPU corpora, maps, staging, and retired resources.
  Check replacement headroom before admission where possible. If retirement
  can restore capacity, defer and let frame progress reclaim it. Reduce
  recenter step or separate edit and camera work if the combined transaction
  is oversized. Surface permanent pressure explicitly, keep the previous
  publication, and make retry or deliberate rebuild available. Keep that
  publication available if a deliberate rebuild fails.
- The verified workload determines edit-latency and queue thresholds.
  An initial benchmark hypothesis is **p95 edit-to-visible ≤100 ms** for
  the typical brush sequence, with no growing backlog at 10 commands/sec.
  Report staged revision latency, queue-inclusive latency, and backlog drain
  separately. A burst or larger CSG operation can exceed that hypothesis
  while still preserving publication and frame budgets.

## Implementation handoff

Tasks A and B are independent CPU groundwork for review before changing the
runtime contracts. Task A is complete and its dedicated tests pass offline.
[Projection](../crates/sdf-core/src/dirty_region.rs), [tests](../crates/sdf-core/tests/dirty_region.rs)

| Task | Ownership | Deliverable and dependency |
| --- | --- | --- |
| A. Dirty-region projection | New core module, core module export, and dedicated CPU tests | Convert supplied old/new influence boxes into disjoint inclusive cell ranges for a snapped domain. Clip outside bounds, apply the existing prune margin and closed-face coverage, deduplicate overlaps, and leave distant move boxes separate. Test negative coordinates, touching faces, off-window boxes, multi-resolution projection, and deduplication. Keep this helper pure. The later runtime task applies the shared ring ownership rule and proves reuse. |
| B. CPU reference fixtures | Dedicated integration test file under `crates/sdf-core/tests/` | Build deterministic ordered add, cut, move, resize, and remove fixtures against the existing full planner and CPU bake oracle. Cover same-AABB geometry changes and a retained brick whose field changes outside the edit AABB. Use current APIs so this is independent of A. |
| C. Stream transaction | `sdf-core/src/clipmap_stream.rs`, `atlas.rs`, existing stream tests | After A and B, add revision-bound planning, safe COW and acknowledgement, retirement/failure handling, and budgeted invalidation with an explicit out-of-region proof. Preserve existing recenter entry points and equivalence tests. |
| D. GPU streaming corpus | `sdf-gpu/src/clipmap_bake.rs` and its packing tests | Factor per-edit packing without changing runtime bindings. Test repacking after add, delete, reorder and parameter change, and test offset and reference limits. Can run once the staged plan is reviewed. |
| E. Fine patch runtime state | `sdf-core/src/detail.rs` and core detail tests | Retain layout and implement mapping and dirty-cell resolution across all aliases. Use A's projection. Supply patch map deltas and global-slot adoption requirements to C and F. |
| F. GPU revision integration | `sdf-gpu/src/clipmap.rs`, bake WGSL only if needed, GPU stream/detail tests | After C, D and E, bind frozen revisions, submit jobs, and publish the level and fine patch deltas together. Measure upload and bake cost, then tune staging and batch sizes. Keep ordinary and refined startup working. |
| G. Viewer integration | `sdf-app/src/main.rs` and `renderer.rs` | After F, route add, cut and undo through live streaming. Keep current behavior for static backends. Preserve ordered commands across renderer rebuilds and reset them on scene change. Keep redrawing while work is queued and show pending, published or failed status. Use the camera pose that produced the pick buffer when creating an edit during movement. |
| H. Stress and acceptance | GPU example and regression work, `PERF.md` | Design the workload and collect the Phase 7 baseline independently. After F and G, run the same path with edits and report correctness, latency, frame time and peak memory. |

Review A and B before implementing C. Agree on the reuse proof and on how a
revision-bound job is addressed and acknowledged before GPU and allocator
changes proceed. The first end-to-end checkpoint is a bounded sphere
add/cut/undo on the unrefined streaming clipmap. The default refined viewer
switches to incremental edits after patch participation passes its atomicity
tests.

## Verification and exit criteria

- **Core.** Extend clipmap-stream and detail tests with old-region clearing
  after a disjoint move, overlap and exact faces, undo, empty-to-occupied and
  occupied-to-empty, negative origins, same-AABB replacement, ring transitions,
  edits arriving mid-recenter and recentering during edit preparation. Compare
  occupancy by world lattice key with a fresh plan at the published focus.
  Assert unaffected slot reuse, no published reference to a retired slot, no
  premature reuse after failure, progress with one-cell budgets, no partial
  publication after failed allocation or bake, and one slot across patch
  aliases. Exercise capacity with a deliberately undersized pool.
- **GPU.** Use the existing GPU readback helpers to check all 512 samples of
  every dirty fixture brick, plus adjacent duplicate faces and retained
  controls. Compare decoded values against the current CPU teacher using the
  published quantization scale and [PLAN §9.5](../PLAN.md#95-bake-value-oracle-tests)
  tolerances. Compare streamed and fresh maps, hit masks, depths and images at
  identical camera poses and snapped focus. Include stale-corpus hazards after
  deleting a middle edit, fields visible only after recentering, a cut across
  overlapping fine patch boundaries, and failure after one of several
  dispatches. Check frame-by-frame that a pending or failed batch still
  renders the previous publication.
- **Viewer.** Exercise add, cut and undo with a spinning or moving camera,
  followed by eventual quiescence with live redraw disabled. Verify no
  automatic full rebuild for normal finite brush edits with refinement
  enabled. Run the same editing actions on static backends and after changing
  scenes and output size.
- **Performance.** Reuse the camera and reporting conventions of
  `clipmap_flythrough` and `clipmap_stream_audit`. Run a fixed deterministic
  add/cut/move/resize/remove sequence against the 2 km world with default
  refinement and against the 10k-edit stress scene. Include one representative
  1080p, 1 spp camera-only control, one combined run, and a lower-resolution
  configuration if the control already exceeds frame targets. Use the same
  hardware, adapter, path, edit cadence, coverage, scene seed, and capture
  windows for comparisons. Count actual publications and catch-up lag so a
  run that skipped the work cannot pass.
- **Report.** Capture frame p50/p95/p99, update p50/p95/p99 CPU/GPU, queue and
  publication latency, pressure/failures, atlas high water, and peak memory.
  Phase 8 aims for p50 ≤16.7 ms on the declared gameplay workload, with a
  20 ms p95 frame-time reference and ≤1.5 GB acceleration memory
  (≤1 GB preferred). A lower-resolution result must state the reduction.
  Phase 9 carries final reference-machine 1080p/2 km acceptance. Require
  successful convergence and correctness before a performance claim.

The first review should resolve the outside-region proof and its worst-case
cost, acceptable edit latency behind an already-started recenter, and headroom
on default refined large-world poses. Report these measurements before
changing scheduler policy, the sampling representation, or atlas size.
