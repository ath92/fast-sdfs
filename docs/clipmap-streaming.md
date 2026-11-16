# Camera-following streaming (Phase 7)

**Status:** implemented on `feature/clipmap-streaming`, 2026-11-16. This is the
Phase 7 slice of [`PLAN.md`](../PLAN.md) §7: whole-brick recentring, edge-band
dirty detection, slot reuse/retirement, a budgeted incremental bake, and a
scripted flythrough. Dynamic edits remain Phase 8.

The renderer still builds the first stack with the proven Phase 6 full bake.
After that, the published stack follows the camera by replacing only the bricks
that enter or leave a level window.

![Flythrough frame 0 on the streamed stack](../artifacts/clipmap_flythrough_1080.png)

## 1. Atomic recenter

A recenter is not applied until every entering edge brick is baked:

```text
published clipmap + pointer grids + atlas slots   (what the tracer samples)
        │
        ├── maybe_recenter(focus): snap origins, compute entering band
        ├── plan_pending: occupancy + active lists, slot per occupied brick
        ├── bake: one dispatch per level batch, 8³ atlas copy per brick
        └── publish: upload dirty pointer grids, swap focus/origins, retire
```

`ClipmapStream` owns the published [`Clipmap`] and at most one in-flight
`PendingUpdate`; `maybe_recenter` returns `None` while one is in flight. The
tracer keeps using the published origins and maps, so a frame never sees a
half-shifted window. `publish` retires leaving slots through the shared
[`SlotAllocator`], whose two-epoch delay covers frames already in flight.

A brick is keyed by its **world lattice coordinate** on its level, not by a
window-local cell. A recenter changes only the cell index; a reused brick keeps
its atlas slot and its world AABB, so its baked R8 data stays valid.

## 2. Edge band and ring ownership

A moved level enters only `64³ − overlap` cells relative to its published
window. Those cells are enumerated as three non-overlapping slabs in
`for_each_entering`; vacant cells in the overlap are already known empty and
are not re-planned. Under ring ownership a moving finer cube also changes which
cells the coarse level owns; `for_each_ownership_change` visits the union of the
two unowned boxes, which is a thin shell, not the whole level.

Hysteresis is one level-0 brick (`recenter_threshold`): a jittering camera
cannot restart the same whole-brick shift.

## 3. Planning and budget

`CellPlanner` lowers the scene once per level and keeps the interned arena.
`occupied` plans a **batch** through one shared octree descent (the same descent
as the full planner) instead of one independent path per brick. A cold batch is
the expensive case; the cache makes later edge batches cheap.

`ClipmapStream::plan_pending` takes a bounded sample of the finest pending
levels, sorts only that sample by front-facing/distance, and returns the
occupied bricks as `StreamJob`s. The renderer loops the call until its 8 ms CPU
budget or `max_bricks` is reached. Empty edge cells are planned but never
allocated a slot or baked.

If the entering band exceeds `max_edge` (60,000 bricks by default), the recenter
is **not started** and the published stack keeps rendering. This is the plan's
coarse fallback: a fast flight keeps the 2 km stack covering the view while the
fine detail lags, rather than entering an update that cannot publish before it
is stale.

## 4. GPU incremental bake

The streaming bake reuses the existing bindings:

- four job words `[slot, cell, ref_first, ref_count]` are packed into the
  level's `brick_cells` buffer (the full build's cell list is no longer needed
  after startup);
- active-list references are appended to the tail of the instruction arena,
  past the baked edit tapes;
- the shader reads the job words and folds the references with
  `eval_job_fold`, evaluating each edit's tape from the shared corpus.

Each chunk is written, dispatched, and submitted once, so the reused job/ref
regions are ordered correctly. After the compute pass the host records one
8×8×8 buffer-to-texture copy per job, which updates only the entering bricks in
the atlas. `publish` then uploads only the dirty levels' 64³ pointer grids
(1 MiB per level) and the focus-relative level descriptors.

This keeps the storage-buffer count at the device limit: no new bind group
slots are needed.

## 5. Viewer and controls

The large-world viewer streams by default (`SDF_CLIPMAP_STREAM=0` disables it).
Compact debug scenes keep the static build. `B` remains an explicit full rebuild
around the current camera. The performance window reports recenters, baked and
retired bricks, and pending edge work.

```bash
SDF_SCENE=large_world cargo run --release -p sdf-app
#   camera movement now starts budgeted edge updates automatically
#   B = full rebuild; SDF_STREAM_BUDGET=4096 sets the per-frame brick budget
```

If the camera gets more than 75 % of the draw distance from the published focus,
the viewer falls back to a full rebuild rather than rendering past the stack's
coverage.

## 6. Measured

Reference Apple M4 Pro (Metal). Raw flythrough data:
[`harness/perf/clipmap_flythrough.json`](../harness/perf/clipmap_flythrough.json).

| Run | Frames | Resolution | Budget | Render p50 / p95 | Frame p50 / p95 / p99 | Recenters | Edge baked |
|---|---:|---:|---:|---:|---:|---:|---:|
| committed path (20 s) | 1200 | 1920×1080 | 4096 | 11.4 / 15.2 ms | 11.4 / 15.2 / 27.7 ms | 3 | 1,264 |
| committed path (20 s) | 1200 | 320×180 | 4096 | 1.5 / 2.8 ms | 1.5 / 2.9 / 13.1 ms | 3 | 1,658 |
| slowed path (80 s) | 4800 | 320×180 | 4096 | 1.5 / 3.8 ms | 1.5 / 13.3 / 18.4 ms | 141 | 56,122 |

The 20 s path moves up to ~1 m/frame. The entering band is then far over the
cap, so most frames intentionally keep the published stack; three updates fit
where the path slows. The 80 s run exercises the incremental path continuously.
Edge work is ordered fine-to-coarse, in-frustum before offscreen, then by
distance; `StreamView` carries the camera basis and half-angle tangents.
The absolute 60 fps target remains Phase 9.

Correctness is pinned by three tests:

- `clipmap_stream::a_recenter_reuses_bricks_and_matches_a_fresh_stack` (core):
  after a recenter the occupancy of every level matches a fresh
  `ClipmapPlan::plan` at the same focus, including ring ownership.
- `gpu_streaming_recenter_matches_a_fresh_stack_and_reuses_slots` (GPU): a
  streamed render at the new focus matches a fresh stack at hit IoU > 0.999 and
  depth within 5 cm; the update really reuses and retires slots.
- `gpu_published_stack_covers_a_camera_that_flew_away` (GPU): with the camera
  ~1.3 km from the built focus and no updates, the published stack has no
  region-sized holes against the GPU teacher (IoU ≥ 0.97, ≤ 2 % hole blocks).

## 7. Limits

- **Fast flight does not refresh detail.** Above the edge cap the old fine
  levels stay; coarse levels cover the view. This is deliberate, and the
  viewer's distance fallback eventually forces a full rebuild.
- **No eviction.** The atlas still fails loudly on capacity. Streaming keeps
  retired slots for two epochs, so peak occupancy is resident + edge band; the
  measured worst case is well below 512³.
- **No dynamic edits across levels.** A viewer edit still recomposes the scene
  and rebuilds the stack; Phase 8 wires the edit BVH into the streaming dirty
  set.
- **Plan cost is still per-brick active-list work.** The edge batch shares the
  occupancy descent, but each occupied brick still queries the edit index for
  its active list. That is the Phase 8/9 tuning target.

## 8. Reproduce

```bash
# CPU streaming state tests
cargo test --release -p sdf-core --test clipmap_stream

# GPU streaming equivalence and far-camera no-holes
cargo test -p sdf-gpu --test clipmap_stream

# Full flythrough (default 1200 frames at 1920x1080; see env in the example)
cargo run --release -p sdf-gpu --example clipmap_flythrough -- \
  harness/perf/clipmap_flythrough.json

# Slow path that exercises continuous streaming
SDF_FLY_FRAMES=4800 SDF_FLY_WIDTH=320 SDF_FLY_HEIGHT=180 \
  cargo run --release -p sdf-gpu --example clipmap_flythrough -- /tmp/fly_slow.json
```
