# Camera-following streaming (Phase 7)

**Status:** implemented on `feature/clipmap-streaming`, 2026-11-16. This is the
Phase 7 slice of [`PLAN.md`](../PLAN.md) §7: whole-brick recentring, edge-band
dirty detection, slot reuse/retirement, a budgeted incremental bake, and a
scripted flythrough. Dynamic edits remain Phase 8.

The large-world viewer additionally pins world-anchored fine patches around
tagged thin features; see [selective detail](selective-detail.md). These share
the atlas but are excluded from streaming slot reuse.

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

`ClipmapStream` owns the published [`Clipmap`] and the active
`PendingUpdate`. The tracer keeps using the published origins and maps until a
coherent update is ready. `publish` retires leaving slots through the shared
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

### What triggers a recenter

When the camera focus moves at least one level-0 brick (25 cm) from the
published focus, the streamer can start a recenter. Normally it chases at
most `SDF_STREAM_STEP` metres (1 m by default). Transactions use an entering
band cap of 60,000 bricks by default. The HUD reports “stream catching up”
while the published focus closes the gap.

At the viewer's old distance-scaled fly speed (~63 m/s for the large world) the
band is far over the cap, so the stack is deliberately held on the coarse
levels. The world now defaults to **8 m/s** (`SDF_FLY_SPEED` overrides it) and
the per-frame work limit to **8192** (`SDF_STREAM_BUDGET`). In the viewer,
camera-only planning uses a soft **6 ms** lane and edit planning uses **2 ms**.
`SDF_STREAM_CAMERA_MS` sets the camera lane; `SDF_STREAM_PLAN_MS` overrides
both.
Shift multiplies speed by 4, which can still exceed the cap. The HUD
reports skipped recenters, and `B` does a full rebuild at the current camera.
The viewer keeps requesting incremental updates even after the camera stops.
After 30 consecutive skips the streamer allows one oversized catch-up update
using its per-frame planning and bake budgets. The last published stack stays
visible while this work runs.

### Latest-camera scheduling

The large-world viewer prioritizes the current camera. If the camera reverses
or substantially outruns an in-flight camera-only recenter, the scheduler can
redirect it between acknowledged bake batches. Compatible staged bricks and
already checked empty regions carry over by world position. Slots from
discarded work go through normal delayed retirement. Retargeting can happen
once between publications so ordinary camera movement leaves time to finish a
batch. Authored edits continue to publish in order.

When the published focus falls substantially behind the camera, the scheduler
can take a larger step within the entering-band budget. It can publish the
near levels and their parent seam first while the outer levels keep providing
coverage. If a preferred outer move exceeds the cap, the streamer can still
advance the near levels when their seam remains covered. When the eye leaves
the published L0 cube, the default camera scheduler stages the finest windows
directly at the eye. It moves only the levels needed to keep the new windows
nested, with the previous coverage visible until publication. If the eye
also leaves the replacement's fine window, that replacement can be retargeted.
Set `SDF_STREAM_LATEST_CAMERA=0` to disable camera retargeting and direct
recentering. The animation benchmark uses the previous scheduler by default.
Set `SDF_ANIM_LATEST_CAMERA=1` to enable the new mode and compare focus lag,
frame pacing, retargets, and staged bricks retained in its JSON summary.

### Near-first recenter (default)

When the camera needs both near and outer levels to move, the first publication
moves levels 0 and 1 together and updates any affected level 2 shell cells in
the same transaction. The outer origins catch up on the next eligible camera
turn. The scheduler uses a whole-stack recenter if the split would break
nesting between neighboring levels.

This is the default for the viewer and the animation benchmark. Set
`SDF_STREAM_SPLIT_RECENTER=0` or `SDF_ANIM_SPLIT_RECENTER=0` to compare against
a whole-stack recenter. The benchmark summary records the selected mode, and
the benchmark drains deferred outer work when checking convergence.

The three-run AC A/B on `capsule_walk_control` (720p, 300 realtime frames,
whole-ring coverage, 6 ms camera lane, latest-camera scheduler) is in
[`harness/perf/experiments/ac_streaming_2026-11-22`](../harness/perf/experiments/ac_streaming_2026-11-22):

| Mode | Publications | Rate | Frame p50 / p95 / p99 | Update CPU p95 |
|---|---:|---:|---:|---:|
| whole-stack | 120 (119–123) | 22.3/s | 12.71 / 17.46 / 20.20 ms | 11.75 ms |
| near-first (default) | **166 (164–166)** | **30.6/s** | **11.97 / 15.06 / 17.50 ms** | **9.77 ms** |

The split publishes ~38% more camera updates and lowers the frame, planning and
pending tails on this route. It can upload the L2 pointer grid twice, so keep
the opt-out for A/B and for routes where whole-stack publication is cheaper.
Under production region coverage the split is roughly neutral (191 publications
without it, 182 with it, at the same 6 ms lane), but it still lowers the median.

### Independent near regions

Large World enables independent L0 regions when streaming is enabled.
Use `SDF_STREAM_L0_REGIONS=0` for the original ring streamer or `=1` to
enable regions in another streaming scene. L1 keeps its full map so it can supply the field for unresolved L0
cells. Known-empty L0 cells still own their space. Recenters preserve resolved
world cells in the overlap and move only the origins needed to keep the
stack nested. Entering L0 cells can use L1 as soon as those origins publish.

L0 work is divided into world-aligned regions of up to 8³ bricks. The
scheduler admits nearby regions in the current view first. Completed regions
become visible after their bake submissions and upload only the corresponding
2 KiB or smaller pointer boxes. Edits can interrupt a region batch, update
the L1 fallback and resident L0 at the same revision, then resume filling L0
against that revision. Parent origin changes still use coherent transactions.

Set `SDF_STREAM_REGION_LEVELS` to the number of finest levels that can
publish regions independently. Use `0` for the original rings, `2` for
L0–L1 backed by L2, or `3` for L0–L2 backed by L3. The streamer starts
with the coarsest moved regional level, then gives finer levels a turn as
batches publish. Unresolved cells can fall back through multiple levels.
When both L0 and L1 are regional, the two origins follow the requested
focus together. Coarser parents can keep their existing origins where
they still enclose the moved windows.
Regional publications refresh the touched 4³ occupancy blocks on L2 and
coarser levels. The tracer can jump over a block only when every cell is
resolved empty. A block with unresolved cells still needs ancestor traversal.
Retaining more parent coverage uses more atlas slots, and coarser moving
levels outside this count still group origin updates when nesting requires
it. The count takes precedence over the earlier L0 and L1 environment flags.

The compact fBMSDF world (`fbm_world_500m`) defaults to
`RingRegions(2)`: its 4 m base makes level-0 bricks only 6.25 cm, and with
only level 0 regionized a 1 m camera step could drag the whole L1 fallback
and re-plan ~122k terrain cells. Regionizing L1 as well (L2 is the fallback)
cut the measured cost of four 1 m recenters from 116 ms to 19.8 ms for 1.4
extra atlas points. See [`fbm-world-scene.md`](fbm-world-scene.md) §4.

In Large World, `SDF_STREAM_REGION_LEVELS=9` makes all nine moving levels
independent. This mode builds a separate fixed grid over the scene bounds.
Its world-space brick lattice starts at L8's resolution and grows coarser
only as needed to fit the bounds. It allocates atlas slots only for
occupied bricks, with a 64³ pointer grid for lookup. Camera moves leave the
fixed map in place. Rays use it where no moving level covers them or where
every covering level is unresolved. A resolved empty cell still owns its
region.

In-bounds edits update affected fallback bricks in the same revision
publication as the moving levels. If an edit expands the scene beyond the
fixed grid's bounds, the viewer refits the map through its rebuild path.
Scenes with unbounded bounds use a complete moving fallback instead.

To reproduce a sprint followed by a turn without moving the eye, run

```sh
SDF_SCENE=large_world SDF_DEBUG=brick-updates \
SDF_AUTOPILOT=32 SDF_AUTOPILOT_FRAMES=90 SDF_AUTOPILOT_LOOK_BACK=1 \
SDF_EXIT_AFTER_FRAMES=280 SDF_VIEWER_TRACE=/tmp/l0-regions.csv \
cargo run --offline --release -p sdf-app
```

For a longer stress route that reaches the outer rings, set
`SDF_AUTOPILOT_LEVEL=1` to hold altitude and aim down, and use
`SDF_AUTOPILOT=192 SDF_AUTOPILOT_FRAMES=315 SDF_EXIT_AFTER_FRAMES=465`.
This route covers about 1 km. The autopilot advances a fixed distance per
redraw, so these settings specify distance and route rather than wall-clock
speed.

For the held Add Sphere route, the autopilot walks level, aims down and
uses the normal center-pixel pick and repeats at up to 30 stamps per second
starting at frame 15.

```sh
SDF_SCENE=large_world SDF_DEBUG=brick-updates \
SDF_AUTOPILOT=8 SDF_AUTOPILOT_BRUSH=1 SDF_AUTOPILOT_FRAMES=135 \
SDF_EXIT_AFTER_FRAMES=175 SDF_VIEWER_TRACE=/tmp/held-brush.csv \
cargo run --offline --release -p sdf-app
```

The CSV records which level published regions and how many, allocated atlas
slots, brush pick and authoring times, and the stream planning, bake and
publication times.

For the FBM regional streaming baseline, run the same stop/turn route with
both planners:

```sh
for mode in off on; do
  SDF_SCENE=fbm_world SDF_STREAM_REGION_LEVELS=4 SDF_SHADOWS=1 \
  SDF_GPU_CLASSIFY="$mode" SDF_AUTOPILOT=6 SDF_AUTOPILOT_FRAMES=120 \
  SDF_AUTOPILOT_LOOK_BACK=1 SDF_EXIT_AFTER_FRAMES=680 \
  SDF_VIEWER_TRACE="/tmp/fbm-$mode.csv" SDF_GPU_TIMESTAMPS=1 \
  SDF_GPU_SPANS="/tmp/fbm-$mode.jsonl" cargo run --offline --release -p sdf-app
done
```

Join the GPU span `frame` to the viewer CSV's `gpu_frame`. The classifier
reports per-pass `sdf-classify-*` spans, level bake spans
(`classify-bake-l*`), and an atlas copy span (`classify-copies`).
In the CSV, `classifier_completed_submit_us` links a collected result to
its `classifier_submitted_us` row. The readback timestamp is when the host
observed and decoded the result. That delay includes queueing and redraw
cadence. Use the region publication and render submission columns to locate
the first trace that can sample newly published data. Measuring whether
any ray actually sampled that region requires separate visibility feedback.

The pipelined viewer normally streams before waiting for its previous frame.
If a classifier result is outstanding, it uses that same frame fence before
polling the result. The previous frame was queued after the classifier work.
This lets the viewer collect and publish the result on the next redraw even
when the GPU is still finishing that work at the start of the redraw.
On that redraw, the stream first checks if the completed region is still
usable at the current camera pose. It publishes a ready regional batch before
planning more work, so it can submit the next classifier batch within the
same candidate budget. Whole-origin and edit publications still use their
transaction-wide readiness checks.

To check which regions become visible, run the headless FBM primary-ray
diagnostic against fresh builds at matching poses and scene content:

```sh
for mode in off on; do
  SDF_GPU_CLASSIFY="$mode" SDF_SHADOWS=1 cargo run --offline --release \
    -p sdf-gpu --example fbm_world_coverage > "/tmp/fbm-coverage-$mode.csv"
done
```

The 320×180 diagnostic uses four regional levels, advances 0.1 m per step,
and stops and looks back at frame 120. It records which level supplies each
primary surface hit. The CSV compares fresh-build surface pixels with the
streamed result and reports coarser hits and missing hits separately, including
counts for pixels the fresh build serves from L0/L1. Both paths use the
same forward focus bias. The CSV reports requested-focus error and L0/L1
origin errors separately, since the published focus can match even when
a retained level has a different origin. A second fresh
build on the last published lattice separates that effect from a remaining
streaming gap. The diagnostic reports how many surface-bearing regional
publications contributed a primary hit and when they first did so.
This measures surface hits rather than every traversal lookup. Synchronous
readback makes the run a coverage diagnostic. Use the viewer route above for
wall-clock frame pacing.

For a deterministic headless held-brush target, issue an additive sphere stamp
at a chosen cadence and record edit-to-visible latency, max queued,
publications, and frame percentiles:

```sh
# 10 Hz baseline at 60 fps.
SDF_EDIT_HELD_BRUSH=1 SDF_EDIT_EVERY=6 SDF_EDIT_FRAMES=240 \
SDF_EDIT_SCENE=world SDF_EDIT_WIDTH=1280 SDF_EDIT_HEIGHT=720 \
cargo run --offline --release -p sdf-gpu --example clipmap_edit_stress -- \
/tmp/held-brush.json

# Target: one authored stamp per frame.
SDF_EDIT_HELD_BRUSH=1 SDF_EDIT_EVERY=1 SDF_EDIT_FRAMES=240 \
SDF_EDIT_SCENE=world SDF_EDIT_WIDTH=1280 SDF_EDIT_HEIGHT=720 \
cargo run --offline --release -p sdf-gpu --example clipmap_edit_stress -- \
/tmp/held-brush-1perframe.json
```

The viewer's deterministic fixed brush uses `SDF_BRUSH_EVERY` redraws (default
6), while the wall-clock autopilot spray targets 30 Hz, about every second
frame at 60 fps. `SDF_BRUSH_EVERY=1` makes the deterministic route stamp every
redraw.

The headless queue bound is backpressure, not loss: when 16 revisions are
queued, `queue_revision` returns false and the benchmark retries the refused
revision instead of dropping intermediates. Conservative revisions now verify
per-brick reuse before reserving replacement slots. Coalescing held stamps into
one revision per publication window was tried and rejected: it lowered edit
latency but raised frame p50/p95 to 82/98 ms. Reducing per-revision
planning/bake cost without coalescing is the next step.

`gpu_held_brush_backlog_publishes_every_revision_in_order` queues six stamps
before publishing and checks every authored revision publishes in order. This
is a correctness gate; timing remains a benchmark because it depends on the
host GPU.

Local edits can prepare occupancy and brick bake inputs on a CPU worker.
The viewer keeps tracing the published revision while the worker classifies
the dirty cells. Other edit planning can pause between occupancy checks
and resume on a later redraw. After the bakes are queued, edits on stable
origins publish changed 4³ pointer blocks and their occupancy summaries
atomically across the affected levels. Moved maps and broad edits still
upload full grids.

### Watch brick updates in the viewer

Choose **Debug → Brick updates**, or launch with `SDF_DEBUG=brick-updates`.
Newly visible bakes share a hue that changes with each publication. The latest
batch stays bright until another one arrives, the previous three batches dim,
and the rest of the scene stays gray. This includes fine-detail bakes from
edits and uses the rendered surface of each brick.

### World-page sprint and teleport prototype

Enable the prototype for a streamed world with:

```sh
SDF_SCENE=fbm_world SDF_STREAM_WORLD_PAGES=1 SDF_GPU_CLASSIFY=on \
SDF_SHADOWS=1 cargo run --offline --release -p sdf-app
```

It replaces the viewer's selected region count with five independently
streamed moving levels and a pinned coarse world map for bounded scenes.
A cold jump can trace the coarse map before destination streaming finishes.
The L0/L1 cache retains 4³-brick pages by world coordinates when they leave
the moving windows. It projects cached entries back into the existing GPU
pointer grids during admission. This keeps the tracer's bounded grid lookup
in the prototype. The cache retains at most 2,048 pages and 16,384 surface
slots, with headroom for new atlas reservations. Publishing a geometry edit
invalidates retained pages, including their known-empty cells.

During fast travel the stream leads the focus in the direction of motion
within the near window. Sampled primary rays report unresolved fine cells
whose hits came from a coarser map. Those asynchronous requests rank
regional work, and feedback from before a large movement or turn is discarded.
The GPU classifier offers one background batch after presentation, with a
candidate cap and a 2 ms scheduling target estimated from GPU timestamps when
available. Atlas copies get an allowance if their timestamps are unavailable.

Run the headless routes against the same fresh-build controls:

```sh
SDF_STREAM_WORLD_PAGES=1 SDF_GPU_CLASSIFY=on SDF_SHADOWS=1 \
  cargo run --offline --release -p sdf-gpu --example fbm_world_coverage -- teleport
for mode in 0 1; do
  SDF_STREAM_WORLD_PAGES="$mode" SDF_GPU_CLASSIFY=on SDF_SHADOWS=1 \
    cargo run --offline --release -p sdf-gpu --example fbm_world_coverage -- sprint-return
done
```

The teleport route starts outside the moving maps and checks that the first
destination frame hits the pinned map. The sprint route goes out at 32 m/s,
pauses, then sprints back. Its CSV reports restored slots, pending work and
visible coverage at matched poses.

For frame pacing, run the native viewer with the same trace resolution and
GPU timestamps enabled in both modes.

```sh
for mode in 0 1; do
  SDF_SCENE=fbm_world SDF_STREAM_REGION_LEVELS=4 SDF_SHADOWS=1 \
  SDF_STREAM_WORLD_PAGES="$mode" SDF_GPU_CLASSIFY=on \
  SDF_AUTOPILOT=32 SDF_AUTOPILOT_LEVEL=1 SDF_AUTOPILOT_FRAMES=120 \
  SDF_AUTOPILOT_LOOK_BACK=1 SDF_EXIT_AFTER_FRAMES=480 \
  SDF_GPU_TIMESTAMPS=1 SDF_VIEWER_TRACE="/tmp/fbm-sprint-$mode.csv" \
  SDF_GPU_SPANS="/tmp/fbm-sprint-$mode.jsonl" \
    cargo run --offline --release -p sdf-app
done
```

Compare redraw intervals during the moving portion. To test cheaper shadows
with the prototype, repeat that run with `SDF_SHADOW_DISTANCE=32`.

In the Metal check, the first destination frame traced 43,212 primary surface
pixels on the pinned map before any destination bake. The headless sprint and
return restored 2,053 fine atlas slots. On the native 720p trace, the moving
redraw p95 was 26.6 ms for the four-region baseline, 44.7 ms for the prototype,
and 38.1 ms for the prototype with 32 m shadows. The default-shadow prototype's
GPU trace pass p95 rose from 24.9 ms to 44.3 ms, even though all its classifier
batches were submitted after presentation. At the end of the outbound sprint,
the coverage diagnostic also found 377 missing surface pixels out of 50,018
reference hits with the prototype and 7 with the four-region baseline. The
prototype remains opt-in.

#### Optional coarse-to-fine fade

Add `SDF_STREAM_LOD_FADE=1` to the world-page launch command to ease compatible
regional promotions over eight traced frames. The tracer checks for a nearby
parent crossing with a similar normal before easing depth and shading. Changes
in silhouette coverage and geometry edits still appear at publication.

The `sprint-hold` route stops the camera and reports frame-to-frame changes
for the fade, the hard switch on the identical published snapshot, and a
fully resolved build on the same lattice.

```sh
SDF_STREAM_WORLD_PAGES=1 SDF_STREAM_LOD_FADE=1 SDF_GPU_CLASSIFY=on SDF_SHADOWS=1 \
  cargo run --offline --release -p sdf-gpu --example fbm_world_coverage -- sprint-hold
```

In one paired Metal run, the worst frame had 12,215 pixels move by more than
2 cm in ray depth with the fade, down from 14,734 with the hard switch. The
worst RGB change count and silhouette changes did not improve. The native
sprint's moving-redraw p95 was 49.0 ms with the fade and 46.0 ms without it in
a single run per mode. The fade is disabled by default.

### Static-world cache on the regular clipmap

`SDF_STREAM_STATIC_CACHE=1` keeps a bounded in-memory cache of 4,096 completed
camera region plans. The key is the level, world-brick origin and region
dimensions. A hit reuses the occupied and empty decisions. The normal bake
still supplies the samples. `SDF_STREAM_STATIC_BAKES=1` also keeps up to 4,096
departing surface slots from regional levels L2 and coarser. With four regional
levels this covers L2 and L3. The cache shares the existing atlas and releases
cached slots to preserve headroom.

Both options use the CPU planner. They retain the regular moving grids and
their normal ownership rules. Cached data belongs to the immutable base;
existing edit-dominance proofs admit reuse only where the current authored
suffix leaves it valid. Affected regions take the normal planning and bake
path. Larger or unsupported edit suffixes skip cache reuse until the field can
be validated again. Nothing is persisted to disk.

```sh
SDF_SCENE=large_world SDF_STREAM_REGION_LEVELS=4 SDF_GPU_CLASSIFY=off \
SDF_STREAM_STATIC_BAKES=1 SDF_SHADOWS=1 cargo run --release -p sdf-app
```

The `fbm_world_coverage -- sprint-return` diagnostic accepts `SDF_SCENE=large_world`
for the seed-0, 1,503-edit world. In the final replay, the planning cache
alone reused 187,904 cell decisions and took 1.48 s of total planner time
versus 1.28 s for the control. With both caches enabled, the planner took
1.21 s, restored 4,067 atlas slots and matched the fresh build at settlement.
On a native out-and-back run,
the baked cache restored 2,555 slots. Return redraw p95 was 26.4 ms with the
baked cache and 25.4 ms with caching disabled. The cache is opt-in because the
reduced streaming work has yet to improve return frame pacing consistently.
Set `SDF_AUTOPILOT_RETURN=1` to replay the outbound distance after a 30-redraw
pause when `SDF_AUTOPILOT_FRAMES` is specified.

### Shadowed sprint trace on the regular clipmap

Recenters copy overlapping rows and retire slots from the departing slabs.
The bounds update stops once it finds an unresolved cell in a block. The
tracer specializes power-of-two atlas addressing and skips 8³ groups on L2
and coarser only when every cell in the group is known empty. The viewer
writes color and picking depth. The diagnostic render still produces the
normal and traversal textures.

On the Apple M4 Pro, the 720p FBM sprint with four regional levels and shadows
enabled produced these p95 ranges over two runs per build. The comparison
uses redraws 5–119 after startup.

| Phase | Before | With trace and recenter changes |
|---|---:|---:|
| Redraw interval | 25.75–25.98 ms | 24.97–25.57 ms |
| GPU trace | 24.82–25.13 ms | 23.28–23.87 ms |
| CPU recenter | 1.37–2.36 ms | 0.39–0.46 ms |
| CPU publication | 2.09–2.74 ms | 1.46–1.57 ms |

```sh
SDF_SCENE=fbm_world SDF_STREAM_REGION_LEVELS=4 SDF_SHADOWS=1 \
SDF_GPU_CLASSIFY=off SDF_STREAM_WORLD_PAGES=0 \
SDF_AUTOPILOT=32 SDF_AUTOPILOT_LEVEL=1 SDF_AUTOPILOT_FRAMES=120 \
SDF_AUTOPILOT_LOOK_BACK=1 SDF_EXIT_AFTER_FRAMES=180 \
SDF_GPU_TIMESTAMPS=1 SDF_VIEWER_TRACE=/tmp/fbm-sprint.csv \
SDF_GPU_SPANS=/tmp/fbm-sprint.jsonl cargo run --offline --release -p sdf-app
```

Repeat with `SDF_GPU_CLASSIFY=on` to compare classifiers. In two runs per
mode, GPU classification lowered CPU planning p95 from 4.22–4.29 ms to
0.91–1.14 ms. Redraw p95 was 24.63–25.34 ms with GPU classification and
24.89–25.80 ms with CPU classification. The trace accounts for most of
the redraw interval in this configuration.

With `SDF_SHADOWS=1`, the native `clipmap_static_profile --native` produced
identical RGB, primary hit masks and depth at the Large World hero-eye,
hero-air and cave poses with the atlas and occupancy optimizations on and
off. Set `SDF_STATIC_CAPTURE_DIR` to export those buffers. For comparison,
`SDF_TRACE_SPECIALIZE_ATLAS=0` and `SDF_TRACE_MACRO_OCCUPANCY=0` disable
the corresponding trace optimizations. `SDF_VIEWER_PRESENT_ONLY=0`
restores the diagnostic render in the viewer.

### Fixed coarse fallback for teleports

`SDF_STREAM_FIXED_FALLBACK=1` adds one scene-wide coarse grid behind the
regular clipmap in the generated worlds. The grid covers the full scene
through camera moves, so the viewer can draw a destination while the
moving stack catches up. This option works with either classifier.

```sh
SDF_SCENE=fbm_world SDF_STREAM_REGION_LEVELS=4 SDF_SHADOWS=1 \
SDF_GPU_CLASSIFY=on SDF_STREAM_FIXED_FALLBACK=1 cargo run --release -p sdf-app
```

On the 700 m teleport replay, the first destination frame got 43,212 surface
hits from the fixed grid with either classifier. The fresh destination had
43,248 surface hits. The regular clipmap without the fixed grid had zero
destination hits in the sampled frames through frame 32. Both fixed-grid
runs matched a fresh build on the settled lattice. The extra grid used
about 10,100 atlas slots on the native FBM scene and added about 0.2 s to
the first render. Sprint redraw p95 stayed around 25 ms.

Outside the moving stack, the renderer uses an 8 ms CPU planning lane for
camera work while the fixed map draws. The CPU can reject large empty
boxes in one check. GPU classification resumes once the moving stack
covers the camera and any CPU cursor has finished. Edits keep their
usual classifier. `SDF_STREAM_TELEPORT_PLAN_MS=0` restores the normal camera
planner and time budget during the jump.

The native viewer without the fixed map paused for 1.71–1.73 s at the jump
to rebuild. With the fixed map and teleport planning lane, the next redraw
arrived in 15.5–15.6 ms with GPU classification enabled. The moving focus
came within 1 m of its target after 0.76–0.77 s, versus 1.72 s with the fixed
map and GPU classification alone. Fine regions continued to fill after
the moving focus reached the destination.

Set `SDF_AUTOPILOT_TELEPORT_M=700` to start the viewer 700 m along negative X
from its opening pose and jump back after eight redraws. The headless
coverage replay accepts `teleport` and the same fallback and classifier
settings.

## 3. Planning and budget

`CellPlanner` lowers the scene once per level and keeps the interned arena.
`occupied` plans a **batch** through one shared octree descent (the same descent
as the full planner) instead of one independent path per brick. A cold batch is
the expensive case; the cache makes later edge batches cheap.

`ClipmapStream::plan_pending` takes a bounded sample of the finest pending
levels, sorts only that sample by front-facing/distance, and returns the
occupied bricks as `StreamJob`s. With the cell-volume budget, the renderer
checks its soft 2 ms CPU budget between planning calls. Empty edge cells
consume the cell budget without receiving an atlas slot or bake job.

For camera-only work, the viewer budgets octree checks and resumes the same
traversal on the next frame. Each check costs one unit even if it proves a
large region surface-free. The clock is checked between batches of at most
64 checks and their bake preparation. The camera lane default depends on the
coverage: **6 ms for whole rings**, **4 ms for independent near regions**
(production). Edits keep the separate 2 ms lane. `SDF_STREAM_CAMERA_MS` sets
the lane, `SDF_STREAM_PLAN_MS` overrides both lanes, and
`SDF_STREAM_CAMERA_WORK_BUDGET=0` restores the old cell budget and capped camera
steps. The benchmark enables the mode with `SDF_ANIM_CAMERA_WORK_BUDGET=1`;
`SDF_ANIM_CAMERA_MS` sets its lane, or the explicit `SDF_ANIM_PLAN_MS` value
when that is set. Transactions carrying edits, and streams using camera/edit
interleaving, use the cell budget.

Three-run (rings) and five-run (regions) 720p camera-only A/Bs on AC power
with the latest-camera scheduler are in
[`harness/perf/experiments/ac_streaming_2026-11-22`](../harness/perf/experiments/ac_streaming_2026-11-22):

| Coverage | Lane | Publications | Frame p50 / p95 / p99 | Peak pending |
|---|---:|---:|---:|---:|
| whole rings | 4 ms | 89 (75–101) | 10.64 / 14.41 / 16.77 ms | 30.2k |
| whole rings | **6 ms (default)** | **166 (164–166)** | 11.97 / 15.06 / 17.50 ms | 26.2k |
| near regions | **4 ms (default)** | **237 (196–266)** | 9.26 / 12.09 / 14.13 ms | 7.5k |
| near regions | 6 ms | 182 (168–200) | 6.54 / 12.93 / 16.47 ms | 7.3k |

Rings need the longer lane to finish a whole-stack transaction; regions publish
smaller groups and prefer the shorter lane, which also lowers p99 and the
backlog. `SDF_STREAM_CAMERA_MS` or `SDF_ANIM_CAMERA_MS` overrides either. At
1080p the render itself already exceeds the 60 Hz budget, so use 4 ms or less
when tracing there.

`SDF_VIEWER_TRACE` records CPU time spent on occupancy descent, active-edit
selection, and field-bound sampling. Set `SDF_ANIM_PLAN_TIMINGS=1` to collect
the same breakdown in the animation benchmark. Its summary reports totals
over the measured frames, and the JSONL records each frame.
For deeper measurements, `SDF_ANIM_OCCUPANCY_PROFILE=1` adds a summary of the
CPU time for rejected and surviving interval checks and subtree pruning. It
counts a rejection as large when it clears at least 64 candidate cells inside
the requested box. Run this separately from frame-pacing measurements because
it times individual checks inside the descent.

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
around the current camera. The performance window (**P**, or the **Performance**
button; hidden by default) reports recenters, baked and retired bricks, and
pending edge work. **F** toggles the first-person camera, which locks and hides
the pointer so mouse motion looks around in place; **F** or **Esc** releases it.

```bash
SDF_SCENE=large_world cargo run --release -p sdf-app
#   camera movement starts budgeted edge updates automatically
#   SDF_FLY_SPEED=8 sets metres per second (Shift = 4x)
#   SDF_STREAM_BUDGET=8192 sets the per-frame brick budget
#   SDF_STREAM_MAX_EDGE=60000 sets the entering-band cap
#   SDF_STREAM_STEP=1.0 sets the normal recenter step (metres)
#   SDF_STREAM_LATEST_CAMERA=0 uses the previous fixed-step scheduler
#   SDF_STREAM_CAMERA_MS=4 sets the camera lane (rings default to 6 ms)
#   SDF_FOCUS_BIAS=0.1 (default) shifts the stack 1.6 m forward; 0 centres it
#   B = full rebuild at the current camera
```

**Forward focus bias.** `SDF_FOCUS_BIAS` is a fraction of level 0's extent
(16 m for the world): the default `0.1` puts the fine cubes 1.6 m ahead of the
eye; `0.25` puts them 4 m ahead. The initial build and every streaming step use
the same biased focus. Keep it small: rotating the camera rotates the bias
direction, so a large value can trigger several metres of recenter churn. The
HUD prints the current bias. `SDF_FOCUS_BIAS=0` restores eye-centred placement.

Three AC region runs per mode on the straight walking route:

| Bias | Camera publications | Frame p50 / p95 | Peak lag |
|---|---:|---:|---:|
| 0 | 201–219 | 7.58–8.81 / 11.59–11.97 ms | 1.87 m |
| **0.1 (default)** | **254–262** | 7.99–8.42 / 11.43–11.63 ms | 2.56 m |

The turning `camera_only` route was neutral on publication count (163–176 vs
164–174), with a slightly better median but ~0.3 m more lag. The walking cutter
was neutral (99–100 advances, age p95 ~97–99 ms). A 0.1 bias is therefore the
default; larger values remain a tuning knob and need turn/reversal checks.

A headless autopilot drives the same update path:

```bash
SDF_SCENE=large_world SDF_AUTOPILOT=8 SDF_EXIT_AFTER_FRAMES=600 \
  cargo run --release -p sdf-app
# stream: ... recenters ... skipped
```

If the camera gets more than 75 % of the draw distance from the published focus,
the viewer falls back to a full rebuild rather than rendering past the stack's
coverage.

## 6. Measured

Reference Apple M4 Pro (Metal). Raw flythrough data:
[`harness/perf/clipmap_flythrough.json`](../harness/perf/clipmap_flythrough.json).

| Run | Frames | Resolution | Budget | Render p50 / p95 | Frame p50 / p95 / p99 | Recenters | Edge baked |
|---|---:|---:|---:|---:|---:|---:|---:|
| committed path (20 s) | 1200 | 1920×1080 | 4096 | 11.4 / 16.5 ms | 11.4 / 16.5 / 38.3 ms | 7 | 6,776 |
| committed path (20 s) | 1200 | 320×180 | 4096 | 1.5 / 3.0 ms | 1.5 / 3.3 / 23.1 ms | 7 | 6,776 |
| slowed path (80 s) | 4800 | 320×180 | 4096 | 1.5 / 3.8 ms | 1.5 / 20.0 / 25.2 ms | 167 | 58,393 |

The 20 s path moves up to ~1 m/frame. The entering band is then far over the
cap, so most frames intentionally keep the published stack; seven updates fit
where the path slows. The 80 s run exercises the incremental path continuously.
Edge work is ordered fine-to-coarse, in-frustum before offscreen, then by
distance; `StreamView` carries the camera basis and half-angle tangents.
The absolute 60 fps target remains Phase 9.

After the 2026-11-17 update pass (shared planner, box-descent edge planning,
dense window state, per-brick atlas copies) the same 1080p run performs **29
recenters and 45,887 edge bricks** at render p50 10.2 ms and frame p50 / p95 /
p99 10.3 / 24.2 / 32.4 ms. The table above is the pre-pass baseline; the p95
rise is the cost of actually following the fast path instead of skipping it.
See [PERF.md](../PERF.md) §7 and the
[performance review](clipmap-performance-review.md).

**Benchmark coverage.** `clipmap_animation` now defaults to the viewer's
production shape, independent L0 regions (`SDF_ANIM_REGION_LEVELS=1`); set
`0` for whole rings. Three-run AC comparisons at a fixed 6 ms lane and split
off are in
[`harness/perf/experiments/ac_streaming_2026-11-22`](../harness/perf/experiments/ac_streaming_2026-11-22):

| Coverage | Publications | Frame p50 / p95 / p99 | Peak pending |
|---|---:|---:|---:|
| whole rings | 120 (119–123) | 12.71 / 17.46 / 20.20 ms | 21.5k |
| near regions | **191 (190–199)** | **7.41 / 13.16 / 15.90 ms** | **7.3k** |

Region mode is the production path and clearly better on median and backlog.
It also fixes walking-cutter freshness: 99–100 advances at p95 91.5–93.7 ms,
against 6–10 at 1.23–2.73 s for rings. The opt-in camera/edit interleaving
experiment is slightly worse under regions (94–95 advances at 107 ms), so it
stays opt-in. Region mode submits more GPU work per frame, so judge display
pacing from the pipelined viewer trace; ring mode stays available for
cross-version A/B. See [PERF.md](../PERF.md) §17.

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

A measured critique of this update path, with a prioritised fix list and
acceptance criteria, is in
[`clipmap-performance-review.md`](clipmap-performance-review.md). It finds that
a 0.25 m recenter costs ~50 ms of planning plus ~13–19 ms of GPU, and that the
incremental path is sometimes no cheaper than replanning both moving levels from
scratch.

## 8. Edit revisions (Phase 8)

A recenter and an ordered edit now share one transaction. Surface-free bricks
are reused on a sign-only proof: the tracer clamps steps to the brick exit, so
their stored positive/negative magnitude can go stale without changing the
rendered surface. Reused bounds are folded with the edit interval so later
edits stay conservative and local. The stream binds a
frozen `SceneRevision` (composed scene, dense `EditList`, `EditIndex`, and lint
position), remaps the retained window, projects the change's old and new
influence boxes into the **target** window with the prune margin and closed
faces, and clears every cell an edit may change. Changed bricks copy on write:
the published slot stays live, a new slot is baked, and the old one retires only
at publish. Levels whose bricks are unaffected keep their published slots.

The streaming brush queues a stamp immediately when the authored edit queue
is idle. Hard and smooth stamps placed while an edit is in flight share the
next revision and retain their original fold order and blend radii. Each
stamp remains an individual undo command.

The seed is not the whole answer. An edit whose box misses a retained brick can
still change that brick's stored values — a small sphere can become the nearest
surface at a brick's far corner — so an interval-dominance proof marks blocks
outside the seed when the changed operand can win there. Blocks are 4³ bricks,
and their bounds come from sampling the active fold at the block's centre and
corners expanded by `L`; using loose primitive intervals instead leaves the
proof unable to exclude anything. For a smooth stamp, the operand must clear
the dominance threshold by its blend radius before a brick can be reused.
Intersections, queue overflows, and changes without a trailing-edit proof use
whole-stack invalidation. The stream refuses the revision if the atlas cannot
hold the replacement slots and keeps the published view intact.

Publication requires every planned bake to be acknowledged on the queue.
`abort` retires the transaction's unpublished slots (after any submissions that
could reference them) and leaves the published revision rendering. The GPU
corpus is revision-bound: `EditCorpus` packs the ordered tapes off the render
thread and the renderer creates new bake bind groups without touching the atlas
or trace pipeline; compiled tapes are cached by structural node hash so an
appended brush edit compiles one tape, not the whole world.

### Edit bake attribution and coincident-lattice copies

`SDF_EDIT_TRACE`, `SDF_GPU_TIMESTAMPS` and `SDF_GPU_SPANS` attribute an edit's
stamp-to-present latency across planning, bake, copies, publication, and the
presented image; see the
[edit performance findings](clipmap-edit-performance-findings.md#6-instrumentation-added).

A nine-level Large World add sphere re-bakes about 850 bricks and 25,000 active
edit references, and the fixed fallback duplicates the coarsest moving level's
lattice exactly: when the scene fits at that brick size, both grids snap to the
same world bricks. Their stored samples are identical for the same revision, so
the fallback copies the moving level's baked samples instead of evaluating the
same fold twice. That removed 7,400 references and about 34 ms of GPU bake per
edit: held-brush redraw p95 fell from 114 ms to 82 ms and stamp-to-present from
957 ms to 783 ms at the median. `SDF_EDIT_ALIAS=0` restores the duplicate bake.

The planning worker, which was the other half of the latency, splits its dirty
cells into level-aligned 32-cell tasks on a shared work queue. Each thread owns a
planner and a base-active cache; the schedule is assembled by brick position, so
it matches the single-threaded worker exactly. On eight threads the worker drops
from 132 ms to 55 ms and stamp-to-present from 230 ms to 152 ms for an isolated
edit; a held brush (10 Hz stamps) drops from 809/1437 ms to 157/174 ms at
p50/p95 because it stops queueing. `SDF_EDIT_WORKER_THREADS` sets the count, `0`
picks from the machine (at most eight).

## 9. Reproduce

```bash
# CPU streaming state tests
cargo test --release -p sdf-core --test clipmap_stream

# GPU streaming equivalence and far-camera no-holes
cargo test -p sdf-gpu --test clipmap_stream

# Latest-camera benchmark on the 8 m/s walking route
SDF_ANIM_SCENARIO=capsule_walk_control SDF_ANIM_MODE=realtime \
  SDF_ANIM_LATEST_CAMERA=1 cargo run --release -p sdf-gpu --example clipmap_animation -- \
  /tmp/latest-camera.json

# Phase 8 ordered edit transactions (CPU proof + GPU revision publication)
cargo test -p sdf-core --test clipmap_stream_edits
cargo test -p sdf-gpu --test clipmap_edits

# Coincident fixed-fallback copies, edit-latency traces, worker equivalence
cargo test -p sdf-gpu --test clipmap_stream gpu_coincident
cargo test -p sdf-core --test clipmap_stream_edits a_parallel_planning_worker
python3 scripts/edit_perf.py --frames /tmp/iso-frames.csv --events /tmp/iso-events.csv

# Full flythrough (default 1200 frames at 1920x1080; see env in the example)
cargo run --release -p sdf-gpu --example clipmap_flythrough -- \
  harness/perf/clipmap_flythrough.json

# Slow path that exercises continuous streaming
SDF_FLY_FRAMES=4800 SDF_FLY_WIDTH=320 SDF_FLY_HEIGHT=180 \
  cargo run --release -p sdf-gpu --example clipmap_flythrough -- /tmp/fly_slow.json
```
