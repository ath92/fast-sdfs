# Clipmap edit performance: where the edit frame goes

**Status:** measured and fixed 2026-11-21 on `perf-improvments`, Apple M4 Pro
(Metal), Large World with `SDF_STREAM_REGION_LEVELS=9`. The window is the
viewer's default 1280×720, `SDF_DEBUG=brick-updates`, unchanged camera routes
and edit inputs. Raw traces: `/tmp/sdf-edit-perf/final` (frame CSV, edit event
CSV). Reproduction commands are at the end.

The prompt this answers is
[`clipmap-edit-performance-prompt.md`](clipmap-edit-performance-prompt.md).

## 1. The edit frame, measured

Before any change, one Add Sphere (r = 0.5 m at y = 7 m) took **292 ms** from
the stamp to the first presented image. Opt-in instrumentation splits it:

| Stage | Time | How measured |
|---|---:|---|
| stamp → planning worker joined | **193 ms** | edit event log, worker spawn to join |
| … of which the worker thread itself | 173–178 ms | `EditWorkerReport` wall clock |
| worker joined → revision published | 9 ms | host bake submission + publication |
| publication → first presented image | **115 ms** | frame trace `present_submit` − `publish` |
| … of which GPU bake + atlas copies | 110 + 4.5 ms | GPU timestamps |
| **total** | **≈ 307 ms** | |

The same edit re-bakes **847 bricks carrying 24,832 active edit references**,
all in the publication redraw. GPU bake by level, from
`SDF_GPU_TIMESTAMPS=1`:

| level | bricks | active refs | bake ms | copies ms |
|---:|---:|---:|---:|---:|
| 0 | 160 | 643 | 0.00 | 0.83 |
| 1 | 119 | 542 | 1.00 | 0.29 |
| 2 | 109 | 560 | 1.48 | 0.29 |
| 3 | 76 | 443 | 1.55 | 0.21 |
| 4 | 64 | 514 | 2.25 | 0.17 |
| 5 | 66 | 751 | 2.61 | 0.80 |
| 6 | 60 | 1,286 | 5.89 | 0.16 |
| 7 | 85 | 5,293 | 24.27 | 0.55 |
| 8 | 54 | 7,400 | 33.65 | 0.15 |
| **9 (fixed fallback)** | **54** | **7,400** | **33.75** | **0.15** |

Where the 193 ms of planning goes (single-threaded worker, one Add Sphere):

| Worker phase | Time | Share |
|---|---:|---:|
| occupancy descent (847 dirty cells) | 117.1 ms | 73 % |
| per-brick field bounds | 16.6 ms | 10 % |
| per-brick active edit list | 12.3 ms | 8 % |
| planner rebind and reseats | 5.3 ms | 3 % |

The occupancy descent is independent per cell, so it is the part worth
parallelising; the active-list and field-bound work is a third of the cost.

Three findings drive everything below:

1. **Tracing is not the bottleneck.** The trace pass is 1.1 ms p50 in this
   configuration; the costs above are planning and baking.
2. **Coarse levels dominate the bake.** Levels 7–9 are 22 % of the bricks and
   84 % of the GPU bake time. An added sphere floating in mid-air becomes the
   nearest surface over a wide radius, so a 64 m brick's stored distances
   really do change; the per-brick scalar published bounds cannot exclude it.
3. **The fixed fallback duplicates the coarsest moving level exactly.** When
   the fallback fits the scene bounds at the coarsest moving level's brick size
   (Large World at nine levels), both grids snap to the same world lattice, so
   the same 54 bricks with the same 7,400 active references are baked twice —
   once for level 8 and once for the fallback.

## 2. The fix: copy a coincident-lattice brick instead of baking it twice

A brick whose world AABB another level baked **against the same revision** has
identical R8 samples by construction: same sample lattice, same active list,
same corpus. So the planning worker records the world brick
(`brick size, world cell`) of every brick it prepares; when the fixed fallback
reaches a brick with the same key, it reuses that brick's field bounds, skips
the active-list and field-bound work, and the renderer copies the 8³ staging
block into the fallback's atlas slot instead of dispatching the fold.

Guards: same brick size, same world cell, same revision, same transaction. The
copy runs after the source level's submission in the same queue, so the source
staging bytes are already written. The fallback keeps its own slot, its own
pointer grid, and its own retirement, so slot lifetime and copy-on-write are
unchanged. `SDF_EDIT_ALIAS=0` restores the duplicate bake for A/B runs.

## 3. Result

Median of three interleaved runs per configuration, same binary.

### Isolated Add Sphere, nine independent levels

| | p50 | p95 | p99 | worst hitch | stamp → present | refs baked |
|---|---:|---:|---:|---:|---:|---:|
| before | 13.25 | 15.26 | 65.92 | **121.30 ms** | **292 ms** | 24,832 |
| after | 13.70 | 14.60 | 69.45 | **88.50 ms** | **255 ms** | 17,432 |

Worst hitch −27 %, input-to-present −13 %, p50 unchanged within 0.5 ms (the
single publication frame is still the tail; its GPU work drops from 110 ms to
around 76 ms).

### Held Add Sphere, nine independent levels

| | p50 | p95 | p99 | worst hitch | edit latency p50 / p95 | pubs |
|---|---:|---:|---:|---:|---:|---:|
| before | 10.52 | **113.63** | 117.00 | **118.12** | **957 / 1597 ms** | 11 |
| after | 10.50 | **81.66** | 83.42 | **85.20** | **783 / 1320 ms** | 11 |

Redraw p95 −28 %, p99 −29 %, worst hitch −28 %, per-stamp latency −18 %, frame
median unchanged, same number of publications. Edit references per run fall
from 286,470 to 200,532 (−30 %), and the planning worker drops from 143 ms to
132 ms per transaction at the median.

### Camera regression route (sprint and turn, nine levels)

p50 15.2 ms, p95 19.0 ms, worst 61.5 ms, 223–238 publications per run — inside
the pre-change band. One repetition recorded a single 982 ms stall with no
rebuild and no queued stream work, which points at the host rather than the
renderer.

## 4. Parallel planning worker

The worker now splits the dirty cells into level-aligned tasks of at most 32
cells and runs them on a shared work queue, so a coarse level's expensive cells
cannot leave most threads idle. Each thread owns a planner (the descent mutates
the interned prune cache, so a planner cannot be shared) and a base-active
cache; the first thread inherits the warm planner and cache from the previous
transaction and the rest start cold. Alias cells are grouped out before the
descent, so the fixed fallback's duplicate cells never reach it. Output is
assembled by primary position, so the schedule is identical to the
single-threaded worker; `a_parallel_planning_worker_schedules_the_same_bricks_as_a_serial_one`
pins that, and `SDF_EDIT_WORKER_THREADS` selects the count (`0` picks from the
machine, at most eight).

Median of three interleaved runs per thread count, same binary:

| | thread ms | worker ms (wall) | isolated edit latency | held-brush latency p50 / p95 | held-brush pubs |
|---|---:|---:|---:|---:|---:|
| 1 thread | 1 | 132 | 230 ms | 809 / 1437 ms | 4.6 /s |
| 4 threads | 4 | 68 | 166 ms | 160 / 166 ms | 15.3 /s |
| 8 threads | 8 | 55 | **152 ms** | **157 / 174 ms** | **17.5 /s** |

Redraw pacing is unchanged within the matrix (isolated p50 13.3 → 13.3,
p95 14.6 → 15.5; held-brush p50 12.0 → 12.9, p95 86.7 → 87.8), so the change
buys latency and throughput without buying frame time. The held-brush route now
keeps up with the 10 Hz stamp cadence instead of queueing: publications go from
4.6 to 17.5 per second and the stamp-to-present latency drops by about 5×. The
camera sprint-and-turn route, which runs no edits, is unchanged (p50 15.1 ms,
p95 19.2 ms, worst 44 ms).

The worker's phase times in the event log are summed CPU time across threads;
the `ms` field of the `worker` row is wall time and stays the number to compare.

## 5. Scheduling change that was measured and rejected

Streaming the planning worker's prepared bricks to the bake while it keeps
working (with an optional per-redraw budget weighted by active references) was
implemented and measured with the same matrix. It cuts the publication spike but
redistributes the same GPU work across every redraw:

| held brush | p50 | p95 | worst | stamp → present p50 / p95 |
|---|---:|---:|---:|---:|
| no change | 10.52 | 113.63 | 118.12 | 957 / 1597 ms |
| worker streaming | 18.39 | 78.39 | 80.26 | 1387 / 2575 ms |
| worker streaming + alias | 17.63 | 57.28 | 64.61 | 980 / 1590 ms |

The tail improves, but the median frame rises above the 16.7 ms budget and the
per-stamp latency gets worse because each edit now competes with camera work on
every frame. A per-redraw budget below the worker's production rate (≈1,800
references per redraw here) makes it much worse: it piles the transaction up and
raised the isolated edit to 547 ms. The code is not part of this change.

## 6. What is still unresolved

The bounds used to pad the 3³ probe grid by half the brick diagonal. Every
point is within a quarter diagonal of a probe. The edit proof now uses that
covering radius and intersects the resulting enclosure with the ordered active
field interval. Wrapped fields use the interval alone because they can jump at
repeat seams. The 0.5 m sphere schedules 411 GPU level bakes and 20 fallback
copies, down from 793 bakes and 54 copies. Active references drop from 17,432 to
7,692, including 12,693 to 5,171 on L7–L8. Fallback copies now preserve the
distance bytes, quantization metadata, and baked normals.

Three interleaved runs per build on M4 Pro / Metal at 1280×720, with nine
independent levels, eight planning threads, and AC power, gave these medians.

| Isolated Add Sphere | Before | Tighter bounds and full alias copies |
|---|---:|---:|
| GPU bake and copies | 78.25 ms | 67.72 ms |
| Stamp to first submitted edited image | 179.23 ms | 156.94 ms |
| Worst redraw gap | 93.66 ms | 83.66 ms |
| Redraw p95 | 15.52 ms | 15.64 ms |
| Startup to first submitted image | 10.97 s | 11.26 s |

The savings in references and time differ because a coarse dispatch can still
contain expensive bricks. L8 alone takes 32.64 ms in the new run. The startup
measurement includes the initial plan, bake, and bounds seeding.

In one matched walking run, both builds presented all 12 deterministic
stamps and drained the backlog. Redraw p95 went from 80.37 to 51.48 ms and
stamp-to-present p95 from 162.29 to 147.82 ms. In one camera-only sprint and
turn, redraw p50/p95 went from 17.34/20.59 to 17.34/20.47 ms, with the same
peak and final focus lag.

The viewer now batches Add Sphere stamps that arrive while an authored edit
is in flight. A matched 720p Metal run with nine independent levels and 12
deterministic stamps, one every two redraws, reduced authored revisions from
12 to 5. Both builds presented every stamp. Redraw p95 over the run went from
74.08 to 19.51 ms and per-stamp latency p95 from 1,042.01 to 256.75 ms.

The remaining work, in order of expected return:

1. **Reuse previous raw field samples in coarse bricks.** A CPU probe using the
   GPU's ordered f32 fold found that all samples in the remaining L7–L8 jobs
   were unchanged for this sphere. Copying quantized R8 sub-blocks would lose
   the raw distances needed to recompute the brick-wide scale and cross-block
   normal stencils. A bounded raw-sample cache is one way to reuse the old fold
   for exact append-only hard unions.
2. Share one interned scene arena between worker threads with per-thread prune
   caches. Each cold planner costs 5–8 ms to build, which is most of what is
   left of the worker's fixed cost.

## 7. Instrumentation added

All of it is opt-in and off by default; the normal path is unchanged.

- `SDF_VIEWER_TRACE` frame CSV is unchanged, so existing analyses keep working.
- `SDF_EDIT_TRACE=<csv>`: one row per edit event (`stamp`, `queued`, `worker`,
  `bake`, `publish`, `present`, `rejected`) with stamp id, revision, level,
  bricks, active references, chunks, copied bricks, host and GPU time, backlog,
  and atlas slots.
- `SDF_GPU_TIMESTAMPS=1` with `SDF_GPU_SPANS=<jsonl>`: GPU spans per level for
  the bake dispatch and the atlas copies, plus the trace pass. Timestamps are
  resolved once per frame and read back asynchronously, so a profiling run never
  waits on a mapped buffer.
- `SDF_BRUSH_FIXED=1` (`SDF_BRUSH_EVERY`, `SDF_BRUSH_STAMPS`): deterministic
  held-brush stamp sequence, so two configurations author the same stamps even
  when their redraw rates differ.
- `SDF_EDIT_WORKER_THREADS=n`: planning threads (`0` picks from the machine).
- The edit log records `worker` rows for the planner, occupancy, active-list and
  field-bound phases plus the thread count, and presentation events do not need
  a frame trace.
- `scripts/edit_perf.py`: summarizes frame and event CSVs (percentiles, edit
  latency, per-level bake table, GPU spans) and writes JSON.

## 8. Reproduce

```sh
# Isolated edit, nine independent levels, with attribution
SDF_SCENE=large_world SDF_DEBUG=brick-updates SDF_STREAM_REGION_LEVELS=9 \
SDF_EDIT_AT=15 SDF_EDITS=add:0,0,7,0.5 SDF_EXIT_AFTER_FRAMES=80 \
SDF_VIEWER_TRACE=/tmp/iso-frames.csv SDF_EDIT_TRACE=/tmp/iso-events.csv \
SDF_GPU_TIMESTAMPS=1 SDF_GPU_SPANS=/tmp/iso-spans.jsonl \
cargo run --offline --release -p sdf-app

# Held brush
SDF_SCENE=large_world SDF_DEBUG=brick-updates SDF_STREAM_REGION_LEVELS=9 \
SDF_AUTOPILOT=8 SDF_AUTOPILOT_BRUSH=1 SDF_AUTOPILOT_FRAMES=135 \
SDF_EXIT_AFTER_FRAMES=175 SDF_VIEWER_TRACE=/tmp/brush-frames.csv \
SDF_EDIT_TRACE=/tmp/brush-events.csv cargo run --offline --release -p sdf-app

# A/B the fixes with one binary
SDF_EDIT_ALIAS=0 <same command>          # duplicate bake, previous behavior
SDF_EDIT_WORKER_THREADS=1 <same command> # serial planning worker

# Summary
python3 scripts/edit_perf.py --frames /tmp/iso-frames.csv --events /tmp/iso-events.csv
```


## 7. Follow-up (2026-11-22): fBMSDF world edit locality

The compact `fbm_world_500m` scene exposed a general edit-proof bug: the
ordered field interval seeded its union fold with the whole line instead of the
min identity, so a terrain-only brick's published bounds were
`[-inf, +inf]`. One added sphere dirtied 114,285 of 142,972 bricks. The fix seeds
`[+inf, +inf]`, uses the sign-only proof for surface-free bricks, and folds the
edit interval into reused bounds. The same scripted add drops to 80 dirty
cells / 32 baked bricks and ~70–95 ms to first presented image; streamed and cold
renders are pixel-identical. See
[`fbm-world-scene.md`](fbm-world-scene.md) §5.
