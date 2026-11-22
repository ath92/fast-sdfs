# Capsule milestone 1: one moving terrain cutter at 720p

Implemented 2026-11-19 on the reviewed commit `6497233` plus the changes in this
worktree, then reviewed and corrected the same day. Reference device: Apple M4
Pro / Metal, macOS, AC power. Every run reports the generated world fingerprint
`0x230757f91b9fab7d` (seed 0, 1,503 edits, 2 × 2 km, selective detail on,
default atlas normals).

This is the handoff for §4 "First milestone — One moving terrain cutter at 720p"
of [the interactive-world performance plan](interactive-world-performance-plan.md).
It is a correctness pass and a fixed-eye cadence miss, not a performance pass. The measured miss and the next experiment are recorded below.

> **Review status.** The first version of this milestone was not correct. Its
> per-brick proof called a surface-free brick "clean" when the *old* edit node
> covered it wholly, which hid the base surface that a move or removal exposes.
> It also cut the proof off two bricks outside the edit AABB, which misses
> retained bricks whose field values change farther away, and it treated a
> resident brick with unknown bounds as surface-free. The fine-detail proof used
> a Euclidean distance as a field lower bound, which is not valid for a scaled
> subtree. These are fixed below, with regressions. The measurements were
> regenerated after the fixes; the earlier artifacts are preserved under
> `harness/perf/experiments/pre_review/`.

## What was implemented

### Deterministic shared workload

`crates/sdf-core/src/animation_workload.rs` now owns the cutter fixture, so the
headless harness and the live viewer cannot drift apart:

- `capsule_forward()` is `(0, -sin 40°, -cos 40°)`; `capsule_walk_x(t)` is the
  plan's `-4 + 8 (1 - |2u - 1|)` route.
- `CapsuleSample` builds the plan's exact capsule: a `rounded_box` with half
  extents `(r, |b-a|/2 + r, r)` and rounding `r`, rotated from local `+Y` onto
  `b-a` and translated to the midpoint. Its local field is `-r` on the segment
  and zero at radius `r` from the side and both end caps.
- `CutterSpec` derives the endpoints from the *same* camera sample the renderer
  uses: `a = eye + aim * 1.0`, `b = eye + aim * 4.0`, `r = 0.6 m`. The fixed
  case sweeps the aim by `25° * sin(2πt / 2)`; the walk case uses the camera
  forward.
- Four scenarios are registered in `AnimationScenario::ALL`:
  `capsule_fixed_control`, `capsule_fixed`, `capsule_walk_control`,
  `capsule_walk`. The controls sample the identical camera route with no
  cutter.
- `AnimationInstance` installs the capsule once, after the base edit list, as a
  trailing hard `Subtract`; each sample replaces that stable handle through
  `RevisionDriver::replace_transient` (or `EditSession::replace_transient`), so
  simulation poses never consume user undo.

### Viewer route

- The animation selector exposes the four capsule scenarios on the generated
  world (`AnimationScenario` filtering in `crates/sdf-app/src/main.rs`).
- Starting a capsule scenario switches the viewer to `large_world_2km` if it is
  not already there.
- `SDF_ANIM_SCENARIO=capsule_fixed SDF_ANIM_AUTOSTART=1 cargo run --release -p sdf-app`
  starts the same route headlessly at launch. `N` / the Animate row starts it
  interactively.
- The demo now runs on its own `EditSession`, forked from the authored scene, so
  animation poses, failure rebases and the final removal never touch the user's
  undo history. Scene/backend changes and authored edits are refused while a
  demo is active; the demo rebuilds from the published revision instead of
  mutating the user session.
- The scenario lens is applied (`fov_y`), and the frame clock advances before
  the camera and cutter are sampled, so both use the same 60 Hz source sample.

### Harness and instrumentation

`crates/sdf-gpu/examples/clipmap_animation.rs` records, per frame:

- desired sequence/time, admitted revision and scope, published revision, the
  revision and cutter sequence used by the render, render completion, and
  `first_render_after_publish` / `publish_to_render_ms`;
- cutter sequence, displayed cutter sequence, cutter age, whether the pose
  advanced, the current repeated-pose duration;
- admission, recenter, corpus, detail, plan, bake, publish and render times;
- dirty candidate cells, level/fine bakes, upload bytes, queued/pending cells,
  focus lag and the stage that held the gate.

Per-frame JSONL keeps the old fields and adds the cutter/scope/stage fields and
the rendered/displayed sequences. Summary JSON adds `cutter`,
`scope_admissions`, `stages_ms`, `gates`, `world_fingerprint`,
`cutter_removal_revision` and the nominal 60 Hz refresh proxies.

## Fixture validation

The CPU fixture test (`capsule_fixture_cuts_and_restores_the_expected_probes`)
checks the plan's coordinates against the real ordered world:

- eye `(0, 1.7, 12)` is in air;
- the two fixed-sweep probes are
  `(-1.295, -0.871, 9.223)` and `(1.295, -0.871, 9.223)`, both inside the
  original solid and outside the opposite capsule;
- at pose A the signs are `+0.600 / -0.871 m`, at pose B they are
  `-0.871 / +0.600 m`, and removal restores `-0.871 m` at both.

Fresh replay captures at t = 0.5 s and 1.5 s show the cavity at the expected
left and right sweep extremes, with the ground entrance and cavity wall
visible:

- [t = 0.5 s](../artifacts/capsule_milestone/capsule_fixed_t0.5.png)
- [t = 1.5 s](../artifacts/capsule_milestone/capsule_fixed_t1.5.png)

### First-person flythrough

`SDF_ANIM_FLYTHROUGH=1` (with `SDF_ANIM_SCENARIO=capsule_fixed`, replay mode)
renders a deterministic first-person dive through the frozen cutter's cavity.
The cutter is held at `SDF_ANIM_FLYTHROUGH_CUTTER_T` (default 0.5 s), the camera
starts at the hero eye and flies along the capsule axis to just short of the far
cap, backs out and rises to a ground overview. This is a visual check, not a
cadence measurement: the frozen pose makes the summary's cutter age/advance
fields meaningless (`flythrough: true` in the JSON).

```sh
SDF_ANIM_SCENARIO=capsule_fixed SDF_ANIM_MODE=replay SDF_ANIM_FLYTHROUGH=1 \
  SDF_ANIM_FRAMES=420 SDF_ANIM_CAPTURE=/tmp/capsule-fly/cap \
  SDF_ANIM_CAPTURE_EVERY=6 cargo run --offline --release -p sdf-gpu \
  --example clipmap_animation -- /tmp/capsule-fly/run.json /tmp/capsule-fly/run.jsonl
for f in /tmp/capsule-fly/*.ppm; do sips -s format png "$f" --out "${f%.ppm}.png"; done
```

- [entrance](../artifacts/capsule_milestone/capsule_flythrough_entrance.png)
- [inside the cavity](../artifacts/capsule_milestone/capsule_flythrough_inside.png)
- [looking back out](../artifacts/capsule_milestone/capsule_flythrough_exit.png)
- [overview](../artifacts/capsule_milestone/capsule_flythrough_overview.png)

In the live viewer the equivalent is unchecking **Camera path** in the Animate
row and pressing **F**; the captured path is the reproducible version.

## Measurements

Settings for every case: 1280×720, realtime, 300 measured frames, speed 1.0,
selective detail on, default atlas normals, 4,096 level-cell budget, 2 ms
planning budget, 0.5 m maximum focus step, nine ring levels, 512³ atlas.
The static 1080p control is the separate replay run the plan asks for.

These 300-frame runs are a quick diagnostic. The 60 s protocol below is the full
headless gate run (10 s warm-up, 60 s measured, three runs per case); the live
presentation claim remains outstanding.

Reproduce one case from the repository root (repeat with the other three
scenario names and distinct output paths):

```sh
mkdir -p /tmp/sdf-capsule
SDF_ANIM_SCENARIO=capsule_fixed SDF_ANIM_SCENE=world SDF_ANIM_MODE=realtime \
  SDF_ANIM_WIDTH=1280 SDF_ANIM_HEIGHT=720 SDF_ANIM_FRAMES=300 SDF_ANIM_SPEED=1 \
  SDF_ANIM_DETAIL=1 SDF_ANIM_BUDGET=4096 SDF_ANIM_PLAN_MS=2 SDF_ANIM_FOCUS_STEP=0.5 \
  cargo run --offline --release -p sdf-gpu --example clipmap_animation -- \
  /tmp/sdf-capsule/capsule_fixed.json /tmp/sdf-capsule/capsule_fixed.jsonl
```

`SDF_ANIM_EDIT_CHUNK` defaults to 4,096 for the animation harness. The live
viewer path is `SDF_ANIM_SCENARIO=capsule_fixed SDF_ANIM_AUTOSTART=1`, or
select the scenario in the Animate row and press `N` after opening
`large_world_2km`.

### Before (reviewed streaming/detail path, intermediate harness)

| Case | Frame p50 / p95 / p99 (ms) | Cutter advances | p95 / p99 age (ms) | Missing |
| --- | ---: | ---: | ---: | ---: |
| `capsule_fixed_control` | 4.47 / 5.97 / 7.47 | — | — | — |
| `capsule_fixed` | 10.05 / 15.81 / 31.67 | 5 (1.7%) | 2,178 / 2,277 | 24 |
| `capsule_walk_control` | 11.25 / 19.20 / 24.75 | — | — | — |
| `capsule_walk` | 9.94 / 19.13 / 39.37 | 6 (2.0%) | 1,797 / 1,904 | 22 |

The baseline artifacts were captured with the cutter instrumentation but the
reviewed streaming/detail code and no `edit_plan_chunk` field; they are not a
clean-checkout run of `6497233`. The baseline cutter frame times look low only
because the run mostly did *not* publish: 5 and 6 updates in 300 frames.

### After (this worktree)

Regenerated after the review fixes, with the corrected harness. This table is a
headless render-completion diagnostic, not the plan's live presentation run.

The frame counts are not refresh counts. Over the measured wall interval the
fixed run offered 443 nominal 60 Hz sample slots, so its 298 distinct rendered
poses are **67.3%** of the slots (the earlier 100% was per rendered frame). The
walk run offered 389 slots and advanced 64 times, **16.5%**. The summary field
`nominal_60hz_cutter_advance_share_proxy` records this proxy.

| Case | Frame p50 / p95 / p99 (ms) | Cutter advances | p95 / p99 age (ms) | Missing | Longest repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| `capsule_fixed_control` | 8.48 / 11.56 / 13.02 | — | — | — | — |
| `capsule_fixed` | 24.73 / 26.87 / 30.54 | **298 (99.3%)** | 39.41 / 41.49 | **0** | 46.7 ms |
| `capsule_walk_control` | 12.62 / 20.93 / 24.08 | — | — | — | — |
| `capsule_walk` | 16.31 / 35.28 / 37.28 | **64 (21.3%)** | 214.22 / 225.74 | **0** | 136.7 ms |

Static controls, same build:

| Case | Frame p50 / p95 / p99 (ms) |
| --- | ---: |
| Static 720p (`capsule_fixed_control`) | 8.48 / 11.56 / 13.02 |
| Static 1080p (`static_control`, replay 180 frames) | 20.24 / 20.40 / 21.55 |

The 1080p control still matches the reviewed 20.24 ms p50 floor; the 11–12 ms
trace target is not reached. The 720p control's p50 moved from 5.24 to ~8.5 ms
between runs on the same host (twice, after the fix); the 1080p control did not
move. The fixed cutter's `render` p50 is 6.4 ms, *lower* than its control's
8.5 ms, which is not physically meaningful. Treat single 720p runs as
host-state sensitive; the plan's three-run protocol exists for this reason.

Traces and summaries:
[fixed control](../harness/perf/capsule_fixed_control_1280x720.json),
[fixed cutter](../harness/perf/capsule_fixed_1280x720.json),
[walk control](../harness/perf/capsule_walk_control_1280x720.json),
[walk cutter](../harness/perf/capsule_walk_1280x720.json),
[static 1080p](../harness/perf/static_control_1920x1080_milestone1.json).
The corresponding baseline and `_trace.jsonl` files sit next to them.

### 60 s protocol (the gate run)

The plan's full headless protocol: 10 s warm-up, 60 s measured, three
independent realtime runs per case on AC power with the same settings. This is
still render-completion timing, not display presentation
(`presentation_measured: false`); the live display claim remains outstanding.
Runs are in `harness/perf/gate/<case>_60s_run{1,2,3}.json`; summarize them with
`python3 harness/perf/gate/summarize.py`. The JSON summaries are the table's
source; each per-frame trace is ~4 MB raw (gzip-compressed here) and supplies
the age distribution and the transaction-latency columns.

| Case | Run | Frames | Frame p95 / p99 | Advances | 60 Hz slots | Age p95 / p99 | >33.3 ms | Missing | Longest repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `capsule_fixed_control` | 1 | 3,255 | 10.70 / 11.59 | — | — | — | — | 0 | — |
| | 2 | 3,289 | 11.07 / 12.07 | — | — | — | — | 0 | — |
| | 3 | 3,248 | 10.34 / 11.50 | — | — | — | — | 0 | — |
| `capsule_fixed` | 1 | 2,244 | 29.90 / 31.43 | 2,242 | 62.2% | 43.43 / 45.52 | 1,361 (60.7%) | 0 | 51.6 ms |
| | 2 | 2,295 | 29.47 / 32.04 | 2,294 | 63.7% | 42.53 / 44.77 | 1,309 (57.0%) | 0 | 52.4 ms |
| | 3 | 2,180 | 30.32 / 32.59 | 2,179 | 60.5% | 44.23 / 46.40 | 1,423 (65.3%) | 0 | 55.4 ms |
| `capsule_walk_control` | 1 | 3,303 | 20.67 / 23.43 | 675 pubs | — | — | — | 0 | — |
| | 2 | 3,300 | 21.00 / 23.42 | 675 pubs | — | — | — | 0 | — |
| | 3 | 3,320 | 20.06 / 22.89 | 677 pubs | — | — | — | 0 | — |
| `capsule_walk` | 1 | 2,803 | 35.57 / 38.31 | 583 | 16.2% | 217.03 / 233.34 | 2,798 (99.8%) | 0 | 227.2 ms |
| | 2 | 2,807 | 35.55 / 38.53 | 588 | 16.3% | 214.93 / 229.24 | 2,798 (99.7%) | 0 | 223.6 ms |
| | 3 | 2,777 | 36.10 / 39.37 | 577 | 16.0% | 216.58 / 235.11 | 2,770 (99.7%) | 0 | 289.2 ms |

The fixed-eye refresh share is 60.5–63.7% of nominal 60 Hz slots, not 98%. Its
p99 age passes (44.8–46.4 ms) and only 1–3 measured frames exceed 50 ms; the p95
age and frame-work budgets miss. The walk case is unchanged from the diagnostic:
the camera control itself publishes only ~11.3 times/s.

### Transaction latency

The trace records the frame that starts a recenter/edit transaction
(`recenter_*` non-zero) and the frame that publishes it. Across the three runs:

| Case | Transaction | n | p50 | p95 | max |
| --- | --- | ---: | ---: | ---: | ---: |
| `capsule_walk_control` | camera only | 2,024 | 78 ms | 86 ms | 94 ms |
| `capsule_walk` | edit + recenter | 1,629 | 72 ms | 92 ms | 205 ms |
| `capsule_walk` | camera only | 6 | 78 ms | 80 ms | 80 ms |
| `capsule_walk` | edit only | 116 | 0 ms | 0 ms | 0 ms |
| `capsule_fixed` | edit only | 6,715 | 0 ms | 0 ms | 0 ms |

A walk camera transaction takes 78 ms p50 / 86 ms p95 and the stream publishes
one every ~89 ms. That is the time-to-first-usable-view proxy: near the plan's
100 ms LOD target, but far too infrequent for 60 Hz cutter refreshes. The fixed
case has a static camera, so its edit publishes in the same frame; its age is
dominated by the per-pose CPU stage, not the transaction.

### Next experiments (run)

**Edit-first commit (`SDF_ANIM_COMBINE=1`, walk, one 60 s run).** 519 advances (18.2% of
frames, 14.4% of 60 Hz slots), age p95 221.9 ms, frame p95 36.0 ms, 999 total
publications (519 edit, 480 camera-only). Splitting the transaction shortens the
longest repeated pose (138.9 ms vs 223–289 ms) but *reduces* the cutter advance
count and worsens the pose age: the extra camera-only turns publish coverage
without advancing the cutter. It is not the walk fix.

**Smaller commit (`SDF_ANIM_BUDGET=1024`, one 60 s run).** Walk control publications
fall from 675 to 201 (3.3/s); walk advances fall from 583 to 173 (5.6%), age p95
732 ms, frame p95 34.3 ms. Smaller chunks make each transaction take more frames
and increase the backlog. `4,096` is the better setting; this is not the walk
fix either.

**Conclusion.** The serial camera transaction rate limits walking performance.
The [current streaming plan](interactive-world-performance-plan.md#2-publish-useful-static-coverage-sooner)
calls for a stable margin around the eye and more frequent publication of smaller
coherent groups. At the time of this run, the next fixed-eye experiment was frame
pipelining to overlap the CPU stage (`plan` ~5.9 ms, `detail` ~8.9 ms) with the
~6.4 ms render.

## What dominated the baseline and what changed

The baseline admitted 6 targets in 300 frames. A local capsule replacement
dirtied ~8.7k cells per admitted pose, all in level 0. Edit planning was capped
at 256 cells per call and the proof seeded whole 1 m blocks, so one pose took
~17–30 frames to publish. Publication itself carried a 6–8 ms `retire_slots`
scan and a detail-map diff scan.

Changes, each measured in isolation:

1. **Per-brick interval proof.** `proof_blocks` now evaluates the changed
   node's own conservative interval per brick, seeded by a block prefilter,
   instead of dirtying every cell in the old/new AABB. For the diagonal
   capsule this reduced a fixed-eye edit from ~8.7k dirty cells to ~1.5k.
   A tighter `Primitive::RoundedBox` interval (distance to the inner box /
   segment, max at the query-box corners) makes the capsule's own bounds much
   tighter than the generic inradius bound.
2. **Batched direct scheduling.** Proven cells go through one
   `CellPlanner::occupied(&cells)` batch instead of one `occupied_in_box`
   descent per 4³ block. Their new field bounds decide whether they still hold
   a surface; resident bricks are scheduled directly. This took the fixed-eye
   edit from 5 publications to ~300 (298 rendered distinct poses in 300 frames).
3. **Configurable edit plan chunk.** `MAX_EDIT_PLAN_CHUNK` stays 256 for
   interactive edits; the animation path sets 4,096. The default behavior and
   its regression test are unchanged.
4. **Detail publication.** The map commit now records changed spans instead of
   scanning every patch map; `retire_slots` no longer scans all 178k published
   coarse slots (its only caller passes fine-patch slots); fine cells are
   indexed by tile instead of walking every fine cell per edit; and the detail
   planner is reused across revisions. Detail commit dropped from ~6 ms to
   ~0.1 ms and detail preparation from ~13.5 ms to ~4.5 ms; the corrected fine
   proof then raised it to ~8–9 ms (review fixes below).
5. **Pipelined fences.** The harness now leaves the update and trace on the
   same queue and waits once after the render; `SDF_SERIAL_FENCES=1` keeps the
   old serial diagnostic. The `update_gpu_ms` field is 0 when pipelined; the
   wait is inside `render_ms`.

## Correctness

### Review fixes

The original proof was not conservative. The fixes:

1. **Surface-free bricks.** A brick with no published surface is clean only when
   every changed node is wholly outside it (`interval.lo > 0`). The old test
   also accepted a node wholly inside the brick. That is valid for the new
   field, but not for the old one: an old subtract/union that dominated the
   brick may have hidden the base surface, and a move or removal restores it.
   Covered by
   `a_surface_hidden_inside_the_old_capsule_is_restored_when_it_moves_away`.
2. **No unconditional AABB cutoff.** A subtract raises negative field values
   outside its world AABB, and the reach is bounded by the published brick's
   minimum field, not by a fixed number of bricks. Surface-free blocks are still
   skipped when they lie outside the influence AABBs (a change there needs a
   negative node field, which the AABB bounds); blocks with residents always
   reach the node interval. Covered by
   `a_steep_base_surface_outside_two_bricks_of_the_edit_is_still_rebaked`.
3. **Unknown resident bounds.** A resident slot with no recorded interval is now
   `Unknown` and dirty, never "surface-free".
4. **Per-node operators.** Each old/new node is tested with its own operator, so
   a replacement that changes operator cannot use the wrong dominance rule.
5. **Fine detail.** The one-tile second pass now uses the same node intervals
   instead of a Euclidean distance. A distance is not a lower bound on the node
   field for a scaled subtree. The GPU renderer passes the published and target
   nodes into `DetailRuntime::plan_changes`.
6. **Harness measurement.** Cutter advancement and the displayed sequence are
   now taken from the revision the render uses, not from the admission. Pose age
   is source-sample-to-render-completion, the camera and cutter share the source
   sample, and warm-up/measurement windows are supported. The cutter removal is
   a separate transaction after the drain and is reported in `cutter_removal_revision`.

The corrected proof schedules more bricks (the capsule interior, plus resident
fine cells within the field reach). The fixed-eye `detail` stage rose from
~4.4 ms to ~8.0 ms and the coarse dirty set is ~1.5k cells per pose. That is
the cost of the corrected invalidation, not a scheduling regression.

### Test results

- `cargo test --offline -p sdf-core` — all suites pass, including the capsule
  add → A → B → reverse → remove fixture and the two new proof regressions.
- `cargo test --offline -p sdf-core --test detail_runtime` — 6/6.
- `cargo test --offline -p sdf-gpu --test clipmap_edits --test selective_detail
  -- --test-threads=1` — 8 + 2 Metal tests pass, including
  `gpu_capsule_move_and_removal_match_fresh_on_published_lattice` (A/B/removal
  compared to independent fresh builds at the streamed published lattice, with
  an L0 fine-patch cap and an L1 wrapped cap), fresh-frame/dirty-brick
  quantization, and fine-patch map/level co-publication.
- `cargo test --offline -p sdf-app` — 32 viewer tests pass.
- `cargo test --offline -p sdf-gpu --example clipmap_animation` — 5
  measurement/flythrough tests pass.
- `cargo clippy --offline --workspace --all-targets` — clean.

The coarse proof is conservative for resident bricks and for surface-free
bricks: a surface-free brick is skipped only when every changed node is wholly
outside it, and a resident brick only when each node proves itself inert against
the published interval. The precise proof schedules no bake for a sphere wholly
inside the base (covered by the updated
`cached_base_active_lists_match_a_full_dominance_scan` fixture).

## Gate assessment

The full headless protocol is complete. It is still render-completion timing,
not display presentation, so the refresh gate is **not claimed** as a live pass;
the headless 60 Hz proxy already fails the refresh and p95/frame budgets, and
only the fixed-eye p99 age and the missing-pose check pass.

| Gate | Fixed-eye (3 runs) | Walk (3 runs) |
| --- | --- | --- |
| ≥98% advancing cutter refreshes (60 Hz slots) | fail (60.5–63.7%) | fail (16.0–16.3%) |
| p95 pose age ≤33.3 ms | fail (42.5–44.2 ms) | fail (214.9–217.0 ms) |
| p99 pose age ≤50 ms | **pass** (44.8–46.4 ms) | fail (229.2–235.1 ms) |
| Missing visible poses after warm-up | **pass** (0) | **pass** (0) |
| Frame work p95 ≤16.67 ms | fail (29.5–30.3 ms) | fail (35.6–36.1 ms) |
| Frame work p99 ≤25 ms | fail (31.4–32.6 ms) | fail (38.3–39.4 ms) |

The fixed-eye miss grew from the short diagnostic as the run reached steady
state: frame CPU is ~20 ms (`plan` 5.9, `detail` 8.9, `recenter` 2.8, `corpus`
1.2, `bake` 1.1, `publish` 1.6), and the render is ~6.4 ms p50. The corrected
fine proof is the largest single change from the first draft. The remaining
publication-to-display latency is dominated by the per-pose CPU stage plus the
GPU fence; only 1–3 frames in 2,200 exceed 50 ms, so the p99 age is close.

The walk miss is **not** the cutter path. `capsule_walk_control` — the same
camera, no cutter — publishes 675–677 times in 60 s (11.3/s), leaves 15,296
cells pending, and its camera transactions take 78 ms p50 / 86 ms p95. The
cutter adds ~1.5 ms to the same transaction but cannot advance faster than the
camera transaction rate. Edit-first (`COMBINE=1`) and smaller commits
(`BUDGET=1024`) both regress the cutter share (see the next-experiment section).
The gate results point to publishing useful camera coverage more often.

## Decision and next experiment

The [velocity-led follow-up](../PERF.md#11-velocity-led-camera-focus-removed-experiment)
was tested and removed. The [current streaming plan](interactive-world-performance-plan.md#2-publish-useful-static-coverage-sooner)
prioritizes a protected margin around the eye and smaller coherent camera
updates. The decision below records the original gate follow-up.

The milestone is a quantified miss, not a performance pass. Correctness passes;
the fixed-eye p99 age and missing-pose checks pass; the fixed-eye refresh share
(60.5–63.7% of 60 Hz slots), p95 age (42.5–44.2 ms) and frame work
(29.5–30.3 ms p95) fail. The walk case fails every cadence gate. The live
presentation-timing claim is still outstanding, but the headless 60 Hz proxy is
already well below the gate.

Next experiment, in this order:

1. **Predictive camera coverage** (plan §2). The walk control's camera
   transactions take 78 ms p50 / 86 ms p95 and publish at 11.3/s; edit-first
   and smaller commits both regress. Prefetch a stable margin before the eye
   enters it and publish smaller coherent camera groups more often. This is now
   the walk fix, not another cutter-proof or edit-scheduling change.
   *Progress 2026-11-22:* the near-first split half of this item is now the
   default. Three AC whole-ring runs on `capsule_walk_control` raised
   publications from 120 (119–123) to 166 (164–166) per 300 frames and lowered
   frame p95 from 17.46 to 15.06 ms
   ([A/B](../harness/perf/experiments/ac_streaming_2026-11-22)). Under
   production region coverage the split is roughly neutral on count but still
   lowers the median. The stable-margin prefetch remains open.
   *Production follow-up:* the benchmark now measures the viewer's
   `RingRegions(1)` coverage. On that path the walking cutter advances 99–100
   times per 300 frames at p95 91.5–93.7 ms, against 6–10 times at 1.23–2.73 s
   for whole rings. Region publication, not the opt-in interleaving experiment,
   is the effective walking fix; interleaving was slightly worse under regions.
2. **Frame pipelining plus the per-pose CPU stage** for the fixed eye (plan's
   frame-pipelining note). The 60 s p95 is 42.5–44.2 ms; overlapping the ~6.4 ms
   render with the next CPU update is necessary but not sufficient — `detail`
   (~8.9) and `plan` (~5.9) also need to shrink or move off the critical path.
   *Progress 2026-11-22:* pipelining is now the viewer default and cut the
   autopilot redraw-period p95 from 23.49 to 14.14 ms; the per-pose CPU stage
   remains the fixed-eye gap.
3. Only then revisit the render floor: the static 1080p trace is still 20.4 ms
   p50, so the render-side work in plan §4 is required before the 60 Hz frame
   budget can fit the current trace plus edits.

## Follow-up experiment: edit-scheduling (reverted)

These numbers predate the review fixes (the unsound proof and the detail
distance cut), so they describe the first draft's build, not the regenerated
one. The stage comparison remains valid as an A/B of the scheduling change on
that build.

After the milestone run above, the next attempt was to reduce the fixed-eye
frame budget without changing the proof. Four changes were prototyped:

1. **Lazy planner rebind.** Move the per-revision `rebind_scene` loop out of
   `build_update` and let `plan_pending` rebind only the levels with proven
   dirty cells.
2. **Level-intersection skip.** Skip the grid clone and per-brick proof for a
   level whose window does not intersect any old/new edit influence.
3. **Batched fine-detail occupancy.** Replace the per-tile
   `occupied_in_box(min, max)` with one `CellPlanner::occupied(&candidate_set)`.
4. **Resident/empty proof split.** Schedule bricks that already held a surface
   without an occupancy query, using the new field bounds to decide whether
   they still need a slot.

Measured stage effect for the fixed cutter (300 realtime frames, same settings):

| Stage | Milestone code p50 | Lazy rebind + level skip p50 |
| --- | ---: | ---: |
| `recenter` | 1.96 ms | 1.01 ms |
| `plan` | 5.56 ms | 6.83 ms |
| `recenter + plan` | 7.52 ms | 7.84 ms |
| `detail` | 4.40 ms | 4.60 ms |
| frame p95 | 22.05 ms | 33.07 ms* |
| cutter p95 age | 36.6 ms | 47.2 ms* |

\* The follow-up run's GPU tail was `render p95 16.56 ms`; the milestone run's
was `6.19 ms` on the same host earlier. The absolute follow-up numbers are not
a like-for-like A/B. The stage totals are, and they show the scheduling change
is neutral: the rebind cost moved rather than disappeared.

Findings:

- The lazy rebind and level skip are sound but do not pay for themselves on
  this workload. The cutter touches one level; the dirty level still has to
  re-lower its scene, and the skipped levels' grid clones were not the
  dominant cost. Both were reverted so the measured milestone code stays the
  baseline.
- The batched fine-detail occupancy did not improve `plan+bake` because the
  candidate set is dominated by the projected influence cells, not by the
  occupancy query. Reverted.
- The resident/empty split is **not sound** as written: a resident brick can
  become empty after a cut, and `field_bounds` is conservative, so a fresh
  plan disagreed with the streamed occupancy. Reverted. A future version needs
  an exact post-edit emptiness oracle (or a bake result the stream can read)
  before skipping the planner.
- The dominant fixed-eye costs in the corrected build are `plan` (~5.5 ms),
  `detail` (~8.0 ms, up from ~4.4 ms because the corrected fine proof rebakes
  the cells the distance test missed), and the GPU bake/trace tail (`render`
  p95 6–17 ms depending on host state).
  Edit scheduling cannot remove the tail; cross-frame render/update
  pipelining and bake-batching/copy work are the next levers.

Artifacts from the experiment are archived under
[`harness/perf/experiments/`](../harness/perf/experiments/); they are labelled
`edit_scheduling` and do not describe the reverted code path. The notes are
repeated at the rejected code sites in `clipmap_stream.rs` and `detail.rs` so
the next contributor does not need this report open.

## Next implementation note: frame pipelining

The fixed-eye miss is now a latency problem, not a proof problem. The next
prototype should:

1. Submit the render for the currently published revision at the start of a
   frame, then run the CPU update for the next desired sample while the GPU
   draws; wait once at the end and record the displayed pose's age from its
   source sample.
2. Keep the displayed revision and cutter sequence as explicit state. A
   publication this frame becomes the render input for the next frame; a
   camera-only publication does not advance the cutter sequence.
3. Bound frames in flight to one, and keep the serial-fence harness as the
   diagnostic (`SDF_SERIAL_FENCES=1`).
4. Measure with the live viewer's presentation timing, not only render
   completion, before claiming the 60 Hz gate.

The camera/edit decoupling for the walking case remains a separate change:
the walk control already shows the camera entering band, not the cutter, is
holding the publication gate.
