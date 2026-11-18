# Continuous animation: what is implemented

**Status:** implementation note, second pass, 2026-11-18. It records the landed
slice of [the continuous-animation plan](continuous-animation-plan.md), the
responses to [the implementation review](continuous-animation-review.md), and
the tiers that still use the conservative fallback. It does not replace the plan,
and the captures are baselines, not acceptance results.

## Review response

The [review](continuous-animation-review.md) identified correctness, lifecycle,
measurement, and scheduling blockers. This pass addresses them as follows.

| Finding | State | Evidence |
|---|---|---|
| F1 rejected transaction poisons planners | Fixed: live planners carry the revision they are lowered for; every failed setup clears them, and a later camera update rebuilds from the published revision | `stream_review_regressions::rejected_add_and_cut_do_not_poison_later_camera_planners`, planner identity in `clipmap_stream.rs` |
| F2 revision identity reuse / stale corpus | Fixed: sessions and drivers keep a monotonic generation; corpus reuse compares the `RevisionRef` identity, not only its label | `revision_safety_regressions::rejected_targets_never_recycle_a_revision_generation`, `gpu_rejected_target_retry_bakes_the_new_field_not_the_rejected_one` |
| F3 stop/switch ignores in-flight target | Fixed: Stop and scenario switching are desired-state changes; the admitted target publishes or fails first, removals diff from what actually published, and a refused queue submission is retried | `sdf-app/src/animation.rs` tests, `main.rs` pump |
| F4 planning budget not connected | Fixed: `set_stream_plan_budget_ms` drives the actual planning loop, and one callable edit unit is capped independently of camera work | `stream_review_regressions` budget tests; measured costs below |
| F5 edit stream starves camera | Fixed in policy and asserted in the harness: a deferred recenter earns a camera turn, combined captures must record level moves and entering-band work, and convergence includes camera catch-up | `camera_gets_a_turn_under_an_unbroken_edit_queue`, `camera_progress` in the summary |
| F6 freshness excluded preparation/render | Fixed: age is wall time from the desired sample to render completion; visibility uses published poses; never-published handles are counted as missing; replay lag is reported separately; realtime paces presentation | `measurement_tests`, `geometry_age_clock` and `final_render_age_ms` in summaries |
| F7 pause resubmits identical revisions and grows undo | Fixed: `replace_transient` skips identical poses and records no undo, and the demo stays idle while paused | viewer tests, `ten_thousand_simulation_samples_preserve_user_undo_without_history_growth` |
| F8 recovery drops the later subtraction | Fixed: recovery reinstalls the complete ordered scenario, suffix included | `initial_failure_restores_complete_ordered_scenario_suffix` |
| F9 restore reuses handles / accepts wrong base | Fixed: handle allocation is monotonic above all live ids; restore validates base content, suffix length, and handle uniqueness atomically | `revision_safety_regressions` |
| F10 unbounded caches / incomplete memory report | Partly fixed: the corpus cache retains only tapes in the latest corpus and reports its size; planner arenas compact through a fixed-handle workload; summaries report startup, corpus-cache, stream-corpus, and cache-entry peaks | cache metrics in `ClipmapStats`, fixed-mover compaction test |
| F11 fine-patch locality unproven | Fixed for hard local/batch revisions: fine bricks retain conservative field intervals and the outside-seed dominance proof marks every unproven cell; cells without intervals fall back to rebaking | `fine_proof_never_misses_a_changed_cell_outside_the_seed`, `DetailRuntime::plan_changes` |

The viewer still drives an `EditSession` while the benchmark uses
`RevisionDriver`, but both now share the same semantics: one admitted target,
published-to-latest diffs, transient simulation poses, and failure rebase. The
viewer lifecycle tests exercise Stop before publication, Stop mid-pose, scenario
switching, pause, reset, queue refusal, and rebuild release.

## What landed

| Plan milestone | State | Where |
|---|---|---|
| A. Repeatable workload | Implemented: shared scenario generator, deterministic replay and paced real-time playback, 60 Hz desired clock, camera routes, wall-time freshness at render completion, camera-progress assertions, versioned JSON summary and per-frame JSONL trace | `sdf-core/src/animation_workload.rs`, `sdf-gpu/examples/clipmap_animation.rs` |
| B. Desired vs published state | Implemented: one admitted target, bounded authored state, monotonic generation identity, coalesced transforms, published-to-latest diffs, explicit backpressure, cancellation rebase, transient simulation poses that do not grow user undo | `sdf-core/src/animation_state.rs`, `revision.rs` |
| C. Incremental preparation | Partly implemented: edit-index refit-in-place, planner arena rebind with a content-hash tape cache and bounded compaction, a world-brick static-base active-list cache, bounded corpus cache, cold-build/reuse/cache counters | `edit_index.rs`, `bake.rs`, `brickmap.rs`, `clipmap_stream.rs` |
| D. Local updates for arbitrary hard edits | Partly implemented: a **homogeneous trailing batch** tier covers several hard union or subtraction changes, including removals and changes before later edits of the same operator. The fine-patch runtime now applies the same outside-seed dominance proof to retained fine cells. Mixed operators, later different operations, smooth blends, and intersections stay conservative | `revision.rs`, `clipmap_stream.rs`, `detail.rs` |
| E. Bounded frame work | Partly implemented: the requested planning budget drives the actual loop, one callable edit unit is capped independently of camera work, and camera progress is asserted. Publishing still uploads whole level pointer grids | `sdf-gpu/src/clipmap.rs`, `clipmap_stream.rs` |
| F. Viewer demo | Implemented: stop/switch drain the admitted target, pause stays idle, reset/step/speed/object count/camera path, wall-time geometry age and publication HUD, regenerated-brick overlay | `sdf-app/src/animation.rs`, `main.rs` |

## The data path

```text
scenario sample at 60 Hz  (pure function of simulation time)
    -> latest desired authored state, one spec per stable handle
    -> one admitted target, frozen as an immutable SceneRevision
    -> ClipmapStream transaction: dirty proof, copy-on-write slots, bake jobs
    -> atomic publication of pointer grids, occupancy, and fine maps
    -> viewer frame that renders that publication
```

Two properties are enforced by construction:

- **Simulation time does not wait for publication.** The benchmark and viewer
  advance a fixed 60 Hz clock; overload shows up as geometry age, not as slower
  motion.
- **Diffs are always from the published base.** `RevisionDriver` keeps
  `desired`, the admitted target, and `published` separately. `on_canceled`
  discards only the target; the next admission recomputes
  published-to-latest. The viewer does the equivalent by restoring the session
  from the published revision after a rejected target.

## Proven locality tiers

`RevisionScope` is produced from the ordered list, not from the last two input
events:

| Change set | Scope | Proof |
|---|---|---|
| One trailing hard union/subtraction (replace, add, remove) | `Local` | Distance to the old/new influence boxes exceeds the published block bound |
| Several hard unions, all changed positions inside one trailing run of unions | `Batch` | Every changed operand is farther than the published field, so none can be the `min` |
| Several hard subtractions, same trailing-run rule | `Batch` | Every changed operand is below the negative published field, so none can be the `max` |
| A later subtraction after a changed union (or vice versa), mixed operators, smooth blends, intersections, non-hard changes | `Conservative` | No proof; every resident brick is a replacement candidate |

The batch tier is what makes 4 and 16 independently moving appended spheres
publish at all: a conservative edit needs a free replacement slot for every
resident brick, which the 512³ atlas cannot provide at the world's normal
occupancy. It does not claim arbitrary placement: an animated object inserted
*before* a static subtraction remains conservative.

## Incremental preparation

Three costs used to recur on every edit revision:

1. **Edit index.** Replacements now refit the affected leaves and their
   ancestors in place. Adds, removes, and undo reordering rebuild, because the
   spatial partition no longer matches the list. `should_rebuild` reports when
   accumulated leaf growth or refit count justifies a rebuild.
2. **Planner arena.** Live planners are re-lowered into their existing
   hash-consed arena instead of being dropped. Unchanged subtrees keep their node
   ids and world-keyed prune entries; only changed leaves and ancestors are new.
   Leaf tapes are content-hashed, so an unchanged leaf is not recompiled. The
   arena is bounded by leaf growth and rebind count, then rebuilt from scratch.
3. **GPU corpus.** Still repacked per revision today. `prepare_stream_corpus`
   reuses compiled tapes by content hash but recreates the instruction, constant,
   and info buffers. Persistent GPU ranges remain the next milestone-C step.

Counters are surfaced in `StreamStats`: `dirty_edit_cells`, `index_refits`,
`index_rebuilds`, `planner_builds`, `planner_reuses`, `planner_rebinds`,
`planner_tape_compiles`, `batched`, `conservative`. `RevisionPrep` carries the
per-revision index cost, and `PublishStats` carries `upload_bytes` plus a capped
sample of regenerated resident bricks for the overlay.

## Measurement

`clipmap_animation` records, per frame:

- desired sample time and sequence, admission, publication, and wall-time age at
  render completion for the oldest displayed sample per animated handle;
  never-published handles are reported as missing, not zero,
- visibility from the *published* poses, replay lag in simulation samples, and a
  separately measured realtime sample-clock mapping,
- preparation, stream-update CPU submit, device wait, render, and total frame,
- publications, wall-clock publication rate, and the share of frames showing a
  new geometry state,
- dirty candidate cells, regenerated bricks, reused/baked/rebaked bricks,
  upload bytes, refits, planner builds/rebinds/tapes, static-base active-list
  hits/misses, and conservative fallbacks,
- pending bricks, queued revisions, atlas use, startup bytes, revision-corpus
  bytes, CPU corpus-cache bytes and entries, focus lag, camera convergence, and
  geometry convergence.

GPU time is reported as the submit-to-device-completion wait. There are no GPU
timestamp queries yet, so it is not an on-device bake measurement; the summary
sets `"gpu_timestamps": false` and `"timing_mode": "serial_completion_fences"`.

### Baseline captures

The committed captures under `harness/perf/clipmap_animation_*.json` and their
`.jsonl` traces are **baseline** runs: short, single-run, and on one machine.
They establish the workload and the instrumentation, not the plan's 60-second
acceptance gates. `PERF.md` §9 records the table and the departures. The
same four-mover scripted motion and camera route is captured as
[`artifacts/clipmap_animation_four_movers.gif`](../artifacts/clipmap_animation_four_movers.gif)
(still: [`artifacts/clipmap_animation_four_movers.png`](../artifacts/clipmap_animation_four_movers.png)).
The regenerated-brick overlay is a live viewer diagnostic, so the recording shows
the motion, not the overlay.

Known results worth stating plainly:

- Bounded 256-cell planning moves edited-frame p50 to 16–21 ms at 720p, but a
  transaction spans several frames. One mover publishes on 36% of frames with
  92 ms median wall-time age; four movers reach 228 ms p50 / 321 ms p95;
  sixteen movers and the overload run exceed 800 ms.
- The combined camera + mover run now records real recenter work (18 level moves
  at 720p, 21 in realtime) and converges the camera, but only six edit
  publications in 240 frames. Both sides progress; neither stays fresh.
- `fast_flight` is a deliberate stress failure: 122 level moves but the camera
  cannot catch up under the drain cap at a 4096-brick budget and 0.5 m focus
  step.
- A mover followed by a later static subtraction remains conservative. With the
  atlas at roughly 67% occupancy the reservation cannot fit, so every target is
  rejected and the previous publication stays visible.
- Fine-patch local and batch revisions now use the outside-seed dominance proof;
  a brute-force CPU test samples every retained fine cell and finds no changed
  cell left unbaked. Cells without a recorded interval stay conservative.

## Known limits

- **Fine patches** are proven for hard local/batch revisions, but cells without
  a recorded field interval and mixed or smooth revisions remain conservative.
  The proof is sample-point conservative, not a full-image teacher parity test;
  the refined viewer benchmark is still not acceptance evidence.
- **Publication uploads whole level grids.** `publish` writes every 64³ pointer
  grid of a dirty level and its occupancy summary. Bounded spans are the next
  step for the 1–2 ms publish budget.
- **Planning granularity and cost.** One call is capped at 256 edit cells, but
  that call can still exceed the requested 2 ms on the 2 km world; the measured
  update CPU cost is reported. The combined workload shows that per-cell cost,
  not queue policy alone, now limits freshness.
- **Camera progress is bounded but slow.** A deferred recenter earns a camera
  turn, and combined captures must show level movement; at a 4096-brick budget
  the camera work can dominate a combined transaction.
- **Conservative edits fail on the normal atlas.** A conservative revision
  reserves `resident_total` replacement slots; at 67% occupancy it is rejected
  before staging, leaving the published stack rendering.
- **No GPU timestamps.** Bake and copy time is a host wait.
- **Repeated runs.** The baseline captures are one run each. The plan's
  three-run, warm-up-separated protocol is not satisfied.

## Running it

```bash
# Benchmark: deterministic replay, 720p, one trailing union mover.
cargo run --release -p sdf-gpu --example clipmap_animation -- \
  harness/perf/clipmap_animation_trailing_union_1280x720.json

# Choose a scenario and a real-time clock.
SDF_ANIM_SCENARIO=four_movers SDF_ANIM_MODE=realtime \
  cargo run --release -p sdf-gpu --example clipmap_animation

# Viewer: press N, then Start in the Animate row.
cargo run --release -p sdf-app
```

Environment for the benchmark: `SDF_ANIM_SCENARIO`, `SDF_ANIM_FRAMES`,
`SDF_ANIM_WIDTH`/`HEIGHT`, `SDF_ANIM_BUDGET`, `SDF_ANIM_SCENE` (`world` or
`stress`), `SDF_ANIM_DETAIL`, `SDF_ANIM_MODE` (`replay` or `realtime`),
`SDF_ANIM_SPEED`, `SDF_ANIM_PLAN_MS`, `SDF_ANIM_FOCUS_STEP`,
`SDF_ANIM_COMBINE`, `SDF_ANIM_MAX_EDGE`, `SDF_ANIM_CAPTURE`,
`SDF_ANIM_CAPTURE_EVERY`. The summary path is the first argument and the trace
path the second; both default under `harness/perf/`.

## Tests

- `sdf-core/src/animation_workload.rs`: 60 Hz sampling, purity, camera crossing
  the recenter threshold, scenario/handle coverage.
- `sdf-core/src/animation_state.rs`: coalescing, one in flight, cancellation
  rebase, add-then-remove, remove-then-recreate, backpressure, convergence.
- `crates/sdf-core/tests/animation_revision.rs`: index refit equivalence,
  authored-handle round trip, restore-from-published, session/driver agreement,
  planner rebind against a fresh planner, arena compaction.
- `crates/sdf-core/tests/clipmap_stream_edits.rs`: a four-handle union batch
  journals fewer bricks than the resident stack and matches a fresh plan.
- `crates/sdf-core/tests/revision_safety_regressions.rs`: generation recycling,
  handle uniqueness, base/handle validation, identical replacement, transient
  simulation history, aged index rebuild, driver adoption, and fixed-handle
  planner compaction.
- `crates/sdf-core/tests/stream_review_regressions.rs`: rejected-add/cut planner
  poisoning, per-call edit cap, combined camera budget, camera fairness, and
  static-base active-list equivalence.
- `crates/sdf-core/tests/detail_runtime.rs`: alias handling plus the brute-force
  fine-cell proof test.
- `crates/sdf-app/src/animation.rs`: pause, step, stop before publication, stop
  mid-pose, scenario switching, queue refusal, reset, rebuild release, full
  suffix recovery, and long-run undo/clock stability.
- `crates/sdf-gpu/tests/clipmap_edits.rs`: existing GPU bake, stale-corpus,
  failed-edit, and fine-patch publication checks, plus a reject-then-retry test
  that compares the retried field to a fresh build, with scope assertions
  updated for the batch tier.
