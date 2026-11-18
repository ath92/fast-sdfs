# Continuous animation implementation review

**Reviewed:** 2026-11-18, working-tree implementation on top of `a8aa988`.

**Verdict:** useful instrumentation and a promising restricted batch-update path, but not yet a correct, bounded continuous-animation implementation. Fix the failure/recovery and viewer lifecycle bugs before treating these captures as acceptance evidence. Several implementation-note claims overstate what the code actually does.

Scope: [implementation plan](continuous-animation-plan.md), [implementation note](continuous-animation-implementation.md), all modified animation-related core/viewer/GPU files, new scenario/driver/harness modules, related tests, and committed JSON/JSONL captures. This review does not change the implementation. Line references describe the reviewed working tree and may move with subsequent edits.

## 1. What is working and worth keeping

- A shared scenario generator supplies stable-handle movers, deterministic trajectories, and multiple workload tiers.
- `RevisionDriver` separates desired, admitted, and published states and coalesces redundant parameter changes. This is a useful foundation for admission control.
- Index refitting and hash-consed planner rebinds reduce repeated compilation of unchanged geometry.
- A homogeneous trailing run of hard unions or hard subtractions can now use a batch proof instead of automatically invalidating the entire stack.
- Existing copy-on-write publication, atlas retirement, and retained-brick proof machinery remain in use.
- The captures expose substantial performance failures rather than hiding frame time, and the documentation acknowledges that arbitrary mixed CSG, GPU timestamps, long acceptance runs, and fine-patch proofs remain incomplete.

The main problem is that these pieces do not yet form one consistently owned, correctly measured runtime. In particular, the viewer uses `EditSession` directly while the benchmark uses `RevisionDriver`; passing driver tests does not establish viewer behavior.

## 2. Findings requiring fixes

Priorities: **P1** means a correctness or central acceptance blocker; **P2** means a significant functional, measurement, or long-run reliability issue. Findings marked “reproduced” were exercised with temporary CPU regression probes; other findings follow directly from inspected code and/or committed captures. GPU consequences are distinguished from CPU reproductions.

### F1 — P1: rejected transaction setup leaves planners bound to the rejected scene

**Sources:** `crates/sdf-core/src/clipmap_stream.rs:1130`, `:895`, `:1407`.

`build_update` rebinds every live planner to the target scene before dirty-region processing and atlas admission finish. If setup subsequently returns `EditRejected`, `maybe_recenter` records the failure but does not reset or restore those planners. The cleanup in `abort_pending` does not help: no pending transaction was installed.

A subsequent camera-only update uses the published revision's list/index but only reseats the existing planner. Occupancy therefore comes from the rejected scene while baking uses the published scene. A rejected subtraction could omit necessary bricks; rejected added geometry can allocate bricks that do not belong to the published scene.

**Reproduced:** warm a one-level planner by recentering; reject a smooth-union addition using forced atlas headroom; clear the failure; recenter again without another edit. Published occupancy disagreed with a fresh plan at level 0, cell 112503 (`true` versus `false`).

**Fix:** bind planner state to an explicit revision identity, validate that identity on use, and either stage rebinds transactionally or invalidate/rebind on every failed setup path. Add rejection-then-camera-motion coverage, including a rejected cut that would otherwise remove occupancy. Checking only the immediate frame after rejection misses this bug.

### F2 — P1: rebasing reuses revision IDs and can reuse the wrong GPU corpus

**Sources:** `crates/sdf-core/src/revision.rs:467`; `crates/sdf-gpu/src/clipmap.rs:1473`.

`restore_from_revision` rewinds `self.number` to the published revision. The next `freeze` can reuse the identifier of an already prepared, rejected target. `prepare_stream_corpus` decides its buffers are current solely by comparing that identifier, and corpus preparation runs before transaction admission.

Example: publish revision 1; prepare revision 2 with radius 0.6 and reject it; restore revision 1; prepare a different radius 0.8 target, also numbered 2. The GPU cache can retain the radius 0.6 corpus while CPU planning describes radius 0.8. Equal revision labels also defeat the existing label-based job consistency checks.

**Reproduced:** two different target fields received revision number 2 after this restore sequence. The stale-GPU-corpus consequence follows from the cache guard; it was not separately rendered in this review.

**Fix:** keep a monotonic target-generation allocator independent of the published baseline. Never recycle an identity after rejection or cancellation. Prefer an explicit immutable revision identity/generation in corpus and planner caches. Add a GPU test that rejects one target, retries a different target, and checks all relevant baked samples against the new field.

### F3 — P1: stopping or switching an animation does not resolve its in-flight transaction

**Source:** `crates/sdf-app/src/main.rs:1165`.

`stop_animation` drops the demo, restores the session from the published snapshot, and queues removals without canceling or waiting for the renderer's admitted target.

If Stop occurs before the first mover target publishes, the published snapshot contains no movers. Removing the demo handles does nothing, no removal revision is queued, and the still-running target can subsequently publish the supposedly stopped movers. With an already published animation, removals are based on the old pose even though another pose can publish first. This also interacts with revision-ID reuse in F2.

**Fix:** represent Stop/scenario switching as desired-state changes in the same admission owner as normal animation. Finish the admitted target and diff removals from what actually published, or explicitly cancel it with resource cleanup before rebasing. Test Stop before first publication, Stop halfway through a multiframe update, and scenario switching under backlog. Do not ignore a failed queue submission.

### F4 — P1: the advertised 2 ms planning budget is not connected to scheduling

**Sources:** `crates/sdf-gpu/examples/clipmap_animation.rs:328`, `:406`; `crates/sdf-gpu/src/clipmap.rs:1934`, `:2517`; `crates/sdf-core/src/clipmap_stream.rs:1435`.

The harness reads `SDF_ANIM_PLAN_MS` and calls `renderer.set_plan_ms`. That existing method only writes `stats.plan_ms`, described as the time measured during startup planning. The stream still uses a hardcoded **20 ms** deadline. Changing the environment variable does not change scheduling.

The 256-cell edit cap is also a cap on each **piece**, not on each `plan_pending` call. The inner loop consumes additional pieces until the caller's budget is exhausted, which may be 4096 cells. There is no deadline check between those pieces.

**Fix:** introduce a separate scheduling configuration and propagate it into the actual loop. Return after bounded work or pass a deadline through the resumable planner. Account for preparation, rebinds, dirty proofs, fine patches, baking, and publication outside the existing loop. Add a behavioral test that confirms the knob changes admitted work; do not test only that a field was assigned.

Correct the implementation note and PERF statements that say a 2 ms deadline is checked between planning calls. The reviewed code checks a 20 ms deadline.

### F5 — P1: continuous edits starve camera streaming; combined captures do not exercise combined updates

**Sources:** `crates/sdf-core/src/clipmap_stream.rs:836`; `harness/perf/clipmap_animation_movers_and_camera_1280x720.json`; `harness/perf/clipmap_animation_movers_and_camera_realtime_1280x720.json`.

When an edit is waiting and the recenter estimate exceeds `combine_edit_limit`, the stream publishes the edit at the old focus and defers the recenter. Continuous animation supplies another edit whenever admission becomes available, so that deferred recenter need never run. The existing skip/force mechanism is in the no-mutation branch and does not guarantee fairness here.

Both committed combined captures have **`level_moves: 0` and `edge: 0`**. The realtime capture reports 75 theoretical camera crossings, but those are path estimates, not actual streaming. The harness neither asserts nonzero recenter work nor treats camera lag as failed convergence. `converged` only checks authored geometry state; the drain can stop while camera coverage remains behind.

**Fix:** reserve progress for camera work, admit a bounded camera-only transaction periodically, or implement an explicitly fair combined scheduler. Measure focus lag and require it to recover. Assert actual level movement and entering-band work in combined scenarios. Remove the “geometry + recenters together” claim from PERF until a capture establishes it.

### F6 — P1: the freshness metric excludes the work that makes geometry visible

**Source:** `crates/sdf-gpu/examples/clipmap_animation.rs:450–606`; `PERF.md` continuous-animation table and discussion.

The harness samples `sim_time` at frame start, updates `published_times` after update completion, then computes age against that original `sim_time` before rendering. A pose that took 40 ms to prepare/bake and another 10 ms to render can be reported as age zero. Realtime mode has the same missing-current-frame interval. Visibility classification also uses desired positions rather than the positions in the displayed revision.

Replay compounds the interpretation problem: the next pose advances by 1/60 second regardless of wall time. Publishing every replay frame is not publishing at 60 Hz. The 720p trailing-union capture has median frame time 34.67 ms, yet PERF labels it “60 Hz publications.” Four movers take 49.47 ms median while reporting zero age p95.

**Fix:** retain sample timestamps and immutable revision associations, then measure age at first completed render or the best available presentation proxy. Use monotonic wall time with an explicit simulation-clock mapping in realtime mode. Report replay lag in samples separately. Use published poses for the visible subset. Include initial not-yet-published handles explicitly rather than initializing them as displayed at time zero.

The benchmark should also separate diagnostic serial GPU-wait mode from a paced throughput/display mode. Its realtime mode currently changes the sampling clock but does not pace presentation. Documented absence of GPU timestamp queries is appropriate; it does not repair the freshness calculation.

### F7 — P2: pause continuously submits identical revisions and grows viewer undo history

**Sources:** `crates/sdf-app/src/animation.rs:95–119`; `crates/sdf-core/src/animation_workload.rs:691`; `crates/sdf-core/src/revision.rs:534`.

Once no target is in flight, `AnimationDemo::step` reapplies every mover even when paused. `EditSession::replace` does not check equality: it records a change and pushes an undo entry for identical geometry. Consequently Pause keeps preparing and baking, inflates publication counters, and grows history. During normal animation this unbounded session history also grows for every mover sample.

The benchmark's `AuthoredState` has equality checks and a history cap, so its tests do not cover this viewer behavior.

**Reproduced:** pause a four-mover demo, submit and acknowledge its first revision, then step again without changing time. A new revision is returned instead of `None`.

**Fix:** use the same admission/state owner in viewer and benchmark, skip unchanged poses, and exclude continuous simulation samples from unbounded user undo history. Test pause/drain, repeated same sample, single-step, and long-running memory stability.

### F8 — P2: recovery silently removes the later subtraction from the non-trailing scenario

**Source:** `crates/sdf-app/src/animation.rs:159–175`.

If movers have not published, `on_failure` reinstalls mover handles but replaces the instance with `bind(..., Vec::new())`, discarding the scenario's static suffix. `MoversThenCut` therefore becomes a different, easier trailing-union scenario after its initial rejection.

**Reproduced:** suffix length changes from 1 to 0 after restoring the initial published state and calling `on_failure`.

**Fix:** restore/reinstall the complete ordered scenario, including suffix operations, or report the unsupported scenario and remain in a stable failure state. Never achieve progress by changing the requested geometry. Test equivalence of the composed scenario before and after rejection recovery.

### F9 — P2: restore can duplicate live handles and accepts a different base of equal length

**Source:** `crates/sdf-core/src/revision.rs:451–475`.

`next_handle` is restored to the maximum of the highest live handle and the existing allocator value, rather than at least highest-live-handle **plus one**. Restoring into a fresh compatible session can make the next add reuse a live handle.

**Reproduced:** restore a revision containing handle 1 into a fresh session; the next add returns handle 1 again.

The base-compatibility guard only compares list lengths, despite documenting rejection of another base. Two geometrically different bases with the same count can pass and adopt an incompatible index. Existing coverage tests different counts, not different contents at equal count.

**Fix:** preserve monotonic handle allocation above all live IDs and validate base identity/content. Add same-length/different-base coverage and malformed authored-handle validation where public restore APIs accept external snapshots.

### F10 — P2: long-run memory accounting omits growing caches and viewer state

**Sources:** `crates/sdf-gpu/src/clipmap_bake.rs:63–102`; `crates/sdf-gpu/src/clipmap.rs:1022`; viewer session path in F7.

`CorpusCache` retains a compiled tape for every distinct geometry content hash without eviction. Continuously varying transforms/radii produce new entries. This cache predates this change, but continuous animation makes its unbounded lifetime a direct runtime issue. The new planner compaction does not bound this separate cache.

`persistent_bytes_peak` reads a renderer estimate computed from startup allocations; it does not account for this growing CPU cache, planner arenas/prune caches, session history, or transient revision/buffer overlap. A flat reported 302 MiB is not evidence of bounded total animation memory.

**Fix:** bound corpus caches by live/in-flight generations or a measured eviction policy; separate programs from mutable parameters. Instrument CPU cache/history sizes and dynamic/transient GPU allocations. Run long enough to cross planner compaction thresholds and demonstrate memory plateaus. `RevisionDriver::admit` also bypasses `EditIndex::should_rebuild`, unlike `EditSession`, so long-run index-quality behavior currently differs between harness and viewer.

### F11 — P1 acceptance blocker, pre-existing: fine-patch locality is not proven

**Sources:** `crates/sdf-core/src/detail.rs:400–480`; implementation note “Known limits.”

Fine patches project only influence-box seeds for local/batch revisions. The regular levels additionally prove retained-field reuse outside those seeds. The implementation note correctly acknowledges that a retained fine cell outside the seed can store changed distances.

This is not a newly introduced proof defect, but default-detail animation cannot pass the plan's field-correctness contract while it remains unresolved. Atomic publication of maps does not make stale retained samples correct.

**Fix:** extend the retained-brick proof to fine patches or conservatively update the affected fine domain. Add an outside-seed sample-value regression and alias checks. A detail-disabled workload can establish a narrower supported tier; it cannot validate the default-detail tier.

## 3. What remains from the plan

| Milestone | Assessment | Work still required |
|---|---|---|
| A — workload and instrumentation | Useful baseline, incomplete acceptance harness | Correct freshness, actual streaming assertions, phase-specific timings, paced/asynchronous mode, warm-up/repeats, long runs and ~10k-edit captures |
| B — state ownership | Partial; driver stronger than viewer | One shared runtime owner; monotonic generations; Stop/reset/switch/failure semantics; bounded viewer history; preserve full scenario |
| C — incremental preparation | Compilation reuse and index refit implemented | Persistent parameter/program storage, sparse GPU writes, off-thread/resumable preparation, revision-safe caches, bounded memory and accurate counters |
| D — arbitrary local hard edits | Restricted homogeneous suffix tier | Non-trailing edits before different later operators, mixed multi-handle batches, fine-patch proof, adversarial sample-value tests |
| E — bounded scheduling | Not implemented as claimed | Actual configurable deadline, bounded callable work units, budgets for all phases, camera/edit fairness, overload and lag recovery |
| F — viewer and rendering | Demo controls exist, lifecycle faulty | Repair controls; show trustworthy age/progress; capture dirty overlay; profile and reduce native-1080p rendering cost |

Planner rebinds still walk/re-lower the scene and calculate bounds; a cache hit avoiding compilation is not proof of work proportional to the changed handles. Revision creation still composes/clones the base and scene and recalculates aggregate metadata. All these stages remain synchronous. GPU corpus repacking and buffer recreation remain per revision. Preserve the gains, but profile each remaining full-scene pass rather than treating low tape-compilation counts as completion of milestone C.

The new planner compaction test appends thousands of objects rather than replacing a fixed set of moving handles. It demonstrates that a rebuild occurs, not that a fixed-size animation workload remains bounded through compaction. Add that exact workload and measure latency spikes as well as memory.

## 4. What the existing captures actually establish

These are the supplied baseline results; this review did not rerun GPU performance measurements.

| Workload | Median / p95 frame, ms | Interpretation |
|---|---:|---|
| 720p static | 10.20 / 11.25 | Rendering leaves some update headroom |
| 720p one union mover | 34.67 / 38.82 | Already misses the frame target; every replay frame publishes, not 60 publications/s |
| 720p four movers | 49.47 / 52.93 | Restricted batch functionality works, but far from frame target |
| 720p movers + camera, realtime | 53.23 / 67.08 | 143 publications over 12.361 s, about 11.57/s; no actual level movement |
| 1080p static | 20.26 / 21.35 | Render-only target also requires optimization |
| 1080p four movers | 60.98 / 66.04 | Both rendering and updates need improvement |

Do not use the current age columns as first-render freshness. “Converged” means the driver accepted the final desired authored state; it does not validate final atlas values, camera catch-up, or visual equivalence to a fresh build. The non-trailing scenario correctly reports failure in the harness, but viewer recovery changes that scenario through F8.

## 5. Recommended next changes, in order

1. **Repair correctness and identity first:** F1/F2/F3, plus handle/base restore validation. Add rejection-followed-by-motion and reject/retry GPU oracle tests.
2. **Unify viewer and benchmark state ownership:** eliminate the duplicate admission lifecycle; repair pause, stop, reset, switching, and suffix recovery. Bound undo behavior for simulation samples.
3. **Repair measurement before collecting more acceptance captures:** first-render age, monotonic timestamps, actual recenter assertions, correct publication-rate labels, camera-lag convergence, and full memory reporting.
4. **Make scheduling real:** wire the budget into execution, bound each callable unit, include preparation/publication, and guarantee camera progress under sustained edits. A smaller constant alone will not solve the synchronous work outside the loop.
5. **Close the supported-field correctness tier:** fine patches and retained samples, multi-handle hard subtraction, non-trailing mixed CSG, and cancellation at each stage. Keep unsupported tiers visibly unsupported.
6. **Finish incremental preparation and render headroom:** persistent GPU ranges/parameters, worker or resumable CPU preparation, bounded caches, then profiling-driven native-1080p optimization.
7. **Run the plan's acceptance protocol:** 10-second warm-up, 60-second measurement, three repetitions, default detail, normal and ~10k-edit density, fixed and realtime workloads, long-run compaction/memory checks, and a viewer recording with the dirty overlay.

## 6. Validation performed in this review

Existing tests run successfully:

```sh
cargo test -p sdf-core --lib animation -- --nocapture
cargo test -p sdf-core --test animation_revision --test clipmap_stream_edits \
  --test detail_runtime -- --skip planner_rebind_falls_back_to_a_clean_arena
```

Results: **26 animation unit tests + 9 revision tests + 7 stream-edit tests + 5 detail-runtime tests passed**. The append-heavy 4,200-iteration compaction test was deliberately excluded; no claim is made about that test. `git diff --check` passed at review time.

Five temporary regression probes were then run against the actual modules and all failed on their expected invariants:

| Probe | Observed failure |
|---|---|
| Reject scene mutation, then camera-only recenter | Published occupancy differs from a fresh plan |
| Restore a published baseline and prepare a different retry | Both distinct targets receive revision ID 2 |
| Restore into a fresh session, then add | Existing and new edit both receive handle 1 |
| Pause, publish initial target, step unchanged | Another revision is produced |
| Reject the initial `MoversThenCut` installation and recover | Static suffix count falls from 1 to 0 |

The temporary probes were removed from the crate after execution; implementation files were left unchanged. Their setup is described above so each can become a permanent regression test alongside its fix. No GPU execution, live viewer inspection, or new wall-time performance comparison was performed in this review. GPU corruption consequences and Stop lifecycle failures are code-path findings rather than observed rendered screenshots.
