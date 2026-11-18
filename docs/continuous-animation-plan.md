# Continuous SDF animation and bounded streaming updates

**Status:** implementation plan, 2026-11-18. Milestones A and B and the viewer demo are implemented, with partial C, D, and E; a review follow-up fixed the identified identity, lifecycle, measurement, and fine-patch proof defects. See [the implementation note](continuous-animation-implementation.md) and [the review](continuous-animation-review.md) for the proven tiers, counters, baseline captures, and remaining limits.

**Objective:** animate one sphere through terrain, then several independent objects, while the camera crosses clipmap boundaries. Keep rendering responsive, publish fresh geometry at a measurable cadence, and make update cost depend primarily on changed geometry rather than total scene size.

This extends the implemented Phase 8 transaction path and supplies a concrete workload for Phase 9 performance acceptance. It does not replace the existing correctness contracts. Relevant context: [main plan](../PLAN.md), [Phase 8 design](phase8-implementation-plan.md), [current performance results](../PERF.md#8-ordered-edit-streaming-phase-8), and [Turitzin video transcript](../research/turitzin-dynamic-sdf-engine-video.md).

## 1. Starting point and gaps

The repo already has field-only rendering, sparse R8 distance bricks, camera-following clipmaps, active-edit lists, copy-on-write atlas slots, and atomic publication across levels and fine patches. Reuse these mechanisms.

The remaining problems are upstream of, and around, sparse baking:

| Current behavior | Consequence for animation | Primary implementation area |
|---|---|---|
| `EditSession::freeze` composes the list and scene, rebuilds the index, and evaluates the Lipschitz bound | Small movement still prepares the whole scene | `sdf-core/src/revision.rs`, `edit_index.rs` |
| Every edited revision clears cached planners | Cold scene lowering and pruning recur | `sdf-core/src/clipmap_stream.rs`, `brickmap.rs` |
| GPU corpus packing recreates instruction, constant, and info buffers | Tape compilation reuse does not imply sparse uploads | `sdf-gpu/src/clipmap.rs`, corpus packing code |
| Local scope requires one hard union/subtract change to the trailing edit | Multiple moving objects or an earlier object can invalidate the whole stack | `sdf-core/src/revision.rs`, `clipmap_stream.rs` |
| Planning has a 20 ms deadline, with preparation outside that deadline | A brick budget does not protect a 16.7 ms frame | `sdf-gpu/src/clipmap.rs`, viewer frame pump |
| Frozen revisions are processed in order; overflow becomes conservative | Obsolete poses can consume update capacity | revision queue and transaction admission |
| 1080p rendering alone can exceed 16.7 ms | Faster updates alone cannot establish 1080p60 | trace shader, detail configuration, render profiling |

Existing M4 Pro captures report 720p edited frame p50/p95 of 9.16/34.85 ms and 1080p control p50 of 18.17 ms. These are historical baselines, not predictions. The existing edit workload issues one command every six frames; its committed 720p edited capture has no clipmap recenters. Its frame timing also starts after command/revision creation. Preserve it as a regression fixture, but do not use it alone to claim continuous animation support.

## 2. Scope and operating contracts

### Initial supported animation

- Stable-handle translation and radius changes for bounded hard-union and hard-subtraction shapes.
- One animated object first; then 4 and 16 independently animated objects as the initial acceptance tiers.
- Objects at arbitrary positions in the ordered edit list, including before later cuts and unions.
- Simultaneous camera recentering and edits with default selective detail enabled.
- The 2 km world at ordinary density, followed by the existing roughly 10k-edit world representation.

Smooth operations, intersections, large topology changes, and arbitrary graph replacement remain explicit capability tiers. Retain a correct conservative fallback until each has a proven incremental implementation. Do not silently label them fast local updates.

Physics, collision meshing, materials, and gameplay are separate milestones. This plan demonstrates geometry animation and interactive viewing.

### Invariants

1. A rendered publication references one coherent geometry revision, clipmap layout, and fine-patch map.
2. Never overwrite a slot that the published view or in-flight GPU work can still read.
3. Keep ordered CSG semantics. Stable handles are not dense list indices.
4. Dirty selection covers old and new influence, support margins, duplicated sample faces, empty-to-occupied transitions, and affected fine-patch aliases.
5. Bounds alone are a seed, not a proof that stored distances outside those bounds are unchanged.
6. Failed, canceled, or superseded preparation cannot publish stale buffers or leak slots.
7. Cache identity includes geometry and operator versions. An unchanged AABB is not an unchanged field.
8. Unsupported or overloaded updates retain the last valid publication and report their state explicitly.

## 3. Milestone A — A repeatable continuous-animation workload

### Shared scenario driver

Add a small GPU-independent scenario module, tentatively `sdf-core/src/animation_workload.rs`, and a harness example `sdf-gpu/examples/clipmap_animation.rs`. Share the scenario generator with the viewer so the benchmark and visual demo exercise identical commands.

Represent an animation sample by simulation time, sequence number, stable handle, and desired parameters. Sample a fixed 60 Hz simulation clock. Do not advance animation only when a revision publishes: that would make overload look smooth by slowing simulation itself.

Provide two execution modes:

- **Deterministic replay:** fixed sample times and a fixed camera path for correctness and comparisons. Report throughput without presenting it as real-time display performance.
- **Real-time playback:** sample desired state from elapsed monotonic time, pace rendering normally, and record missed deadlines and skipped intermediate animation samples. Do not issue an unbounded catch-up burst after a stall.

Record seed, scene density, object sizes/speeds, camera path, resolution, detail settings, coverage mode, budgets, adapter, backend, power context, and commit identifier in each result.

### Scenario progression

| Scenario | Purpose |
|---|---|
| Static camera, static world | Render-only control at the same view and detail |
| Moving camera, static world | Isolate recentering and entering-band work |
| One trailing union sphere crossing terrain | Establish the existing local fast-path baseline |
| One moving subtraction sphere/tunnel | Exercise restoring the old location and clearing the new one |
| One non-trailing sphere with later CSG operations | Expose the current trailing-edit restriction |
| 4, then 16 independent movers | Exercise a multi-handle batch every simulation tick |
| Movers plus continuous camera translation | Force geometry changes and nonzero recenters together |
| Movers crossing a fine-patch edge and LOD boundary | Exercise aliases, duplicated faces, and atomic publication |
| Deliberate overload and recovery | Establish bounded queues, freshness policy, and eventual convergence |

Choose camera routes that cross the configured recenter threshold repeatedly at a documented normal movement speed. Assert nonzero level moves, entering bricks, and edit publications; a moving camera that never recenters is not a passing combined workload. Keep a separate fast-flight stress route.

### Measurements

Begin end-to-end timing before command generation and revision preparation. Record:

- CPU time for commands, snapshot creation, index maintenance, lowering, dirty discovery/proofs, active lists, packing, upload encoding, and publication.
- GPU time for baking, copies, tracing, and shading where timestamp queries are available; report unsupported measurements explicitly.
- Frame p50/p95/p99/max and deadline-miss rate, plus per-frame traces around spikes.
- Desired sample time, admission time, preparation completion, bake submission/completion, publication, and first render using that publication.
- **Geometry age:** age of the displayed geometry's simulation sample. Measure per handle or report the oldest visible animated handle so one frequently updated object cannot hide starvation of another.
- Distinct geometry publications per second and the share of rendered frames showing a new geometry state.
- Changed handles, dirty candidate cells, actual baked bricks, reused bricks, uploaded bytes, refits, full planner rebuilds, and conservative fallbacks.
- Pending targets, preparation jobs, superseded samples, atlas allocations/retirements, and persistent plus transient memory.

Use asynchronous timestamp/readback collection in throughput runs. Keep a separately labeled diagnostic mode with explicit GPU waits; serial waits are useful for attribution but change overlap and frame behavior. Publication submission is not proof of display: label GPU completion and presentation proxies accurately.

### Deliverables and exit

- Versioned JSON summary and per-frame trace output under `harness/perf/`.
- Repeatable workload selection and configuration, with documented invocations once implemented.
- Baseline captures for 720p and 1080p, including all controls and at least one failing multi-object case.
- A visual recording showing the same scripted motion and camera route.

## 4. Milestone B — Separate desired state from published state

Introduce explicit state ownership before adding a worker:

```text
60 Hz desired state
    -> admission/coalescing against a known revision
    -> immutable prepared target
    -> budgeted planning and baking into unpublished slots
    -> atomic publication
    -> first rendered frame using that publication
```

Track published, admitted/in-flight, and latest desired states independently. Commands that arrive during baking update desired state without mutating the frozen target.

Coalesce repeated transforms and parameter changes for the same handle. Invalidation must be relative to the state actually used as the base of the next transaction. If work is canceled back to the published revision, calculate published-to-latest differences; if it completes, calculate differences from that newly published target. Never derive dirty regions only from the last two input events.

Preserve semantic barriers for add/remove, operator changes, undo, and ordered CSG commands. A transform superseded by a later transform is different from an operation whose ordering changes the result. Specify and test add-then-remove and remove-then-recreate behavior.

Bound the queue structurally: one admitted transaction plus a bounded latest-state map and a bounded ordered command queue. Backpressure on ordered commands must be explicit; do not discard meaningful commands or force whole-stack invalidation merely because many redundant movement samples arrived.

Do not cancel every in-flight target when a newer pose arrives: that can starve publication forever. Prefer finishing a bounded admitted target, then admitting the newest desired state. Allow cancellation at documented preparation boundaries when no GPU-visible resources have been committed, or when a measured overload policy justifies retirement of unpublished work.

**Exit:** under a deliberately slow consumer, queues remain bounded, meaningful command ordering is preserved, each supported handle makes progress, and stopping the animation converges to the exact final desired state.

## 5. Milestone C — Make preparation incremental

### Persistent CPU representation

Keep an immutable static base and versioned records for dynamic handles. Replacing a transform should update its record and dependent metadata rather than reconstructing the entire base graph.

- Add index leaf updates and ancestor refitting; measure query degradation and rebuild the tree only when quality or structural changes justify it.
- Preserve authoring order when resolving candidates after refits or spatial rebuilds.
- Retain compiled primitive/program structure for parameter-only changes where the representation permits it.
- Maintain conservative Lipschitz metadata incrementally, including radius/scale and operator changes. Do not reuse an invalid bound for speed.

### Persistent planner and proof caches

Design revision-safe planner reuse rather than simply removing the current planner reset. Use stable node/handle identities and dependency versions. A cached prune, occupancy result, or interval proof must be invalidated if any input it depended on changed.

Support reuse across both world-domain reseating and scene edits. Share immutable lowered scene data across levels where practical, while keeping domain-dependent state separate. Track cache hits, invalidations, and memory growth.

A first safe step is to move full preparation onto a worker with immutable inputs and generation-tagged outputs. This isolates stalls but is not the final performance solution: measure whether preparation throughput can sustain incoming targets. Incremental reuse must then reduce total work.

### Persistent GPU corpus

Separate stable program storage from frequently changing parameters where possible. Reuse allocated instruction/constant/info buffers with capacity headroom and update changed ranges. Maintain explicit mappings between stable handles, ordered edits, and packed program offsets.

Structural edits may trigger repacking; translation should not routinely repack the static world. Preserve buffers referenced by pending GPU submissions through versioned storage or completion-aware retirement. Add bounded compaction for accumulated retired program ranges so long animation runs do not grow memory indefinitely.

**Exit:** parameter-only movement of one handle no longer performs a full static-scene lowering or full static-corpus upload each tick. Verify actual counters, not just lower elapsed time. Repeat at normal and approximately 10k-edit density to detect hidden linear work.

## 6. Milestone D — Local updates for arbitrary hard edits

This is a correctness-sensitive algorithm milestone, not a relaxation of `is_local`.

1. Generalize the dirty seed to multiple changed handles, keeping old/new boxes separate for distant moves and deduplicating overlap.
2. Project into target clipmap windows and fine patches, including currently empty cells. Account for camera ownership changes in the same transaction.
3. Develop an ordered-fold dependency or interval proof for arbitrary changed operands. Later subtraction/union operations can mask or expose an earlier edit; evaluating only the changed primitive is insufficient.
4. For candidate blocks, evaluate old/new contributions and unchanged portions of the ordered fold. Reuse a block only when the stored-field/occupancy contract proves it safe. Descend ambiguous blocks and conservatively rebake unresolved ones.
5. Rebuild active lists only where dependencies changed, and bake against the target revision's complete relevant ordered fold.
6. Include fine-patch map deltas and allocation changes in the existing atomic publication.

Start with multiple hard edits and non-trailing hard edits. Treat smooth blends and intersections as later proof extensions with their own fixtures. If the proof cannot establish useful locality for a supported tier, document the restriction and measured fallback instead of claiming arbitrary animation support.

Required adversarial fixtures include an earlier sphere followed by a cut, a moving cut revealing older geometry, overlapping movers, a radius/shape change with an unchanged AABB, a change becoming the nearest surface outside the seed, and empty-to-occupied transitions.

**Exit:** arbitrary-position hard edits and multi-handle batches agree with a fresh build at the same target revision and camera. Small local movement does not automatically enter whole-stack conservative scope.

## 7. Milestone E — Bound work across the whole frame

Replace the isolated 20 ms planning loop with scheduling that accounts for all preparation and update stages. Use resumable jobs with bounded units for proof descent, active-list construction, packing, and fine-detail work. Checking a deadline between large indivisible jobs is insufficient.

Initial tuning hypotheses are 1–2 ms of update CPU time on the viewer thread and 3–4 ms of GPU update work per frame. These are proposed budgets, not measured guarantees, and must fit alongside the measured rendering cost. Worker CPU time is reported separately, not hidden.

Use observed job costs and GPU timestamps to adapt batch sizes. A fixed brick count is a safety ceiling, not a time estimate: active-list length and edit complexity vary.

Schedule camera and geometry work together with explicit fairness. Prioritize near/visible regions for processing, but preserve the existing transaction's atomic publication. Processing near bricks first does not make them visible early if far work remains; track that latency explicitly. Partial per-region publication is out of scope unless designed as a separate consistency model.

Reserve atlas headroom before admitting work. On overload, reduce admitted animation sample rate and coalesce redundant targets while continuing to render the published scene. Report increasing geometry age. Do not mask overload through frequent synchronous rebuilds, silently skipped edits, or unbounded queues.

**Exit:** ordinary updates respect the measured main-thread budget; prolonged overload remains bounded; after load subsides, freshness recovers without a full rebuild. The combined camera/animation workload shows neither edit starvation nor camera starvation.

## 8. Milestone F — Viewer demo and rendering headroom

Expose the shared scenarios in the viewer with start/pause/reset, single-step, object-count and speed controls, and a camera-path toggle. Pausing freezes desired motion while pending work drains; reset follows the normal ordered-state semantics.

Show frame time, geometry age, publication rate, pending work, and dirty/reused brick counts. Add a regenerated-brick overlay similar to the video so locality can be inspected directly. Keep timings and revision details in diagnostics rather than ordinary interaction controls.

For 1080p, profile the render-only control before tuning. Separate traversal, empty-space skipping, brick sampling, normals, and shading. Optimize the dominant measured component and compare identical camera paths and detail settings. Do not assume baking is the only bottleneck.

If native 1080p60 is not yet achieved, record 720p or reduced-detail results as explicitly reduced targets. Any dynamic resolution experiment must report actual resolution and retain a native-resolution control.

## 9. Validation and acceptance

### Correctness gates

- CPU tests for coalescing, revision bases, cancellation, stable handles, index refit, and cache invalidation.
- Fresh-build occupancy comparison after sampled animation targets and combined recenters.
- GPU bake-value checks for every dirty brick in small fixtures, adjacent duplicated faces, and targeted retained bricks outside the dirty seed.
- Fine-patch alias, authoritative EMPTY entry, and map-publication consistency tests.
- Abort, insufficient capacity, delayed GPU completion, and superseded-worker-result tests.
- Long-run resource checks: no stale slot references, no premature retirement, no steadily growing program/corpus/queue memory.

Use the existing CPU field oracle and quantization tolerances for bake validation. Keep full-image teacher parity advisory for the field-only renderer; visual review should focus on holes, stale trails, popping, boundary artifacts, and animation cadence.

### Proposed performance gates

Run controls and workloads on the reference M4 Pro/Metal with a documented power state. Use at least 10 seconds of warm-up and 60 seconds of measured playback, repeated three times. Report each run and variation, not only the fastest sample. Report cold startup separately.

| Tier | Required evidence |
|---|---|
| Single mover at 720p | Stable queue/memory; no routine full rebuild; frame p50 ≤16.7 ms, p95 ≤20 ms, proposed p99 ≤25 ms; geometry-age p95 ≤33.3 ms |
| 4 movers plus camera at 720p | Same frame/freshness gates; nonzero recenters; arbitrary edit positions; no conservative fallback for the supported hard-edit workload |
| 16 movers and approximately 10k-edit world | Report scaling, throughput, miss rate, and memory; identify the supported capacity envelope before promoting this tier to a release gate |
| Product target at native 1080p | Single and 4-mover combined workloads meet the same frame/freshness gates with default selective detail; total acceleration memory ≤1.5 GB |
| Deliberate overload | Bounded pending state/resources, responsive rendering, no corruption, and measured convergence after desired changes stop |

These frame thresholds match the main plan's median/p95 definition rather than guaranteeing that every frame meets 16.7 ms. Report deadline misses explicitly. The additional geometry-age and p99 thresholds are proposals to validate against perceptual review.

A geometry-age p95 of 33.3 ms is an interactive freshness target, not proof of 60 geometry updates per second. Claim 60 Hz geometry only when publication and first-render timestamps demonstrate that cadence without accumulating lag. Otherwise state both render rate and geometry update rate.

### Completion evidence

- Before/after JSON and traces for the same workload configurations.
- A short visual capture of one and several movers with concurrent camera streaming and the dirty-brick overlay.
- A table of supported operators, handle positions, object counts, scene densities, and measured limits.
- Updated `PERF.md` and links from `PLAN.md` once actual acceptance results exist.

## 10. Implementation order and review boundaries

1. **Instrumentation and baseline:** scenario driver, complete timing boundaries, captures, and viewer playback skeleton. No performance claims yet.
2. **State and coalescing:** desired/admitted/published ownership with overload and ordering tests.
3. **Preparation isolation:** immutable worker preparation and stale-result rejection; quantify remaining total preparation cost.
4. **Incremental preparation:** index refits, planner dependency invalidation, and persistent GPU ranges, each with independent counters and correctness gates.
5. **Broader locality:** arbitrary hard edits, then multi-handle batches, with fresh-build and bake-oracle checks.
6. **Scheduling:** resumable work, adaptive batches, shared budgets, fairness, and recovery.
7. **Render optimization and acceptance:** profile the remaining render cost, complete the demo, and publish reproducible measurements.

Keep each step reviewable with a known passing workload. Diagnose render headroom as early as the baseline; land render changes separately so improvements are attributable. Do not postpone correctness validation until the final performance pass.

The first useful deliverable is a continuously moving sphere with honest frame and geometry-age traces. The milestone is complete when multiple supported objects and camera streaming remain fresh and bounded together—not merely when the common frame is fast between occasional edits.
