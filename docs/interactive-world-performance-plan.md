# Interactive SDF world performance plan

Reviewed 2026-11-18 at `6497233` on Apple M4 Pro / Metal.

## Executive decision

Keep the signed-distance field (SDF) authoring model, sampled clipmap, and copy-on-write brick bakes. Change how the runtime uses them in three places.

1. **Give moving objects a per-frame render path.** Store their shape in object space and upload transforms or small analytic parameters every frame. The current path freezes a world edit, invalidates bricks, and waits for an entire transaction before displaying the next pose. Its measured four-mover cadence is 6.4 Hz at 720p.
2. **Make finer world coverage arrive sooner.** Protect a margin around the eye and prioritize near-visible coverage. Try independent publication of small, coherent camera updates using the current atlas first. Move to incrementally resident world-space pages if the current level grids and ring ownership still impose a whole-stack barrier.
3. **Recover 1080p render headroom in parallel.** The latest static 1080p control is already 20.24 ms median before viewer UI, animation, or streaming. Target a static trace near 11–12 ms p95 on the reference device so the frame has room for the rest of the game.

Keep authored edits ordered, addressable, reversible, and independent of rendered caches. Make one camera-driven moving cut the first topology milestone. Run it alongside the static render control before choosing a larger streaming or renderer change. Ordinary moving actors have their own integration milestone.

## Status 2026-11-22

Implemented in this pass, with AC measurements in
[PERF.md](../PERF.md) and raw data under
[`harness/perf/experiments/ac_streaming_2026-11-22`](../harness/perf/experiments/ac_streaming_2026-11-22):

- near-first recenter is the default; whole-ring runs moved from 120 to 166
  publications per 300 frames with lower p95;
- camera planning has a coverage-dependent lane (4 ms for regions, 6 ms for
  rings), and the viewer pipelines frames by default;
- the benchmark now measures the viewer's `RingRegions(1)` production coverage,
  which also fixes walking-cutter freshness (99–100 advances at p95 ~92 ms,
  versus 6–10 at 1.2–2.7 s for rings);
- publication uses generation-stamped slot tables (ring publish-core 1.6–2.5 →
  0.5–1.1 ms);
- the animation teardown waits for off-thread removal planning and avoids
  blocking on an empty GPU queue; cutter runs finish in ~15 s with exit 0.

The one-ahead revision pipeline is now implemented for animation and the live
viewer: cutter advances rise from 96–97 to 151–156, age p95 falls from ~104 to
~65 ms, and frame p95 falls from ~19.3 to ~16.3 ms, at ~1.5 ms higher frame p50.
Manual held-brush authoring still uses the one-in-flight path; its deterministic
headless mode and correctness test are in
[`clipmap-streaming.md`](clipmap-streaming.md#watch-brick-updates-in-the-viewer).

Remaining work is architectural:

- manual held-brush at **one edit per frame**: keep up with a stamp every
  redraw and reduce edit-to-visible p95 without adding a frame-p50 penalty. Queue
  overflow no longer drops revisions or forces a whole-resident Conservative
  transaction; it applies backpressure. A short 2026-11-23 diagnostic (40
  frames, 1280×720, detail on, battery) retains backpressure and one revision
  per publication. Coalescing 40 one-per-frame stamps into 20 revisions lowered
  edit latency to p50/p95 112/116 ms but raised frame p50/p95 to 82/98 ms, so it
  was rejected and reverted. The next step is reducing per-revision planning/bake
  cost without coalescing. The headless
  `SDF_EDIT_HELD_BRUSH=1 SDF_EDIT_EVERY=1` route is the target;
- near-eye residency or a page table for bounded prefetch;
- a per-frame actor path instead of clipmap edits for ordinary movers;
- native 1080p render headroom (the static trace is still ~20 ms).

The renderer now derives the atlas side from the adapter's 3D-texture limit and
drops coarse levels when that smaller atlas cannot hold the requested plan. This
is a desktop capacity fallback; a web-specific budget is still undefined.

## 1. Baseline and scope

The product path is the native viewer on `sdf-app`, using a nine-level field-only clipmap and selective detail on the generated 2 × 2 km seed-0 world. Level 0 spans 16 m with 0.25 m bricks. The 512³ atlas and its allocator serve the levels and fine detail. The CPU field and GPU teacher remain useful as correctness oracles, and dense and brickmap modes remain useful for experiments. The current target is native 1080p at 60 Hz with roughly 2 km visibility. [Project overview](../README.md) · [Clipmap design](clipmap.md) · [Main plan](../PLAN.md)

### Fresh runs from the reviewed commit

These single-run release probes used the 1,503-edit world, default atlas normals, selective detail, and the headless animation harness. Static controls used 180 replay frames. Active runs used 300 realtime-paced frames with a 4,096-cell budget and a 0.5 m maximum focus step. The benchmark measures wall time with serial GPU completion fences. Its frame timings exclude build and pacing sleep, and it has no window, UI, or compositor presentation. Power state was unrecorded.

| Case | Frame p50 / p95 / p99 (ms) | Distinct pose publications/s | Pose age p95 (ms) | Peak camera focus lag |
| --- | ---: | ---: | ---: | ---: |
| Static 720p | 10.17 / 11.46 / 14.30 | — | — | — |
| Static 1080p | 20.24 / 21.21 / 22.69 | — | — | — |
| Camera only 720p, 4.71 m/s | 18.37 / 28.04 / 37.96 | — | — | 4.45 m |
| Four movers, static camera, 720p | 17.04 / 39.86 / 43.30 | 6.41 | 376.83 | — |
| Sixteen movers plus camera, 720p, 4.71 m/s | 16.85 / 26.13 / 83.33 | 1.32 | 1,437.16 | 22.56 m |

The camera-only run published **49** updates across 300 frames and missed the 16.7 ms work deadline on **73.7%** of frames. The combined run needed **337 drain frames** after motion stopped and missed the work deadline on **53.7%** of measured frames. Its largest update CPU interval was **70.48 ms** on a frame with no publication. Publication is expensive, and substantial spikes also occur earlier in the pipeline. Both static controls reported about **813.5 MiB** in the renderer's persistent-byte estimate. The default atlas normal allocation alone accounts for 512 MiB, roughly the difference from the older animation captures. [Harness settings and timing](../crates/sdf-gpu/examples/clipmap_animation.rs#L352) · [Normal formats and default](../crates/sdf-gpu/src/clipmap.rs#L208) · [Historical measurements](../PERF.md#9-continuous-animation-phase-9-baseline-review-follow-up)

Historical captures widen the failure envelope. A single trailing union at 720p published at 15.6 Hz with 167 ms p95 age. The mover followed by a later subtraction had zero publications and failed to converge. The recorded fast-flight route also failed to converge. That route peaks around 168 m/s. The viewer's ordinary and Shift speeds are 8 and 32 m/s, so acceptance needs dedicated runs at both game speeds. The existing combined workload uses sixteen movers. Add a four-mover moving-camera gate to isolate the initial product tier. [Historical summaries](../harness/perf/) · [Scenario definitions](../crates/sdf-core/src/animation_workload.rs#L394) · [Viewer configuration](../crates/sdf-app/src/main.rs#L642)

### Reproduce the largest fresh regression

Run from the repository root on a Metal-capable machine. Use the same command with `camera_only` or `four_movers` for active controls. For the static controls, select `static_control`, `replay`, and 180 frames, with `SDF_ANIM_WIDTH=1920 SDF_ANIM_HEIGHT=1080` for the 1080p run.

```sh
mkdir -p /tmp/sdf-world-review
SDF_ANIM_SCENARIO=movers_and_camera SDF_ANIM_MODE=realtime SDF_ANIM_FRAMES=300 \
  cargo run --offline --release -p sdf-gpu --example clipmap_animation -- \
  /tmp/sdf-world-review/combined.json /tmp/sdf-world-review/combined.jsonl
```

## 2. Findings in the current runtime

| Priority | Finding | Impact and source |
| --- | --- | --- |
| P0 | Motion is gated by world revision publication | The viewer advances its clock while a target is pending, but admits a new pose only after the previous one resolves. Coalescing bounds backlog and produces visible jumps when publication is slow. Even for hard trailing batches, changing one or several values repeatedly touches world-level planning, proof, baking, and publication. [Animation admission](../crates/sdf-app/src/animation.rs#L94) · [Revision scope](../crates/sdf-core/src/revision.rs#L138) |
| P0 | Finer coverage is blocked by the slowest part of the update | The stream freezes a maximum-step focus, processes all pending levels, and waits for both level and detail jobs before publishing. The planner already visits fine levels and prioritizes frustum proximity. A ready visible brick still waits behind unrelated work. A 0.5 m step taking six 60 Hz frames tops out at 5 m/s, so a larger cell budget alone cannot guarantee catch-up. Camera turns address starvation while retaining the shared completion barrier. [Recenter and admission](../crates/sdf-core/src/clipmap_stream.rs#L834) · [Planning order](../crates/sdf-core/src/clipmap_stream.rs#L1454) · [Publication gate](../crates/sdf-gpu/src/clipmap.rs#L2063) |
| P0 | Static tracing consumes the 1080p frame | A full-resolution compute pass traverses level shells and brick grids, with fine-patch BVH intervals, field marches, grazing scans, and normals at the hit. These are candidates for profiling. Current timings establish the render floor without attributing its cost to any one shader function. [Level and detail traversal](../crates/sdf-gpu/src/clipmap_trace.wgsl#L353) · [Trace dispatch](../crates/sdf-gpu/src/clipmap.rs#L2849) |
| P0 | Ordered edit failure can affect user state | Demo recovery restores the viewer's `EditSession` from the published snapshot, which clears undo history and pending local changes. Brush commands use a separate queue submission path while the demo can have an admitted target. A later brush subtraction after a previously trailing mover can force that mover into conservative scope. Add an end-to-end failure test with a brush command queued behind a rejected pose and verify command, order, and undo state. [Viewer edit submission](../crates/sdf-app/src/main.rs#L1285) · [Failure recovery](../crates/sdf-app/src/animation.rs#L185) · [Session restore](../crates/sdf-core/src/revision.rs#L493) |
| P1 | The 2 ms planning setting covers only part of frame work | Recenter setup, remapping, rebind, corpus packing and upload, and detail preparation precede the deadline. A single planning call can overrun it, and bake recording and publication follow the loop. The current fix wires up the knob and caps edit work per call. The missing control is a bound on each stage and on end-to-end submission work. [GPU stream step](../crates/sdf-gpu/src/clipmap.rs#L1890) · [CPU update setup](../crates/sdf-core/src/clipmap_stream.rs#L1014) |
| P1 | Publication and bake carry fixed overhead | A dirty level uploads its whole 64³ pointer grid, **1 MiB per level** before occupancy and descriptors. The host constructs retirement and proof state. New revisions repack cached tapes into fresh GPU buffers and rebuild bind groups. Level batches submit separately and issue one distance-atlas copy per baked brick. Instrument these costs individually before changing storage formats. [CPU publication](../crates/sdf-core/src/clipmap_stream.rs#L1663) · [GPU corpus](../crates/sdf-gpu/src/clipmap.rs#L1521) · [Bake batching and publication](../crates/sdf-gpu/src/clipmap.rs#L2210) |
| P1 | The viewer stalls before presentation and on edit picking | Live rendering calls `device.poll(Wait)` before UI composition and present. Click picking on the clipmap calls `read_frame()`, which reads the color image and G-buffer to get one depth value. The viewer also has synchronous full-rebuild fallback paths for invalidation or camera lag. These paths can add spikes absent from the headless data. [Viewer render wait](../crates/sdf-app/src/main.rs#L1491) · [Pick readback](../crates/sdf-app/src/renderer.rs#L463) · [Rebuild fallback](../crates/sdf-app/src/main.rs#L2363) |
| P1 | Fine detail competes for atlas headroom | Thin features use pinned, authoritative patches. The historical default allocated about 79k unique fine bricks, and current static probes occupied about 67% of available slots overall. The conservative path reserves up to every resident level brick, and fine changes need capacity too. A full replacement can be impossible at normal occupancy. [Fine detail residency](selective-detail.md#cost-and-bounds) · [Conservative reservation](../crates/sdf-core/src/clipmap_stream.rs#L1204) |
| P2 | Existing metrics can miss visible quality failures | Focus distance and final catch-up establish progress but give no distribution for when a useful fine page first reaches a visible pixel. The harness uses frustum overlap of published mover bounds as a visibility estimate and render completion as its timing endpoint. It also calls the 16-mover and camera cases with budgets different from the viewer defaults. [Benchmark freshness](../crates/sdf-gpu/examples/clipmap_animation.rs#L612) · [Viewer defaults](../crates/sdf-app/src/main.rs#L642) |

The earlier animation review identified revision-ID reuse, planner poisoning, stop/switch lifecycle, pause churn, and camera starvation. The follow-up added guards and regression coverage. Build on those fixes, including immutable revision identities, conservative interval proofs for level and fine bricks, and old-publication preservation until a replacement is ready. [Earlier review](continuous-animation-review.md) · [Follow-up implementation](continuous-animation-implementation.md#review-response)

## 3. Target runtime and correctness contracts

| Data | Authority and update cadence |
| --- | --- |
| Authored world | Immutable base identity plus stable-ID ordered commands, with a monotonically identified scene snapshot. User undo/redo operates on commands, including grouped strokes or drags. Cache failure cannot discard a committed command or its history. |
| Simulation | Per-tick actor poses and parameters. Rendering samples or interpolates immediately before frame encoding. A user transform edit to an actor is an authored command. Transient simulation poses are runtime state. |
| Rendered world | Versioned brick payloads and coherent pointer/occupancy tables derived from the world snapshot. Residency may change at the same revision. Geometry changes stage replacement data and flip all mutually dependent visible pages together. |
| Local continuous CSG | A bounded explicit graph of operands that need per-frame composition in a declared order. Evaluate in local influence volumes with conservative bounds and a measured per-frame cost. Large or complex changes can use the ordered asynchronous edit path with a pending preview. |

Define artist-facing operation semantics before migration. An actor may be a separate solid, a member of an explicitly ordered dynamic CSG group, or a persistent world edit. For example, if a brush operation must cut both terrain and an actor, encode that relationship in the graph. Reordering operands to keep a trailing batch eligible changes the model. A page cache, a proxy mesh, and a preview are derivations of these semantics.

Keep a single owner for desired authored state, ordered commands, admissions, publication, and failure recovery. Use the existing `RevisionDriver` and `EditSession` contracts as a starting point, with explicit treatment for durable commands and independently coalescible simulation updates. Store versioned save data in the native shell when persistence is added. Include the base identity or generator fingerprint, stable IDs, canonical operation order and parameters, and schema version. Rebuild acceleration from the save, and place file IO and scheduling outside the portable `sdf-core`. For gameplay queries, consume a revision-associated authoritative field or collision proxy with declared readiness. A quantized view-dependent render LOD is unsuitable as the sole collider. [Core revision model](../crates/sdf-core/src/revision.rs#L209) · [Driver](../crates/sdf-core/src/animation_state.rs#L448) · [Portability boundaries](../WEB_PORTABILITY.md)

## 4. Implementation sequence

### First milestone — One moving terrain cutter at 720p

> **Status 2026-11-19:** the workload, viewer route, correctness fixture and
> four-case measurements are implemented. The first proof draft was reviewed and
> corrected (surface-free bricks hidden by the old node, an unsound AABB cutoff,
> unknown resident bounds, and a distance-based fine cut); the measurements were
> regenerated. The full headless 10 s warm-up / 60 s measured / three-run
> protocol is complete: the fixed-eye case advances on 60.5–63.7% of nominal
> 60 Hz slots (p95 age 42.5–44.2 ms, p99 44.8–46.4 ms, frame p95 29.5–30.3 ms);
> the walking case advances on 16.0–16.3% (p95 214.9–217.0 ms, frame p95
> 35.6–36.1 ms). The fixed-eye p99 age and missing-pose checks pass; everything
> else misses. See the [milestone report](capsule-milestone-1.md) for the per-run
> evidence, transaction latency and the next experiment. Edit-first
> (`COMBINE=1`) and smaller commits (`BUDGET=1024`) were measured after the gate
> and both regress the walk cutter share; the walk limiter is the serial camera
> transaction rate (78 ms p50, ~11/s). Follow-up experiments are recorded in
> [PERF.md](../PERF.md#11-velocity-led-camera-focus-removed-experiment). The
> streaming priority is now smaller coherent camera updates (§2). Live
> display timing remains outstanding, so the refresh gate is not claimed.

> **Progress 2026-11-22 — near-first camera publications.** The near-first
> recenter from §2 is now the default (`SDF_STREAM_SPLIT_RECENTER=0` opts out).
> Three AC runs on `capsule_walk_control` (720p, 300 realtime frames,
> whole-ring coverage, 6 ms camera lane) raised camera publications from 120
> (119–123) to 166 (164–166), or 22.3 to 30.6 per second, and lowered frame p95
> from 17.46 to 15.06 ms and update CPU p95 from 11.75 to 9.77 ms. This is the
> first step of §2.2 "smaller coherent commits"; the protected near-eye margin,
> dirty-row/toroidal publication and page-table items remain open. Evidence:
> [`harness/perf/experiments/ac_streaming_2026-11-22`](../harness/perf/experiments/ac_streaming_2026-11-22).

> **Progress 2026-11-22 — coverage-dependent camera lane.** Camera-only
> planning has its own budget instead of sharing the 2 ms edit slice. Five AC
> runs per mode showed 6 ms is right for whole rings (89 to 166 publications),
> while regionized production coverage prefers 4 ms (237 publications at p95
> 12.09 ms, against 182 at p95 12.93 ms for 6 ms). The default is now 6 ms for
> `Coverage::Ring` and 4 ms for regions. `SDF_STREAM_CAMERA_MS` /
> `SDF_ANIM_CAMERA_MS` override it; `SDF_STREAM_PLAN_MS` overrides both lanes.

> **Progress 2026-11-22 — pipelined viewer frames.** Pipelining is now the
> default (`SDF_VIEWER_PIPELINED=0` opts out). Three AC autopilot runs cut the
> redraw-period p95 from 23.49 to 14.14 ms and the median from 12.78 to
> 10.20 ms. Per-update CPU rises (p50 1.47 to 2.53 ms) because each redraw
> overlaps more work but stays inside the frame. Display refresh timing is
> still unmeasured.

> **Progress 2026-11-22 — region coverage also fixes edit freshness.** With
> the benchmark now on `RingRegions(1)`, the 8 m/s walking cutter advanced
> 99–100 times at p95 91.5–93.7 ms, against 6–10 times at 1.23–2.73 s under
> whole rings. Interleaving under region coverage was a small regression
> (94–95 advances at 107 ms), so it stays opt-in; the region scheduler already
> prevents camera/edit starvation in the production path.

> **Region-level check 2026-11-22.** `RingRegions(2)` for Large World did not
> improve cutter freshness over one level (99–100 advances both; age p95
> 96.2–96.9 vs 97.3–98.5 ms) and raised frame p50 from 8.6 to 10.2 ms. Large
> World stays at `RingRegions(1)`.

> **Measurement note 2026-11-22 — production regions.** The viewer streams
> Large World as `RingRegions(1)`; the benchmark now defaults to that shape
> (`SDF_ANIM_REGION_LEVELS=0` restores whole rings). Three AC runs at a fixed
> 6 ms lane showed 191 publications at p50 7.41 ms and 7.3k peak pending for
> regions, against 120 at 12.71 ms and 21.5k for rings. Product pacing should
> still be judged from the pipelined viewer trace.

> **Publication bookkeeping 2026-11-22.** `ClipmapStream::publish` now uses
> reusable generation-stamped slot tables instead of two `BTreeSet`s. Ring
> publish-core fell from 1.6–2.5 ms to 0.5–1.1 ms; region-mode p95 was
> unchanged and median CPU lower.

> **Stop-path teardown fixed 2026-11-22.** The final cutter removal is a local
> ~1.4k-cell edit planned off-thread. The benchmark drain spun 4,000 iterations
> in ~20 ms and exhausted its cap before the worker finished. It now waits
> 1 ms while a removal worker is pending, with a 60 s bound, and only calls
> `ctx.wait()` when the step actually submitted GPU work. A 300-frame region
> run completes in 14.8 s and a 240-frame ring run in 13.6 s, both exit 0 and
> validate removal. The live viewer stop path uses the redraw loop and was not
> re-timed.

> **Detail budget probe 2026-11-22.** Capping fine-patch jobs per step at
> 256–4096 did not change frame p95 (~19 ms) or cutter freshness (99 advances,
> ~97 ms p95). Detail off lowered p95 to 11.5 ms but not cutter age. Reverted;
> the cutter is transaction-latency bound, not detail-bound.

> **Forward focus bias default 2026-11-22.** A 0.1 bias (1.6 m ahead) raised
> straight-route camera publications from 201–219 to 254–262 with slightly
> better p95 and +0.7 m lag; turning and cutter routes were neutral. It is now
> the default; `SDF_FOCUS_BIAS=0` restores eye-centred placement.

> **Option 2 attempt 2026-11-23.** The apparent 42.3→38.6 ms gain from skipping
> cutter-interior cells was an indexing bug (`EditChange.position` is the
> authored-suffix index). The corrected skip, with pinned fine-patch bounds
> protected, is green but neutral (42.3 ms). The L2+ subset and per-worker
> planner pool are also neutral/slower. Occupancy replanning is not the 42 ms
> bottleneck; option 2 needs a different incremental-planner design.

> **Post-bias retune 2026-11-22.** With the 0.1 bias, a 3 ms region camera
> lane gives the same publications with ~0.3 ms lower p95, but cutter age is
> slightly worse (median 98.8 vs 97.6 ms). The 4 ms default stays. Recenter
> steps 0.25/0.5/1.0 m are within noise; viewer 1.0 m and benchmark 0.5 m are
> kept.

> **Transaction latency 2026-11-22.** Admission→publication on the region
> walking cutter is p50 42.4 ms / p95 45.2 ms / max 64.8 ms. The benchmark now
> reports this directly; it is the baseline for incremental planner work.
> Worker parallelism is not the limiter: 1/2/4/8 workers all measured p50
> 42.4–42.9 ms. The rate is set by the publish pipeline/frame cadence. An
> opt-in same-frame wait trades frame time for latency: 8 ms yields 136
> advances at p50 15.9 ms but misses p95, while 20 ms yields 248 advances at
> p50 33.8 ms. No default change.

> **Option 1 first slice 2026-11-23.** One-ahead admission plus pre-render
> worker start raises cutter advances from 96–97 to 151–156 and lowers age p95
> from ~104 to ~65 ms; frame p95 falls from ~19.3 to ~16.3 ms, while frame p50
> rises from ~9.5 to ~10.9 ms. The benchmark defaults to this pipeline;
> `SDF_ANIM_PIPELINE=0` restores serial admission. The viewer `AnimationDemo`
> now prepares/promotes one target ahead and starts its worker before render;
> this is unit-tested, not headless-measured.

> **Cutter cadence 2026-11-22.** The production walking cutter publishes ~100
> times per 300 frames (~60 ms per revision, age p95 ~97 ms). Detail off lowers
> frame p95 from 19.2 to 11.5 ms but leaves cadence unchanged; worker thread
> counts, edit-first, and interleaving do not help. The limiter is the
> per-revision scene rebind/planning path, so the next step is incremental
> planner updates for stable handles rather than scheduling tuning. The
> pipelined viewer was also slow in the same probe (36 cutter changes over 180
> frames, compositor-bound), so this is not a benchmark serial-fence artifact.

> **Rejected probes.** A gated camera-velocity lead and a dense publication
> bitset were tried and reverted; neither improved camera throughput. The lead
> and bitset probes ran during a battery-degraded session, so their numbers are
> not recorded here. See [PERF.md](../PERF.md#negative-results-kept-so-nobody-repeats-them).

**Deliverable.** Add a reproducible benchmark and a live-viewer route for one moving hard-subtraction capsule on the existing seed-0 world. While it moves, the ground must cut at the new location and restore at the old location. Start with the existing revision, atlas and bake path and measure the unmodified streaming behavior on the new workload. Use the measurements to make one targeted improvement at a time. This is a rendering milestone. Physics, persistent brush/undo integration, simultaneous cutters, smooth CSG, and arbitrary edit-order acceleration belong to later milestones. The reference target is native 1280×720 on M4 Pro / Metal with default atlas normals, nine ring levels, selective detail and a 512³ atlas. The static 1080p control runs in parallel as a separate measurement.

#### A. Implement the deterministic workload

1. **Share the sampler across the harness and viewer.** Put the route and capsule geometry in the GPU-independent workload code. Use the existing 60 Hz `sequence_at` and `sample_time`. Sample the latest sequence from monotonic elapsed time with no catch-up burst or slowdown on stalled frames. Keep the existing `trailing_subtract` sphere workload as a control. Its `MoverPose::node()` produces a sphere. Use a cutter sample with explicit endpoints and call `RevisionDriver::replace_transient(handle, EditOp::Subtract, node)` for the headless workload. Register the four scenarios in the headless selector and make them selectable from the viewer's existing animation UI on the generated world. Route their scripted eye and forward through both streaming and rendering. Use the existing animation admission and stop lifecycle where applicable. [Shared workload](../crates/sdf-core/src/animation_workload.rs) · [Revision driver](../crates/sdf-core/src/animation_state.rs#L591) · [Viewer demo](../crates/sdf-app/src/animation.rs) · [Viewer scenario selector](../crates/sdf-app/src/main.rs#L1259)
2. **Use one trailing hard subtract.** Append the capsule once after the entire base edit list, then replace its node under the same handle at each distinct pose. For the ordered base field `B(p)` and capsule field `C(p)`, the target is `max(B(p), -C(p))`. Compute endpoints as `a = eye + aim * 1.0` and `b = eye + aim * 4.0`, with unit-length `aim` and radius `r = 0.6 m`. Use the existing `Node::rounded_box(Vec3::new(r, |b-a| / 2 + r, r), r)` with `|b-a|` denoting segment length. Rotate local `+Y` onto `b-a` and translate to `(a+b)/2`. Check that the field is `-r` on the segment and zero at radius `r` from both the side and an end cap. This reuses the existing CPU and GPU primitive implementation. [Rounded-box distance](../crates/sdf-core/src/primitive.rs#L79)
3. **Implement four named runs from the table.** All runs use vertical FOV 45° and a 40° downward pitch. The forward vector at zero yaw is `(0, -sin(40°), -cos(40°))`. In the fixed-eye pair, keep the render camera stationary and vary the cutter aim independently to isolate edits from streaming. In the walking pair, the cutter aim is the camera forward vector. Units are metres, seconds and degrees in the table. For the walking route use `u = (t / 2).rem_euclid(1.0)` and `x = -4 + 8 * (1 - abs(2*u - 1))`. This travels 8 m each way at 8 m/s. Sample both controls with the same clock and camera code as their cutter cases.

| Scenario | Eye / camera | Cutter |
| --- | --- | --- |
| `capsule_fixed_control` | `(0, 1.7, 12)`, zero yaw | Off |
| `capsule_fixed` | Same fixed camera | Aim yaw `25° * sin(2πt / 2)` around zero yaw |
| `capsule_walk_control` | `(x, 1.7, 12)`, zero yaw | Off |
| `capsule_walk` | Same walking route | Aim follows camera forward |

4. **Validate the fixture before timing.** Capture fresh clipmap renders at the two fixed-case sweep extremes, `t = 0.5 s` and `1.5 s`. Confirm that the ground entrance and cavity wall are visible at both poses. Use each pose's endpoint `b` as its probe. A CPU check against the default ordered world verified that the eye is in air and that the two probes, approximately `(1.295, -0.871, 9.223)` and `(-1.295, -0.871, 9.223)`, are inside the original solid and separated from the opposite capsule. At pose A the expected field signs at probes A/B are positive/negative, at B they are negative/positive, and on removal both are negative. The expected cut and restored distances at each probe are approximately `+0.600 m` and `-0.871 m`. If the captures show the cut is obscured, adjust the route once, recheck the probes and record the new coordinates for both A/B variants. Keep the default world and settings. Report the world fingerprint with every run. [World generation](../crates/sdf-core/src/large_world.rs#L99)

#### B. Baseline the existing path and record a pose through publication

1. **Keep a single admitted target and one latest desired sample.** Associate the simulation sequence and sample timestamp with the immutable admitted revision. While it is in flight, overwrite only the latest desired sample. Update the displayed cutter sequence only when render uses the corresponding published edit revision. A camera-only publication may advance the clipmap focus while retaining the same cutter sequence. A rejection leaves the last published field intact. On stop, drain the final pose, remove the same handle through an edit transaction, and wait for its published removal before ending the demo. Leave the user's undo history outside this experiment by using a dedicated demo session.
2. **Run the current local proof first.** Confirm the one trailing `EditOp::Subtract` replacement gets `RevisionScope::Local`. Let the current planner project separate old and new influence boxes, include shared sample faces, and apply interval dominance outside those boxes. The old pose is the last **published** pose, including when input poses were skipped or a prior target failed. Use the existing ordered active lists, level planner, selective-detail path, and `stream_step` bake and publication. Measure CPU cost and replacement footprint even when the scope is local. [Scope rules](../crates/sdf-core/src/revision.rs#L126) · [Dirty seeding and proof](../crates/sdf-core/src/clipmap_stream.rs#L1310) · [GPU stream step](../crates/sdf-gpu/src/clipmap.rs#L1890)
3. **Extend the existing JSON summary and per-frame JSONL.** Record the following fields while keeping the current aggregate timing and failure counters. Use event timestamps across frames for the same revision. A per-frame total cannot distinguish a ready bake from a waiting publication. Name CPU encode/submit time and GPU completion separately. Use delayed timestamp readback when supported. The existing serial update/render fences can establish completion bounds in a diagnostic run. Label those bounds as such, and keep synchronous frame captures and verification readbacks out of timed runs. [Harness trace](../crates/sdf-gpu/examples/clipmap_animation.rs#L131) · [Stream counters](../crates/sdf-gpu/src/clipmap.rs#L319)

| Record | Required fields |
| --- | --- |
| Run settings | Commit, mode and case, adapter and power state, world fingerprint, internal and output size, atlas/normal/detail settings, budgets, warm-up, measurement interval and timing source |
| Pose and frame | Frame ID, desired sequence/time, admitted revision/sequence, revision and cutter sequence used by render, render completion, viewer present submission, and refresh timing when available |
| Update stages | Per-revision admission/setup and reserve, corpus preparation, proof and planning, bake/copy submission and completion for the cutter-dependent group, pointer/occupancy/detail publication, first render using the published cutter. Record which remaining stage or job category held the gate when that group was ready. |
| Work and pressure | Separate camera-entering, cutter-dirty and shared work where the planner can attribute it. Count candidate cells (including empty slots), proof-expanded candidates, planned/baked level and fine bricks, copy count, bytes uploaded by resource, and staged/retired slot counts and free-slot low-water mark. Report unattributed work explicitly. |
| Outcome | Rejected/retried revisions and reasons, missing expected cuts, longest repeated displayed pose, missed work deadlines, focus lag and maximum backlog. Include failure and missing frames in their respective denominators. |

4. **Save the baseline before changing scheduling.** First run short replay checks and 300-frame realtime diagnostic runs for all four cases. Fix the comparison settings at `4096` examined/planned level cells per frame, `2 ms` planning budget, `0.5 m` maximum focus step, `1.0` playback speed, selective detail on and default atlas normals. Record the actual applied settings. For any later A/B change, rerun the same cases with identical settings and report separately if a budget is itself the variable. After adding the scenario names, use this example command from the repository root. Repeat it for each scenario with distinct output paths.

```sh
mkdir -p /tmp/sdf-capsule
SDF_ANIM_SCENARIO=capsule_fixed SDF_ANIM_SCENE=world SDF_ANIM_MODE=realtime \
  SDF_ANIM_WIDTH=1280 SDF_ANIM_HEIGHT=720 SDF_ANIM_FRAMES=300 SDF_ANIM_SPEED=1 \
  SDF_ANIM_DETAIL=1 SDF_ANIM_BUDGET=4096 SDF_ANIM_PLAN_MS=2 SDF_ANIM_FOCUS_STEP=0.5 \
  cargo run --offline --release -p sdf-gpu --example clipmap_animation -- \
  /tmp/sdf-capsule/capsule_fixed.json /tmp/sdf-capsule/capsule_fixed.jsonl
```

#### C. Optimize the stage identified by the baseline

- **If CPU planning, reservation, or corpus preparation dominates,** start with fixed-eye edits. Profile influence projection, proof-block visits, level-grid cloning/clearing, active-list construction, and corpus uploads independently. Keep the order and conservative proof semantics. Reuse unchanged base programs and limit planning work over the affected world bricks before changing the bake shader. Count proof-expanded candidates, active refs and allocations to show what improved. Treat insufficient atlas capacity as an explicit failed/deferred target and preserve the last coherent snapshot.
- **If the cutter group is ready but waits for publication,** first implement an edit-only commit against the current published lattice. Freeze that lattice for the edit target. Include every affected region reachable by the tracer at that pose, including both old and new cut, duplicated samples at brick faces, authoritative fine-patch cells and aliases, and any coarse level the tracer can sample in that region. Use existing copy-on-write slots and update pointers, occupancy and patch metadata together before the first trace of the new revision. Reclaim retired slots only when prior GPU readers are safe. Begin with the existing full pointer upload as a control. If upload or host publication dominates, compare coalesced dirty spans/rows and the corresponding occupancy blocks. Use complete row/block updates where the existing texture layout requires them. In the walk case, keep camera work on its own progress budget. On any camera/edit commit, reuse staged data only if its lattice and scene generation still match, otherwise replan the affected work. The camera must keep advancing and recover after stopping. Record any trade-off in focus or near-view coverage. World-space residency is the next prototype only if the existing ring cannot make these small commits coherent and timely.
- **If bounded local bake or copy time dominates,** split evaluation and atlas-copy time and compare job count, active refs, and bytes. Compare a smaller copy/bake batch or reuse of static data first. If the proven footprint still misses budget, try the local-volume evaluation in §4.3 with the original ordered base field available inside the cutter. Preserve the same cavity probes and pose-age gate.
- **If the controls already miss their budgets,** report the fixed-eye render floor and the walk-only streaming cost separately. Validate cutter latency on the fixed-eye route while working on the measured control bottleneck. Keep 720p settings fixed for the pass claim. Run the existing `static_control` at native 1080p in parallel and use §4.4 to attribute the trace cost.

#### D. Verify correctness and decide whether the milestone passes

1. **CPU correctness.** Add coverage using the existing stream tests for add → move A to B → reverse → remove. At A and B, verify the ordered field signs at both saved probes. With small work batches, assert that the published maps and revision remain unchanged until the new target is ready, including when the target is rejected or aborted. Cover a replacement that enters a previously unallocated solid cell, two disjoint old/new boxes with no geometric dirty seed between them, and an overlapping move across a brick face. Add a boundary fixture that crosses a level seam and a fine-patch footprint. Verify proof-added cells independently of geometric seeds. On stop or failure, check that a later accepted target is based on the last published field and that staged slots are reclaimed. [Existing CPU cut and abort tests](../crates/sdf-core/tests/clipmap_stream_edits.rs#L276)
2. **Metal correctness.** In separate untimed runs, compare published poses A, B, and the removed state to independent fresh builds of the same ordered edit list at the streamed renderer's **published lattice**, with identical render camera and detail settings. Use the existing frame/depth and dirty-brick quantization comparators. Check the cut region as well as whole-frame coverage so that a tiny cavity cannot disappear inside a global ratio. Include at least one seam or fine-patch pose. Compare the before/after difference at a fixed view for restoration and report any discrepancy outside the affected footprint. Run `cargo test --offline -p sdf-core --test clipmap_stream_edits` and `cargo test --offline -p sdf-gpu --test clipmap_edits --test selective_detail -- --test-threads=1` for the focused checks. [Fresh-frame and quantization tests](../crates/sdf-gpu/tests/clipmap_edits.rs#L182)
3. **Cadence and latency.** Use §5's 10 s warm-up, 60 s measured interval and three runs per case for the final A/B. For both cutter cases, count a refresh as advanced only if it uses a distinct newer cutter pose. Presenting a new camera view with stale geometry does not advance the cutter. Count missing and repeated poses as failures for refresh coverage. Report pose age from the source sample timestamp to presentation, or to the explicitly labeled render-completion proxy for headless runs. Target ≥98% advancing refreshes on the live 60 Hz measurement, p95 age ≤33.3 ms, p99 ≤50 ms, frame work p95 ≤16.67 ms and p99 ≤25 ms. Report the longest repeated pose, and exclude only the separate warm-up and final removal/drain from these gates. Use a real presentation-timing measurement to claim the refresh gate. Headless output can establish a diagnostic result.
4. **Handoff evidence.** Deliver the benchmark and viewer invocation, fixed settings, four-case before/after summaries and traces, correctness captures, and a short decision with the measured dominant stage. The milestone can finish with a quantified miss and the next experiment identified. Mark it as a performance pass only when the correctness and live cadence gates pass for both cutter cases. If fixed-eye passes and walk misses, compare the walk control and attribute the additional latency before changing the cutter path again.

#### Subsequent work

The cutter milestone can begin without the full instrumentation and streaming changes below. Reuse its measurements and fixtures as the integration work expands.

### 0. Measure the viewer and separate sources of latency

- Bring the viewer and headless harness onto a shared runtime update interface and route inputs. First add instrumentation without changing behavior. Log commit, adapter, power state, output and actual trace resolution, normal and detail modes, per-stage budgets, wall-clock movement speed, and whether timings use fences, timestamp queries, or a presentation proxy.
- Timestamp authored submission, prepare, admission/reserve, planner work, bake and copy, pointer upload, publication, first render using its snapshot, surface acquire, and present submission. Use capability-gated GPU timestamps with delayed readback. Keep the serial-fence benchmark as a diagnostic. Record viewer pacing and queue depth independently, and label the difference between GPU completion, present submission, and actual display.
- Track per-actor frame sequence, pose age, and longest hold. Track per-page request-to-ready and ready-to-first-visible latency, L0/L1 queue age, percentage of visible pixels using coarser-than-target LOD, known-empty versus missing cells, reversals, and cancellations. Produce a level/coverage view with ready, pending, stale, and fallback visible. Keep overlay collection optional when timing.
- Add one four-mover plus moving-camera route, a straight 8 m/s route, 32 m/s sprint, stop/start and 180-degree turn, and a separate teleport case. Include ground, cave, thin structures and grazing sightlines. Record both cold and steady-state results with scripted identical camera paths.
- Compare each route to an offline sequence rebuilt at selected poses on the same lattice. A jump present in both sequences points to the inherent change in sampling or shading at the LOD boundary. Extra jumps or prolonged coarse coverage in the streamed sequence measure residency delay. This comparison gives separate targets for prefetch and transition quality.
- Deliver a trace showing which stages account for the slowest frames before tuning them. In the baseline trace, the 70.48 ms CPU spike belongs to a frame with no publication. The current trace cannot divide that interval precisely enough.

### 1. Move ordinary actors onto the frame loop

- Prototype one sphere, then the current four movers, with an immutable shape ID, transform or radius, conservative world bounds, and a compact transform upload. Use analytic intersections for the simple demo shapes. Try local tracing of an object-space baked field for more complex stable shapes. Compare rasterized mesh proxies derived from the same source if the trace cost exceeds budget and their silhouettes meet the quality bar.
- Use per-frame visibility culling and front-to-back bounds. Start with a small visible array and switch to screen tiles or a refittable BVH when measured object counts justify it. Composite into a common depth, normal, and object-ID contract. Test intersections with terrain, camera inside a solid, moving actors behind occluders, silhouettes, occlusion across clipmap boundaries, and picking the displayed pose. For overlapping or ordered solids, test against the field and evaluate the necessary composition inside the affected volume.
- Render from the latest simulation pair with controlled interpolation. Handle pause, step, visibility changes, and teleports explicitly. Leave motion samples out of user undo and world revisions. Prove the four mover transforms cause zero clipmap edits, level rebakes, and full corpus reallocations. Then measure sixteen actors and characterize the capacity envelope.
- Keep the old clipmap-driven motion behind a diagnostic switch until the new path passes correctness and pacing. In parallel, begin the static trace work below, because an accelerated actor path alone cannot make the current 1080p frame fit.

### 2. Publish useful static coverage sooner

The [near-first recenter](clipmap-streaming.md#near-first-recenter-default)
publishes L0/L1 and the affected L2 seam before moving the outer origins. It is
now the default after three AC whole-ring runs showed ~38% more publications
with lower frame and planning tails (see the progress note above); under
production region coverage it is roughly neutral on count but still lowers the
median.
The viewer also [redirects obsolete camera-only work](clipmap-streaming.md#latest-camera-scheduling)
and reuses compatible staged coverage. Catch-up can use a near-first split
under the entering-band cap.

1. **Protect near-visible coverage with existing grids.** Keep a fine coverage margin around the current eye and prioritize missing coverage using the current frustum. Reserve a near-visible lane with per-frame CPU and GPU time budgets, and a separate allowance for committed edits and distant coverage. Test coverage during strafes, stops, and reversals. Allow obsolete camera jobs to expire before allocation or bake.
2. **Reduce the cost and size of each publication.** Keep world lattice keys through planning, bake, and residency. Prototype toroidal addressing, dirty rows or page ranges, incremental 4³ occupancy and interval summaries, and slot reference accounting instead of whole-level regeneration and scans. Coalesce small uploads where calling overhead outweighs bytes saved. Stage compatible level groups or visible regions while holding the coarser coverage needed under them. Measure cost and time-to-first-use with the smallest coherent group. Cap preparation, encode and GPU bake separately, and schedule or split outliers without blocking the next trace.
3. **Introduce a world-space page table if the atomic ring remains the limiting factor.** Use keys such as `(level, x, y, z)`, a compatible content generation, and compact residency entries with three distinct meanings. Resident surface needs a slot, known empty needs an authoritative empty marker, and missing needs a valid ancestor or an explicit fallback. Preserve a bounded overlap of compatible parent data under fine regions. Existing ring ownership deliberately drops coarse interiors and the tracer clips coarse shells. Turning an unbaked fine entry into an ordinary empty pointer would therefore create holes or reveal removed geometry. Add page-aware traversal and seam tests before enabling partial publication. Pinned fine patches need the same generation and empty-cell rules wherever they replace clipmap coverage.
4. **Handle lag without wedging the frame.** Admit requested fine coverage near the current eye even when an old target is stale. For a teleport, select a coarse valid view or stage a new stack asynchronously, then promote near-visible detail. Keep last valid data until the replacement can be presented. Under pressure, spend reserved capacity on near-visible work, reclaim canceled jobs safely, and drop obsolete offscreen requests. Once residency is stable, test a small stable transition band only where valid coarse and fine samples agree sufficiently. Compare seam continuity, stable silhouettes and stop/turn captures before enabling temporal blending or dithering in the product.

Re-use the current atlas, brick format, and box planner in this phase. Move CPU planning and proof work that can exceed the frame budget to bounded worker jobs with immutable inputs, cancellation checks at bounded units, and generation-checked results. Keep GPU queue ownership explicit. Compare smaller coherent commit groups against the current whole-transaction baseline. If smaller commits meet the visual and latency gates across all routes, defer the page-table migration. [Current ring semantics](../crates/sdf-gpu/src/clipmap_trace.wgsl#L504) · [Existing streaming contracts](clipmap-streaming.md)

### 3. Make non-destructive world edits local and reliable

- Consolidate viewer brush, undo/redo, and demo or game requests under one admission owner. Compute invalidation from the currently published world and preserve independently queued authored commands when another target fails. Bound queue memory and coalesce transient drags or repeated absolute poses by handle. Preserve order for real operations and make backpressure visible. Give invalid targets a typed outcome and retry resource pressure only when capacity or demand changes.
- Preserve baked world semantics for moderate edits. Keep old and new bounds separate for large moves, expand proven influence for operators and quantization, evaluate ordered active lists, and invalidate ancestors and aliased detail where required. Extend local proofs for arbitrary-position hard CSG using conservative interval or suffix-dominance analysis against the affected fold, with local fallback recomputation where the proof is inconclusive. Test cavities and empty-to-occupied cells, far moves, equal-AABB changes, removal of cutters, and matches against a fresh build.
- Stage affected visible pages together for a world revision, with generation-aware parent fallback. Reuse an old page only when its field is proven unchanged for the new revision. Reserve bounded scratch for a visible affected footprint and stage broad edits progressively behind a single publication boundary or in a separately staged cache generation. Define the scope above which a world edit is presented as pending. Measure atlas low-water marks and protect a near-camera reservation. Keep command history and the last coherent published geometry through rejection and recovery.
- For required continuous cuts or smooth joins, build the smallest representative local-volume prototype. Share compiled static programs and bind changed operands or parameters by stable handle. Evaluate enough of the original ordered field to preserve topology and sign, including when a cut exposes surfaces in previously unallocated solid interiors. A surface-only lossy parent atlas lacks this information. Use relative transforms, ordered active lists and a conservative step rule. Compare to the CPU or GPU teacher inside the influence region and across its boundary. Set a volume, operand and screen-coverage envelope from measured GPU time. Outside that envelope, stage an asynchronous world edit with a clearly distinct preview.
- Move click picking to a compact asynchronous GPU hit query, tied to the exact displayed camera, revision and actor pose. Preserve responsive brush feedback with preview and confirmed placement. For save/reload and gameplay query integration, verify the regenerated world, ordered command log and visible/collision revision agree before marking an edit usable in gameplay.

### 4. Recover the render budget and remove frame-loop stalls

- First measure static passes with the same poses at 720p, 1080p and intermediate scales, with normal source, detail traversal, grazing scan, shading and G-buffer outputs varied one at a time. Collect DDA steps, atlas loads, detail candidates, scan invocations, per-pass GPU time and memory. Test the camera route separately. Keep visual comparisons at matched poses. The existing normal A/B shows pose-dependent timing and a large memory delta, so evaluate lower-bandwidth encodings or selective residency with normal quality comparisons before changing the default. [Normal A/B data](../harness/perf/clipmap_normals_perf_1280x720.json)
- Start with ranked changes supported by those counters. Candidates include front-to-back region traversal, occupancy hierarchy improvements on measured expensive levels, tighter baked per-brick ray bounds, hierarchical empty-space skipping, and cheaper field sampling using the existing atlas layout. Keep a separate check for grazing misses and thin detail. Compare a render-only pass that avoids optional write traffic when selecting fewer G-buffer outputs. Make binding and format changes portable or capability-gated.
- Split render encoding from submission. Remove the per-frame blocking wait, gather timing and pick results asynchronously, and bound submitted frames in flight to one or two initially. Schedule trace and compositor before best-effort background bakes where possible. Maintain ordered GPU writes before reads, use submission order or completion tracking appropriate to the resource lifetime, and tie reuse of per-frame buffers and staged atlas slots to that protocol. Test surface resize, device/surface recovery, and atlas reuse under deliberately queued GPU work. Keep full rebuilds off the live redraw path. Resize output targets independently from world resources so resolution experiments do not rebuild the volume.
- If native 1080p still misses after the two highest-value trace changes, prototype reduced internal resolution and temporal reconstruction with depth, motion and disocclusion handling, or a raster/proxy path for measured expensive static content. Report performance with the actual internal resolution, retain the native control, and compare ghosting, motion quality, thin features, and LOD edges. Consider replacing primary world traversal only if the static control still has insufficient GPU headroom or residency costs remain dominant after the bounded-update prototype. Preserve the authored CSG representation and oracle through any renderer change.

## 5. Acceptance gates

Use 10 s warm-up and 60 s measured playback, three independent runs per case on the reference M4 Pro/Metal, with the power state recorded. Confirm results in the live viewer on a fixed 60 Hz display or equivalent presentation-timing test. Report the full distribution, each run and its missed refreshes, and time to first usable view separately. Below are proposed first-pass budgets to validate with capture and playback.

| Area | Proposed pass condition |
| --- | --- |
| 720p first cutter milestone | Pass the fixed-eye and walking capsule cases above, including fresh-build correctness, ≥98% advancing cutter refreshes at 60 Hz, and p95 pose age ≤33.3 ms. Report both control cases alongside the cutter runs. |
| 720p first integration | With default selective detail and atlas normals, four independent visible movers, a normal 8 m/s route and representative brush/undo events, deliver new content on at least 98% of 60 Hz display intervals. Report p50/p95/p99 and longest stall. Use p95 ≤16.67 ms and p99 ≤25 ms for frame work before compositor pacing. |
| Native 1080p release target | Meet the same pacing and correctness gates at 1920×1080 internal resolution. Get representative static GPU trace p95 to about 11–12 ms before claiming budget for actor rendering, bakes, composition, and game work. Report reconstructed 1080p separately if shipped as another mode. |
| Motion | On frames with a continuously moving visible actor, the displayed pose advances on at least 98% of refresh intervals, with p95 pose age ≤33.3 ms and p99 ≤50 ms. Track the longest repeated pose and screen-space error against the deterministic trajectory. Initial visible missing actors after warm-up count as failures rather than falling out of the age distribution. Measure both separate actors and any continuous CSG tier that the game requires. |
| Normal-speed LOD | At 8 m/s, target L0/L1 visible request-to-ready p95 ≤100 ms and ≤1% of near-view surface pixels below target LOD at p95. Derive the expected LOD from a fresh, same-revision control and count only pixels where finer coverage materially changes quality. Include quick turns, near-ground cave entry and pinned thin features. Require no coherent missing-surface blocks or stale edited surfaces. |
| Sprint and recovery | At 32 m/s demonstrate continuous valid coverage, active near-visible promotion, bounded backlog, and recovery to normal-quality coverage within 250 ms of stopping or completing a scripted turn. Record the fallback coverage and its duration while sprinting. For teleport, measure time to first valid coarse frame and time to near-detail separately. |
| Authored editing | Ordinary local add/cut/undo shows a correct committed result within 100 ms p95 while actors and camera move, with immediate next-frame preview. Use fresh-build comparisons at identical camera and revision, plus pointwise bake-value oracle tests. Verify edit order, alias updates, no old surfaces after delete, and preservation of author commands and undo through failures, cancel, save/reload, and atlas exhaustion. Track broad edits under their documented latency envelope. |
| Capacity | Track total acceleration memory against the project’s 1.5 GB limit including resident and retired slots, staging, current and pending corpora, page tables, planner caches, and in-flight allocations. Run 16 actors, approximately 10k base edits, heavily edited patches, and a 20-minute mixed soak. Report the largest passing workload, memory plateau or growth, queue age, and cancellation/retry rate. |

Use a controlled A/B at each stage. Compare static trace, camera-only, one mover, four movers, four movers with camera, and four movers with camera plus brush/undo. Add sixteen movers, the denser world, and continuous CSG beyond the first capsule workload as capacity probes until their required envelopes are defined. Test adversarial ordering, occlusion, thin features, fine/coarse boundaries, move-and-reverse, camera-in-solid, and pressure while a previous frame is still queued. Use the current Metal verification and no-holes tests as foundations, with additional tests for the new residency invariants and prior-publication behavior. [Current Metal gate](../ci/metal_verify.sh) · [Prior workload and acceptance design](continuous-animation-plan.md#9-validation-and-acceptance)

### Decisions after the first prototypes

| Evidence | Next decision |
| --- | --- |
| Per-frame actors meet pose cadence and create zero world rebuild work | Replace the demo's normal move path and keep clipmap edit animation available as a diagnostic and ordered CSG workload. |
| Smaller coherent grid commits meet visible LOD goals | Keep the current clipmap shape and atlas. Revisit page-table migration when world scale or edit locality justifies it. |
| Fine data bakes on time but remains invisible behind unrelated slabs or levels | Ship incremental world-space residency with valid ancestor coverage. This is the first larger streaming overhaul justified by that result. |
| Relevant pages are still too expensive to generate before they are needed | Compare a bounded world-keyed cache of prepared or pre-baked static pages against worker planning and more efficient GPU bakes. Key reusable content by base fingerprint, representation settings and edit dependencies. Add disk caching only after measuring generation and IO. |
| Native 1080p static trace still consumes the budget | Run the render alternatives in §4 on the same scenes. Select a new backend only after a prototype shows enough measured headroom at acceptable quality. |
| Continuous ordered cuts exceed the supported local-volume envelope | Agree which game mechanics truly need per-tick topology. Keep bounded local evaluation for the proven cases and staged, semantically correct world edits for the broader ones. |

## 6. Review verification

- Ran six focused CPU integration suites covering animation revisions, stream scheduling, edit publication, fine-detail invalidation, and revision safety, plus the viewer unit tests. All **73** tests passed.
- Ran the existing clipmap streaming, ordered edit, and selective-detail tests on Metal with one test thread. All **11** tests passed.
- Ran the five current-commit release probes in §1. The fresh timings are headless observations on one device. Windowed presentation, screen-visible LOD debt, per-stage GPU timestamps, and the long-run acceptance protocol remain implementation and verification work.
