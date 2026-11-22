# Improve Add Sphere performance at nine independent clipmap levels

Work in the current `fast-sdfs-2` branch. Improve frame pacing and time to first visible edit while holding Add Sphere and moving through Large World with `SDF_STREAM_REGION_LEVELS=9`. Keep the camera streaming behavior of all nine independent levels and keep the fixed world fallback current with authored edits.

## Starting point

- Local edits prepare occupancy and bake inputs on a CPU worker. Stable levels publish changed 4³ pointer and occupancy blocks. The affected levels, fixed fallback, and selective-detail patches publish together at one revision. [Streaming design](clipmap-streaming.md)
- In the last isolated sphere test on Metal, the edit took about **292 ms** to present. The longest foreground planning slice was **0.11 ms**, and publication uploaded **23 KiB**. The held-brush route still hit **115 ms p95 redraw time**, with a **10.5 ms median**. On the edit publication frames in that run, render submission to observed completion was about **112 ms p95**. That measurement includes earlier work on the same GPU queue, so it leaves bake, copies, trace, and queue wait unresolved.
- A previous experiment that capped edits by a fixed number of bricks per redraw made the held-brush run worse. Coarse and fine bricks can carry very different numbers of active CSG references. Use measured work and edit latency when evaluating a scheduling change.

## 1. Measure where the edit frame goes

Run the isolated sphere and held-brush baselines at nine independent levels. Run the isolated edit at one independent level as a control. Keep the device, resolution, debug mode, camera route, and edit inputs the same between runs. The held-brush script repeats every 100 ms of wall time, so slower configurations can emit more stamps over the same route. Record attempts, accepted stamps, published revisions, and backlog. Use a fixed sequence of world-space stamps if that difference makes the comparison hard to interpret.

```sh
SDF_SCENE=large_world SDF_DEBUG=brick-updates SDF_STREAM_REGION_LEVELS=9 \
SDF_EDIT_AT=15 SDF_EDITS=add:0,0,7,0.5 SDF_EXIT_AFTER_FRAMES=65 \
SDF_VIEWER_TRACE=/tmp/sdf-isolated-edit.csv \
cargo run --offline --release -p sdf-app

SDF_SCENE=large_world SDF_DEBUG=brick-updates SDF_STREAM_REGION_LEVELS=9 \
SDF_AUTOPILOT=8 SDF_AUTOPILOT_BRUSH=1 SDF_AUTOPILOT_FRAMES=135 \
SDF_EXIT_AFTER_FRAMES=175 SDF_VIEWER_TRACE=/tmp/sdf-held-brush.csv \
cargo run --offline --release -p sdf-app
```

Add opt-in GPU timestamps where the adapter supports them. Separate level brick bakes, selective-detail bakes, atlas copies, and clipmap tracing as far as the available timestamp support allows. Read back timing results asynchronously so profiling leaves frame pacing representative. Keep CPU submission and observed completion timings for queue delay. Attribute bake jobs and active references to the edit revision and level, with a separate count for the fixed fallback and selective-detail patches. Also measure time from brush input to worker completion, bake submission, revision publication, and first edited image presented. [GPU streamer](../crates/sdf-gpu/src/clipmap.rs) · [Bake code](../crates/sdf-gpu/src/clipmap_bake.rs) · [Viewer trace](../crates/sdf-app/src/frame_trace.rs)

## 2. Implement the smallest fix supported by the trace

- **If the bake dominates**, identify the levels and active lists driving shader work. Compare bake time against brick count and total active references. Try one measured change that reduces the dominant work, such as avoiding repeated evaluation of unchanged CSG operands where the result can be reused exactly. If scheduling contributes to the hitch, try a per-redraw budget weighted by measured bake cost. Compare both redraw p95 and input-to-present latency with the current scheduler.
- **If atlas copies dominate**, measure bytes and command counts per brick. Check whether adjacent staging writes or atlas copies can be batched, or whether some copies can be removed while preserving atlas layout and slot lifetime. Use GPU time and frame pacing to judge the change.
- **If tracing dominates**, profile the same camera pose with and without pending bake work to separate trace cost from queue delay. Independent levels currently bypass the empty-block shortcut. Try maintaining occupancy summaries for partial camera publications and restoring skipping where the summary is current. An unresolved cell must keep the block eligible for fallback traversal.
- **If the brush queue dominates**, isolate time waiting for earlier revisions. Test batching consecutive hard-union stamps from the same stroke if the existing edit-scope rules prove the batch matches the ordered result. Preserve undo and the order of mixed operations.

If a scheduling change smooths redraws but delays visible edits, report both effects. Establish the bottleneck and verify one improvement before attempting a larger design change such as an analytic brush overlay. Keep the last coherent revision visible until all of the affected maps can commit together. Preserve resolved-empty ownership, correct fallback through unresolved regions, and safe slot reuse. [CPU streamer](../crates/sdf-core/src/clipmap_stream.rs) · [Clipmap shader](../crates/sdf-gpu/src/clipmap_trace.wgsl)

## 3. Verify the result

- Repeat the nine-level isolated edit and held-brush comparisons. Report p50 and p95 redraw time, worst edit hitch, input-to-present latency, edit publications per second, pending edits at release, and peak atlas slots. Track progress toward the **16.7 ms** frame budget.
- Run the Large World sprint-and-turn trace to catch regressions in camera update gaps with nine independent levels.
- Run the CPU edit and Metal streaming suites. Check results against a fresh bake for Add Sphere and undo, including an edit that crosses a clipmap or selective-detail boundary. Verify that the fixed fallback shows the same authored revision as the moving levels.
- Report the change, before-and-after measurements, any unresolved bottleneck, and paths to the raw traces.
