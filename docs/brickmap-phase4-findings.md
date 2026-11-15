# Phase 4 brickmap — findings and failed approaches

Status: **resolved** — see [Resolution](#resolution-2026-11-15) below; every blocker
listed in this document turned out to be an implementation defect, not an open
question. The body is kept as the record of what was tried and why it failed.
Branch: `feature/brickmap`
Stable checkpoint: `8129bf9` — *Use pure interval pruning for smooth CSG* (pre-fix)
Date: 2026-11-15

## Resolution (2026-11-15)

Analysis in [`brickmap-phase4-research.md`](brickmap-phase4-research.md) found that
all four "blocked" items were bugs or over-conservative policy choices, and they
are now fixed:

| Was listed as blocked | Actual cause | Fix |
|---|---|---|
| Hard-difference pruning "has no sound bound yet … mechanism not isolated" | `prune_scene_intervals` recursed through `Transform` **without that transform's matrix**, so child intervals were evaluated in the wrong coordinate frame (2,549 in-brick sign errors on `csg`, 12,083 on `menger_cut`) | the planner now pushes a transform stack down to the leaves and interns a world-space CSG arena |
| "…still changes quality" after cutter culling | pruned tapes were only valid **inside** the brick, while the tracer evaluates them up to 4 voxels outside it; a dropped cutter there adds material | pruning margin is now `PRUNE_MARGIN_H = TRACE_SCAN_H + 1` voxels, shared with the shader through `params.step_scale.y`, and pinned by tests |
| "Smooth unions must be kept whole" / "smooth CSG speedup limited" | sign pruning was the wrong criterion; a `min`/`max` operand may be dropped whenever it can never be *selected* over the domain (interval dominance) | value-exact dominance pruning for every operator, which also makes the pruned **bake** legal for smooth CSG (Attempt 11's wall is gone) |
| "Menger2 bake is dominated by per-brick tape/sample work" | 9.7% of bricks had no primitive overlap and were handed the **global** 16,306-instruction tape; they were provably empty and were 96.8% of bake work | hierarchical interval-descent planner: a cell gets a brick only if the field's interval over that cell encloses zero |

Measured at 1280×720 (Apple M4 Pro, `harness/perf/brickmap_v0.json`), before → after:

| Scene | Build ms | Render ms | Slots | Tape corpus |
|---|---|---|---|---|
| `menger2` | 1629 → **258** (plan 131 + bake 124) | 52 → 74 | 114,866 → 70,424 | 2,121 → 2,856 tapes, 7.2 MiB |
| `menger_cut` | 13,329 → **276** (plan 133 + bake 143) | 8,609 → **69** | 129,624 → 75,544 | 2,672 tapes, 9.3 MiB |
| `orb_cluster` | 504 → 364 | 1,478 → **340** | 33,210 → 25,904 | 5,142 tapes, 56 MiB |
| `trefoil_knot` | 161 → 125 | 1,033 → **255** | 13,153 → 10,278 | 2,224 tapes, 16 MiB |
| `helix_tower` | 96 → 33 | 498 → **79** | 10,503 → 6,381 | 331 tapes, 1.5 MiB |
| `csg` | 45 → 35 | 67 → **35** | 17,090 → 12,280 | 9 tapes, 0.2 MiB |
| `smooth_maze` | 81 → 47 | 33 → 44 | 10,216 → 7,384 | 956 tapes, 5.6 MiB |

Quality is at or above the pre-fix checkpoint on all 24 golden scenes: PSNR
49.8–81.9 dB, hit IoU ≥ 0.9990, depth p95 ≤ 0.0004, normal p95 ≤ 0.17°, with the
GPU test gate raised from `PSNR > 20 / IoU > 0.90` to `PSNR > 45 / IoU > 0.995`.

The before/after table above mixes two power states (the "before" column is the
committed baseline). A controlled A/B - pre-fix commit `8e0a626` built in a worktree and
both binaries run back-to-back on battery, twice each - confirms the direction and
sharpens it: `csg` 1.9×, `smooth_blob` 2.3×, `helix_tower` 6.0×, `trefoil_knot` 3.7×,
`orb_cluster` 4.7× faster to render; `menger2` 1.50× and `smooth_maze` 1.38× slower.
Battery versus mains is only worth ~0–6% here, so the two regressions are real.

Two honest regressions:

- `menger2` and `smooth_maze` render ~40% slower than before. Value-exact tapes are
  longer than the old sign-culled ones (menger2: mean 57 → 119 instructions) because
  keeping an operand's *value* is a stronger requirement than keeping its sign.
  That is the price of a pruned bake that reproduces the global field, and it is a
  deliberate trade: `menger2` build fell 6.3× and `menger_cut` build fell 48×.
- The tape corpus for long smooth-blend chains is large (`orb_cluster` 56 MiB) because
  nearly every brick keeps a different operand window. `MAX_TAPE_INSTRUCTIONS`
  (6M instructions ≈ 120 MiB) bounds it and falls back to one global tape past the
  cap; no golden scene hits the cap today.

New trace counters (`BrickmapRenderer::read_counters`) show the remaining trace cost
is split roughly evenly between hit refinement (~13 exact-tape evaluations per hit)
and the correctness nets (~14 scan samples per ray: bracketing, near-hit and the
surface-brick coverage scan). The counters themselves cost < 3%.

This document records the Phase 4 implementation work, the approaches that were tried, and why the remaining work is blocked. It is intended to prevent retrying approaches that already failed and to make the next decision explicit.

## Executive summary

What works:

- CPU brick planning, compact slot allocation, and the fixed AABB tree.
- GPU R8 atlas bake and DDA brick traversal.
- Exact tape refinement and bounded brick-local coverage scans.
- CLI backend and teacher-vs-brickmap review bundle.
- Deduplicated per-brick pruned tapes for **hard-union** scenes.
- Pruned-tape bake for hard-union scenes.
- **Pure interval pruning for smooth CSG without 8³ sample validation.**
- Golden brickmap parity passes on the current checkpoint.

What does not work yet:

- Hard-difference pruning (`csg`, `menger_cut`).
- Faster-than-dense performance on compact scenes.
- Fast Menger2 bake.
- Full Phase 4 acceptance.

Current measured highlights:

| Scene | Result |
|---|---|
| `menger2` | ~1.7 s bake, ~52 ms render at 720p, PSNR 48.93, IoU 1.0000 |
| `smooth_maze` | ~33 ms render at 720p, PSNR 74.84, IoU 1.0000 |
| `smooth_blob` | PSNR 79.61, IoU 1.0000 |
| `smooth_intersect` | PSNR 78.03, IoU 1.0000 |
| `smooth_gear` | PSNR 76.44, IoU 1.0000 |
| `menger_cut` | hard-difference path, ~14 s bake / ~5.5 s render |

## Current architecture

- 8³ bricks / 7³ cells; 512³ R8 atlas.
- 64³ top-level brick grid; 448³ effective resolution.
- CPU planner: AABB prefilter, scene-SDF center filter, compact slot allocation, fixed 4³ tree.
- GPU bake: one workgroup per allocated brick; R8 staging buffer.
- Trace: DDA over the brick map, local exact refinement, exact bracket search, and surface-brick coverage scans.
- Hard-union scenes: deduplicated per-brick pruned tapes for both bake and trace.
- Smooth CSG: subtree intervals select pruned tapes for trace; bake remains global to preserve R8 field values.
- Hard-difference scenes: global tape.

## Attempt timeline

| Commit | Attempt | Outcome |
|---|---|---|
| `afd5965` | Design contract | Accepted |
| `f5865cf` | CPU planner/tree | Accepted |
| `cae3526` | GPU bake/traversal/CLI | Accepted |
| `870941d` | Review pairs | Accepted |
| `53993f1` | DDA and performance baseline | Accepted |
| `5e6faba` | Docs/budget | Accepted |
| `e59a0d9` | Camera-level exact fallback for seam misses | Corrected artifacts; **rejected** as a two-path design whose worst case is the exact teacher trace |
| `a888b38` | Removed exact fallback | Accepted architectural direction |
| `5326e29` | Added `menger_cut` (single cube minus holes) | Diagnostic scene retained |
| `7dea0d1` | Brick-local exact bracket search | Performance improved; normal seam artifacts remained |
| `1b36295` | Surface-brick exact coverage scan | Fixed `smooth_maze` holes; large render cost |
| `300fd8a` | Per-brick active primitive list prototype | CPU metadata only |
| `1a98a3d` | Union-only pruned tapes | ~10.7× fewer instructions on sampled Menger2 bricks |
| `3559365` | Deduplicated pruned tapes | 2,121 unique tapes / ~2.9 MiB for Menger2 |
| `bd4be49` | Pruned tapes in trace | Menger2 render dropped to ~52 ms |
| `8123b2a` | Pruned-tape bake for hard unions | Menger2 bake dropped from ~15 s to ~1.7 s |
| `ca6f628` | Per-brick sample validation for CSG pruning | Quality restored; safety net considered a smell |
| `fce9631` | Interval arithmetic and `Tape::eval_interval` | Accepted foundation |
| `3101ce7` | Interval-driven CSG pruning with sample validation | Quality held; validation still required |
| `8129bf9` | Pure interval pruning for smooth CSG | **Current checkpoint**; hard differences still global |

## Attempt 1: camera-level exact fallback

A candidate-brick miss was retraced against the full tape from the camera.

Why it was removed:

- It made the renderer a two-path system.
- The worst case became the full teacher trace.
- It hid brickmap hit-quality problems instead of fixing them.
- If most candidate rays fall back, the brickmap loses its performance reason to exist.

The fallback was removed in `a888b38`. This was the correct architectural decision.

## Attempt 2: Menger seam artifacts and `menger_cut`

Observation:

- Union `menger2` showed seam dots/creases.
- A single large cube with holes (`menger_cut`) rendered cleanly in teacher and brickmap after the artifact fixes.
- CPU and teacher references also showed a faint version of the union seam.

Conclusion:

- Part of the Menger seam is scene/CSG-inherent.
- Brickmap-specific extra dots come from sampling/hit/normal placement.
- The cut-hole representation is a useful diagnostic, not a general renderer fix.

Deferred normal issue:

- Sparse normal outliers remain.
- Normal p95 and RGB PSNR hide sub-5% outliers.
- A later quality pass should add a normal-tail metric and per-scene normal maps.

## Attempt 3: brick-local hit coverage

The initial brickmap missed isolated pixels because the grid field can stay positive across a grazing surface.

Changes:

- Exact bracket search around the grid hit.
- Expanded brick-local search interval.
- Surface-brick exact scan at the end of a miss.
- Near-minimum scan for grazing intersections.

Result:

- `smooth_maze` dark holes were eliminated.
- IoU recovered to 1.0 on the affected scenes.
- Render cost increased substantially on complex scenes; `menger2` was around 10.8 s at 720p before pruned tapes.

Lesson:

- A full-brick exact scan is a correctness net, not a performance solution.

## Attempt 4: active primitive lists and pruned tapes

Implemented:

- `BrickPlan.active_primitives`, `active_offsets`, and `active_range(slot)`.
- Union-only active lists.
- `compile_pruned_union`.
- Deduplication by active primitive set.

Results:

- Menger2: 2,121 unique tapes / 253k instructions / ~2.9 MiB instruction payload.
- Menger2 bake: ~15 s → ~1.7 s.
- Menger2 render: ~52 ms at 720p.

Important limitation:

- Active lists are only sound for hard-union trees.
- Intersection/difference trees need CSG-aware pruning.
- Deduplicating tapes is viable; a tape per brick without dedup is not.

## Attempt 5: sample validation for CSG pruning

Pruned tapes for smooth CSG were validated against the global tape at the 8³ bake lattice. Any sign/value mismatch fell back to the global tape.

Why it worked:

- It caught bad pruning before rendering.
- It restored quality on `smooth_blob`, `smooth_intersect`, `smooth_gear`, and `smooth_maze`.

Why it was rejected as a final design:

- 8³ samples are not a proof.
- A blend or thin feature can be missed between samples.
- It is a runtime fallback, not a conservative pruning decision.
- Worst-case performance remains global.

This was explicitly treated as a temporary safety net.

## Attempt 6: interval arithmetic

Implemented:

- `Interval` with conservative add/sub/mul/div/neg/abs/sqrt/square.
- Interval min/max and smooth min/max.
- `Tape::eval_interval(bounds)`.
- Containment tests, including random sample checks.

Result:

- The interval engine itself passed containment tests.
- The remaining problem was the pruning policy, not raw interval evaluation.

## Attempt 7: interval subtree pruning

First implementation:

- Cached a compiled tape per subtree.
- Classified each subtree over the brick.
- Pruned union children that were provably outside.
- Pruned smooth-difference cutters.
- Kept intersection children unless provably outside.

Failure:

- Smooth-union operands were pruned based on their own positive interval.
- A positive operand can still create a surface through the smooth-min blend.
- `smooth_blob` showed ~1,200 differing pixels.
- `smooth_intersect` and `smooth_gear` also regressed.

Diagnostic finding:

- A failing `smooth_blob` brick omitted one lobe.
- The omitted lobe was outside the brick but within the smooth blend range of another positive lobe.
- Removing it changed the smooth-min result and created a false surface.

This established the key rule:

> Never prune a smooth-union operand solely from its own interval. A positive operand can still participate in the blend.

## Attempt 8: combined smooth-union bound

Tried:

- Omit `a` only if `A.lo - B.hi > k`.
- Omit `b` only if `B.lo - A.hi > k`.
- Otherwise keep both.

This is the correct direction for smooth-union interaction, but recursive child pruning still caused regressions because a primitive operand could be removed inside the child before the parent blend was considered.

## Attempt 9: keep smooth-union operands whole

Final working smooth-CSG policy:

- Do not prune smooth-union operands at all.
- Keep both operands intact.
- Apply interval pruning only where the operation is safe:
  - hard union outside children,
  - differences/smooth differences with conservative cutter checks,
  - intersections with confirmed outside operands.

Result:

- Pure interval pruning works for smooth CSG.
- No 8³ sample validation.
- `smooth_blob`, `smooth_intersect`, `smooth_gear`, `smooth_maze` are clean.

Tradeoff:

- Smooth-union scenes do not get subtree elimination in the blend path.
- Some of the expected speedup is lost; the remaining wins come from differences/intersections and hard-union tapes.

## Attempt 10: hard-difference pruning

Goal:

- Prune cutters from `max(a, -b)` and keep the zero set exact.

Tried variants:

1. AABB cutter culling.
2. Interval cutter culling.
3. Keep `a` unchanged and cull only `b`.
4. Global normals for hard-difference scenes.

Observed failures:

- `csg` dropped from ~78 dB to roughly 52 dB with cutters-only pruning.
- `menger_cut` retained 133 differing pixels and PSNR ~45.5 dB.
- AABB and interval cutter culling both changed visible output.
- `menger_cut` bake remained ~14 s; render ~3.5 s.
- A test of cutter interval positive claims at 8³ samples plus 20,000 random points per brick found no false positive.

Conclusion:

- The hard-difference failure is not explained by a simple cutter interval containment bug.
- The remaining error is likely in positive-field/normal/boundary interaction or exactly how the pruned field is used by refinement.
- No hard-difference variant was accepted.

## Attempt 11: pruned bake

Hard-union:

- Works and is the main win: Menger2 bake ~15 s → ~1.7 s.

Smooth CSG:

- Pruned bake produced incorrect R8 field values because omitted positive operands change the scalar field.
- Bake was kept on the global tape for smooth CSG.

Hard difference:

- Pruned bake was not accepted; quality regressions.

## Performance findings

Dense comparison:

| Workload | Dense | Brickmap |
|---|---:|---:|
| Menger2, 64³ dense / 64 brick grid | 70 ms bake, 2.38 s render | 1.7 s bake, 52 ms render |
| CSG, 256³ dense / 64 brick grid | 34 ms bake, 9 ms render | ~70 ms render |
| smooth_gear 256³ dense | 143 ms bake, 35 ms render | ~139 ms render |

Conclusions:

- Brickmap wins complex rendering (Menger2).
- Dense wins compact scenes.
- Menger2 bake is still too slow for an interactive pipeline.
- Full Phase 4 acceptance (faster than dense on high-res/large scenes, memory <512 MB, no cracks) is not yet met.

## Current quality state

At `8129bf9`:

- Golden brickmap parity test passes.
- Pure interval pruning for smooth CSG passes without 8³ validation.
- Hard-difference scenes remain on the global tape.
- Hard-union `menger2` uses deduplicated pruned tapes for bake and trace.

## Why the remaining work was blocked

> **Superseded:** every item below was resolved on 2026-11-15 — see
> [Resolution](#resolution-2026-11-15). Kept as the record of the incorrect diagnosis.

1. Hard-difference pruning has no sound bound yet. The current interval arithmetic is conservative, but pruning cutters from `max(a, -b)` still changes quality. The exact mechanism is not isolated.
2. The smooth-union fix deliberately keeps both operands, so smooth CSG speedup is limited.
3. Menger2 bake is dominated by per-brick tape/sample work, not trace.
4. Compact-scene performance still favors dense.

## Next viable directions (as of the blockage; all superseded)

### A. Dedicated hard-difference bound

Build an interval bound for the full difference result over the brick:

```text
D = max(A, -B)
```

Use the bound to decide whether a cutter can be removed without changing the zero set **and** the sampled field used by refinement. Test the bound against the actual `csg` and `menger_cut` failure pixels before enabling it.

### B. Accept hard differences on the global tape

Keep the current hard-difference path and focus on:
- bake acceleration,
- compact-scene traversal,
- Phase 5 incremental updates.

This is the lowest-risk path but does not satisfy the “hard-difference pruning” completion criterion.

### C. Revisit the completion bar

If compact-scene parity with dense is not required, accept:
- brickmap for complex/large scenes,
- dense for compact scenes.

That decision needs to be explicit.

## Reproduction

Build and test:

```bash
cargo test -p sdf-core --test brickmap_contract   # the pruning contract
cargo test -p sdf-core --test brickmap_plan       # slot layout and tapes
cargo test -p sdf-gpu --test brickmap             # teacher parity, counters, shader guard
cargo test -p sdf-core --test interval
```

Render current review pairs:

```bash
bash scripts/review.sh
open review/index.html
```

Key files:

- `crates/sdf-core/src/brickmap.rs` (planner + interned pruner)
- `crates/sdf-core/src/interval.rs`
- `crates/sdf-core/src/tape.rs`
- `crates/sdf-gpu/src/brickmap.rs`
- `crates/sdf-gpu/src/brickmap_bake.wgsl`
- `crates/sdf-gpu/src/brickmap_trace.wgsl`
- `docs/brickmap-design.md` §5.3b (the pruning contract)
- `docs/brickmap-phase4-research.md` (the analysis that unblocked this)
- `PLAN.md`
