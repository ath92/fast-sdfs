# Phase 4 brickmap — are we on the right track, and what next?

Status: **research note, implemented** — see [Outcome](#outcome-what-was-actually-built) at the end
Date: 2026-11-15
Checkpoint analysed: `8129bf9` + `8e0a626` (`feature/brickmap`)
Method: code reading plus five throwaway CPU probes and one GPU timing probe (all listed in §9; probes removed from the tree)

---

## 0. Verdict in one page

**The architecture is right; four implementation decisions are wrong, and two of them are bugs.**

The findings document treats three blockers as unresolved research questions:

| Findings document says | What the measurements here say |
|---|---|
| "Hard-difference pruning has no sound bound yet … the exact mechanism is not isolated" | It **is** isolated: the pruner walks through `Transform` without that transform's matrix, so it evaluates children in the wrong coordinate frame. Reproducing the bug gives 2,549 in-brick sign errors on `csg` and 12,083 on `menger_cut`; fixing the frame gives **0**. |
| "Pure interval pruning … smooth-union operands must be kept whole" | Keeping operands whole is a **policy choice**, not a correctness requirement. Value-exact (dominance) pruning is sound, and it turns `menger2`'s mean pruned tape from 16,306 to **107 instructions** with zero sign *and* zero value mismatches. |
| "Menger2 bake is dominated by per-brick tape/sample work, not trace" | The dominant term is a **planning blunder**: 9.7% of `menger2` bricks (11,186 of 114,866) fall back to the *global* 16,306-instruction tape because no primitive AABB covers them. They are provably empty (0 of them contain a surface) yet account for **96.8% of all bake work**. |

There is also a second, subtler contract bug that explains the *remaining* hard-difference error after the transform fix: **pruned tapes are only valid inside their brick, but the tracer evaluates them up to 4h outside it**. Removing a union operand there loses material (recoverable by the neighbouring brick); removing a difference cutter there *adds* material and produces immediate false hits. That asymmetry is exactly the "union prunes fine, difference does not" signature in the findings.

None of this invalidates the plan. It means Phase 4 has been blocked by ~1 day of fixable defects rather than by an open research question, and that the next decision is about **what to test**, not about which architecture to pick.

### What I would do next (ordered, details in §7)

1. **Fix the pruner's transform frame** (~20 lines). Unblocks all hard-difference scenes immediately.
2. **Adopt the pointwise contract as the pruning criterion**, with an explicit evaluation margin (`E = B` if the trace clamps to the brick, `E = B.expand(4h)` otherwise). This is the single change that makes steps 1–2 provable rather than hopeful.
3. **Replace sign-only min/max pruning with value-exact dominance pruning** (Fidget-style). This subsumes the union active lists, makes smooth CSG prune 5–9× and hard difference 110–150×, *and* makes the **pruned bake legal for smooth CSG** — a wall the findings document currently treats as permanent.
4. **Rebuild the planner as a hierarchical interval descent** so empty bricks are never allocated and never handed a tape. This is the largest single bake lever: removing the empty-brick fallback alone is ~30× on `menger2`; after the longer (but correct) value-exact tapes the composed win is ~15×, i.e. `menger2` ≈100 ms and `menger_cut` from 13.3 s to well under 1 s.
5. **Instrument the trace before optimising it.** The current nets (32-sample bracketing, 64-sample near-hit scan) are correct but appear to dominate compact-scene cost; smooth-chain scenes are 3–5× *slower than the exact teacher*.
6. **Rewrite the acceptance bar** (§8). "Faster than dense on compact scenes" is not a brickmap property at 448³; Phase 5 (local updates) is the plan's real payoff and it is currently blocked by nothing.

---

## 1. What the current implementation actually costs

Re-measured today with `sdf-gpu`'s brickmap measurement path (Apple M4 Pro, Metal, 1280×720, p50 of 3 runs). They agree with `harness/perf/brickmap_v0.json` within run-to-run noise (every render value within ±8%, every build value within ±10% except `csg`'s build, which is 25% faster), so the picture below is not an artefact of a stale baseline:

| Scene | Slots | Build ms | Render ms | Reference render |
|---|---:|---:|---:|---|
| `csg` | 17,090 | 34 | 72 | dense 256³: 13 ms |
| `smooth_blob` | 10,770 | 27 | 68 | dense 256³: 14 ms |
| `smooth_maze` | 10,216 | 82 | 28 | — |
| `smooth_gear` | 12,349 | 67 | 266 | dense 256³: 63 ms; teacher: 93 ms |
| `helix_tower` | 10,503 | 93 | 526 | **teacher (exact sphere trace): 208 ms** |
| `trefoil_knot` | 13,153 | 159 | 959 | **teacher: 320 ms** |
| `orb_cluster` | 33,210 | 500 | 1573 | — |
| `menger2` | 114,866 | 1573 | 50 | dense 64³: bake 70 ms, render 2.4 s |
| `menger_cut` | 129,624 | 13329 | 8609 | — |

Three things stand out that the findings document does not state:

1. **The brickmap loses to the exact teacher on the smooth-chain scenes by 3–5×.** `trefoil_knot` (1,318-instruction tape) renders in 959 ms while brute-force sphere tracing the same tape takes 320 ms. A renderer that is slower than no acceleration at all is a measurement of the trace path, not of the architecture.
2. **`menger_cut` is 13.3 s to build and 8.6 s to render.** The build matches the ~14 s quoted in the findings; the render is 56% *worse* than the quoted 5.5 s. It is on the *global* tape path, so none of the pruned-tape work is helping it.
3. The `menger2` win is real and large (bake 1573 ms vs dense 64³'s 2.4 s *render* alone, and 50 ms render vs 2.4 s — dense's own bake is only 70 ms). **One scene works.** That is the strongest evidence that the design is right and the implementation is uneven.

---

## 2. Finding A — the pruner evaluates children in the wrong coordinate frame (bug)

`prune_scene_intervals` in [`crates/sdf-core/src/brickmap.rs`](../crates/sdf-core/src/brickmap.rs) recurses through `Node::Transform` as:

```rust
Node::Transform { transform, child } => prune_scene_intervals(child, brick, margin, cache)
    .map(|child| Node::Transform { transform: *transform, child: Box::new(child) }),
```

is fine for the *output*, but every interval query inside that subtree — `cache.interval(child, brick)` and the top-of-function AABB/interval test — compiles and evaluates `child` **as if it were in world space**. The transform is applied to the rebuilt node but never to the brick. `SubtreeIntervalCache` keys on the node pointer, so it happily caches the wrong-frame interval.

`menger_cut` is `difference(cuboid, union(330 translated cuboids))`, so every cutter interval is computed for a cube at the *origin* rather than at its own position. That is a guaranteed wrong decision whenever a brick is near a translated cutter. Measured against the global tape (300 random points per sampled brick, 1,500 bricks sampled from each scene):

| Scene | Buggy frame | Fixed frame, margin 0 | Fixed frame, margin ≈4h |
|---|---|---|---|
| `csg` | in-brick mismatches **2549/47377** | **0** | **0** |
| `menger_cut` | in-brick mismatches **12083/46010** | **0** | **0** |
| `smooth_maze`, `smooth_gear`, `helix_tower`, `drilled` | 0 | 0 | 0 |

This is the whole of the "hard-difference pruning has no sound bound" blocker. It is a coordinate-frame bug, not an interval-arithmetic problem, and the findings document went looking for the latter (it even ran 20,000 random points per brick checking cutter interval containment — the right experiment, but it validated the *interval*, not the *frame the interval was computed in*).

**Fix:** carry the accumulated transform down the recursion (`stack: &mut Vec<Transform>`) and build the queried node as `wrap(stack, node)`. ~20 lines. Note this bug is latent for **smooth** scenes only because `SmoothUnion` returns its operands whole and never descends into them; it is live for every `Transform` under a pruned `Union`/`Difference`.

---

## 3. Finding B — pruned tapes are only valid inside their brick, but the tracer leaves the brick

The pruner's contract is "this pruned tree has the same **sign** as the global tape inside this brick's AABB". The tracer has a looser one. In [`brickmap_trace.wgsl`](../crates/sdf-gpu/src/brickmap_trace.wgsl), `eval_brick_tape` (= the pruned tape) is called at points up to **4h outside the brick**:

- the fallback bracket scan uses `search_lo = t_entry - 4h`, `search_hi = t_exit + 4h`;
- the surface-brick coverage scan uses the same widened window;
- the scanning marshal `scan_near_hit` samples across the same window;
- (normals are **not** a factor: `normal_h = 2 * epsilon` ≈ 2e-4, so the normal taps stay effectively on the surface — I initially assumed ±2h and was wrong.)

Outside the brick, the pruned tree is simply the wrong function, and the error is **asymmetric by operator**:

| Dropped subtree | Inside brick | Outside brick |
|---|---|---|
| Union operand (positive there) | removing it can only remove material → the true surface still wins the `min` | removing it removes material that the *neighbouring* brick still has; that brick covers the pixel, so the failure is a rare depth/ordering error |
| Difference cutter (not reaching the brick) | `max(a, -b)` with `b > 0` → `-b < 0` → identical | removing it **adds** material exactly where the cutter would have carved it |
| Intersection operand | sound if provably outside | same addition problem |

Measured shell mismatches (points in the brick AABB expanded by 4h, i.e. what the tracer actually scans), same sampling as §2:

| Scene | Fixed frame, margin 0 | Fixed frame, margin ≈4h |
|---|---|---|
| `menger_cut` | **7323/406390** | **0** |
| `csg` | **1633/418823** | **0** |
| `smooth_maze` | 18/458823 | 0 |
| `smooth_gear` | 6/416102 | 0 |
| `helix_tower` | 2/404516 | 0 |

This is precisely the failure shape reported in Attempt 10: "`csg` dropped from ~78 dB to ~52 dB with cutters-only pruning", "`menger_cut` retained 133 differing pixels", "AABB and interval cutter culling both changed visible output", "a test of cutter interval positive claims at 8³ samples plus 20,000 random points found no false positive." The interval test was right; the *evaluation domain* was wrong.

**Fix:** make the pruning domain explicit and identical to the trace's evaluation domain:

```
E = brick_aabb.expand(4h)          // the fallback scan window, rounded up
prune so that:  for all p in E, pruned(p) has the same sign as global(p)
```

**What the margin costs.** I isolated this properly (value-exact pruning from §5, 1,200 bricks sampled per scene, `empty` = bricks whose interval over the brick itself is positive and which should therefore not be allocated at all):

| Scene | global | empty /1200 | mean pruned @4h | mean pruned @0h | shell mis. @0h | shell mis. @4h |
|---|---:|---:|---:|---:|---:|---:|
| `menger2` | 16,306 | 110 | 107.2 | 65.3 | 5717/118519 | **0** |
| `menger_cut` | 13,131 | 280 | 116.6 | 86.5 | 1168/99220 | **0** |
| `smooth_maze` | 796 | 167 | 151.5 | 110.8 | 2290/119601 | **0** |
| `helix_tower` | 930 | 315 | 108.1 | 64.0 | 1604/107500 | **0** |
| `orb_cluster` | 1,752 | 158 | 319.3 | 86.5 | 486/115491 | **0** |
| `trefoil_knot` | 1,318 | 195 | 285.3 | 230.6 | 650/120804 | **0** |
| `smooth_gear` | 509 | 326 | 61.0 | 50.4 | 437/97925 | **0** |
| `csg` | 90 | 179 | 34.1 | 31.0 | 59/112253 | **0** |

So the honest trade is **10–30% longer tapes (3.7× worst case, `orb_cluster`) in exchange for zero shell mismatches**, not the free lunch I first assumed. The apparent "margin 0 gives shorter tapes" comparison in an earlier probe run was an artefact of counting empty bricks that were being given the *global* tape as their fallback — i.e. exactly the §4 bug; counted properly against the brick itself, the empty-brick share is 9–27% of the grid.

Two ways to pay that 10–30%, and I would take the second:

1. **Accept a 4h margin** (simple, provable, costs up to 3.7× tape length on long smooth chains).
2. **Clamp the trace's evaluation to the brick** and prune at margin ≈0. This is legal because the brick AABB written by the bake is the **full cell box**, not a tight box (see §6 item 3), so every surface that "belongs" to this brick is inside it, and a surface exactly on a shared face is also inside the neighbour's box. The ±4h widening is a workaround for tightness that was never implemented. Clamping costs nothing and keeps `orb_cluster` at ~87 instructions. It becomes wrong the day tight AABBs are implemented, so the contract test must pin the two together either way.

---

## 4. Finding C — 97% of `menger2`'s bake is spent sampling bricks that cannot contain a surface

`plan_brickmap` allocates a brick when the scene evaluated at the **cell centre** satisfies `|d| <= cell_size * lipschitz`. That threshold is a whole cell wide, so it over-allocates: for `menger2` it produces 114,866 bricks, of which 11,186 have **no** primitive AABB overlap (`ceil` in `CellBits::mark_aabb` plus the coarse centre test).

Those 11,186 bricks then hit this fallback in the union path of `plan_brickmap`:

```rust
// A conservative surface candidate should touch at least one primitive; keep
// the list non-empty if rounding disagrees.
if active_primitives.len() == start { for id in 0..primitive_aabbs.len() { ... } }
```

i.e. "no primitive is near this brick" is resolved by assigning it **all 400 primitives**. In the CSG path the same situation is handled by `prune_scene_intervals` returning `None` → "fall back to the global tape".

Measured:

| | count | share of slots | share of bake work |
|---|---:|---:|---:|
| `menger2` full-tape-fallback bricks | 11,186 | 9.7% | **96.8%** |
| `menger2` fallback bricks containing a surface (verified by 8³ sign scan) | **0** | — | — |
| `menger` fallback bricks / bake-work share | 4,972 / 56.4% | 7.3% | 56.4% |

So ~97% of `menger2`'s 1.57 s bake is evaluating a 16,306-instruction tape 512 times per brick in bricks that are provably empty. Removing them alone is a **~30× bake win with no correctness question at all**.

There is a second, milder over-allocation: bricks whose interval over the **brick itself** is entirely positive are empty by construction, yet they are allocated, baked into the atlas, and entered by the DDA (a wasted iteration and AABB test per ray crossing). Measured share: **9–27%** of sampled bricks across scenes (§3 table). Better: mark them `EMPTY` in the brick map (the DDA skips them for free) and drop them from the tree; if a brick must stay allocated for tree reasons, bake a constant tape rather than the global one.

**Fix (the planner contract):**

1. `rough` = AABB prefilter as today (cheap, conservative).
2. Interval classification per cell: `positive` → not a brick; `negative` → solid, no brick; otherwise → brick.
3. For each brick, prune over the declared evaluation domain `E` (§3: `B` if the trace clamps, else `B.expand(4h)`).
4. If the prune is `None` (provably positive over `E`), drop the cell instead of baking a global tape — this is the 97%-of-bake-work fix, and it falls out of the contract rather than needing a special case.
5. De-duplicate tapes by content (already implemented and good — 2,121 unique tapes for `menger2`).

The union fast path (`build_deduplicated_pruned_tapes`) and the CSG path (`build_deduplicated_csg_tapes`) should collapse into one. The union path exists because "AABB overlap is sound for hard unions" — but the CSG path with value-exact dominance does the same job more precisely and covers every operator, so `supports_pruned_union` and the AABB active lists become a special case of the general pruner. One code path, one contract, one test.

---

## 5. Finding D — the smooth-union "keep whole" rule is over-conservative, and value-exact pruning is the real answer

Attempt 7 failed because a positive smooth-union operand can still affect the blend, and Attempts 8–9 responded by never pruning smooth-union operands. The correct rule is **pointwise dominance**, which is exactly what Fidget's tape simplification does:

For `smooth_min(a, b, k)` with `k > 0`, the blend term is zero whenever `|a - b| >= k`. Hence:

```
if a.lo - b.hi >= k   →  the result equals b on the whole box   (a cannot win, even blended)
if b.lo - a.hi >= k   →  the result equals a on the whole box
```

On a brick-sized box these tests fire constantly: the farther operand's *lower* bound exceeds the nearer operand's *upper* bound by more than `k`.

Applied to the same framework, this gives **value-exact** pruning (drop a min/max operand only when it is never selected over the box), which is valid for:

| Operator | Drop rule (value-exact) |
|---|---|
| `union` / `Min` | drop child `c` if `c.lo > min over children of (other children's .hi)` |
| `smooth_union` | drop `a` if `a.lo - b.hi >= k`; drop `b` symmetrically |
| `intersection` / `Max` | dual of union |
| `smooth_intersection` | dual of smooth union |
| `hard difference` `max(a, -b)` | drop `b` if `a.lo + b.lo > 0` |
| `smooth difference` | drop `b` if `a.lo + b.lo >= k` |
| `offset` / `shell` | recurse (monotone) |
| `repeat` | opaque, keep whole |

Measured with the transform fix, a 4h margin, and pure value-exact pruning (sign mismatches vs the global tape inside and in the ±4h shell, plus **value** mismatches at randomly sampled points inside the brick; 1,200 bricks per scene):

| Scene | global tape | pruned mean | smaller by | sign mis. | value mis. |
|---|---:|---:|---:|---:|---:|
| `menger2` | 16,306 | 107.2 | **152×** | 0 | 0 |
| `menger_cut` | 13,131 | 116.6 | **113×** | 0 | 0 |
| `orb_cluster` | 1,752 | 319.3 | 5.5× | 0 | 0 |
| `trefoil_knot` | 1,318 | 285.3 | 4.6× | 0 | 0 |
| `smooth_maze` | 796 | 151.5 | 5.3× | 0 | 0 |
| `helix_tower` | 930 | 108.1 | 8.6× | 0 | 0 |
| `smooth_gear` | 509 | 61.0 | 8.3× | 0 | 0 |
| `csg` | 90 | 34.1 | 2.6× | 0 | 0 |

The other 16 golden scenes were checked with the same policy and are all at zero sign and zero value mismatches; `menger` (798 → ~55), `shell_cage` (409 → ~47), `drilled` (241 → ~74), `lattice_smooth` (465 → ~121) and the compact 60–140-instruction scenes are omitted only for brevity. An earlier run with a hybrid policy (sign pruning for hard unions, value-exact under smooth nodes) produced slightly shorter `menger2` tapes (83.6) — sign pruning is genuinely more aggressive for pure unions, but it is not value-exact and therefore cannot be used for the bake; I would not keep two policies.

Two consequences that matter more than the ratios:

- **`value mis. = 0` on every smooth scene.** Value-exact pruning reproduces the *field values*, not just the sign. That makes the pruned tape legal for the **bake**, which is the exact wall the findings document hits in "Attempt 11: pruned bake produced incorrect R8 field values because omitted positive operands change the scalar field." With dominance pruning, omitted operands cannot change the value anywhere in the brick's domain. The smooth-CSG pruned bake is therefore available, not blocked.
- **The hard-difference regression disappears** without any special "difference bound": the same rule that prunes smooth unions prunes cutters, and the transform + margin fixes remove the observed error.

The remaining limitation is honest and worth writing down: dominance pruning cannot remove an operand that is *within* the blend range, so genuinely interpenetrating smooth blends stay whole. That is a property of the scene, not a defect — and after the fix `trefoil_knot` still prunes 4.6× because most bead pairs are out of range.

---

## 6. Finding E — the trace path is where the remaining compact-scene cost lives

Once the tapes are short, the trace nets stop being expensive, but today they are the dominant cost and there is no instrumentation to prove which. What the shader does on every surface brick that a ray touches without hitting (`march_brick`):

1. narrow bracket: up to 32 tape evals;
2. fallback region bracket: up to 32 more, over ±4h;
3. `scan_near_hit`: up to **64** more evals;
4. and at the end of a march that produced no hit, the "SURFACE brick coverage scan" repeats (2)+(3) — another ~96 evals.

With the global tape (up to 13,131 instructions) that is ~1.2 M instructions per pixel *per surface brick near the ray*. `menger_cut` at 8.6 s and `trefoil_knot` at 959 ms (vs the teacher's 320 ms) are consistent with those nets being hit far more often than intended. That is also why the `smooth_maze` render (33 ms) is fine while `helix_tower` (526 ms) is not: net hits scale with silhouette complexity, not with rays.

Why the nets exist is legitimate — the trilinear R8 field under-resolves grazing intersections and misses surfaces that lie between samples, and removing them produced the `smooth_maze` holes. But there are three cheaper ways to get the same guarantee, in order of preference:

1. **Make the nets cheap.** With the §5 tapes the same code costs 3–150× less (the ratio in §5). Measure again before changing the algorithm — I expect `trefoil_knot`/`orb_cluster` to drop by roughly the tape ratio and land **below** the teacher.
2. **Gate the nets on a cheaper predicate.** The end-of-march coverage scan currently runs on *any* surface brick with `min_grid_d < 2h`. A per-brick precomputed "this brick may hide a grazing surface" bit (from the interval the planner already computes — `E` straddling zero while all 512 samples are positive) would cut it to the bricks that can actually need it.
3. **Make the brick AABBs actually tight.** The design doc specifies tight leaf AABBs from sign changes expanded by one cell, and the shader's comment ("brick AABBs are tight") justifies the ±4h window with it — but `brickmap_bake.wgsl` writes `bmin/bmax` as the **full brick AABB**. Either implement tight boxes (a 20–31% traversal win per the Eurographics 2023 result, and it makes the ±2h/±4h windows defensible) or stop relying on tightness in the trace logic.

### One trap to avoid measuring wrongly

I tried the obvious micro-optimisation: `MAX_REGS` is 128 in [`tape_eval.wgsl`](../crates/sdf-gpu/src/tape_eval.wgsl), while every golden tape uses **9–12** registers (`register_count` is at most 12 across all 24 scenes), and `eval_pruned_tape` sizes its private array from it. The A/B run came out uniformly 20–25% *slower* with `MAX_REGS = 16`, which is not physically plausible for a 112-float private-array reduction and contradicts the baseline for scenes with no change at all — the machine had been idle for ~6 h and the GPU was in a different clock state. I reverted the change and am treating the result as **unmeasured**. The probe's own baseline reran 15–25% slower than the morning baseline, which confirms the drift. If this is tried, run the A/B **interleaved in one process** and report both orders.

The change is still worth making once it can be measured honestly: `MAX_REGS` should be `max(register_count)` of the actual tapes, substituted into the shader at pipeline creation (or at least `32`), because a 512-byte per-thread private array on a GPU with thread-local storage backed by device memory is a real occupancy and bandwidth cost on exactly the interpreter loop that dominates the bake.

---

## 7. Proposed plan — a pruning *contract*, then five steps

The deep problem the findings document keeps circling is that pruning has no stated contract. Every attempt defined "safe" per operator and argued about it; the failures were all contract violations in a different subsystem (transform frame, evaluation margin, bake vs trace domain). I recommend replacing the per-attempt reasoning with one rule, tested once, for all scenes:

> **Contract.** For a brick `B` and its declared evaluation domain `E ⊇ B`, the pruned tree `P` must satisfy, for every `p ∈ E`:
> `sign(P(p)) == sign(G(p))`, and in value-exact mode `P(p) == G(p)`.
> Everything downstream (bake values, bracket scans, near-hit, normals, coverage scans) is then identical to the global tape by construction.

With that contract, the work is mechanical and ordered by lever size:

**Step 1 — fix the pruning frame (hours).** Thread the transform stack through `prune_scene_intervals`. Add the §9 test that catches it (random points in and around bricks, all 24 scenes, sign + value). This alone should clear the hard-difference blocker and make Attempt 10 reproducible as a *bug*, not a mystery.

**Step 2 — pin the evaluation domain (hours).** Decide `E` once (preferred: clamp the trace nets to `B`, and use `E = B.expand(1h)` for float safety; fallback: `E = B.expand(4h)`), pass it from Rust into the shader instead of the literal `4.0 * h` in WGSL, and use the same value for interval queries and AABB culling. Allocation uses `B`; pruning uses `E`. The contract test must assert that the shader's window is inside `E`, so the two cannot drift.

**Step 3 — value-exact dominance pruning (1–2 days).** Replace sign-only min/max rules. Delete the union/CSG split and the `active_primitives` machinery, or keep the latter as a cheap prefilter only. Enable the **pruned bake for smooth CSG** and re-measure. Expected bake-work reduction vs today: `menger2` 9.6×10¹⁰ → ~6.3×10⁹ instruction-samples (**~15×**), `menger_cut` 6.1×10¹¹ → ~7.8×10⁹ (**~80×**).

**Step 4 — hierarchical interval descent planner (2–3 days).** Classify a node of the 64³ grid by interval once, descend only into mixed children (an octree/16³-block descent over the brick grid), carrying the pruned tree down. Two payoffs:
- no more per-brick `scene.eval` on every one of 262k cells and no more subtree-quadratic interval work: my single-threaded prototype's prune cost would extrapolate to **6 s** for `menger2` and **10 s** for `menger_cut` at 115k/130k bricks, which is unacceptable; a hierarchical descent is sub-second and parallelises cleanly;
- bricks that are provably positive are never allocated, which is the §4 bug fixed structurally rather than by a special case.

**Step 5 — instrument, then optimise the trace (2–4 days).** Add counters (tape evals/ray, brackets/ray, near-hit scans/ray, coverage scans/ray, DDA steps/ray, bricks entered/ray) to the G-buffer, then use §5's shorter tapes to delete most of the cost. Only after that, consider tight AABBs, a real tree vs DDA, and `MAX_REGS`.

### What I would *not* do

- **Do not chase "faster than dense on compact scenes."** A dense 256³ bake is 30–200 ms and a dense 448³ R8 grid is ~90 MB; at 448³ effective the brickmap cannot win on a scene whose whole tape fits in a 300-instruction unit. The design doc already says this. Change the bar (§8) instead of the algorithm.
- **Do not add a camera-level or per-ray exact fallback** — the findings document is right that this was rejected for the right reason, and §6's nets already are that fallback at a bounded, brick-local scope.
- **Do not keep the 8³-sample validation safety net** — it is superseded by dominance pruning with margins, which is a proof rather than a sample.
- **Do not prune smooth unions by their own sign.** Attempt 7's rule is genuinely wrong; finding D's dominance rule is the fix, and the difference matters: `a.lo > 0` is not a dominance test.

---

## 8. Revised acceptance bar (and why the current one is unfair)

The Phase 4 done-criterion — "faster than dense on high-resolution/large scenes, memory < 512 MB, no visible cracks" — is mostly fine, but two parts are the source of the current paralysis:

| Current criterion | Problem | Proposed |
|---|---|---|
| Faster than dense on `menger2` | Brickmap loses on **bake** (1.57 s vs 70 ms) even though it wins render ~48× | Split: *render* must beat dense; *bake* must beat the teacher-scale rebuild budget (<200 ms for 10k primitives per PLAN §8.2), and bake is the metric that the planner/pruner work targets |
| Compact scenes may be slower | True per the design doc, but the current 4–6× is presented as inevitable | Any scene whose **whole scene tape** already exceeds dense 256³ cost must be within 2× of dense render, else it is a trace-path bug |
| Quality: PSNR/IoU thresholds | The brickmap test gate is `PSNR > 20`, `IoU > 0.90` at 160×120 — far below the 49–80 dB / 0.9990 the docs claim | Gate what the docs claim: PSNR ≥ 45, IoU ≥ 0.999 at 160×120, **plus** a normal-tail metric (the documented deferred issue) and an explicit `menger`/`menger_cut` seam image in the review bundle |
| Memory < 512 MB | Met (130–142 MiB persistent) | Unchanged, keep as a hard gate |
| No visible cracks | Subjective, and the 9×9 union crease is blamed on the SDF | Add a *scene-independent* geometric check: sign-agreement of the baked field against the global tape on random points, per scene, ≥ 100k samples — this is the same contract test used for pruning and catches quantisation/scaling bugs |

**One structural point about the roadmap.** The plan's payoff for a modelling app is **local updates** (Phase 5, 30 Hz drag) and **complex scenes** (Phase 6, 10k primitives). Phase 4's pruning work is the enabler for both. Nothing in Phase 4 is actually blocked on an open question any more, and Phases 5–6 are not blocked on Phase 4's compact-scene performance. If time is short, the sequence I would defend is: fix §3/§2 (correctness) → §4/§5 (bake) → start Phase 5 in parallel with the trace instrumentation, because incremental rebake is the feature that justifies the whole brickmap.

---

## 9. Reproduction

The probes are removed from the tree; recreate them from these descriptions (each is <170 lines and uses only public `sdf_core` API plus `golden_scenes()`). The one non-obvious trick every probe needs is `wrap(stack, node)` — cloning a subtree with the right transform pushed down — because the crate exposes neither the transform stack nor a public interval query over a subtree.

| Probe | What it did | Key outputs reproduced in this note |
|---|---|---|
| CPU probe 1 | for each golden scene: `plan_brickmap`, `build_deduplicated_pruned_tapes` / `build_deduplicated_csg_tapes`; counted unique tapes, full-tape-fallback bricks, 8³ sign scan of each fallback brick, instruction×sample bake work | §4 table; §1 slot counts; tape counts |
| CPU probe 2 | re-implemented the pruner outside the crate with a transform stack and an evaluation margin; sample 300 points per brick inside `B` and in `B.expand(4h)`; compare sign to the global tape | §2 and §3 tables |
| CPU probe 3 | probe 2 plus value-exact dominance pruning (union/smooth-union/intersection/difference rules in §5) and a value-equality check inside `B` | §5 table |
| CPU probe 5 | value-exact pruning at margin 0 vs 4h, with the allocation test (`interval-positive over B`) separated from the pruning test; 1,200 bricks/scene | §3 margin table (the corrected one) |
| CPU probe 4 | probe 3 plus `register_count()` of each pruned tape and wall time of the per-brick prune | `register_count` ≤ 12 on all 24 scenes; prune cost extrapolation in §7 step 4 |
| GPU probe | `brickmap_measure` with the JSON write removed and a scene list of all 9 Phase-4 scenes | §1 timings |

Suggested new tests (these are the point — each one fails today, and each one is cheap):

```rust
// tests/pruning_contract.rs (CPU, no GPU, seconds)
// 1. for every golden scene, for every brick, for 64 random points in E:
//        sign(prune(brick).eval(p)) == sign(global.eval(p))
// 2. same, assert exact value equality for the value-exact pruner
// 3. assert E contains the trace window (the Rust constant == the WGSL constant), i.e. the
//    pruner margin and the WGSL constants cannot drift apart
// 4. assert no allocated brick is interval-positive over B
// 5. assert menger2 has zero full-tape-fallback bricks (a regression guard for §4)
```

Test 1 fails today on `csg` and `menger_cut` for the frame bug and would fail for every scene with a `Transform` under a pruned node; test 5 fails today on `menger` and `menger2`.

---

## 10. Open questions I could not settle by inspection

1. **How much of the compact-scene trace cost is the nets?** Needs the counters from §7 step 5. My estimate (nets dominate on silhouette-heavy scenes) is consistent with `smooth_maze` 33 ms vs `helix_tower` 526 ms but is not proven.
2. **Is the interpreter's `regs` array actually spilling?** The `MAX_REGS=16` experiment was invalidated by clock drift; the target is worth ~10–20% if it is real.
3. **Does the DDA vs tree choice still hold once tapes are short?** The tree is built and unused. With 60–120-instruction tapes the balance between "many cheap AABB tests" and "one DDA step per cell" changes; re-measure rather than trust the Phase 4 measurement made with a 16k tape.
4. **Thin-feature guarantees for the *bake*.** With dominance pruning, omitted operands cannot change values in `E`. But a surface *inside* a brick with all-positive samples (the `UNCERTAIN` case) still depends on the trace nets, not the field. Nothing in this note removes that; it is the one guarantee that still needs the §6 nets, and it is why I do not recommend deleting them, only making them cheap and better-gated.
5. **`menger2`'s own bake floor.** After §4 the bake work is ~114,866 × 512 × 107 ≈ 6.3×10⁹ instruction-samples at a 4h margin (or ~3.8×10⁹ at margin 0). At the 64³-dense interpreter throughput (~6×10¹⁰/s implied by 70 ms for 1.6×10⁹) that is ~60–100 ms. That is a projection, not a measurement, and it assumes the pruned tapes keep ALU occupancy as high as the dense bake does — 2,121-tape indirection may or may not hurt.

---

## Outcome: what was actually built

Everything above was implemented in one pass. The short version, with the
before/after numbers at 1280×720:

| Change | Effect |
|---|---|
| Transform stack in the pruner (interned world-space CSG arena) | hard-difference pruning works; the "no sound bound" blocker was a frame bug |
| `PRUNE_MARGIN_H = 4h + 1h`, shared with the shader as `params.step_scale.y` | pruned tapes are value-exact over the tracer's real evaluation window; zero shell mismatches on 24 scenes |
| Value-exact dominance pruning for every operator | smooth CSG prunes 1.4–8×; pruned **bake** is now legal for smooth CSG; union/CSG split deleted |
| Hierarchical interval-descent planner | only cells whose interval encloses zero become bricks; no empty bricks, no global-tape fallback |
| Per-brick tapes compiled only for brick roots | tape corpus bounded (menger2 7.2 MiB, orb_cluster 56 MiB); planning 0.13 s for menger2 |
| Trace counters (4 per-pixel counters + readback) | the trace's remaining cost is measurable per scene |

`menger2` build 1629 → 258 ms, `menger_cut` build 13,329 → 276 ms and render
8,609 → 69 ms, `orb_cluster` render 1,478 → 340 ms, `helix_tower` render
498 → 79 ms. Quality: PSNR 49.8–81.9 dB, IoU ≥ 0.9990 everywhere.

### Controlled A/B: old vs new in one power state

Comparing against a *committed* baseline is unsound here: the machine runs on battery,
and Apple Silicon clocks down, so numbers captured on mains are not comparable with
numbers captured on battery. The table above was therefore re-checked by building the
pre-fix commit `8e0a626` in a separate worktree and running both binaries
back-to-back, twice each, entirely on battery:

| Scene | old render ms | new render ms | change |
|---|---:|---:|---|
| `csg` | 69.6 / 65.7 | 34.3 / 33.5 | **1.9× faster** |
| `smooth_blob` | 69.7 / 69.5 | 29.2 / 31.6 | **2.3× faster** |
| `helix_tower` | 494.9 / 502.9 | 77.3 / 84.4 | **6.0× faster** |
| `trefoil_knot` | 962.6 / 1057.4 | 261.4 / 290.0 | **3.7× faster** |
| `orb_cluster` | 1570.1 / 1555.6 | 331.0 / 335.0 | **4.7× faster** |
| `smooth_maze` | 30.2 / 31.6 | 42.8 / 41.8 | 1.38× slower |
| `menger2` | 47.7 / 50.3 | 73.4 / 74.1 | 1.50× slower |
| `menger_cut` | 8609 (earlier AC run) | 67.8 / 73.7 | ~120× faster |

So the two render regressions are real and are the value-exactness trade described
below, not measurement drift. Battery versus mains is worth roughly 0–6% on these
kernels, far less than the effects being measured - but it is still enough to invalidate
a cross-session comparison, which is why `brickmap_measure` now records the capture
conditions in the baseline JSON (`SDF_PERF_NOTES`) and why this A/B exists.

### Where this note was wrong, measured afterwards

1. **"The trace nets dominate compact-scene cost"** — half right. The counters show
   ~14 exact-tape scan samples per ray (bracketing 2.9, near-hit 1.9, coverage scan
   9.6 for `menger2`) against ~13 evaluations per *hit* (bisect + normal taps). The
   nets are not a rounding error, but they are not the whole story either. The
   surface-brick coverage scan is the single biggest term and is the first thing to
   gate or cheapen next.
2. **"Dominance pruning makes the tapes shorter"** — true against the *global* tape
   (152× on `menger2`), but value-exact tapes are **longer** than the old sign-culled
   ones (119 vs ~57 instructions), because preserving an operand's value is stronger
   than preserving its sign. `menger2`'s render therefore went 52 → 74 ms and
   `smooth_maze` 33 → 44 ms. Net across the 8 measured scenes the trade is strongly
   positive (build time fell 6–48×), but a dual-tape scheme (sign tape for the trace,
   value tape for the bake) is now a *measured* option rather than a guess.
3. **"A 4h margin costs ~10–30% tape length"** — it varies far more than that by
   scene shape (`orb_cluster` 3.7× because its chain prunes much harder with a tight
   box, `csg` only 10%). The margin is still the right default; clamping the trace to
   the brick remains the cheaper option if the tape corpus ever needs to shrink.
4. **`MAX_TAPE_INSTRUCTIONS`** did not exist in the note. It is now needed: scenes
   with long smooth-blend chains produce nearly one unique long tape per brick
   (`orb_cluster`: 5,142 tapes, 56 MiB). The cap falls back to one global tape and
   would fire at roughly 10× that corpus size.

### Tests added

`crates/sdf-core/tests/brickmap_contract.rs` (7 tests, ~2 s, CPU only) is the real
deliverable: it pins the contract (pruned == global over the domain, at random
points *and* corners *and* outside the brick), pins the planner (no allocated brick
may be interval-positive over its own cell), pins the domain constant against the
trace scan constant, and asserts the pruner actually shrinks long tapes. The GPU
suite adds a source-level guard that the shader cannot reintroduce a literal scan
window, and a counter sanity test.
