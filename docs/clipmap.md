# Multi-level clipmap core (Phase 6)

**Status:** landed on `feature/clipmap-core`, 2026-11-16. This is the Phase 6
slice of [`PLAN.md`](../PLAN.md) §6: level geometry, a shared-atlas bake, and
fine-to-coarse field-only traversal for the 2 km world. Streaming (recentring
without a rebuild) is Phase 7 and is not here.

**What it renders:** the real `large_world_2km` edit list (~1,503 edits), eight
nested `64³` brick grids around a focus point, one `512³` R8 atlas, lossy
trilinear hits. At 1080p the committed poses render in 9–29 ms on the reference
M4 Pro; the build is ~0.5–1.0 s of planning plus ~0.7–2.0 s of baking, because
this phase deliberately rebuilds the whole stack instead of streaming.

![Two-kilometre clipmap at the hero pose](../artifacts/clipmap_large_world.png)

---

## 1. Level geometry

For level `L`:

```text
extent_L    = base_extent * 2^L             // 32 m base
brick_L     = extent_L / 64                 // 8³ samples, 7³ cells
cell_L      = brick_L / 7                   // one voxel
origin_L    = round((focus - extent_L/2) / brick_L) * brick_L
```

The origin snaps to **whole bricks of that level**, so a focus move only shifts
bricks and never resamples an existing one (PLAN §6.2). The CPU type lives in
[`sdf-core::clipmap`](../crates/sdf-core/src/clipmap.rs); tests pin the table
against PLAN §6, the half-brick centring tolerance, and whole-brick movement.

| Level | Extent | Cell | Brick |
|---:|---:|---:|---:|
| 0 | 32 m | 7.1 cm | 50 cm |
| 1 | 64 m | 14.3 cm | 1 m |
| 2 | 128 m | 28.6 cm | 2 m |
| 3 | 256 m | 57 cm | 4 m |
| 4 | 512 m | 1.14 m | 8 m |
| 5 | 1024 m | 2.29 m | 16 m |
| 6 | 2048 m | 4.57 m | 32 m |
| 7 | 4096 m | 9.14 m | 64 m |

The stack reaches ±2048 m, which is the settled 2 km draw distance; no ninth
level.

## 2. Ownership: full nested first, ring behind a flag

`Coverage::FullNested` lets every level cover its whole cube and relies on the
renderer testing fine levels first. It is the debugging mode PLAN §6.3 asks for.

`Coverage::Ring` gives level 0 the centre and level `L > 0` only its cube minus
level `L − 1`'s *actual* snapped cube. The planner drops bricks that lie wholly
inside the finer cube and keeps every brick that straddles the boundary, which
is PLAN's one-brick overlap. Subtracting the immediate neighbour is exact: a
level doubles in extent, so the finer cube is strictly inside the coarser one
even with independent snapping (the snap is at most half a brick, the nesting
margin is half the finer extent).

Measured at `hero_air`, `seed = 0`, `density = 1.0`:

| Coverage | Bricks | Atlas share |
|---|---:|---:|
| Full nested | 88,062 | 33.6 % of 512³ |
| Ring | 69,306 | 26.4 % |

Ring removes 21 % of the payload, almost all of it in levels 3–7. Full nested is
kept as a selectable mode (`SDF_CLIPMAP_COVERAGE=full`) for A/B work; a
ring-versus-full render of the same scene agrees at IoU > 0.99 with identical
depths on the shared surface (`crates/sdf-gpu/tests/clipmap.rs`).

## 3. Atlas and slots

One `512³` R8 atlas (128 MB) holds every level's bricks. Slots are **level-major
and dense**: level `L`'s slot `i` is global slot `slot_base[L] + i`, so

- the atlas brick coordinates are `slot % 64, (slot/64) % 64, slot/4096`;
- per-brick metadata is indexed by the global slot;
- the per-brick active-list range table is indexed by the global slot;
- each level's pointer grid stores the *global* slot, not a level-local one.

`ClipmapPlan::plan` fails with `AtlasCapacity` rather than dropping bricks when
the total does not fit (PLAN §5.2). The renderer keeps one 8 MB metadata array
sized to the live slot count, not to the atlas capacity.

## 4. Bake: one edit corpus, per-level active lists

The bake is the Phase 5 product path (`PLAN.md` §4.3), not per-brick pruned
tapes. `ClipmapBake` compiles every edit's subtree once, then walks each level's
planned bricks and asks the edit BVH for that brick's active edits under the
interval-dominance policy. References are laid out level-major in the same
packed format as the single-cascade active-list path:

```text
instrs = [refs][every edit's tape]
consts = [every edit's constants][that edit's k]
info   = [one range per global slot][per-edit tape info]
```

Each level is baked with one dispatch over its global slot range
`[slot_base, slot_base + slots)`. The bake shader's end-of-range is now an
explicit `bake_info.z` rather than `grid_info.y`, because the active-list
consumer needs the *global* slot count for its edit-info offset while the
dispatch covers only one level. That is the only change to the shared bake
shader, and the single-cascade path passes `base + count` for the same value.

## 5. Traversal

`Ray → per-level shells → DDA → lossy march`:

1. `trace` loops levels fine-to-coarse. Each level is clipped to its AABB and,
   in ring mode, minus the finer cube (a crossing can split the interval into
   two shells).
2. `trace_level` walks the level's 64³ pointer grid with a DDA and calls
   `march_brick` for occupied cells.
3. `march_brick` is the field-only path from PLAN §5.5: trilinear R8 samples
   are the surface, hit placement interpolates the epsilon crossing, normals are
   the analytic gradient of the same interpolant, and a bounded field-only scan
   closes grazing silhouettes. There is no tape evaluation on the hit path.

**Coordinates are focus-relative.** The camera and every level origin are
uploaded relative to `Clipmap::focus`, so the f32 shader works with numbers near
the camera even at ±2 km. The bake metadata is in world coordinates; the tracer
therefore derives each brick's AABB from the level descriptor instead of mixing
frames. That is also why the hit returns `t` (a distance) rather than a world
position.

## 6. Debug views and counters

- `DebugView::Level` (`SDF_DEBUG=level`, or the viewer's Debug menu) colours the
  hit by owning level: level 0 is dark grey, level 1 red, level 2 green, level 3
  yellow, level 4 blue, level 5 magenta, level 6 cyan, level 7 white. Level
  boundaries and duplicate coverage are obvious in this view; other backends fall
  back to the SDF view for it.
- Atlas occupancy, per-level brick counts, plan/bake time, and focus are in the
  HUD and in `ClipmapStats`.
- Per-pixel counters report bricks entered, level segments entered, and coverage
  scans; `harness/perf/clipmap_seed0.json` records them per pose.

![Level colouring](../artifacts/clipmap_levels.png)

## 7. Measured

Reference Apple M4 Pro (Metal), 1920×1080, `seed = 0`, `density = 1.0`, ring
ownership, full rebuild per pose. Raw data:
[`harness/perf/clipmap_seed0.json`](../harness/perf/clipmap_seed0.json).

| Pose | Bricks | Plan | Bake | Render p50 | p95 | Atlas | Bricks/ray |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hero_eye` | 92,080 | 1.04 s | 1.63 s | 28.8 ms | 41.7 | 35.1 % | 8.04 |
| `hero_air` | 69,306 | 0.88 s | 1.48 s | 25.4 ms | 25.4 | 26.4 % | 4.28 |
| `mid_air` | 29,270 | 0.62 s | 0.70 s | 27.9 ms | 55.4 | 11.2 % | 3.67 |
| `far_eye` | 60,379 | 0.56 s | 0.72 s | 23.9 ms | 27.8 | 23.0 % | 6.78 |
| `edge_out` | 54,139 | 0.54 s | 0.75 s | 20.4 ms | 24.1 | 20.7 % | 2.54 |
| `cave` | 99,095 | 0.98 s | 1.94 s | 8.9 ms | 13.8 | 37.8 % | 1.61 |

Each renderer holds the 128 MB atlas plus a 128 MB bake staging buffer, so the
measured footprint is ~280 MiB per pose including metadata and the packed edit
corpus (`persistent_bytes` in the JSON).

Reading the numbers:

- **The atlas is not the constraint.** The worst pose uses 38 % of a 512³ atlas
  with no eviction, matching the capacity estimate in
  [`large-world-scene.md`](large-world-scene.md) §6.
- **The 60 fps target is Phase 9's.** 1080p p50 is 9–29 ms; the plan does not
  ask Phase 6 to hit 16.7 ms, and the p95 column is three samples per pose, so
  treat the spikes as noise to investigate in Phase 9, not as a regression.
- **Bake is now bake-bound, not plan-bound, at the hero pose.** 1.7 s for 92k
  bricks at 1080p is a static-build cost; Phase 7 removes the full rebuild, and
  Phase 9 profiles the bake kernel.
- **Plan cost is still the folded-tree descent** (~0.5–1.0 s for eight levels),
  exactly the measurement `large-world-scene.md` §6 predicted. Level 0 at
  `hero_air` is legitimately empty: an aerial focus sees only sky in a 32 m box.

## 8. Known limitations

- **Thin features are chunky, not gone.** A 0.4 m bridge deck at level 0
  (0.5 m bricks, 7 cm cells) renders as a beaded tube; a 4 cm railing is below
  two cells and is a wavy approximation. The coarse levels cannot represent
  these at all. This is the documented lossy trade from PLAN §4.5; the cutoff is
  ~14 cm at level 0, ~28 cm at level 1, and doubles per level.
- **No streaming.** `B` rebuilds the stack around the camera (0.5–2 s). Flying
  far from the built focus keeps rendering, but near-field detail stays at the
  old centre until a rebuild. Phase 7.
- **No incremental edits across levels.** A click edit recomposes the scene and
  rebuilds the whole stack. Phase 8 wires the edit BVH into per-level dirty
  regions.
- **No eviction or ring culling by frustum.** If a pose ever exceeds the atlas,
  the build fails loudly (`AtlasCapacity`); it does not evict. Measured worst
  pose is 38 %, so this is headroom, not a blocker.
- **p95 is not yet 60 fps.** Phase 9 owns traversal/bake profiling.

## 9. Reproduce

```bash
# Per-pose plan/bake/render at 1080p, and the committed perf JSON
cargo run --release -p sdf-gpu --example clipmap_measure -- \
  harness/perf/clipmap_seed0.json

# Captures (PPM; convert with sips on macOS)
SDF_CLIPMAP_CAPTURE_DIR=artifacts/clipmap \
  cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/clipmap.json

# Ring versus full, and a single-level control
SDF_CLIPMAP_COVERAGE=full SDF_CLIPMAP_POSE=hero_eye \
  cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/full.json
SDF_CLIPMAP_LEVELS=1 SDF_CLIPMAP_POSE=hero_eye \
  cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/one.json

# GPU oracle and compositing tests
cargo test -p sdf-gpu --test clipmap

# Viewer: starts on the clipmap for the large world; B rebuilds around the camera
SDF_SCENE=large_world cargo run --release -p sdf-app
SDF_SCENE=large_world SDF_WORLD_POSE=3 cargo run --release -p sdf-app
SDF_SCENE=large_world SDF_DEBUG=level cargo run --release -p sdf-app
```

## 10. Code seams

| Path | Purpose |
|---|---|
| `crates/sdf-core/src/clipmap.rs` | Level geometry, snapped origins, ownership, ray shells, slot-packed plans |
| `crates/sdf-core/tests/clipmap.rs` | Table, snapping, ownership, shell tiling, plan/capacity tests |
| `crates/sdf-gpu/src/clipmap.rs` | Shared-atlas renderer, per-level bake dispatch, trace/render/readback |
| `crates/sdf-gpu/src/clipmap_bake.rs` | Cross-level active-list packing and the CPU oracle |
| `crates/sdf-gpu/src/clipmap_trace.wgsl` | Fine-to-coarse shell traversal, lossy march, level debug view |
| `crates/sdf-gpu/tests/clipmap.rs` | Bake-value oracle, ring/full parity, coarse-level far-field hits |
| `crates/sdf-gpu/examples/clipmap_measure.rs` | Per-pose perf JSON and captures |
| `crates/sdf-app/src/renderer.rs` | `Clipmap` backend and rebuild-on-demand wiring |
| `harness/perf/clipmap_seed0.json` | Committed 1080p baseline |
