# `large_world_2km` — scene specification

**Status:** proposed, 2026-11-16. Settles the content question left open by
[`PLAN.md`](../PLAN.md) §9.3 / Appendix C, which name the scene but never
describe it.

**Sibling:** the compact [`fbm_world_500m`](fbm-world-scene.md) spends the same
clipmap atlas over a 4 m base level on a 500 m fBMSDF island.

**Role:** a Phase 5–9 *benchmark* scene, not a golden image. It exists to make
atlas capacity, active-list width, LOD transitions, and the 2 km draw distance
measurable. It is not a correctness gate and is never compared pixel-for-pixel
against the teacher at 1080p.

---

## 1. Authoring form

The world is authored **once**, as an ordered edit list (the product
representation, PLAN §4.1). Everything else is derived:

```text
LargeWorld::generate(seed) -> Vec<Edit>
    ├── oracle:  EditList::to_node()  -> Node  (folded CSG, CPU f64 evaluator)
    └── render:  edit BVH -> per-brick active lists -> bake
```

Rules:

- The generator emits edits directly. It does not build a `Node` tree and
  flatten it; a `Node -> Vec<Edit>` flattener exists only to bring the existing
  24 golden scenes through the new path as a parity test (§9).
- Local CSG stays *inside* an edit as a subtree. A building is one edit whose
  subtree is `box - cutouts`, not five global edits. This keeps the global list
  almost entirely `union` and the folded oracle tree shallow (depth ≈ 2 +
  deepest subtree).
- The ordered list is **not order-insensitive**. Bands are emitted in a fixed
  order so a subtract never cuts material authored later (§4).

## 2. Frame and bounds

| | Value |
|---|---|
| Axes | Y up, right-handed, metres |
| World extent | X,Z ∈ [−1000, 1000] (2 × 2 km); Y ∈ [−60, 400] |
| Ground level | Y = 0 (slab top) |
| Hero region | sphere of radius 150 m at the origin |
| Draw target | 2000 m from the camera |

The camera roams anywhere inside the world; the draw target is measured from
the camera, not from the origin.

**Settled (2026-11-16, revised):** nine levels at a 16 m base extent reach
±2048 m, and that ~2 km draw distance over a 2 × 2 km world is accepted. The
16 m base halves the near-field cell size (3.6 cm at level 0) against the
original 32 m/eight-level choice; the 2.5 km target stays retired.

## 3. Content bands

Edit counts are for `seed = 0` at default density; the density knob (§11)
scales rocks and structures only.

| Band | Edits | Geometry | Typical AABB | Ops |
|---|---:|---|---|---|
| Ground | 1 | Cuboid, half-extents (1600, 30, 1600), top at Y = 0 | world | union (identity base) |
| Hills | 31 | Spheres of radius 60–250 m seated below grade, so the visible part is a dome | 60–250 m | smooth_union, k = 2.5–7 m |
| Caves | 33 | 30 tunnels: capsule = `RoundedBox{half:(ε, L/2, ε), rounding: r}`, r = 3–6 m, L = 40–300 m, plus 3 caverns (sphere r = 15–25 m) | 3–25 m | subtract, k = 0 except 3 tunnels with k = 2 m |
| Structures | 408 | 400 buildings: rounded box, footprint 6–14 m, height 5–35 m, minus 1–3 door/window cutouts; 8 pinned hero towers (40–60 m) with hollow interiors and arched openings | 3–30 m | union; subtree uses subtract |
| Thin band | 136 | 120 railing runs (posts r = 0.05 m, rails r = 0.04 m, 1.2 m high, 4 m spans), 6 bridges (0.4 m deck, 20 m span), 10 shells (0.15 m) — all within 200 m of origin | 0.5–20 m | union |
| Scatter | 900 | Rocks: spheres/ellipsoids r = 0.5–8 m, smooth-unioned into the terrain | 0.5–8 m | smooth_union, k = 1–2 m |
| **Total** | **≈ 1510** | | | |

**Pinned anchors.** The hero towers, the 6 bridges and the 3 caverns sit at
*hard-coded* positions, not seeded jitter. Camera poses (§7) and thin-feature
assertions depend on them, so they must survive a seed or density change.

**Broad-edit budget.** Only the ground slab spans the world. Hills are 60–250 m
objects, so at the coarse levels a given brick overlaps a handful of them. Keep
the world-spanning edit count ≤ 2; otherwise level 7's active list degenerates
into "everything" and the active-list design buys nothing.

## 4. Emission order and non-interference

```text
slab, hills[0..32], cave_cuts[0..33], buildings[0..408], thin[0..136], rocks[0..900]
```

Consequences the generator must enforce, not merely intend:

- A cave subtract only removes terrain because it is emitted before structures
  and rocks. The generator asserts that every cave AABB, expanded by its blend
  radius plus one brick diagonal at level 0, contains no structure, thin-band,
  or rock origin.
- `smooth_subtract` with k = 2 m pulls material toward the subtrahend, so the
  interference check uses the expanded AABB, never the tight one.
- Rocks after caves means rocks are never cut by caves; this is intentional and
  cheap, and the assertion above keeps it consistent.

A violation shows up as either an assertion at generation time or a bake-value
oracle failure (§8), which is exactly the split we want.

## 5. Determinism

- `splitmix64(seed ^ band_id ^ index)` → three `f64` in [0, 1). Implemented in
  `sdf-core` with no dependencies and no ambient state, so it runs identically
  under wasm.
- Placement is stratified per band, not rejection-sampled, so counts are exact
  and independent of the RNG stream.
- A test pins `fnv1a(edit ids, ops, quantized AABBs, counts)` for seed 0. Any
  accidental change to the generator fails that test rather than silently
  moving every baseline.

## 6. Capacity: measured, not estimated

`cargo run --release --example clipmap_counts -p sdf-core -- <pose> full` plans
every level around a camera pose and counts candidate bricks. Measured
2026-11-16 on `seed = 0`, `density = 1.0` (1503 edits, fingerprint
`0x230757f91b9fab7d`), full nested grids:

| Level | Extent | Brick | `hero_air` | `far_eye` |
|---:|---:|---:|---:|---:|
| 0 | 16 m | 0.25 m | 0 | 8,192 |
| 1 | 32 m | 0.5 m | 0 | 9,627 |
| 2 | 64 m | 1 m | 575 | 9,661 |
| 3 | 128 m | 2 m | 9,705 | 15,025 |
| 4 | 256 m | 4 m | 20,200 | 14,045 |
| 5 | 512 m | 8 m | 15,875 | 10,012 |
| 6 | 1024 m | 16 m | 18,240 | 9,071 |
| 7 | 2048 m | 32 m | 19,365 | 5,955 |
| 8 | 4096 m | 64 m | 4,173 | 4,164 |
| **Total** | | | **88,133 (33.6 %)** | **85,752 (32.7 %)** |

**Conclusion: a 512³ atlas is enough; the 1 GB atlas in PLAN §5.2 is not
needed.** The worst measured pose uses a third of the slots (45 MB of brick
payload) with no ring ownership and no eviction. Ring ownership cuts `hero_eye`
to 98,519 slots (37.6 %) and `hero_air` to 69,368 (26.5 %), so there is ~2.5×
headroom before the atlas — rather than the level table — becomes the thing to
change.

Three things the measurement settled that the estimate had wrong:

- **Level 0 can be empty.** An aerial eye 40 m up sees only sky in a 16 m box, so
  levels 0 and 1 had zero candidates at `hero_air`. Level occupancy is a
  property of the camera, not of the world; capacity planning must use the worst
  pose, not a nominal one.
- **Terrain is not the whole story.** Levels 2–6 land at 10–20k bricks, not the
  ~10k a bare heightfield predicts, because structures and their cutouts fill in
  above the ground. The outermost level (4096 m) is the cheap one at 4.2k: it
  outgrows the 2 km world, so the world's own footprint bounds it.
- **Planning is the slow part, not baking.** The folded tree has ~1500 edits and
  interval evaluation is O(tree) per block, so a full nine-level plan costs
  ~0.5–0.9 s. That is the cost active lists are meant to remove, and it is the
  first number to watch in step 4.

## 7. Camera poses

Committed as data in the generator module so captures and perf runs are
comparable.

| Id | Eye | Look at | Stresses |
|---|---|---|---|
| `hero_eye` | (0, 1.7, 12) | (0, 8, −30) | Level 0 detail, railing thin features, hollow tower |
| `hero_air` | (0, 40, 0) | (0, 0, −60) | Levels 0–2, LOD transitions inside the hero region |
| `mid_air` | (0, 300, 300) | (0, 0, 0) | Levels 3–4, structure silhouettes, sky fraction |
| `far_eye` | (−950, 5, 850) | (0, 20, 0) | ~1.3 km draw, coarse-level shading, terrain silhouette |
| `edge_out` | (950, 8, 950) | (1900, 0, 1900) | Empty-space cost, sky fraction, no accidental far hits |
| `cave` | cavern-0 anchor | along tunnel 0 | Interior subtract, no sky, no holes |

`clipmap_flythrough` is a 20 s Catmull-Rom path through `hero_eye → hero_air →
mid_air → far_eye → edge_out` at 60 fps (1200 frames), used for Phase 7 p95.

## 8. Acceptance derived from this scene

- **No holes.** For each pose, the GPU teacher (the folded tape, an independent
  path) and the clipmap render at 160×90; hit masks are compared in 8×8 blocks.
  A block where the teacher sees geometry and the clipmap sees none is a hole.
  No block with ≥ 25 % teacher coverage may be empty, hole blocks must stay
  ≤ 2 % of covered blocks, and hit IoU must be ≥ 0.97 per pose. The block
  granularity is what lets documented sub-cell thin features disappear without
  passing a region-sized hole.
- **Atlas pressure.** Report occupancy, high-water mark, allocator frees per
  frame, and a hard failure if a bake cannot get a slot (PLAN §5.2 forbids
  silent drops).
- **Active-list width.** Histogram of active edits per baked brick, measured with
  the *sound* policy (`ActivePolicy::Interval`, value-based dominance;
  `cargo run --release --example large_world_active -p sdf-core`):

  | Level | Extent | Bricks | Mean | p95 | Max | Query time |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 64 m | 563 | 8.5 | 10 | 11 | 2 ms |
  | 3 | 256 m | 20,189 | 13.6 | 23 | 29 | 67 ms |
  | 4 | 512 m | 15,875 | 18.5 | 30 | 42 | 58 ms |
  | 5 | 1024 m | 18,234 | 22.4 | 40 | 74 | 60 ms |
  | 6 | 2048 m | 19,353 | 31.9 | 56 | 127 | 69 ms |
  | 7 | 4096 m | 4,173 | 70.4 | 133 | 231 | 24 ms |

  The fold is therefore 8–70 edits instead of 1,503, and the whole per-level query
  pass costs 2–69 ms against 190–280 ms for the interval descent over the folded
  tree. Box-only culling gets the width down to 1–28 but is *unsound* for smooth
  blends (see `docs/brickmap-design.md`); the difference is the price of
  correctness, and tightening the interval bounds is the obvious next win.
- **Thin features.** The 0.04 m rail must be visible at ≤ 20 m at level 0 and
  may legitimately vanish at levels where 2 cells > 0.04 m; document the
  cut-off per level rather than failing it.
- **Bake values.** All 512 samples of a deterministic surface-brick sample,
  plus every dirty brick, against the CPU f64 oracle (PLAN §9.5).
- **Counters** land in `harness/perf/large_world_seed0.json`; images go to
  `review/` captures, never to the golden corpus.

## 9. Scenes to add, and what they catch

A sibling set, `edit_golden`, kept out of the frozen 24 (see the rationale in
[`examples.rs`](../crates/sdf-core/src/examples.rs)):

| Scene | Contents | Catches |
|---|---|---|
| `edit_pair` | Rounded box − 2 spheres + smooth-unioned blob, as ordered edits | Op order and flattening, cheaply |
| `edit_many` | 8³ = 512-sphere subset of `ten_thousand_spheres` | Active lists where ~20 edits overlap a brick |
| `edit_thin` | 0.15 m shell + railing cluster at unit scale | Quantization loss on thin features before the big world exists |

Plus two tests that need no new scene:

- **Flattener parity:** for all 24 golden scenes, compare the folded `Node` from
  the edit list against the original at 4096 stratified points with the CPU f64
  evaluator; require ≤ 1e-9 absolute difference. This validates the flattener
  independently of rendering.
- **Compact oracle:** the existing goldens rendered through the field-only
  brickmap path at low resolution, reviewed against the teacher (PLAN §9.3's
  `compact_oracle`).

## 10. Explicitly out of scope

- No golden images or hash baselines of the 2 km world.
- No 1080p teacher render of it: the folded oracle for ~1500 edits is a
  ~40k-instruction tape, fine for sparse point queries and hopeless per-pixel.
  Visual sanity comes from brickmap-only captures plus the §8 miss-mask check.
- No new art assets, textures, or materials. Clay shading throughout.

## 11. Knobs

| Knob | Default | Effect | Invariant |
|---|---|---|---|
| `seed` | 0 | All jitter | Pinned anchors do not move |
| `density` | 1.0 | Rocks (×900) and buildings (×400) | Hero region always filled first |
| `hill_amplitude` | 30 m | Terrain relief | Must stay below the slab top margin |
| `world_extent` | 2000 m | ±1000 m bounds | Diameter ≥ the 2 km draw |

Any knob change regenerates the §5 hash and the §6 counts; both are reported in
the perf JSON so a scene change never masquerades as a renderer regression.

## 12. Viewer preview

**Phase 6 update (2026-11-16):** the multi-level clipmap exists and is the
default backend for this scene; see [`clipmap.md`](clipmap.md). The
single-cascade crop described below is kept as a comparison backend, and it is
still the fastest way to inspect one region at a fixed resolution.

```bash
SDF_SCENE=large_world cargo run --release -p sdf-app            # 512 m crop
SDF_SCENE=large_world SDF_WORLD_CROP=2048 cargo run --release -p sdf-app
SDF_SCENE=large_world SDF_WORLD_POSE=3 cargo run --release -p sdf-app
```

Controls: `Crop` picks 384/512/1024/2048 m; `B` (or `Rebake`) rebakes around the
camera; the crop rebakes automatically once the camera reaches 32 % of the crop
from its centre. `SDF_WORLD_POSE=0..5` selects a committed pose (see §7) and
`SDF_WORLD_CROP` sets the crop, which is what headless captures use.

Known limitations of the crop preview (the clipmap removes the LOD limits; its
own limits are in [`clipmap.md`](clipmap.md) §8):

- **No streaming.** A rebake is a full rebuild of one cascade (~150–600 ms
  including tape compilation), so flying produces occasional stalls. There is no
  level-of-detail: one crop has one resolution.
- **The crop is a box, not a frustum.** Geometry outside it is missing, so the
  world ends at a visible plane instead of fading to a far level. The crop is
  centred on the world's surface band, not on the camera, so flying high still
  keeps the ground in view.
- **Shading is the clay prototype.** Up-facing surfaces already sit near white
  after gamma, so terrain relief reads weakly. Presentation is Phase 10.

## 13. Code seams

| Path | Purpose |
|---|---|
| `crates/sdf-core/src/edit.rs` (new) | `Edit`, `EditOp`, `EditList`, expanded-AABB and Lipschitz helpers, `to_node`, `EditList::from_node` |
| `crates/sdf-core/src/large_world.rs` (new) | Generator, camera poses, pinned anchors |
| `crates/sdf-core/tests/edit_flatten.rs` (new) | Flattener parity over the 24 goldens, hash pin, non-interference assertions |
| `crates/sdf-core/src/golden.rs` | `edit_golden_scenes()` sibling set (§9) |
| `crates/sdf-gpu/src/brickmap.rs` | Domain/atlas/active-list plumbing (PLAN §10, Phase 5) |
| `harness/perf/large_world_seed0.json` | Counters and timings from §8 |
