# `fbm_world_500m` — compact fractal-terrain scene

**Status:** new example scene, 2026-11-22.

**Role:** a compact sibling of [`large_world_2km`](large-world-scene.md). It
answers a specific question: if the world is four times smaller on each axis,
can the same 512³ clipmap atlas buy four times finer detail near the camera?
The terrain is built with Inigo Quilez's fBM SDF construction
([“FBM SDFs”](https://iquilezles.org/articles/fbmsdf/)) rather than a stack of
displaced primitives, so the detail is fractal at every scale and a single tape
instruction evaluates it.

---

## 1. What the technique changes

A traditional fBM displacement adds a noise value to a distance:

```text
d = sdf_host(p) + amplitude * fbm(p)
```

That is no longer a distance, so sphere tracing, interval bounds, and the
brickmap's step logic all become unsound as the amplitude grows.

The fBM SDF construction instead makes each octave an SDF and combines it with
SDF operators:

```text
for each octave:
    n  = scale * sdBase(rotated p)        // an SDF itself
    n  = smax(n, d - 0.1*scale, 0.3*scale) // clip to an inflated host
    d  = smin(n, d, 0.3*scale)             // union, not addition
    p  = M * p; scale *= gain
```

`sdBase` is the minimum of eight random-radius spheres at the corners of the
unit lattice cell containing `p`, so every octave is a real distance field.
The two limits in the article are what make the field usable here:

- The field is never above the host's distance, because `smin` returns at most
  its arguments' minimum and the host is one of them. That gives the planner a
  tight upper bound and keeps the surface on the host.
- One octave can lower the host by at most `0.1*s + 0.3*s/4 = 0.175*s`, so the
  maximum relief above the host is `0.175 * sum(s_i) = 0.175 / (1 - gain)`
  base cells. With `gain = 0.4`, that is `0.292` cells; the committed bound is
  `0.30` ([`FBM_TERRAIN_RELIEF`](../crates/sdf-core/src/primitive.rs)).

The construction was checked, not assumed: a sampled gradient test measures
`|∇f| ≤ 1.0` on the committed scene (`crates/sdf-core/tests/fbm_terrain.rs`).
The renderer's step scale and the planner's interval both rely on that.

### One primitive, not thousands of edits

`Primitive::FbmTerrain` is a single closed-form field. It has to be, or the
representations drift:

| Path | How it evaluates the terrain |
|---|---|
| CPU tree / `EditList` | `FbmTerrain::eval` (f64) |
| CPU tape | `Op::FbmTerrain`, a six-constant parameter block |
| Brickmap bake, clipmap bake, dense, teacher | the same opcode in WGSL |

The tape instruction packs the three point registers into `a`, `b`, and the
high half of `imm`; the low 16 bits index the parameter block. Ten octaves cost
one instruction instead of roughly a thousand scalar operations, which is what
lets the op live inside the existing 128-register interpreter.

The host is a finite square box: half-width 250 m, top at y = 0, skirt 80 m
deep. The primitive is local, so the world generator translates it like any
other node.

## 2. Scene content

| Band | Edits | Geometry |
|---|---:|---|
| Terrain | 1 | fBM SDF island, 500 × 500 m, 250 m base cell, 10 octaves, gain 0.4 |
| Structures | 6 | hollow watch towers on a 92 m ring, 14–23 m tall |
| Thin | 18 | 0.04 m radius survey posts in a 7 m ring around spawn |
| Rocks | 362 | 360 scattered spheres r = 0.25–2.4 m plus two pinned detail boulders |
| **Total** | **387** | |

The ordered list is emitted terrain → towers → detail boulders → posts → rocks. Rocks avoid the
spawn and tower floors; towers are seated by evaluating the terrain height at
their centre. No edit is unbounded: the terrain's AABB already includes the
proven relief margin.

Poses are seated on the surface with the same height query:

| Pose | Eye | Stresses |
|---|---|---|
| `hero_eye` | spawn + 1.7 m | level 0/1, posts, tower silhouette |
| `hero_air` | spawn + 55 m, looking across the island | levels 0–2, LOD transitions |
| `detail_eye` | 1.2 m above ground, 6 m from a pinned boulder | smallest octaves, 0.9 cm cells |
| `summit` | highest sampled point + 2.5 m | terrain silhouette |
| `mid_air` | (0, 380, 300) | levels 6–8, whole island |
| `far_eye` | (−235, 55, 235) | whole island, coarse shading |
| `edge_out` | (170, surface + 25, 170) looking at the rim | island edge, sky fraction |
| `top_down` | (0, 330, 0) | overview and atlas shape |

![fBM terrain world poses](../artifacts/fbm_world_poses.png)

## 3. Why 4× smaller means 4× finer

The 2 km world uses a 16 m level-0 extent, so a level-0 cell is
`16 / (64 * 7) = 3.57 cm`. The 500 m world keeps the same 512³ atlas and the
same nine levels, but spends them over a **4 m** base extent:

| | `large_world_2km` | `fbm_world_500m` |
|---|---:|---:|
| World | 2000 × 2000 m | 500 × 500 m |
| Level 0 extent | 16 m | 4 m |
| Level 0 cell | 3.57 cm | **0.89 cm** |
| Draw distance | 1024 m | 512 m |
| Finest fBM lattice cell (10 octaves) | — | 0.49 m |
| Atlas | 512³, 262,144 slots | 512³, 262,144 slots |

Level 0 is four times finer in each axis, and every coarser level is likewise
four times finer in world space for the same cost. That is the detail knob the
scene exists to demonstrate. The trade is draw distance: 512 m instead of
1024 m, which is enough for a 500 m island (the `edge_out` pose intentionally
looks past it).

Planning every level at every committed pose (ring ownership, 512³ atlas):

| Pose | Slots | Atlas |
|---|---:|---:|
| `hero_eye` | 135,474 | 51.7 % |
| `hero_air` | 46,861 | 17.9 % |
| `detail_eye` | 136,189 | 52.0 % |
| `summit` | 146,587 | 55.9 % |
| `mid_air` | 8,324 | 3.2 % |
| `far_eye` | 59,986 | 22.9 % |
| `edge_out` | 86,452 | 33.0 % |
| `top_down` | 10,108 | 3.9 % |

`detail_eye` is the worst case: a camera 1.2 m above a fractal surface sees
finest-level bricks in every direction. 52 % leaves ~126k slots free, enough
for the streamer's 2,048-slot edit headroom, though roughly double the 2 km
world's 34 % worst case. The viewer streams with `ring-l1-regions` (levels 0 and
1 independent, level 2 the fallback), which is 54.9 % at this pose. If it grew
further, the next levers would be a bigger atlas, fewer levels, or a coarser
base extent.

Reproduce with:

```text
cargo run --release --example fbm_world_counts -p sdf-core
```

Each row prints its per-level slot counts as well.

## 4. Streaming recenter

The scene now defaults to a 16 m base with eight levels, a 5 m world-anchored
patch set (0.71 m samples) as its pinned floor, and `RingRegions(4)`. The
measurements in this section were taken on the earlier 4 m base with
`RingRegions(2)`: level-0 bricks were 6.25 cm, and a camera flying at 6 m/s
crossed several of them per frame. The first version streamed with
`RingRegions(1)`: level 0 published independently, but **L1 was a full fallback
map**. A near-field recenter that crossed an L0 region boundary then had to move
the whole L1 window to keep the stack nested, and the planner saw ~122k entering
edge cells. Almost all of them were empty air, but each candidate brick still
ran the generic active-list and 27-point field-bounds work, and the terrain
octave stack made every one of those evaluations expensive.

The scene now defaults to `RingRegions(2)`: L0 and L1 publish as independent
world-aligned regions, with L2 as the fallback. A recenter is a handful of small
region batches instead of a whole-level move. Measured with
`fbm_world_stream_profile` over four 1 m camera steps on an M4 Pro:

| Coverage | Recenter wall | Per metre | Bricks | Atlas |
|---|---:|---:|---:|---:|
| `RingRegions(1)` | 116 ms | 29 ms | 139,172 | 53.1 % |
| `RingRegions(2)` | **19.8 ms** | **5.0 ms** | 142,972 | 54.5 % |

At 6 m/s that is ~30 ms of recenter work per second instead of ~174 ms. The
cold build is unchanged at ~2.7 s; this fix targets camera motion, not the
initial bake. The atlas cost is 1.4 percentage points.

Two smaller terrain-specific changes accompany it:

- **Terrain-only bricks skip the 27-probe field-bounds grid.** The 3×3×3 probe
  exists to tighten loose generic primitive bounds. The fBM terrain's interval
  is already a tight 1-Lipschitz enclosure (one centre evaluation plus the cell
  radius), so the probes only re-evaluate the octave stack 27 times. Skipping
  them is conservative, never unsound, and cut the old L1 path from 142 ms to
  116 ms.
- **The terrain is still a dedicated opcode, not a generic CSG tree.** That is
  what makes the octave stack one instruction and lets the interval skip be
  written against `FbmTerrain` specifically.

The deeper "terrain special case" the video probably refers to — level-aware
octave counts, a cached base-noise texture, or a coarse height/occupancy macro
cache for planning — is not needed for this world once the region fix lands.
The profile hits ~5 ms per metre at the committed detail, which is below the
frame budget at normal flight speed.

Reproduce with:

```text
SDF_PROFILE_COVERAGE=r1 cargo run --release -p sdf-gpu --example fbm_world_stream_profile -- 1.0
cargo run --release -p sdf-gpu --example fbm_world_stream_profile -- 1.0
```

## 5. Edits stay local

A 0.5 m sphere added 15 m from the camera used to dirty **114,285 of 142,972
resident bricks**, bake **114,237**, and take ~960 ms from stamp to first
presented image. Two separate problems compounded:

1. **The union fold identity was wrong.** `active_interval` seeded the ordered
   fold with `Interval::infinite()` (`[-inf, +inf]`). The first union therefore
   kept `-inf` in its lower bound, so every terrain-only brick's published
   bounds were `[-inf, +inf]` and no brick could ever be proven unchanged.
   Seeding with the min identity `[+inf, +inf]` fixes the published bounds.
2. **The proof was value-conservative.** Adding a sphere changes
   `min(terrain, sphere)` over a wide cone of positive distances even where no
   surface exists, so every surface-free brick in that cone was rebaked. A
   surface-free brick now only needs its **sign** preserved: the tracer clamps
   each step to the brick exit and visits every brick along the ray, so a stale
   positive step hint cannot skip a surface in another brick. Bricks that
   straddle zero keep the full value proof because their samples feed the hit
   surface.

Reused surface-free bricks also fold the edit interval into their stored
bounds, so the next edit still has a conservative enclosure and repeated
spheres stay local.

Measured on the same scripted edit:

| | Before | After |
|---|---:|---:|
| Dirty cells | 114,285 | **80** |
| Bricks baked | 114,237 | **32** (L3) |
| Stamp → first presented image | ~960 ms | **~70–95 ms** |

A five-stamp fixed brush on the same world bakes 11–15 bricks per authored
revision. A streamed edit and a cold rebuild of the same scene produce
**pixel-identical 3D viewports**; the edit is visible in both and absent
without it.

![A streamed sphere edit](../artifacts/fbm_world_sphere_edit.png)

## 6. Acceptance

- `crates/sdf-core/tests/fbm_terrain.rs`: deterministic fingerprint, finite
  bounds, positive above / negative below, interval soundness over 28,800
  samples, tape/tree parity, tape interval soundness, measured 1-Lipschitz
  bound, terrain-only `field_bounds` conservatism, finite terrain-only
  published bounds, local add revision, committed poses outside the terrain,
  and parameter validation.
- `crates/sdf-gpu/tests/fbm_terrain.rs`: GPU teacher vs CPU tree on the same
  terrain (`hit IoU ≥ 0.98`, depth p95 ≤ 5 cm, PSNR ≥ 28 dB).
- The clipmap capacity probe above, run at every pose.
- `crates/sdf-app/src/scenes.rs` pins the fBMSDF world's two independent near
  region levels, and `fbm_world_stream_profile` reports the recenter split.
- Visual captures are in `artifacts/fbm_world_*.png`; they are review images,
  not golden baselines.

## 7. Explicitly out of scope

- No golden images or hash baselines. The terrain is generated and tuned, not
  an oracle scene.
- No new shading model. The clay prototype is unchanged; captures use the
  existing clipmap shaded view.
- No caves, bridges, or 400-building city. The content is a scale reference for
  the terrain and the thin-feature LOD cut-off.
- No 1080p teacher render of the whole world. The tree path is used for the
  oracle and for the one-terrain GPU parity test.

## 8. Code map

| Path | Purpose |
|---|---|
| `crates/sdf-core/src/primitive.rs` | `FbmTerrain`: host box, octave loop, interval proof, surface query |
| `crates/sdf-core/src/fbm_world.rs` | 500 m generator, towers/posts/rocks, poses |
| `crates/sdf-core/src/tape.rs` | `Op::FbmTerrain` and its six-constant block |
| `crates/sdf-core/src/bake.rs` | union interval identity, terrain-only bound shortcut |
| `crates/sdf-core/src/revision.rs` | surface-free sign proof and reused-brick bound fold |
| `crates/sdf-gpu/src/fbm_terrain.wgsl` | the same construction on the GPU |
| `crates/sdf-core/examples/fbm_world_counts.rs` | capacity probe |
| `crates/sdf-gpu/examples/fbm_world_capture.rs` | build, bake, render, and capture |
| `crates/sdf-gpu/examples/fbm_world_stream_profile.rs` | recenter cost, split by plan/bake/publish and level |
| `crates/sdf-app/src/scenes.rs` | catalog entry and world clipmap shape |

![Viewer on the 500 m fBM world](../artifacts/fbm_world_app.png)

The viewer opens on the committed `hero_eye` pose. At 1280×720 the HUD reports
142,972 bricks, 54.5 % atlas, and a 3.0 s full build on an M4 Pro (streaming
uses `ring-l1-regions`, which adds the fixed fallback level to the 52 % ring
plan above). The posts are 0.04 m radius and still resolve at level 0.

## 9. Running it

```bash
# Viewer (clipmap, streaming by default)
SDF_SCENE=fbm_world cargo run --release -p sdf-app
SDF_SCENE=fbm_world SDF_WORLD_POSE=detail_eye cargo run --release -p sdf-app

# Offline captures, one per pose
SDF_FBM_CAPTURE_DIR=artifacts/fbm_world \
  cargo run --release -p sdf-gpu --example fbm_world_capture -- all

# Capacity probe
cargo run --release --example fbm_world_counts -p sdf-core

# Recenter profile (defaults to the scene's ring-l1-regions mode)
cargo run --release -p sdf-gpu --example fbm_world_stream_profile -- 1.0
```

`SDF_FBM_CELL` and `SDF_FBM_OCTAVES` regenerate the terrain with different
broad-form/detail trade-offs; the committed defaults are 250 m and 10 octaves.
