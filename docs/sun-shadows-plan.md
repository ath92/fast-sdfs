# Simple sun shadows — implementation plan

**Status:** implemented 2026-11-22, opt-in and pending visual review. This is
the minimal plan; no AO, no GI, no temporal accumulation, and no extra render
passes.
**Scope:** one hard visibility ray per primary hit, cast toward the directional
sun and bounded at a distance. Any-hit early-out is the first optimization, not
the shipped version. Ambient/sky stays unshadowed.
**Future:** AO and one-bounce GI are a separate, later track in
[`shadows-gi-plan.md`](shadows-gi-plan.md). Do not mix them into this slice.

---

## 0. TL;DR

Yes: exactly the approach you described.

- After the primary hit, offset the hit point along the normal by a small bias.
- March a ray from that point toward the sun (`params.light.xyz`).
- If anything is hit before the shadow distance, the pixel is in shadow;
  otherwise it is lit.
- Apply that visibility only to the direct-sun term; leave the ambient/sky term
  alone.

This is the cheapest useful shadow for the clipmap path because it needs **no
new G-buffer, no history, no temporal reprojection, and no second pass**. It
reuses the existing `trace`/`trace_range` traversal. The first version can reuse the existing `trace()` and check
`hit.hit && hit.t < shadow_distance`; parameterizing `trace` with a max
distance (it already passes `hi` to `trace_range`) makes the traversal stop at
the shadow cap. The next optimization is a no-normal, any-hit variant that
returns on the first crossing.

Measured on the reference M4 Pro: **+1.1 ms p50 at 720p** and **+9.9 ms p50 at
1080p** for one full-res ray per hit pixel. The earlier 2–4 / 4–8 ms estimate was
optimistic because this version reuses nearest-hit `trace()` and pays for the
blocker's normal; the any-hit variant is the first optimization. At 1080p the
primary trace is already ~24 ms, so shadows push it over 60 fps; the fallback is
a half-resolution shadow mask (described in §7), not a different algorithm.

---

## 0.1 Implementation status (2026-11-22)

Landed:

- `clipmap_trace.wgsl`: `Hit.voxel`, `TraceParams.shadow`, `trace_bounded`,
  `sun_visibility`, `shade(hit)`, and `DebugView::Shadow` (8).
- `ShadowSettings` (`enabled`, `distance`, `bias`, `fade_voxel`) with
  `SDF_SHADOWS` / `SDF_SHADOW_DISTANCE` / `SDF_SHADOW_BIAS` /
  `SDF_SHADOW_FADE_H`; `ClipmapRenderer::{set_shadows, set_shadow_settings}`.
- GPU test `crates/sdf-gpu/tests/shadows.rs`: flat-ground acne and
  sphere-shadow coverage.
- Captures: `artifacts/clipmap_shadow_demo_{off,on,mask}.png` (the easy visual
  check: ground box + resting sphere), plus
  `artifacts/clipmap_shadow_hero_eye_{off,on}.png` and
  `artifacts/clipmap_shadow_mask_hero_eye.png` for the 2 km world.
- Measurements in [`PERF.md`](../PERF.md): 720p `hero_eye` p50 12.8 → 13.9 ms;
  1080p p50 23.9 → 33.8 ms (not a 60 fps tier).

Not done yet: any-hit/no-normal traversal, soft SDF penumbra, half-res mask,
1080p budgeting, AO/GI.

Manual validation:

```sh
# Simplest visual check: ground + resting sphere, writes off/on/mask.
cargo run --release -p sdf-gpu --example clipmap_shadow_demo

# 2 km world captures (already rendered into artifacts/):
SDF_SHADOWS=1 SDF_CLIPMAP_POSE=hero_eye SDF_CLIPMAP_WIDTH=1280 \
  SDF_CLIPMAP_HEIGHT=720 SDF_CLIPMAP_CAPTURE=artifacts/clipmap_shadow_hero_eye_on.ppm \
  cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/shadow.json

# Interactive viewer, opt-in:
SDF_SHADOWS=1 cargo run --release -p sdf-app
```

Look for: no flat-surface acne, a sphere/rail shadow that touches its contact
point, no dark blotches at coarse level transitions, and acceptable cost at the
viewer's 720p tier. If that looks good, the next optional step is the any-hit
`occluded()` traversal.

---

## 1. What "cheap" means here

The ray is a **secondary visibility ray**, but it is much cheaper than a GI
ray:

| Cost factor | Shadow ray | GI ray |
|---|---|---|
| Hits needed | First hit only | Closest hit + normal + shading |
| Normal at secondary hit | Not needed | Needed |
| Bounces | None | One |
| Samples per pixel | 1 (hard) | 1+ with temporal |
| History/temporal | Not required | Required for quality |
| Extra pass | Not required | Required for practical cost |

Cheap tricks that apply directly:

1. **Skip pixels that cannot be lit.** If `dot(n, sun) <= 0`, the direct term is
   zero; do not cast a shadow ray.
2. **Skip miss pixels.** Only hit pixels need shadows.
3. **Cap the ray.** A directional sun is infinite; stop at ~100–200 m. Far
   shadows are subpixel anyway.
4. **Any-hit early-out.** Stop on the first crossing; no nearest-hit bookkeeping.
5. **Skip coarse levels.** If the hit's voxel is larger than ~1 m, the shadow
   is unreliable; fade it or skip the ray. A wrong coarse shadow is worse than
   no shadow.
6. **Bias by the hit voxel, not a global epsilon.** This is the one thing that
   must be right or every surface self-shadows.

---

## 2. Minimal code changes

### 2.1 Add the hit voxel size to the hit record

The shadow bias must scale with the level that produced the hit; level 0's cell
is 3.6 cm, level 7's is 4.57 m. `Hit` currently has `level` and `slot` but no
voxel size, and detail patches report level 0 while using the detail brick's
size. Add:

```wgsl
struct Hit {
    // existing fields...
    voxel: f32,   // desc.cell.y at the hit
};
```

Set it in `lossy_hit` from `desc.cell.y`; `trace_detail` already builds a
descriptor with `cell.y = detail_brick / 7`, so this works for detail patches
too. `miss` sets `0.0`. This is a shader-local change; `Hit` is not a public
Rust type.

### 2.2 Add a shadow uniform

Extend `TraceParams` with one `vec4`:

```wgsl
shadow: vec4<f32>,  // x = enabled, y = max distance, z = bias scale, w = fade voxel
```

Update the Rust `ClipTraceParams` mirror and its initialization in
`render_inner`. Do **not** add a field to `ClipmapRenderConfig`: 26 call sites
construct it field-by-field. Keep the shadow settings in `ClipmapRenderer`
(parsed from env in `new_inner`, with optional setters) and write the vec4 each
frame.

Suggested defaults:

```text
enabled      1 when SDF_SHADOWS=1, otherwise 0
max distance 200 m                  SDF_SHADOW_DISTANCE
bias scale   0.5                    SDF_SHADOW_BIAS
fade voxel   1.0 m                  SDF_SHADOW_FADE_H
```

### 2.3 Add the visibility helper

The least-code version reuses the existing `trace()` with a bounded max
distance:

```wgsl
fn sun_visibility(hit: Hit) -> f32 {
    if (params.shadow.x < 0.5) { return 1.0; }
    let n = hit.normal;
    let ndl = dot(n, params.light.xyz);
    if (ndl <= 0.0) { return 0.0; }              // no direct sun anyway
    if (hit.voxel > params.shadow.w) { return 1.0; } // coarse LOD: fade out

    // Bias by the hit voxel; push out if the hit is slightly inside.
    let bias = max(
        max(params.shadow.z * hit.voxel, -hit.d + 0.1 * hit.voxel),
        1e-3,
    );
    let origin = hit.p + n * bias;

    var counters = vec4<u32>(0u, 0u, 0u, 0u);
    let blocker = trace_bounded(origin, params.light.xyz, params.shadow.y, &counters);
    let occluded = blocker.hit && blocker.t < params.shadow.y;
    return select(1.0, 0.0, occluded);
}
```

Why this is the right first step:

- `trace_bounded()` already handles the clipmap levels, detail patches, and the
  focus-relative frame.
- It returns the nearest hit; for visibility, any hit closer than the cap
  counts.
- It is not the fastest possible version because it reconstructs the blocker's
  normal, but it is the smallest correct change and makes the visual result
  testable immediately.
- If adding `trace_bounded` is undesirable for the first diff, call `trace()`
  and check `t < shadow.y`; the only downside is that the traversal runs to the
  primary max distance instead of stopping at the shadow cap.

### 2.4 Apply it to the direct term only

Change the shade signature to take the hit instead of just the normal:

```wgsl
fn shade(hit: Hit) -> vec3<f32> {
    let n = hit.normal;
    let ndl = max(dot(n, params.light.xyz), 0.0);
    let visibility = sun_visibility(hit);

    let base = vec3<f32>(0.78, 0.73, 0.64);
    let ambient = vec3<f32>(0.10, 0.12, 0.16);
    let sky = vec3<f32>(0.16, 0.20, 0.28) * (0.5 + 0.5 * n.y);

    // Only the sun term is shadowed.
    return base * (0.18 + 0.82 * ndl * visibility) + ambient + sky * 0.35;
}
```

Call it as `shade(hit)` instead of `shade(hit.normal)`. `brick_update_color`
still uses `hit.normal` and is unaffected.

If the look needs a softer terminator, fade the direct term near
`dot(n, sun) ~ 0` rather than trying to blur the shadow.

### 2.5 Debug view and toggles

- Add `DebugView::Shadow = 8` at the end of the enum (preserve existing
  discriminants), update `ALL`, `from_name`, and `label`.
- In the trace shader's debug branch:
  ```wgsl
  } else if (debug == 8u) {
      color = vec3<f32>(sun_visibility(hit));
  }
  ```
- Non-clipmap shaders should map unknown debug values to shaded so the teacher,
  dense, and brickmap backends do not produce garbage.
- Env:
  ```text
  SDF_SHADOWS=1
  SDF_SHADOW_DISTANCE=200
  SDF_SHADOW_BIAS=0.5
  SDF_SHADOW_FADE_H=1.0
  ```
- A `set_shadows(enabled, distance, bias, fade_h)` setter on
  `ClipmapRenderer` is enough; no UI is required for the first slice, but the
  viewer can add a checkbox later.

### 2.6 What does not change

- No new compute pass.
- No G-buffer change beyond the shader-local `Hit.voxel`.
- No history or temporal state.
- No `ClipmapRenderConfig` or `RenderSettings` changes.
- `brickmap_trace.wgsl`, `dense_trace.wgsl`, and `teacher.wgsl` stay as they
  are; this is the clipmap product path. Document that the other backends do
  not have shadows yet.

---

## 3. Bias and LOD rules that keep it from looking broken

### 3.1 Bias

The shadow ray starts at the primary hit. If it starts exactly on the surface,
it will immediately hit the same surface and the pixel will self-shadow. Push
the origin along the normal:

```text
bias = max(bias_scale * voxel_h, -d + 0.1 * voxel_h, 1e-3)
origin = p + n * bias
```

- `voxel_h` is the hit's cell size (from `Hit.voxel`).
- `d` is the field value at the hit (`depth_hit.w` / `Hit.d`). If negative, the
  hit is slightly inside the surface; push out by `-d`.
- `bias_scale` default 0.5. At level 0 that is ~1.8 cm; at level 4 ~29 cm.
- If acne remains at grazing angles, increase the bias with
  `(1 - NdotL)` or fade the direct term near the terminator.
- If contact shadows detach (peter-panning), reduce the scale only for fine
  levels; do not lower it globally.

### 3.2 Coarse levels

The clipmap cell grows from 3.6 cm at level 0 to 9.14 m at level 8. A shadow
ray from a coarse hit is biased by metres and can leak or detach. Start with a
hard cutoff:

```wgsl
if (hit.voxel > fade_voxel) { return 1.0; }  // no shadow on coarse levels
```

`fade_voxel = 1.0 m` cuts off at about level 5. Distant shadows are small on
screen, so this loses little. It also saves time. If a specific far view needs
shadows, raise the cutoff and accept the artefacts; measure.

### 3.3 Shadow distance

A directional sun has no finite distance. Cap the visibility ray at
`SDF_SHADOW_DISTANCE` (default 200 m). This is a deliberate approximation:
casters farther than the cap do not shadow. It keeps the cost bounded and is
visually acceptable for a 2 km game world. The plan's fallback is to raise the
cap per scene, not to remove it.

### 3.4 Thin features

A single ray can miss a thin railing or shell, just like the primary renderer.
This is a field-resolution limitation, not a shadow bug. Do not add a special
shadow traversal; document that shadows inherit the existing thin-feature
limits. If a thin feature matters, the fix is finer geometry/detail patches.

### 3.5 Self-shadow test

The first test scene should be a large ground box with the sun at a shallow
angle:

- The top of the box must be uniformly lit (no acne).
- A sphere resting on the box must have a shadow that meets the contact point
  within the bias tolerance.
- A pixel exactly at the terminator must not flip randomly.

---

## 4. Performance

### 4.1 Expected cost

At 720p there are 0.92 M pixels. Not all are hits, and only front-facing
surfaces need a ray. A reasonable first measurement range:

| Case | Shadow rays | Est. add |
|---|---:|---:|
| 720p, `hero_eye`, ~50% hit, ~50% front-facing | ~0.2–0.4 M | 2–4 ms |
| 1080p, same assumptions | ~0.5–0.9 M | 4–8 ms |

The first version calls `trace()`, which computes the blocker's normal. The
cheap optimization is an any-hit variant:

```wgsl
fn occluded(ro: vec3<f32>, rd: vec3<f32>, tmax: f32) -> bool
```

- Reuse the DDA but return `true` on the first `d < epsilon`.
- Do not call `sample_normal_brick`.
- Do not run the grazing coverage scan unless testing shows it is needed for
  thin shadow casters.
- Keep the same level/focus-relative coordinates.

This can remove a noticeable fraction of the shadow cost, but do it only after
measuring the simple version. Correctness first.

### 4.2 What to expect at 720p/1080p

- **720p:** the primary trace is 8.9–12.6 ms p50. Adding 2–4 ms is likely
  acceptable; p95 may sit near 17–18 ms. Measure `hero_eye`, `hero_air`, and
  `cave`.
- **1080p:** the primary trace is 17.8–21.2 ms p50. Shadows will not fit 60 fps
  without a resolution cut. Do not claim 1080p60 shadows; report the delta and
  use the half-res fallback if 1080p is required.

### 4.3 Half-resolution fallback

If full-res inline shadows are too expensive:

1. After the trace, run a small compute pass at ½ resolution that reads the
   existing depth/normal G-buffer, casts the same visibility ray, and writes a
   half-res shadow mask.
2. Upsample the mask in the shading path with a depth/normal-aware filter, or
   add a separate composite pass.
3. The shadow logic is unchanged; only the dispatch resolution and the
   upsample are new.

This is more code than the inline version, so do it only after the 720p
measurement. It is also the natural place to add soft shadows later.

### 4.4 Optional cheap soft shadows

The SDF-specific trick that does not need extra rays is a penumbra estimate
during the shadow march:

```text
res = 1.0
for each march step:
    d = field(p + dir * t)
    res = min(res, k * d / t)
    if d < epsilon: return 0
shadow = smoothstep(0, 1, res)
```

This gives a soft, deterministic shadow from one ray, at the cost of a custom
march that samples the field instead of the nearest-hit `trace()`. It is a good
second step if hard shadows look too crisp, but it is not required for the
simple version. Do not start with jittered sun-disk sampling unless temporal
accumulation is added; one jittered sample per pixel is just noise.

---

## 5. Tests and acceptance

### 5.1 CPU oracle

For compact scenes, use the exact tape CPU renderer as an independent oracle:

- For each pixel, trace the primary ray with `render::trace_ray`.
- For a hit, cast the same shadow ray toward the sun with a bounded max
  distance and check whether it hits before the cap.
- Compare against the GPU shadow mask on pixels where the CPU and GPU primary
  hits agree in depth (skip silhouettes and grazing pixels).
- Expect high agreement; the clipmap is lossy, so do not require bit equality.

### 5.2 Analytic scene

Build a dedicated test scene: a large ground box with a sphere above it.

- The ground shadow boundary can be checked against the sphere's projected
  silhouette; ignore the terminator band.
- The top of the ground box must be acne-free.
- The sphere-to-ground contact shadow must touch the contact point within the
  bias tolerance.

### 5.3 Regression and visual tests

- **Shadows off:** all existing clipmap, streaming, edit, no-holes, and parity
  tests pass unchanged. This is required; shadows are opt-in.
- **Shadows on:** hit/miss and silhouette masks are unchanged; only shading
  changes.
- **Coarse LOD:** a surface beyond `SDF_SHADOW_FADE_H` is unshadowed; no
  dark blotches appear at level transitions.
- **Debug view:** `shadow` shows a clean binary/soft mask with no holes.
- **Performance:** record 720p and 1080p p50/p95 for `hero_eye`, `hero_air`, and
  `cave` with shadows off/on. Add the numbers to `PERF.md`.
- **Captures:** `artifacts/clipmap_shadows.png` with an off/on comparison.

### 5.4 Acceptance

- At 720p, shadows add **≤4 ms p50** to the primary trace and the viewer remains
  interactive.
- No acne on a flat, sunlit surface.
- Contact shadows touch within `~1 voxel` at level 0.
- No shadow leaks at level boundaries (coarse fade).
- Shadows off is bit-identical to today's output.
- The 1080p delta is documented; no claim of 1080p60 with shadows.

---

## 6. Milestones

| Step | Work | Estimate |
|---|---|---:|
| S1 | Add `Hit.voxel`, `TraceParams.shadow`, `sun_visibility`, shade change, env toggle | 0.5–1 day |
| S2 | Bias/LOD gating, debug view, `SDF_SHADOWS` plumbing | 0.5–1 day |
| S3 | CPU/analytic tests, 720p/1080p measurements, captures, PERF note | 1–2 days |
| S4 | Optional any-hit `occluded()` optimization | 0.5–1 day |
| S5 | Optional SDF penumbra soft shadows | 1–2 days |

**First visible slice:** S1+S2, roughly **1–2 days**. **Shippable simple
shadows:** S1–S3, roughly **3–4 days**.

---

## 7. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Self-shadow acne | High | Medium | Normal offset by `voxel_h`, `-d`, slope-aware bias; flat-plane test |
| Contact shadow detaches | Medium | Medium | Bias only as large as needed; level-dependent test |
| 1080p budget blown | High | Medium | 720p first; half-res mask fallback; document delta |
| Coarse-LOD leaks | High | Medium | Fade/skip above `SDF_SHADOW_FADE_H`; level-seam test |
| `trace()` shadow cost | Medium | Medium | Skip backfaces/misses/far pixels; add any-hit `occluded()` |
| Thin casters missed | Medium | Low | Document; finer detail patches, not a new traversal |
| Shadows change default captures | Low | High | Opt-in env; off path unchanged; run existing gates |

---

## 8. Future track

Once the simple sun shadow is stable, the optional next steps are:

1. **Any-hit traversal** — remove blocker normal reconstruction.
2. **Half-res mask** — if 1080p/quality requires it.
3. **Soft SDF penumbra** — one-ray soft shadows.
4. **AO and one-bounce GI** — see [`shadows-gi-plan.md`](shadows-gi-plan.md);
   do not start that until the simple shadow is measured and accepted.

The existing long-term plan's G-buffer/lighting-pass split is only needed when
AO/GI arrive. Simple sun shadows can stay inside the current trace shader.
