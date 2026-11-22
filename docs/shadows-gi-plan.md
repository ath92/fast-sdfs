# Shadows and global illumination — implementation plan

> **Current scope (2026-11-22): simple sun shadows only, implemented and
> opt-in.** See [`sun-shadows-plan.md`](sun-shadows-plan.md) for the active,
> inline visibility-ray plan and its manual validation checklist. This document
> is the later AO/one-bounce GI track and is not the active milestone.

**Status:** future plan, 2026-11-22. No lighting code is in the tree yet.
**Scope:** sun shadows, sky occlusion/ambient occlusion, and one-bounce diffuse
global illumination for the clipmap product path. Multi-bounce path tracing,
specular GI, caustics, and material authoring are out of scope for v1.
**Related:** [`PLAN.md`](../PLAN.md) §8.3 and Phase 10, [`docs/clipmap.md`](clipmap.md),
[`docs/clipmap-static-render-profile.md`](clipmap-static-render-profile.md),
[`WEB_PORTABILITY.md`](../WEB_PORTABILITY.md).

---

## 0. TL;DR

- **Add shadows first, then AO, then one-bounce diffuse GI.** Do not start with
  probes, screen-space GI, or a path tracer. The first visible slice is a
  half-resolution sun shadow at one ray per pixel per frame with temporal
  accumulation.
- **Use the clipmap itself for visibility.** Shadow/AO/GI rays are ordinary
  secondary rays through the existing traversal. This is the only option that
  sees off-screen geometry and keeps working through edits and streaming.
- **Split the current single compute pass into a G-buffer pass and a lighting
  pass.** The trace already writes depth and normal; move shading out so
  secondary passes can consume them. Keep the old inline shade path for
  lighting-off so existing tests and captures do not change.
- **Lighting stays off by default** until the performance and correctness gates
  in this document pass. It is enabled by an explicit config/env/UI switch.
- **The 1080p outdoor baseline is already over the 60 fps budget** (21.2 ms p50
  at `hero_eye`, 17.8 ms at `hero_air`, from the static profile). Full-resolution
  secondary rays at 1080p are not viable. V1 targets **720p**, half/quarter-res
  effects, and temporal accumulation; 1080p needs either the Phase 9 primary
  wins or an internal render-scale/upscale step.
- **Rough shape of the work:** L0 pass split (1 week), L1 reference shadows
  (1 week), L2 interactive shadows (1–2 weeks), L3 AO (1 week), L4 one-bounce
  GI (2 weeks), L5 materials/polish (1–2 weeks). Shadows + AO alone are about
  4–5 weeks; the full plan is about 6–8 weeks for one experienced graphics
  engineer.

**For the current scope, see [`sun-shadows-plan.md`](sun-shadows-plan.md): one
hard visibility ray per hit, inline in the existing trace, no AO/GI. The work
below is the later track.**

---

## 1. Goals, non-goals, definitions

### Goals

- Sun shadows that are anchored to the field hit, do not acne on flat surfaces,
  and do not detach visibly at contact points.
- Sky occlusion (AO) that darkens creases and undersides without haloing.
- One-bounce diffuse GI: color bleeding from nearby lit surfaces and sky bounce,
  accumulated over frames rather than solved per frame.
- Correct behaviour while the world updates: edits, recenters, and streaming
  keep lighting consistent with the published bricks.
- Real-time on the M4 Pro at **720p** for the first tier; 1080p only with a
  measured budget, render scale, or the Phase 9 primary-ray improvements.
- No WGSL feature beyond baseline WebGPU; no new native-only dependency.
- Lighting-off remains bit-identical to today's output, so the existing golden,
  no-holes, streaming, and edit tests remain meaningful.

### Non-goals

- Path tracing, multi-bounce GI, caustics, refraction, volumetric lighting.
- Specular reflections or a PBR material model. V1 is diffuse clay.
- Baking RGB or irradiance into the brick atlas. Edits and a moving sun would
  invalidate it, and it would spend the atlas budget the renderer needs.
- Screen-space SSAO/SSGI as the product path. It cannot see the off-screen
  2 km world and would add a second, divergent visibility path.
- Hardware ray tracing.
- Web performance parity. The shaders must stay portable; web timing is not a
  target.

### Definitions used in this plan

| Term | Meaning here |
|---|---|
| **Sun shadow** | Binary/soft visibility from a hit toward the directional sun, ray-marched through the clipmap. |
| **AO / sky visibility** | Fraction of a cosine-weighted hemisphere around the normal that reaches the sky within a short radius. Drives the ambient/sky term. |
| **One-bounce GI** | For cosine-weighted rays that hit another surface, gather that surface's direct sun + sky radiance and add it to the primary surface. No second bounce. |
| **Reference mode** | Full-resolution, many-sample, no-temporal path used for captures and correctness tests. Not interactive. |

---

## 2. Where the renderer is today

### 2.1 One pass, inline shading

The clipmap render is a single compute dispatch:

- [`ClipmapRenderer::render_inner`](../crates/sdf-gpu/src/clipmap.rs) builds
  `ClipTraceParams`, writes them, and dispatches
  [`clipmap_trace.wgsl`](../crates/sdf-gpu/src/clipmap_trace.wgsl) at output
  resolution (one ray per pixel).
- The same shader traces, shades, applies gamma, and writes the final
  `rgba8unorm` image. `shade(normal)` at
  [`clipmap_trace.wgsl:644`](../crates/sdf-gpu/src/clipmap_trace.wgsl) is a
  constant clay albedo plus a directional Lambert term and a small sky/ambient
  term.
- The G-buffer is already there:
  - `depth_hit` (`rgba32float`): `t`, hit flag, step count, signed distance at
    the hit.
  - `normal_out` (`rgba32float`): hit normal in `xyz`; `w` is free.
  - `counters_out` (`rgba32uint`): traversal diagnostics.
- The output texture is `rgba8unorm`, already bound for display by the app.
- There is no separate lighting pass, no material ID, no previous-view history,
  and no render-scale/upscale path.

Relevant anchors (line numbers as of 2026-11-22):

| Item | Location |
|---|---|
| Trace params / bindings | `crates/sdf-gpu/src/clipmap_trace.wgsl:11`, `:55` |
| Hit record | `crates/sdf-gpu/src/clipmap_trace.wgsl:47` |
| Field sample + normal | `crates/sdf-gpu/src/clipmap_trace.wgsl:160` |
| March / level / range / trace | `crates/sdf-gpu/src/clipmap_trace.wgsl:298`, `:365`, `:540`, `:606` |
| Inline shade / background / gamma | `crates/sdf-gpu/src/clipmap_trace.wgsl:644`, `:652`, `:657` |
| Trace pipeline + layout | `crates/sdf-gpu/src/clipmap.rs:632`, `:665` |
| Trace textures | `crates/sdf-gpu/src/clipmap.rs:991` |
| Render dispatch | `crates/sdf-gpu/src/clipmap.rs:3577`, `:3663` |
| App render settings | `crates/sdf-app/src/main.rs:1914` |
| CPU reference shade | `crates/sdf-core/src/render.rs:269` |

### 2.2 What the G-buffer already gives us

The lighting passes can reconstruct the hit from the existing G-buffer without
adding a world-position texture:

```text
uv      = (pixel + 0.5) / resolution
dir     = normalize(forward + right * ((uv.x * 2 - 1) * tan_half * aspect)
                            + up    * ((1 - uv.y * 2) * tan_half))
p       = eye + dir * depth_hit.r          // focus-relative, like the tracer
n       = normal_out.xyz
voxel_h = normal_out.w                     // new: owning level's voxel size
```

`eye`, `forward`, `right`, `up`, `tan_half`, `aspect`, and `focus` are already
packed in `TraceParams`. `depth_hit.w` carries the field value at the hit, which
is useful for shadow bias.

### 2.3 Performance reality

The primary trace alone misses the 60 fps target outdoors at 1080p. From the
static profile ([`docs/clipmap-static-render-profile.md`](clipmap-static-render-profile.md)):

| View | 1080p p50 / p95 | 720p p50 / p95 |
|---|---:|---:|
| `hero_eye` (ground) | 21.22 / 21.33 ms | 12.56 / 13.98 ms |
| `hero_air` (elevated) | 17.76 / 19.00 ms | 8.87 / 10.15 ms |
| `cave` | 7.60 / 7.65 ms | 3.83 / 5.09 ms |

The 1080p flythrough in [`PERF.md`](../PERF.md) is 10.2 ms p50 after the
streaming-update pass, but the static profile is the honest baseline for a
lighting budget because it measures the trace without mixing in update work.

Consequences:

- At 1080p outdoors there is **no headroom** for full-resolution secondary rays.
  A single full-res shadow ray is roughly another 30–100% of the primary trace
  depending on occlusion.
- At 720p `hero_eye` has roughly 2.7 ms of p95 headroom to 16.7 ms; `hero_air`
  has about 6.5 ms; `cave` has much more. The first interactive target is
  therefore 720p, with effects at half or quarter resolution.
- Temporal accumulation is not a nicety; it is how one or two rays per effect
  pixel become a stable image.

### 2.4 Implications for the design

1. **Do not touch the default path.** Lighting is an optional runtime mode.
2. **Secondary work must be resolution-scaled.** Shadow/AO at ½ resolution and
   GI at ¼ resolution are the starting point. A full-resolution reference mode
   exists for tests and captures only.
3. **Reuse the traversal.** A second visibility structure would duplicate the
   clipmap and diverge from edits/streaming. Secondary rays through the same
   `trace` are the correct primitive.
4. **Plan for temporal.** Reprojection, history validation, jitter, and reset
   rules are part of the design, not an optimization pass.
5. **Measure by pass.** Add GPU spans for shadow/AO/GI/composite before tuning.

---

## 3. Design options

| Option | Cost | Correctness in a 2 km editable world | Off-screen? | Edits/streaming | Verdict |
|---|---|---|---|---|---|
| **A. Screen-space post (SSAO/SSGI/screen-space shadows)** | Low | Screen-space only; thickness/leak artifacts; light-space shadow projection needs extra work | No | Reuses depth only | Fallback or debug aid, not the product path |
| **B. SDF ray-marched secondary rays (recommended)** | Medium | Uses the same field/LOD/edit data as the primary ray; correct off-screen; bias/LOD issues must be handled | Yes | Automatic once buckets publish | **Primary approach** |
| **C. World-space radiance cache / probes** | High | Amortized, off-screen, potentially multi-bounce; needs probe grid, relocation, update scheduling, invalidation | Yes | Needs explicit invalidation | V2/stretch after B |
| **D. Offline path tracer (CPU/teacher)** | Very high | Ground truth for compact scenes | Yes | Not interactive | Test oracle only |

### 3.1 Why not start with screen-space

Screen-space AO and screen-space shadows are cheap and tempting, but this world
is 2 km deep, editable, and already has a complete ray-traced visibility
structure. Screen-space effects miss geometry behind the camera, leak at
silhouettes, and would need a second shadow-projection path. They are useful as
a debug comparison or a weak-GPU fallback, not as the primary implementation.

### 3.2 Why not start with probes

The Brixelizer GI reference uses a two-level radiance/irradiance cache and is a
good long-term model ([`research/notes.md`](../research/notes.md) §1). But a
probe grid adds a large amount of new machinery — probe placement, octahedral
storage, visibility/relocation, temporal update budgets, edit invalidation, and
atlas memory — before the basic shadow/AO ray path has been measured. Build the
secondary-ray path first; probes can then replace or augment the GI gather.

### 3.3 Why not a path tracer

Multi-bounce path tracing is explicitly outside the 60 fps target. One-bounce
diffuse GI is the useful, bounded subset: it captures the dominant color
bleeding and sky bounce at a fraction of the cost.

### 3.4 Decision

**Ray-marched secondary rays through the clipmap, staged:**

1. Shadows (direct sun visibility).
2. Sky occlusion/AO.
3. One-bounce diffuse GI.
4. Optional probes / multi-bounce later.

The reference mode uses the same traversal with many samples and no temporal
filter, so it is a like-for-like correctness oracle rather than a different
algorithm.

---

## 4. Target pipeline

### 4.1 Frame graph

```text
                       full resolution
  ┌──────────────────────────────────────────────────────────┐
  │ Trace (G-buffer)                                         │
  │  depth_hit, normal_out, counters; output only when      │
  │  lighting is off (legacy path)                           │
  └──────────────────────┬───────────────────────────────────┘
                         │ depth + normal + voxel_h
                         ▼
  ┌──────────────────────────────────────────────────────────┐
  │ G-buffer downsample (effect resolution)                  │
  │  half depth (t, hit, voxel_h), half normal               │
  └───────┬───────────────────────────────┬──────────────────┘
          │                               │
          ▼                               ▼
  ┌───────────────┐               ┌───────────────┐
  │ Shadow pass   │               │ AO pass       │
  │ 1 sun ray     │               │ N hemisphere  │
  │ + history     │               │ rays + history│
  └───────┬───────┘               └───────┬───────┘
          │                               │
          │         ┌───────────────┐     │
          └────────▶│ GI pass       │◀────┘
                    │ 1 bounce ray  │
                    │ + history     │
                    └───────┬───────┘
                            │ shadow / ao / gi (+ histories)
                            ▼
  ┌──────────────────────────────────────────────────────────┐
  │ Composite / lighting (full resolution)                   │
  │  direct sun + sky * AO + bounce; bilateral upsample;     │
  │  tone map; debug views; write output                     │
  └──────────────────────────────────────────────────────────┘
```

### 4.2 Pass table

Resolution: `effect_w = ceil(width / scale)`, `effect_h = ceil(height / scale)`.
Defaults: `scale = 2` for shadow and AO; GI may use `scale = 4` (reads the
half-res G-buffer) once measured. Budgets are targets, not claims.

| Pass | Dispatch | Reads | Writes | Format | Budget @1080p |
|---|---|---|---|---|---:|
| Trace | `ceil(w/8) × ceil(h/8)` | clipmap, params | `depth_hit`, `normal_out`, counters; `output` iff lighting off | existing | existing |
| Downsample | `ceil(ew/8) × ceil(eh/8)` | full depth/normal | half depth `(t, hit, d, voxel_h)`, half normal | `rgba32float` | <0.2 ms |
| Shadow | effect res | half G-buffer, clipmap, history, light params | shadow current | `rgba32float` (r = visibility, g = depth, b/a spare) | 1.5–3 ms |
| AO | effect res | half G-buffer, clipmap, history, light params | AO current | `rgba32float` (r = visibility) | 1–2.5 ms |
| GI | effect res or ¼ | half G-buffer, clipmap, history, light params | GI current | `rgba32float` (rgb = incoming radiance) | 0.5–2 ms |
| Composite | `ceil(w/8) × ceil(h/8)` | full G-buffer, effect currents, light params | `output` | `rgba8unorm` | 0.5–1 ms |

The shadow/AO/GI passes read their previous frame's texture as a sampled texture
and write the current texture with `texture_storage_2d<..., write>`. The two
textures swap after submission; no copy is needed.

### 4.3 Trace pass changes

- Keep the traversal and hit logic exactly as they are.
- Add `voxel_h` to `Hit` and a `voxel` output. The regular path sets it from
  `desc.cell.y`; `trace_detail` already builds a descriptor with
  `cell.y = detail_brick / 7`, so the detail path works without a new branch.
- Store `normal_out.w = voxel_h * hit_flag`.
- Add a `lighting_enabled` flag to `TraceParams` (use the unused
  `step_scale.w`). When false, behave exactly as today and write the final
  output. When true, write only the G-buffer and skip the legacy output write;
  the composite pass owns `output`.
- Do **not** add a fifth storage texture to the trace pass. The baseline limit
  is four storage textures per shader stage, and the trace already uses four
  (`output`, `depth`, `normal`, `counters`). Material IDs, when they arrive, go
  into `normal_out.w` (or replace `depth_hit.w` if the SDF-at-hit debug view is
  retired).

### 4.4 G-buffer downsample

- For each effect pixel, load the 2×2 full-resolution block.
- Choose the sample with the smallest positive `t` (the nearest surface) and
  copy its normal, `d` (field value), and `voxel_h`. This avoids blending
  foreground and background normals at silhouettes.
- If no sample hits, write hit = 0 and let the lighting passes early-out.
- At ¼ GI resolution, the pass can read the half-res texture and do the same
  2×2 selection, or read a 4×4 full-res block; measure which is cheaper.

### 4.5 Shadow pass

Per effect pixel with a hit:

1. Reconstruct `p`, `n`, `voxel_h`, and the field value `d` from the half-res
   G-buffer.
2. If `dot(n, sun) <= 0`, store 0 (backfacing to the sun; no ray).
3. If the hit is on a coarse level, or its distance from the camera exceeds
   the shadow fade distance, fade toward visibility 1 (see §7). This is both a
   quality and a cost control.
4. Bias the origin: `origin = p + n * bias`, where
   `bias = max(0.25 * voxel_h, -d + 0.1 * voxel_h, 1e-3)` (details in §7).
5. Choose a direction in the sun cone (hard if `softness == 0`; otherwise jitter
   within the disk using a per-pixel/per-frame low-discrepancy sample).
6. `visible = !occluded(origin, dir, shadow_max_distance)`.
7. Temporal-reproject and blend with the history; write the accumulated
   visibility and the current linear depth in `g` for the next frame's
   validation.

One ray per pixel per frame is the default. At ½ resolution this is ¼ of the
primary ray count; temporal accumulation supplies the soft-shadow samples.
A full-resolution, 8–16-ray reference mode exists for captures and tests.

### 4.6 AO pass

Per effect pixel with a hit:

1. Build a tangent basis around `n`.
2. For `i` in `0..ao_rays` (default 2):
   - Cosine-sample a direction in the hemisphere.
   - `occluded(p + n * bias, dir, ao_distance)`.
3. `ao = escaped / ao_rays`.
4. Temporal-reproject and accumulate.

The AO radius is short (default 1.5 m) because this is contact/crease shading,
not long-range sky occlusion. It is the cheapest way to get the "grounded"
look. A separate bent-normal output is optional; v1 uses the geometric normal.

### 4.7 GI pass

Per effect pixel with a hit (often ¼ resolution):

1. Build a tangent basis around `n`.
2. For `i` in `0..gi_rays` (default 1):
   - Cosine-sample a direction.
   - `hit = trace_bounded(p + n * bias, dir, gi_distance)`.
   - If it hits a surface:
     - Read the secondary normal and `voxel_h`.
     - Approximate that surface's outgoing radiance as
       `albedo * (sun_color / π * max(dot(n2, sun), 0) + sky_ambient(n2))`.
       V1 deliberately does **not** cast a second shadow ray from the secondary
       hit and does not apply AO at that hit; those are known approximations,
       not hidden correctness claims.
   - If it misses, add nothing (sky is handled by the AO/sky term, so the two
     terms do not double-count).
3. Average the hit radiance, temporal-reproject, and accumulate.

GI is the noisiest pass because one ray per pixel is a poor estimator. Temporal
accumulation plus the composite's bilateral upsample is the intended answer.
The reference mode uses 8–32 rays and no temporal filter for comparisons.

**Combined AO+GI option.** Once both passes are stable, they can share one
hemisphere dispatch: a miss contributes to AO visibility, a hit contributes to
GI radiance, and the ray count is `max(ao_rays, gi_rays)`. That removes a
dispatch and gives GI more samples, at the cost of using the longer GI distance
for AO. Measure before merging; keep the separate passes as the reference and
fallback.

### 4.8 Composite / lighting pass

Per full-resolution pixel:

1. Reconstruct `p`, `n`, `voxel_h`; if the pixel missed, write the sky
   background and return.
2. Upsample shadow/AO/GI with a depth/normal-guided bilateral filter.
3. Compute the linear radiance:
   ```text
   direct = albedo/π * sun_color * max(dot(n, sun), 0) * shadow
   sky    = albedo * sky_ambient(n) * ao
   bounce = albedo * gi
   color  = direct + sky + bounce
   ```
4. Apply exposure and tone mapping, then gamma, and write `output`.
5. Debug views bypass the lighting math and display the selected buffer
   (shadow, AO, GI, direct-only, history rejection).

When a pass is disabled by the selected tier, the composite uses the neutral
value: `shadow = 1` when shadows are off, `ao = 1` when AO is off, and
`gi = 0` when GI is off. That keeps the tiers additive and makes the lighting
math independent of which passes ran this frame.

When lighting is off, the composite pass is skipped entirely and the trace
writes the old image. This keeps the default frame exactly as it is today; the
composite path only exists for lighting-on modes.

### 4.9 Frame ordering and submission

- One command encoder, one submit per rendered frame.
- Order: trace → downsample → shadow → AO → GI → composite.
- `queue.write_buffer` for uniforms before the encoder; swap history indices
  and update the previous-view state after submission.
- Add `GpuSpanKind::Shadow`, `Ao`, `Gi`, and `Composite` so the existing
  `SDF_GPU_TIMESTAMPS` path reports each pass. Increase the query budget if
  necessary (currently 192 timestamps per frame; four new span pairs fit).

---

## 5. Shader structure and bindings

### 5.1 Split the shader into common, trace, and light modules

The primary shader is 747 lines and lighting needs the traversal but not the
primary outputs. Split it:

| File | Contents |
|---|---|
| `clipmap_trace_common.wgsl` | structs, constants, traversal bindings (group 0), `intersect_aabb`, `sample_brick`, `sample_normal_brick`, `march_brick`, `trace_level`, `trace_detail`, `trace_range`, `trace_bounded`, `occluded` |
| `clipmap_trace.wgsl` | group 1 primary outputs, debug functions, `shade`/`background` for the legacy path, `main` |
| `clipmap_light.wgsl` | group 1 lighting resources, `lighting` entry, `shadow`/`ao`/`gi` entries, sampling helpers, `composite` |

The modules are concatenated at pipeline creation, matching the existing bake
shader pattern:

```rust
let trace_source = format!(
    "{}\n{}",
    include_str!("clipmap_trace_common.wgsl"),
    include_str!("clipmap_trace.wgsl")
);
let light_source = format!(
    "{}\n{}",
    include_str!("clipmap_trace_common.wgsl"),
    include_str!("clipmap_light.wgsl")
);
```

### 5.2 Bind group layout

Split the current group 0 into two groups so the lighting passes do not have to
bind the primary output textures:

- **Group 0 — traversal (shared):** `TraceParams`, `LevelDesc` array,
  `brick_maps`, `atlas`, `BrickMeta` array, `occupancy`, `detail_tree`,
  `detail_maps`, `normal_atlas`.
- **Group 1 — trace outputs (trace only):** `output`, `depth_hit`,
  `normal_out`, `counters_out`, `brick_updates`.
- **Group 1 — lighting resources (light only):** `LightParams` uniform,
  sampled half/full G-buffer, sampled history textures, storage current effect
  textures, debug parameters.

The trace bind group and the lighting bind group share the same traversal bind
group. This keeps `maxStorageTexturesPerShaderStage` at four or fewer per pass
and avoids read-only storage texture support assumptions.

`measure_trace_work` currently builds a diagnostic pipeline with only group 0.
It must be updated to use both trace layouts.

### 5.3 `TraceParams` changes

Keep the existing layout; use the unused `step_scale.w` for
`lighting_enabled` (0 = legacy, 1 = G-buffer only). Do not grow the struct for
lighting-specific values; those live in `LightParams`.

Add to `Hit`:

```wgsl
voxel: f32,   // desc.cell.y at the hit, for bias and LOD policy
```

### 5.4 Traversal API for secondary rays

Add two wrappers in the common module:

```wgsl
// Existing nearest-hit logic, but bounded by tmax instead of params.misc.w.
fn trace_bounded(ro: vec3<f32>, rd: vec3<f32>, tmax: f32,
                 counters: ptr<function, vec4<u32>>) -> Hit

// Any-hit test with no normal reconstruction. This is the shadow/AO workhorse.
fn occluded(ro: vec3<f32>, rd: vec3<f32>, tmax: f32,
            counters: ptr<function, vec4<u32>>) -> bool
```

`trace()` becomes `trace_bounded(ro, rd, params.misc.w, counters)` so the
primary path is unchanged. `trace_range` already takes `hi`; propagate `tmax`
through it and through the detail loop. Start with `occluded` implemented as a
bounded trace and early-out; if it profiles hot, add a no-normal, no-grazing-scan
march variant that returns on the first crossing and document the resulting
thin-feature limit.

### 5.5 Lighting uniforms

`LightParams` (a single uniform buffer, rewritten each frame) should carry:

```text
sun_dir_time        vec4<f32>   // xyz world dir, w frame index
sun_color           vec4<f32>   // rgb * intensity, w exposure
albedo              vec4<f32>   // rgb clay/material albedo, w unused
sky_zenith          vec4<f32>
sky_horizon         vec4<f32>
screen              vec4<f32>   // width, height, 1/width, 1/height
effect              vec4<f32>   // effect width, height, scale, gi_scale
camera              vec4<f32>   // tan_half, aspect, shadow_softness, shadow_max
prev_eye            vec4<f32>   // focus-relative to prev_focus
prev_forward        vec4<f32>
prev_right          vec4<f32>
prev_up             vec4<f32>
prev_focus          vec4<f32>
prev_camera         vec4<f32>   // prev tan_half, prev aspect, history weight, valid
misc                vec4<f32>   // ao_distance, gi_distance, ao_rays, gi_rays
```

Fit within the 64 KiB uniform limit easily. Keep the CPU and GPU structs
`#[repr(C)]` with explicit padding.

### 5.6 G-buffer texture usage

`create_gbuffer_texture` currently creates `Rgba32Float` with
`STORAGE_BINDING | COPY_SRC`. Add `TEXTURE_BINDING` so the lighting passes can
`textureLoad` the depth/normal channels. This is a sampled read of an
unfilterable format; use `textureLoad`, not `textureSample`, and declare the
bind-group entry as `TextureSampleType::Float { filterable: false }`. A
filterable layout will fail pipeline validation for `Rgba32Float`.

### 5.7 Rust-side API

Avoid changing `ClipmapRenderConfig`: 26 call sites construct it field-by-field,
and adding a field would touch all of them for no benefit. `RenderSettings` is
built in roughly 50 places across tests and examples for the same reason; keep lighting
out of it. Instead:

```rust
pub struct LightingConfig { /* Copy; see §6.1 */ }

impl ClipmapRenderer {
    /// Allocate/replace the lighting resources. Call after `new`, before `render`.
    pub fn set_lighting(&mut self, config: LightingConfig) -> Result<(), String>;
    pub fn clear_lighting(&mut self);
    pub fn lighting_config(&self) -> Option<&LightingConfig>;
    /// Drop temporal history (tests, captures, scene teleports).
    pub fn reset_lighting_history(&mut self);
}
```

- Validate the config (effect scales are 2 or 4, ray counts are non-zero,
  colors/exposure are finite) and return a clear error instead of creating a
  broken pipeline.
- Compile the lighting pipelines once in `set_lighting`; rebuild only if the
  effect resolution changes.
- Allocate effect/history textures lazily so lighting-off renderers keep their
  current memory footprint.
- `render(&self)` keeps its signature. Temporal state lives in a
  `Mutex<LightingState>` (single render thread; the lock is uncontended) or in
  atomics plus a small mutex for the previous view.
- `set_lighting` is a no-op if the config is unchanged.

### 5.8 Debug views

Add to `DebugView` at the end (preserve existing discriminants):

| View | Value | Meaning |
|---|---:|---|
| `Shadow` | 8 | Accumulated sun visibility |
| `Ao` | 9 | Accumulated sky visibility |
| `Gi` | 10 | Accumulated one-bounce radiance (tonemapped) |
| `Direct` | 11 | Direct sun only, no AO/GI |

`DebugView::ALL` grows to 12. The app menu and CLI usage pick them up
automatically; non-clipmap shaders should map unknown debug values to the shaded
view so teacher/dense/brickmap do not produce garbage.

### 5.9 GPU spans and stats

- Extend `GpuSpanKind` with `Shadow`, `Ao`, `Gi`, `Composite`; update `label`
  and `level`.
- Add a `LightingStats` block to `ClipmapStats`:
  - quality, effect resolution, effect bytes;
  - temporal frame count and history-valid flag;
  - secondary-ray counts if atomics are added.
- The HUD can show a single line: `lighting: shadows 1/2 · ao 2 · gi 1/4`.

### 5.10 App / environment switches

Library default: lighting off.

```text
SDF_LIGHTING=off|shadows|ao|gi|reference
SDF_LIGHTING_SCALE=2          # 2 = half, 4 = quarter (shadow/AO)
SDF_GI_SCALE=4                # 4 = quarter; GI gather
SDF_SHADOW_SOFTNESS=0.01      # radians; 0 = hard
SDF_SHADOW_MAX=200            # metres
SDF_AO_RAYS=2
SDF_AO_DISTANCE=1.5
SDF_GI_RAYS=1
SDF_GI_DISTANCE=15
SDF_LIGHTING_TEMPORAL=1
```

The viewer reads these once at startup and adds a Lighting section with a
quality combo and the softness/ray controls. Rebuilding the renderer (output
size, backend, scene) must re-apply the current `LightingConfig`.

---

## 6. Lighting model and math

### 6.1 `LightingConfig`

Suggested fields (all `Copy`):

```rust
pub struct LightingConfig {
    pub quality: LightingQuality,      // Off, Shadows, Ao, Gi, Reference
    pub sun_direction: Vec3,           // world-space, normalized
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub albedo: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub exposure: f32,
    pub shadow_softness: f32,          // radians
    pub shadow_max_distance: f32,
    pub coarse_fade_h: f32,             // fade effects above this voxel size
    pub effect_scale: u32,             // 2 or 4; shadow/AO
    pub gi_scale: u32,                 // 4 by default; GI
    pub ao_rays: u32,
    pub ao_distance: f32,
    pub gi_rays: u32,
    pub gi_distance: f32,
    pub temporal: bool,
}
```

Defaults must reproduce the current look when `quality == Off`. Keep the sun
direction and clay albedo identical to today's
`Vec3::new(-0.35, 0.8, 0.45)` / `(0.78, 0.73, 0.64)` so the first lighting-on
capture is comparable.

### 6.2 Sky and sun

Use one sky function for the background, the AO term, and GI rays:

```text
sky_radiance(dir)  = mix(sky_horizon, sky_zenith, 0.5 + 0.5 * dir.y)
sky_ambient(n)     = mix(sky_horizon, sky_zenith, 0.5 + 0.5 * n.y)
```

`sky_radiance` is the radiance seen along a direction (background and GI
misses). `sky_ambient` is the cosine-weighted average sky radiance over the
hemisphere, i.e. irradiance / π, so the Lambertian sky term is
`albedo * sky_ambient(n)` with no extra factor. The current background uses a
very dark lower sky (`(0.03, 0.04, 0.07)` to `(0.30, 0.40, 0.55)`). Keep those
values as the default horizon/zenith, then calibrate the sun/sky split so the
lighting-off and lighting-on images are close in overall exposure.

Set `TraceParams.light` (used by the existing brick-update debug view) and
`LightParams.sun_dir` from the same `LightingConfig`, so debug and lighting
cannot drift. Direct sun is a directional light. A physical sun disk is about 0.5° across;
`shadow_softness = 0.01` rad is a good default. A hard shadow is
`softness = 0`.

### 6.3 Direct, ambient, and bounce

With `a` the albedo, `S` the sun radiance, `L` the direction toward the sun,
`V` the accumulated sun visibility, `A` the accumulated sky visibility, and
`G` the average incoming radiance from surface hits:

```text
direct = a / π * S * max(dot(n, L), 0) * V
sky    = a * sky_ambient(n) * A
bounce = a * G
color  = direct + sky + bounce
```

Calibrate `S` and the sky colors so `direct + sky` roughly matches the current
`base * (0.18 + 0.82 * ndl) + ambient + sky * 0.35`. The exact match is not
required, but a large exposure jump makes A/B captures useless.

### 6.4 Cosine-weighted sampling

For AO and GI, sample the cosine-weighted hemisphere with a low-discrepancy
pair:

```wgsl
let u = fract(radical_inverse_2(i) + hash(pixel, frame));
let v = fract(radical_inverse_3(i) + hash(pixel, frame));
let r = sqrt(u);
let phi = 2π * v;
dir = normalize(tangent * r * cos(phi) + bitangent * r * sin(phi) + n * sqrt(1 - u));
```

A simple hash (e.g., PCG) of `(pixel.x, pixel.y, frame, pass_id)` is enough.
Do not use a global RNG; determinism matters for tests and captures.

### 6.5 Soft sun shadows

For a soft shadow, sample the sun disk:

```wgsl
let r = sqrt(rand());
let phi = 2π * rand();
let offset = tan(softness) * (t1 * r * cos(phi) + t2 * r * sin(phi));
let dir = normalize(sun_dir + offset);
```

With one ray per frame and temporal accumulation, the penumbra converges.
Without temporal accumulation this is noisy; the reference mode uses many rays.

### 6.6 Tone mapping

Compute lighting in linear radiance, then:

```text
color = 1 - exp(-color * exposure)      // or an ACES fit
color = pow(max(color, 0), 1/2.2)
```

Match the existing gamma 2.2 output. If the first lighting-on captures look
flat, add a small contrast/saturation step in the composite, not in the
individual passes.

### 6.7 Materials

V1 uses a single clay albedo. Do not add per-edit materials until shadows/AO
are stable. When materials arrive:

- Add a `material` field to `Edit`/`EditList` (authoring side).
- Resolve the material at the hit from the closest edit / slot; do not bake RGB
  into the atlas.
- Store a material ID in `normal_out.w` if it can be packed with `voxel_h`, or
  add a small palette lookup and a dedicated G-buffer channel by splitting the
  trace into two output groups.
- Use the same albedo for the secondary hit in GI so color bleeding is
  meaningful.

Per-edit materials are a separate milestone (L5) and should not block L2/L3.

---

## 7. Bias, LOD, and coordinate hazards

### 7.1 Level geometry and shadow quality

Cells grow quickly with level ([`docs/clipmap.md`](clipmap.md) §1):

| Level | Cell | Brick |
|---:|---:|---:|
| 0 | 3.6 cm | 25 cm |
| 1 | 7.1 cm | 50 cm |
| 2 | 14.3 cm | 1 m |
| 3 | 28.6 cm | 2 m |
| 4 | 57 cm | 4 m |
| 5 | 1.14 m | 8 m |
| 6 | 2.29 m | 16 m |
| 7 | 4.57 m | 32 m |
| 8 | 9.14 m | 64 m |

A shadow ray from a level-4 hit is already biased by tens of centimetres; from
level 7 it is metres. Coarse-level shadows are not trustworthy at contact
scale. The policy:

- **Bias by the hit voxel size, not a global constant:**
  `bias = max(0.25 * voxel_h, -d + 0.1 * voxel_h, 1e-3)`, where `d` is the field
  value at the hit (negative means the hit is slightly inside).
- **Slope-scale it:** increase the bias as `dot(n, sun)` approaches zero, e.g.
  multiply by `1 + 2 * (1 - clamp(dot(n, sun), 0, 1))`. Grazing surfaces need
  more separation.
- **Fade shadows on coarse levels.** For `voxel_h > coarse_fade_h` (start
  with 1 m), blend visibility toward 1. Far shadows are subpixel and a wrong
  coarse shadow is worse than no shadow. The same cutoff fades AO and GI.
- **Fade with camera distance.** Beyond a fade distance (start with 200 m),
  blend visibility toward 1; the shadow ray itself is also capped at
  `shadow_max_distance`. This is both a quality and a cost decision.
- **Detail patches** use `voxel_h = detail_brick / 7`; they are fine geometry
  and should keep sharp shadows. The `Hit.voxel` field makes this automatic.
- **AO and GI follow the same coarse-level policy.** Fade/skip AO where
  `voxel_h` is too large to resolve a crease; GI can still use distant coarse
  geometry for broad bounce, but one ray at that scale is not worth its cost.
  The cutoff is a config field, not a hidden constant.

### 7.2 Self-shadow acne

The main failure mode. Test it explicitly on a flat ground box:

- Shadow ray starts at `p + n * bias`; if it immediately hits, the bias is too
  small.
- On a plane at grazing sun angles, the penumbra/terminator needs more bias.
- A binary shadow with a hard terminator can show stair-steps at the field's
  resolution; soft shadows or a small `NdotL` fade hides it.
- Do not use the primary `epsilon` (1e-3) as a shadow bias; it is far smaller
  than the voxel size at coarse levels.

### 7.3 Peter-panning

Too much bias detaches contact shadows. The trade-off is level-dependent:
small bias at level 0, larger at coarse levels where the shadow is faded
anyway. The acceptance test checks both acne and contact detachment on the
same scene.

### 7.4 Thin features

Thin shells and railings can be missed by a single shadow ray and by the
coverage scan. This is the same field-resolution limitation as the primary
renderer (see `docs/clipmap.md` §8). Do not add a special shadow traversal in
v1; document that shadows inherit the thin-feature limits. If a thin feature
matters, the fix is finer geometry/detail patches, not a different shadow
algorithm.

### 7.5 Coordinate frames

- All level origins and the camera are **focus-relative**; `Hit.p` is
  focus-relative. Secondary rays use the same frame.
- `trace_detail` subtracts `params.focus` from world-space node bounds; do not
  subtract it again in the lighting pass.
- Sun direction and sky direction are translation-invariant; they need no focus
  adjustment.
- History reprojection must convert back to world with the **current** focus
  and then to the previous camera frame with the **previous** focus:

  ```text
  world      = p + focus
  prev_local = world - prev_focus - prev_eye
  z          = dot(prev_local, prev_forward)
  uv_prev    = ...
  ```

  Never reproject focus-relative coordinates directly across a recenter.

### 7.6 Precision

At ±2 km, f32 has roughly sub-millimetre resolution near the focus. The offset
and history depth tests should use relative tolerances, not absolute world
epsilons. `bias` is in the hit's local scale; keep it f32.

### 7.7 Edits and streaming

- Lighting sees only published bricks, consistent with the primary image.
- Any revision publication invalidates history (see §8.4). V1 uses a global
  reset; a later refinement can invalidate only the projected dirty AABBs.
- Recentering changes level ownership near the focus. Reprojection uses the
  previous focus, so ordinary recenters do not need a reset; depth/normal
  validation catches ownership changes. A teleport of many bricks resets
  history to avoid level-transition ghosts.
- Continuous animation publishes a revision nearly every frame. Temporal GI
  cannot converge there; use a higher ray count, a stronger spatial filter, or
  disable GI for animated scenes. Document the trade-off.

---

## 8. Temporal accumulation and denoise

### 8.1 Why temporal

At ½ resolution and one shadow ray per pixel, a soft sun disk is undersampled.
At ¼ resolution and one GI ray, a single frame is very noisy. Temporal
reprojection turns 1 spp/frame into an effective 10–30 spp after a short
convergence period, and it is the only way to fit the budget.

This is lighting history, not TAA. If TAA is added later, share the
reprojection math but keep the lighting and color histories separate; their
rejection rules and reset triggers differ.

### 8.2 Reprojection

For each effect pixel, reconstruct the current hit position `p` and project it
into the previous camera:

```text
world      = p + focus
prev_local = world - prev_focus - prev_eye
z          = dot(prev_local, prev_forward)
if z <= 0: reject
ndc.x      = dot(prev_local, prev_right) / (z * prev_tan * prev_aspect)
ndc.y      = dot(prev_local, prev_up)    / (z * prev_tan)
uv_prev    = (ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)
```

Load the history at `uv_prev` with `textureLoad` plus manual bilinear
filtering (`Rgba32Float` is unfilterable); reject if outside `[0, 1]`.

### 8.3 History validation and blending

- Store the current linear depth `z_cur` in the history's spare channel.
- Reject if `abs(z_cur - z_hist) > 0.1 * z_cur + bias_floor`.
- Depth-only validation is a known limitation at overlapping silhouettes;
  add a packed normal history if ghosts survive the depth test.
- Reject if the frame is the first after `set_lighting`, a revision change, or a
  large focus shift.
- Blend:
  ```text
  alpha = history_valid ? history_weight : 0
  current = mix(sample, history, alpha)
  ```
  Start with `history_weight = 0.9` for shadow/AO and `0.95` for GI when the
  camera is still, dropping to `0.8` when it moves. A per-pixel sample count can
  ramp `alpha` from 0 to the steady value over the first few frames.
- For binary shadow history, clamp to `[0, 1]`. For AO, clamp to `[0, 1]`. For
  GI, clamp to non-negative and to a generous upper bound to prevent fireflies
  from accumulating.

### 8.4 Reset triggers

| Trigger | Action |
|---|---|
| First lighting frame | history invalid |
| Revision number changes (edit publication) | history invalid for one frame |
| Focus teleport (many bricks) | history invalid; ordinary recenters reproject and validate depth |
| Output resolution / effect scale change | reallocate textures, history invalid |
| Camera cut / scene rebuild | new renderer, history invalid |
| Lighting quality changes | effect buffers may persist; set invalid |
| Sun direction/color changes | radiance history is stale; set invalid |
| Albedo/material changes (L5) | secondary-hit radiance changed; set invalid |

A global reset on an edit is a one-frame noise flash. Acceptable for v1; a
dirty-AABB projected scissor is the follow-up.

### 8.5 Jitter and sampling patterns

- Shadow: concentric disk sample in the sun cone; rotate the pattern per frame.
- AO/GI: cosine hemisphere with a per-pixel/per-frame hash; alternate the
  hemisphere sequence each frame.
- Use a deterministic hash so headless captures and tests reproduce.
- Do not use `fract(sin(dot(...)))`; use a small integer PCG/xxhash-style
  function.

### 8.6 Spatial filter / upsample

The composite performs a bilateral upsample from the effect resolution:

```text
w_i = bilinear_weight_i
    * exp(-abs(z_i - z_center) / depth_scale)
    * pow(max(dot(n_i, n_center), 0), normal_power)
```

For shadow, a small blur is acceptable. For AO/GI, use a 3×3 effect-space
gather at high quality and a 2×2 bilinear gather at low quality. If GI is at
¼ resolution and the upscale looks blocky, add a separate joint-bilateral
filter pass before composite; measure before adding it.

### 8.7 Headless convergence

Examples and captures must render N frames before reading back (e.g., 64 for a
still). The `clipmap_lighting` example should expose `SDF_LIGHTING_FRAMES` and
default to a converged count for captures and a small count for timing. Tests
that compare images must reset temporal state explicitly. The viewer also has
to stay in its continuous/live redraw mode while temporal accumulation is
active; on-demand mode should either accumulate a fixed number of frames or
accept a noisier still.

---

## 9. Performance budgets and quality tiers

### 9.1 Cost model

At 1080p there are 2.07 M primary rays. At ½ effect resolution there are 518 K
effect pixels; at ¼ there are 130 K. A secondary ray is usually cheaper than a
primary ray because it can early-out on the first hit and skips normal
reconstruction for shadows, but it traverses the same levels.

Rough planning numbers (to be replaced by measurements):

| Work | Rays @1080p | Est. add |
|---|---:|---:|
| Shadow, 1 ray @ ½ res, backfaces and far pixels skipped | ~0.3–0.5 M | 2–3 ms |
| AO, 2 rays @ ½ res, short distance | ~1 M | 2–3 ms |
| GI, 1 ray @ ¼ res | ~0.13 M | 0.5–1.5 ms |
| Downsample + composite | — | 0.5–1 ms |
| **Shadows + AO + GI** | — | **~5–8 ms** |

At 720p the same tiers cover roughly 40% of the pixels, so expect
**~1.5–3 ms** for the full set. That is consistent with the 720p `hero_eye`
headroom (2.7 ms p95), though it is tight; shadow-only or AO-only tiers exist
precisely for this.

### 9.2 Quality tiers

| Tier | Shadow | AO | GI | Notes |
|---|---|---|---|---|
| **Off** (default) | — | — | — | Current inline shade; bit-identical output |
| **Shadows** | 1/2 res, 1 ray, soft | — | — | Cheapest visible win; first slice |
| **AO** | 1/2 res, 1 ray | 1/2 res, 2 rays | — | Grounded contact shading |
| **GI** | 1/2 res, 1 ray | 1/2 res, 2 rays | 1/4 res, 1 ray | One-bounce color bleed |
| **Reference** | full res, 8–16 rays | full res, 32–64 rays | 1/2 res, 8–32 rays | Captures/tests only |

Tiers are additive. A later adaptive mode can drop GI → AO → shadows when the
frame budget is exceeded; do not build that before the basic tiers are stable.

### 9.3 Acceptance targets

These are gates, not claims:

- **Lighting off:** existing tests pass unchanged; output matches today's image
  exactly (or within 1 LSB if the composite path is ever used for off).
- **720p, tier GI, `hero_eye`:** p50 ≤ 16.7 ms, p95 ≤ 20 ms on the M4 Pro.
  If this cannot be met, the default tier at 720p is Shadows or AO and the
  result is documented.
- **1080p:** report p50/p95 for each tier. The default interactive tier at
  1080p must stay within the same 16.7/20 ms budget; if it does not, require
  an internal render scale (e.g., 0.75–0.85) or leave lighting opt-in.
- **Per-pass:** shadow + AO + GI compute ≤ 4 ms at 720p; ≤ 8 ms at 1080p.
- **Memory:** ≤ +64 MB for effect/history textures at 1080p.
- **No frame-time spike on first lighting frame:** pipeline creation should
  happen at build/config time, not on the first render.

### 9.4 Render scale

If 1080p lighting is required before the Phase 9 primary improvements land, add
an internal render scale:

- Render the trace/G-buffer at `ceil(display * scale)`.
- Composite/upscale to the display size with a cheap depth-aware or
  edge-aware filter.
- The app already rebuilds on output-size changes; a scale selector fits the
  same path.
- This is a separate feature from lighting, but it is the likely enabler for
  1080p + GI. Do not silently reduce resolution; expose it in the HUD/UI.

### 9.5 Measurement plan

Extend the existing profiling:

- `GpuSpanKind` per pass; `SDF_GPU_TIMESTAMPS=1`.
- A new `clipmap_lighting` example: poses (`hero_eye`, `hero_air`, `cave`),
  resolutions (720p/1080p), tiers, 12 warm-up / 72 measured frames, JSON with
  p50/p95/p99, per-pass spans, effect resolution, history validity, and memory.
- Optional atomics counters for shadow/AO/GI rays and hits, read back only in
  the example.
- Store a baseline JSON in `harness/perf/` once stable; use a `--check` mode
  with generous tolerances rather than a hard CI performance gate.

---

## 10. Testing and verification

The existing gates are [`ci/gate.sh`](../ci/gate.sh) (CPU, no GPU) and
[`ci/metal_verify.sh`](../ci/metal_verify.sh) (Metal). Name GPU lighting tests
`gpu_*` so the CPU gate skips them, and add the important ones to
`metal_verify.sh` at low resolution.

### 10.1 CPU reference oracle

Implement the lighting math and a CPU reference in `sdf-core`:

- `LightingConfig` and the sky/sun functions, shared with the GPU by
  construction (the shader duplicates the constants; a test can pin the
  numeric defaults).
- A reference renderer that, for compact golden scenes, traces the exact tape
  for primary and secondary rays. Reuse `trace_ray` (with a bounded max distance for shadow/AO
  rays) and a deterministic cosine/cone sampler.
- A low-resolution reference path is slow but acceptable for 160×90 or
  320×180 tests.

### 10.2 Analytic tests

Build a dedicated test scene (not a golden scene): a large ground box with a
sphere above it.

- **Shadow:** analytically compute whether the primary ground hit is occluded
  by the sphere for a fixed sun direction; compare the GPU shadow mask. Ignore
  pixels near the silhouette/terminator and grazing angles.
- **AO:** on the open top of the ground box, visibility should be ~1.0; in a
  concave corner formed by two boxes, it should be < 1.0.
- **Self-shadow:** a flat ground plane under a sun must have no acne; inspect
  the shadow mask variance on a region that should be uniformly lit.
- **Contact:** a sphere resting on the ground should have a shadow that meets
  the contact point within the bias tolerance.

### 10.3 GPU parity tests

- **Shadow vs CPU oracle:** at 320×180, compare the reference (full-res,
  multi-ray) shadow mask and the interactive (½-res, temporal) mask after
  convergence. Expect high agreement away from silhouettes; report disagreement
  percentage and do not fail on lossy-field boundary pixels.
- **AO vs CPU hemisphere:** a flat box top and a corner; compare converged AO
  to a 1024-sample CPU reference. Tolerance ~0.05 in the corner, ~0.02 on the
  open plane.
- **GI vs CPU one-bounce:** at 160×90, compare converged GPU GI to a CPU
  one-bounce reference on a simple lit scene. Expect a broad match; exact
  numbers are not meaningful because the clipmap is lossy.
- **Energy/furnace:** under a uniform white sky with no sun, an open flat
  surface should return approximately the sky radiance within sampling/bias
  tolerance, and no pixel should exceed it by more than the filter tolerance.
  This catches sky double-counting and runaway history.

### 10.4 Temporal and robustness tests

- **Static stability:** render 64 frames at a fixed camera; frame 64 vs frame
  32 mean absolute difference below a threshold; no NaNs/infs.
- **Disocclusion:** render pose A, then pose B for 32 frames; compare to a
  fresh 32-frame render at B. No persistent ghost of A.
- **Edit invalidation:** publish an edit, then compare after N frames to a
  fresh renderer at the same revision. A one-frame flash is allowed; a
  persistent ghost is a failure.
- **Determinism:** same frame index and camera produce identical output; the
  hash-based sampler has no global state.
- **Backface / miss:** no shadow rays for `NdotL <= 0`; no lighting work for
  miss pixels.
- **LOD seam:** cast a shadow across a known level boundary; a visibility
  discontinuity that does not correspond to geometry is a failure, not an
  acceptable LOD artefact.

### 10.5 Regression gates

- Lighting off: all existing clipmap, streaming, edit, no-holes, and parity
  tests pass unchanged.
- Lighting on: silhouettes and hit/miss masks are unchanged; only shading
  changes.
- `clipmap_no_holes` with lighting on (silhouette coverage) still passes.
- Shader compile: naga validation of the concatenated common+light source and
  Metal pipeline creation. Add `naga` to `sdf-gpu` dev-dependencies for a
  parse/validate test, or extend the existing shader test pattern.
- Portability: no new WebGPU features; ≤4 storage textures per stage; ≤8
  storage buffers per stage; no push constants/bindless/subgroups.

### 10.6 Captures and review

Add `artifacts/clipmap_shadows.png`, `clipmap_ao.png`, and
`clipmap_gi.png` (shaded, shadow/AO/GI debug, and off/on comparisons) once the
features land. Add the lighting example to `scripts/review.sh` with a low frame
count and to `ci/metal_verify.sh` at a small resolution.

---

## 11. Milestones

Estimates are for one experienced graphics engineer and include debugging.

### L0 — Multi-pass refactor (1 week)

- Split `clipmap_trace.wgsl` into common/trace/light modules.
- Two bind groups: traversal + per-pass outputs.
- Add `voxel_h` to `Hit`; store it in `normal_out.w`.
- Add `TEXTURE_BINDING` to the G-buffer textures.
- Add `trace_bounded` / `occluded`; keep `trace()` behaviour.
- Add the composite pass in direct-only mode for debugging; the default
  lighting-off path still skips it and the trace writes the old image.
- Update `measure_trace_work` for the two-group layout.
- **Exit:** all existing tests pass; a pipeline with lighting disabled is not
  slower than today by more than noise.

### L1 — Reference shadows (1 week)

- Add `LightingConfig` + `set_lighting` + effect textures.
- Full-resolution hard shadow ray in the composite path (or a dedicated pass)
  with no temporal filter.
- Debug view; CPU/analytic shadow tests; first captures.
- **Exit:** shadows are correctly anchored on the ground/sphere scene; no acne
  on a flat top; CPU oracle agreement is high; reference image exists.

### L2 — Interactive shadows (1–2 weeks)

- ½-res shadow pass, history, reprojection, bilateral upsample.
- Soft sun cone sampling; backface/far-pixel skips; coarse-level fade.
- Temporal stability and disocclusion tests; performance measurement.
- **Exit:** 720p Shadows tier within budget; visually close to the reference;
  no persistent ghosting on camera motion or edits.

### L3 — Sky occlusion / AO (1 week)

- ½-res AO pass, 2 cosine rays, history, upsample.
- Sky term in composite; debug view; CPU/AO tests.
- **Exit:** open plane ~1.0, corners darker, no self-occlusion; 720p AO tier
  within budget.

### L4 — One-bounce diffuse GI (2 weeks)

- ¼-res GI pass, 1 cosine ray, history, bilateral upsample.
- Secondary-hit sun+sky approximation; optional secondary shadow ray behind a
  flag.
- GI debug view; CPU one-bounce comparison; energy/NaN tests.
- **Exit:** visible color bleed/sky bounce, stable after convergence, 720p GI
  tier within budget or documented fallback.

### L5 — Materials and polish (1–2 weeks, optional)

- Per-edit albedo (if desired) and a small palette.
- Tone mapping/exposure, quality UI, env plumbing, HUD stats, captures,
  documentation, performance tuning.
- **Exit:** presentation-quality captures without a regression to the default
  path.

### L6 — Probe GI / multi-bounce (stretch)

- World-space irradiance/radiance cache (Brixelizer-GI-style) for off-screen and
  multi-bounce; invalidation on edits/recenters; update budget.
- **Exit:** measurable quality improvement over one-bounce at an agreed cost.

**First visible slice:** end of L2 (~3–4 weeks). **Shippable lighting:** end of
L3 or L4 (~4.5–7 weeks). Do not block Phase 9 performance work on L5/L6.

---

## 12. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Lighting cannot fit 1080p60 on the current primary trace | High | High | 720p-first tiers, half/quarter-res effects, temporal accumulation, optional render scale; keep lighting opt-in |
| Coarse-LOD shadow bias causes leaks or detached shadows | High | Medium | Bias by `voxel_h`, slope-scale, fade shadows beyond a level/distance, debug view, tests |
| Self-shadow acne | High | Medium | Normal offset using `-d`, slope bias, soft shadows, flat-plane test |
| Temporal ghosting on edits/recenters | High | Medium | Revision/focus reset, depth validation, disocclusion tests; dirty-AABB invalidation later |
| Shader split regresses the primary path | Medium | High | Keep the legacy inline shade path, exact-image gate, incremental commits, full test suite |
| GI is too noisy at 1 ray | High | Medium | Temporal + bilateral upsample; raise rays or lower GI resolution; optional spatial filter pass |
| GI energy double-counts sky | Medium | Medium | GI stores hit radiance only; sky is the AO term; furnace/energy tests |
| Storage-texture limit or read-only storage portability | Low | Medium | Two bind groups, one storage texture per effect pass, sampled G-buffer, `rgba32float` already proven |
| Dynamic animation prevents GI convergence | High | Medium | Higher ray count, stronger filter, or disable GI for animated scenes; document |
| Scope creep into materials/path tracing | High | High | L5 optional, L6 stretch, non-goals list, gate on L2/L3 first |

---

## 13. Open decisions

These are the choices that change the plan materially. Recommendations are in
parentheses.

1. **Scope:** shadows + AO only (≈4–5 weeks), or add one-bounce GI (≈6–8 weeks),
   or go straight to a probe radiance cache (≈10–12 weeks)?
   *(Recommend: shadows + AO first, then one-bounce GI. Probes later.)*
2. **1080p requirement:** is 1080p60 non-negotiable for lighting, or is an
   internal render scale / 720p fallback acceptable?
   *(Recommend: 720p first; allow render scale for 1080p. The current primary
   trace cannot hit 1080p60 outdoors.)*
3. **Materials:** stay with clay for v1, or add per-edit albedo before GI?
   *(Recommend: clay for v1; per-edit materials in L5. GI with a constant albedo
   is still useful and much cheaper to validate.)*
4. **Shadow style:** hard-edged stylized shadows, or soft sun-disk shadows?
   *(Recommend: soft via temporal jitter; hard as a debug/reference mode.)*
5. **Default on/off:** should the viewer enable shadows by default once L2
   passes, or stay opt-in until L4?
   *(Recommend: opt-in until the 720p performance gate and captures are stable;
   then turn on Shadows for the viewer and keep GI opt-in.)*
6. **Screen-space fallback:** do we need an SSAO/screen-space shadow tier for
   weak devices/web?
   *(Recommend: no for v1. If web becomes a target, revisit.)*

---

## Appendix A — Effect buffer layout and memory

At 1080p, `Rgba32Float` = 16 bytes per pixel.

| Buffer | Resolution | Pixels | Bytes each | Count | Total |
|---|---|---:|---:|---:|---:|
| Shadow current + history | 960×540 | 518 K | 8.3 MB | 2 | 16.6 MB |
| AO current + history | 960×540 | 518 K | 8.3 MB | 2 | 16.6 MB |
| GI current + history | 480×270 | 130 K | 2.1 MB | 2 | 4.2 MB |
| Half depth | 960×540 | 518 K | 8.3 MB | 1 | 8.3 MB |
| Half normal | 960×540 | 518 K | 8.3 MB | 1 | 8.3 MB |
| **Total** | | | | | **~54 MB** |

`Rgba16Float` would halve this after the format is validated on the target
adapter. The existing G-buffer remains 2 × ~33 MB at 1080p; the lighting add is
within the 1.5 GB acceleration budget.

## Appendix B — Pseudo-code

All secondary passes use the same hit-bias helper (`d` is the field value at the
primary hit; negative means slightly inside):

```wgsl
fn hit_bias(g: GBufferSample) -> f32 {
    return max(max(0.25 * g.voxel_h, -g.d + 0.1 * g.voxel_h), 1e-3);
}
```

### B.1 Shadow pass

```wgsl
@compute @workgroup_size(8, 8)
fn shadow_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (outside_effect(gid.xy)) { return; }
    let g = load_half_gbuffer(gid.xy);
    if (!g.hit) { store_shadow(gid.xy, 1.0); return; }

    let p = reconstruct_position(g.uv, g.t);
    let n = g.normal;
    let ndl = dot(n, params.sun_dir);
    if (ndl <= 0.0) { store_shadow(gid.xy, 0.0); return; }
    if (fade_shadow(g.voxel_h, g.t)) { store_shadow(gid.xy, 1.0); return; }

    let bias = hit_bias(g);
    let dir = sample_sun_cone(gid.xy, params.frame, params.shadow_softness);
    let vis = select(0.0, 1.0, !occluded(p + n * bias, dir, params.shadow_max_distance));
    let blended = temporal_blend(gid.xy, vis, g.t, history);
    store_shadow(gid.xy, blended);
}
```

### B.2 AO pass

```wgsl
@compute @workgroup_size(8, 8)
fn ao_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = load_half_gbuffer(gid.xy);
    if (!g.hit) { store_ao(gid.xy, 1.0); return; }
    let p = reconstruct_position(g.uv, g.t);
    let basis = tangent_basis(g.normal);
    var escaped = 0.0;
    for (var i = 0u; i < params.ao_rays; i++) {
        let dir = cosine_hemisphere(basis.t, basis.b, g.normal, gid.xy, params.frame, i);
        escaped += select(0.0, 1.0, !occluded(p + g.normal * hit_bias(g), dir, params.ao_distance));
    }
    let ao = escaped / f32(params.ao_rays);
    store_ao(gid.xy, temporal_blend(gid.xy, ao, g.t, history));
}
```

### B.3 GI pass

```wgsl
@compute @workgroup_size(8, 8)
fn gi_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = load_effect_gbuffer(gid.xy);
    if (!g.hit) { store_gi(gid.xy, vec3(0.0)); return; }
    let p = reconstruct_position(g.uv, g.t);
    let basis = tangent_basis(g.normal);
    var radiance = vec3(0.0);
    for (var i = 0u; i < params.gi_rays; i++) {
        let dir = cosine_hemisphere(basis.t, basis.b, g.normal, gid.xy, params.frame, i + 32u);
        let hit = trace_bounded(p + g.normal * hit_bias(g), dir, params.gi_distance, counters);
        if (hit.hit) {
            let n2 = hit.normal;
            let sun = params.sun_color / PI * max(dot(n2, params.sun_dir), 0.0);
            radiance += params.albedo * (sun + sky_ambient(n2));
        }
    }
    radiance /= f32(params.gi_rays);
    store_gi(gid.xy, temporal_blend(gid.xy, radiance, g.t, history));
}
```

### B.4 Composite

```wgsl
@compute @workgroup_size(8, 8)
fn composite_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = load_full_gbuffer(gid.xy);
    if (!g.hit) { store_output(gid.xy, background(g.dir)); return; }
    let shadow = upsample_shadow(gid.xy, g);
    let ao = upsample_ao(gid.xy, g);
    let gi = upsample_gi(gid.xy, g);
    let direct = params.albedo / PI * params.sun_color * max(dot(g.normal, params.sun_dir), 0.0) * shadow;
    let sky = params.albedo * sky_ambient(g.normal) * ao;
    let bounce = params.albedo * gi;
    let color = direct + sky + bounce;
    store_output(gid.xy, gamma(tonemap(color * params.exposure)));
}
```

## Appendix C — File map

| File | Change |
|---|---|
| `crates/sdf-gpu/src/clipmap_trace_common.wgsl` | **New.** Shared traversal, structs, bindings. |
| `crates/sdf-gpu/src/clipmap_trace.wgsl` | Split; group 1 outputs; `voxel_h`; legacy shade path. |
| `crates/sdf-gpu/src/clipmap_light.wgsl` | **New.** Shadow/AO/GI/composite entry points and lighting resources. |
| `crates/sdf-gpu/src/clipmap.rs` | Config/setter, pipelines, bind groups, effect textures, passes, history, stats, spans. |
| `crates/sdf-gpu/src/lib.rs` | `DebugView` additions, re-exports, G-buffer usage. |
| `crates/sdf-gpu/src/gpu_timers.rs` | New span kinds. |
| `crates/sdf-core/src/lighting.rs` | **New.** `LightingConfig`, sky/sun math, CPU reference helpers. |
| `crates/sdf-core/src/lib.rs` | Export `lighting`. |
| `crates/sdf-core/src/render.rs` | Optional CPU reference shading path. |
| `crates/sdf-app/src/main.rs` | Env/UI, lighting state, debug views, capture flags. |
| `crates/sdf-app/src/renderer.rs` | Pass-through `set_lighting`; re-apply on rebuild. |
| `crates/sdf-cli/src/main.rs` | Debug-view names/usage for the new views (clipmap remains app/example-only). |
| `crates/sdf-gpu/examples/clipmap_lighting.rs` | **New.** Captures, per-pass timings, JSON. |
| `crates/sdf-gpu/tests/lighting.rs` | **New.** GPU shadow/AO/GI/temporal tests. |
| `crates/sdf-core/tests/lighting.rs` | **New.** CPU math/reference tests. |
| `crates/sdf-gpu/Cargo.toml` | Add `naga` dev-dependency for shader validation. |
| `PLAN.md` | Phase 10 link and revised estimate; risk/open-question rows. |
| `README.md` | Lighting section once implemented. |
| `ci/metal_verify.sh` | Low-res lighting smoke/capture. |
| `scripts/review.sh` | Lighting captures. |
| `docs/clipmap.md` | Lighting section after L4. |
| `PERF.md` | Lighting measurements. |

## Appendix D — References

- AMD FidelityFX Brixelizer GI, GDC 2024:
  <https://gpuopen.com/gdc-presentations/2024/GDC2024_GI_with_AMD_FidelityFX_Brixelizer.pdf>
  — the two-level radiance/irradiance cache model for the L6 stretch.
- AMD Brixelizer documentation:
  <https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v1.1.0/docs/techniques/brixelizer.md>
  — sparse SDF bricks, cascades, invalidation.
- Inigo Quilez, “Ray-marched shadows”:
  <https://iquilezles.org/articles/rmshadows/>
  — SDF soft-shadow/penumbra estimation if the temporal approach needs a
  deterministic alternative.
- Inigo Quilez, “Ambient occlusion”:
  <https://iquilezles.org/articles/ao/>
  — SDF AO sampling patterns.
- H. Hansson-Söderlund, A. Evans, T. Akenine-Möller, “Ray Tracing of Signed
  Distance Function Grids”, JCGT 11(3), 2022:
  <https://jcgt.org/published/0011/03/06/>
  — brick traversal and field-only hit semantics.
- [`research/notes.md`](../research/notes.md) §1 and §8 — Brixelizer GI numbers
  and the project’s fit.
