use sdf_core::{Camera, RenderSettings, Vec3, golden_scenes};
use sdf_gpu::{BrickmapConfig, BrickmapRenderMode, DebugView, GpuContext};
use sdf_harness::{compare_gbuffers, compare_images};

fn settings() -> RenderSettings {
    RenderSettings {
        width: 160,
        height: 120,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    }
}

#[test]
fn gpu_brickmap_renders_sphere() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let scene = sdf_core::Node::sphere(1.0);
    let camera = Camera::default();
    let settings = settings();
    let config = BrickmapConfig {
        bake_source: sdf_gpu::BakeSource::PrunedTapes,
        brick_grid: 64,
        width: settings.width as u32,
        height: settings.height as u32,
        render_mode: BrickmapRenderMode::Exact,
    };

    let mut brickmap = ctx
        .brickmap_renderer(&scene, config)
        .expect("brickmap renderer");
    brickmap.build().expect("brickmap build");
    brickmap
        .render(&camera, &settings, DebugView::Shaded)
        .expect("brickmap render");
    let frame = brickmap.read_frame().expect("brickmap readback");
    let teacher = ctx
        .render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
        .expect("teacher render");
    let image = compare_images(&frame.image, &teacher.image, 24);
    let geo = compare_gbuffers(&frame.gbuffer, &teacher.gbuffer);
    eprintln!(
        "brickmap sphere: psnr={:.1} ssim={:.4} iou={:.4} depth95={:.5} normal95={:.3}° slots={} bake={:.1}ms",
        image.psnr,
        image.ssim,
        geo.hit_iou,
        geo.depth_p95,
        geo.normal_p95_degrees,
        brickmap.stats().slots,
        brickmap.stats().bake_ms
    );

    assert!(image.psnr > 45.0, "PSNR {:.2}", image.psnr);
    assert!(geo.hit_iou > 0.995, "IoU {:.4}", geo.hit_iou);
    assert!(brickmap.stats().slots > 0);
    // Pruned tapes must be the only path: no brick may fall back to the global
    // tape on a scene this small (the global tape is shorter than a brick tape
    // only for single-primitive scenes).
    assert!(!brickmap.stats().tape_budget_exceeded);
}

#[test]
fn gpu_brickmap_renders_golden_scenes() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let camera = Camera::default();
    let settings = settings();
    let scenes = golden_scenes();
    for (name, scene) in scenes {
        let config = BrickmapConfig {
            bake_source: sdf_gpu::BakeSource::PrunedTapes,
            brick_grid: 64,
            width: settings.width as u32,
            height: settings.height as u32,
            render_mode: BrickmapRenderMode::Exact,
        };
        let mut brickmap = ctx
            .brickmap_renderer(&scene, config)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        brickmap
            .build()
            .unwrap_or_else(|e| panic!("{name}: build: {e}"));
        brickmap
            .render(&camera, &settings, DebugView::Shaded)
            .unwrap_or_else(|e| panic!("{name}: render: {e}"));
        let frame = brickmap.read_frame().unwrap();
        let teacher = ctx
            .render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
            .unwrap();
        let image = compare_images(&frame.image, &teacher.image, 24);
        let geo = compare_gbuffers(&frame.gbuffer, &teacher.gbuffer);
        eprintln!(
            "{name:16} psnr={:6.2} iou={:.4} depth95={:.5} normal95={:6.2}° slots={:6} bake={:6.1}ms",
            image.psnr,
            geo.hit_iou,
            geo.depth_p95,
            geo.normal_p95_degrees,
            brickmap.stats().slots,
            brickmap.stats().bake_ms
        );
        assert!(geo.hit_iou > 0.995, "{name}: IoU {:.4}", geo.hit_iou);
        assert!(image.psnr > 45.0, "{name}: PSNR {:.2}", image.psnr);
    }
}

#[test]
fn gpu_brickmap_is_deterministic_and_within_budget() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let scene = sdf_core::Node::sphere(1.0);
    let camera = Camera::default();
    let settings = settings();
    let config = BrickmapConfig {
        bake_source: sdf_gpu::BakeSource::PrunedTapes,
        brick_grid: 64,
        width: settings.width as u32,
        height: settings.height as u32,
        render_mode: BrickmapRenderMode::Exact,
    };

    let mut first = ctx.brickmap_renderer(&scene, config).unwrap();
    first.build().unwrap();
    first.render(&camera, &settings, DebugView::Shaded).unwrap();
    let a = first.read_frame().unwrap();
    first.build().unwrap();
    first.render(&camera, &settings, DebugView::Shaded).unwrap();
    let b = first.read_frame().unwrap();

    assert_eq!(a.image.pixels, b.image.pixels);
    assert_eq!(a.gbuffer.depth, b.gbuffer.depth);
    assert_eq!(a.gbuffer.normal, b.gbuffer.normal);
    assert!(first.stats().persistent_bytes < 512 * 1024 * 1024);
    assert!(first.stats().peak_bytes < 512 * 1024 * 1024);
}

#[test]
fn trace_shader_uses_the_shared_scan_window() {
    // The pruner guarantees a pruned tape over brick +/- TRACE_SCAN_H voxels. If
    // the shader widened its scan window with a literal instead of the uniform,
    // the two would drift and omitted operands would reappear outside the proven
    // domain (the classic hard-difference false hit).
    let source = include_str!("../src/brickmap_trace.wgsl");
    for line in source.lines() {
        let code = line.split("//").next().unwrap_or("");
        assert!(
            !code.contains("4.0 * h"),
            "trace shader must take the scan window from params.step_scale.y, found: {line}"
        );
    }
    assert!(source.contains("params.step_scale.y"));
}

#[test]
fn gpu_trace_counters_describe_the_frame() {
    // Counters are the only visibility into where the trace spends its exact-tape
    // evaluations; a silent regression to zero would hide a whole class of bugs.
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "menger2")
        .unwrap()
        .1;
    let settings = settings();
    let config = BrickmapConfig {
        bake_source: sdf_gpu::BakeSource::PrunedTapes,
        brick_grid: 64,
        width: settings.width as u32,
        height: settings.height as u32,
        render_mode: BrickmapRenderMode::Exact,
    };
    let mut brickmap = ctx
        .brickmap_renderer(&scene, config)
        .expect("brickmap renderer");
    brickmap.build().expect("build");
    brickmap
        .render(&Camera::default(), &settings, DebugView::Shaded)
        .expect("render");
    let counters = brickmap.read_counters().expect("counters");
    assert_eq!(
        counters.pixels,
        settings.width as u64 * settings.height as u64
    );
    assert!(counters.bricks > 0, "no bricks entered");
    assert!(counters.bricks_per_ray() < 64.0, "implausible brick count");
    assert!(counters.scan_samples_per_ray() < 4096.0);
}

/// The tracer must never accept a "hit" that is not actually on the surface.
///
/// The grid field can report a near-hit where the exact field is nowhere near
/// zero (a grazing ray, a thin feature between samples, or a pruned tape that
/// omitted something it should not have). Every hit therefore has to survive
/// refinement, and this test checks that twice per pixel: the SDF the shader
/// recorded at the hit must be ~0, and - independently of the shader - the
/// *global* tape evaluated at the reconstructed hit point must also be ~0.
#[test]
fn gpu_exact_refine_rejects_false_positive_hits() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let settings = settings();
    let camera = Camera::default();
    let scenes = golden_scenes();
    // Thin features, hard differences, grazing tunnels and the high-curvature
    // Menger are where a false positive would come from.
    for name in ["thin_shell", "menger_cut", "smooth_maze", "menger2", "csg"] {
        let scene = scenes
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .unwrap_or_else(|| panic!("missing scene {name}"));
        let global = sdf_core::compile(scene).expect("compile");
        let config = BrickmapConfig {
            bake_source: sdf_gpu::BakeSource::PrunedTapes,
            brick_grid: 64,
            width: settings.width as u32,
            height: settings.height as u32,
            render_mode: BrickmapRenderMode::Exact,
        };
        let mut brickmap = ctx
            .brickmap_renderer(scene, config)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        brickmap.build().unwrap_or_else(|e| panic!("{name}: {e}"));
        brickmap
            .render(&camera, &settings, DebugView::Shaded)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let frame = brickmap
            .read_frame()
            .unwrap_or_else(|e| panic!("{name}: {e}"));

        // Rebuild the shader's camera basis so a pixel's ray is reproducible.
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let tan_half = (camera.fov_y * 0.5).tan();
        let width = settings.width as f64;
        let height = settings.height as f64;
        let aspect = width / height;

        let mut hits = 0usize;
        let mut worst_reported = 0.0f64;
        let mut worst_global = 0.0f64;
        for y in 0..settings.height {
            for x in 0..settings.width {
                let pixel = y * settings.width + x;
                if frame.gbuffer.hit[pixel] == 0 {
                    continue;
                }
                hits += 1;
                // 1. The shader's own SDF at the hit. `bisect_hit` returns the
                //    outside end of the bracket, so this is small and positive.
                let reported = f64::from(frame.gbuffer.sdf[pixel]).abs();
                worst_reported = worst_reported.max(reported);

                // 2. Independent check against the global tape, at the point the
                //    G-buffer says the ray hit. A false positive shows up here as
                //    a large |d| even if the shader's own bookkeeping agrees with
                //    itself.
                let uv = ((x as f64 + 0.5) / width, (y as f64 + 0.5) / height);
                let dir = (forward
                    + right * ((uv.0 * 2.0 - 1.0) * tan_half * aspect)
                    + up * ((1.0 - uv.1 * 2.0) * tan_half))
                    .normalize();
                let point = camera.eye + dir * f64::from(frame.gbuffer.depth[pixel]);
                let global = global.eval(point).abs();
                worst_global = worst_global.max(global);
            }
        }
        eprintln!(
            "{name}: {hits} hits, worst |sdf| at hit {worst_reported:.2e}, worst global |d| {worst_global:.2e}"
        );
        assert!(hits > 0, "{name}: no hits to check");
        // A false positive is at least a quarter voxel away from the surface
        // (h = 7G/side ~ 5e-3 for these scenes); 1e-3 is well below that and
        // well above f32 reconstruction noise.
        assert!(
            worst_reported < 1e-3,
            "{name}: a hit was accepted with SDF {worst_reported:.3e}"
        );
        assert!(
            worst_global < 1e-3,
            "{name}: a hit sits {worst_global:.3e} from the global surface"
        );
    }
}

#[test]
fn gpu_brickmap_lossy_mode_is_field_only() {
    // The lossy mode exists to remove exact-tape work from the hit path. These
    // counters are the contract: no bracket scans and no near-hit scans may run.
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let settings = settings();
    let camera = Camera::default();
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "thin_shell")
        .unwrap()
        .1;
    let config = BrickmapConfig {
        bake_source: sdf_gpu::BakeSource::PrunedTapes,
        brick_grid: 64,
        width: settings.width as u32,
        height: settings.height as u32,
        render_mode: BrickmapRenderMode::Lossy,
    };
    let mut brickmap = ctx
        .brickmap_renderer(&scene, config)
        .expect("lossy brickmap renderer");
    brickmap.build().expect("build");
    brickmap
        .render(&camera, &settings, DebugView::Shaded)
        .expect("render");
    let frame = brickmap.read_frame().expect("readback");
    let counters = brickmap.read_counters().expect("counters");
    let hits = frame.gbuffer.hit.iter().filter(|hit| **hit != 0).count();
    let worst = frame
        .gbuffer
        .hit
        .iter()
        .zip(frame.gbuffer.sdf.iter())
        .filter(|(hit, _)| **hit != 0)
        .map(|(_, sdf)| f64::from(sdf.abs()))
        .fold(0.0, f64::max);

    eprintln!(
        "lossy thin_shell: {hits} hits, brackets={}, near={}, coverage={}, worst |sdf|={worst:.2e}",
        counters.brackets, counters.near_scans, counters.coverage_scans
    );

    assert!(hits > 0, "lossy mode produced no hits");
    assert_eq!(counters.brackets, 0, "exact bracket scan ran in lossy mode");
    assert_eq!(
        counters.near_scans, 0,
        "exact near-hit scan ran in lossy mode"
    );
    // The shader records the interpolated stored distance at the hit. It should
    // be the hit epsilon, not an exact-tape zero.
    assert!(
        worst < 1e-3,
        "lossy hit is more than a voxel from the stored surface: {worst:.3e}"
    );
}

#[test]
fn gpu_brickmap_lossy_mode_tracks_exact_geometry() {
    // Lossy mode is allowed to look different, but it must still be the same
    // object: silhouettes and depth should track the exact path closely.
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let settings = settings();
    let camera = Camera::default();
    let scenes = golden_scenes();
    for name in ["thin_shell", "smooth_maze", "scaled_rings"] {
        let scene = scenes
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .unwrap_or_else(|| panic!("missing scene {name}"));
        let make = |render_mode| BrickmapConfig {
            bake_source: sdf_gpu::BakeSource::PrunedTapes,
            brick_grid: 64,
            width: settings.width as u32,
            height: settings.height as u32,
            render_mode,
        };

        let mut exact = ctx
            .brickmap_renderer(scene, make(BrickmapRenderMode::Exact))
            .unwrap_or_else(|e| panic!("{name}: exact init: {e}"));
        exact.build().unwrap();
        exact.render(&camera, &settings, DebugView::Shaded).unwrap();
        let reference = exact.read_frame().unwrap();

        let mut lossy = ctx
            .brickmap_renderer(scene, make(BrickmapRenderMode::Lossy))
            .unwrap_or_else(|e| panic!("{name}: lossy init: {e}"));
        lossy.build().unwrap();
        lossy.render(&camera, &settings, DebugView::Shaded).unwrap();
        let frame = lossy.read_frame().unwrap();

        let image = compare_images(&frame.image, &reference.image, 24);
        let geo = compare_gbuffers(&frame.gbuffer, &reference.gbuffer);
        eprintln!(
            "{name:16} lossy vs exact: psnr={:6.2} iou={:.4} depth95={:.5} normal95={:6.2}°",
            image.psnr, geo.hit_iou, geo.depth_p95, geo.normal_p95_degrees
        );
        assert!(
            geo.hit_iou > 0.99,
            "{name}: lossy/exact IoU {:.4}",
            geo.hit_iou
        );
        assert!(
            image.psnr > 20.0,
            "{name}: lossy/exact PSNR {:.2}",
            image.psnr
        );
    }
}

/// The atlas is the bake's contract: decoded R8 samples must match the teacher
/// SDF at the same world coordinates within the quantization step.
///
/// This is deliberately not a full-image parity test. It isolates the bake and
/// the pruned/active edit evaluation from traversal, LOD, and shading: a ray can
/// be wrong for traversal reasons while every stored distance is correct, and
/// vice versa. It is the test class the clipmap plan keeps even after dropping
/// exact per-hit refinement.
#[test]
fn gpu_brickmap_atlas_values_match_teacher() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let settings = settings();
    let scenes = golden_scenes();
    for name in ["csg", "thin_shell"] {
        let scene = scenes
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .unwrap_or_else(|| panic!("missing scene {name}"));
        let global = sdf_core::compile(scene).expect("compile global tape");
        let config = BrickmapConfig {
            bake_source: sdf_gpu::BakeSource::PrunedTapes,
            brick_grid: 64,
            width: settings.width as u32,
            height: settings.height as u32,
            render_mode: BrickmapRenderMode::Exact,
        };
        let mut brickmap = ctx
            .brickmap_renderer(scene, config)
            .unwrap_or_else(|e| panic!("{name}: init: {e}"));
        brickmap
            .build()
            .unwrap_or_else(|e| panic!("{name}: build: {e}"));

        let slots = brickmap.stats().slots as u32;
        assert!(slots > 0, "{name}: no bricks");
        let (grid_min, side) = brickmap.debug_domain();
        let grid = brickmap.grid();
        let cell_size = side / f64::from(grid);
        let h = cell_size / 7.0;
        // Deterministic spread across the slot range. Each selected brick is
        // checked exhaustively (all 512 samples).
        let stride = (slots / 48).max(1);
        let mut checked_bricks = 0usize;
        let mut samples = 0usize;
        let mut saturated = 0usize;
        let mut max_error = 0.0f64;
        let mut max_error_ratio = 0.0f64;
        let mut sign_flips = 0usize;

        for slot in (0..slots).step_by(stride as usize) {
            let cell = brickmap.debug_slot_cell(slot);
            let (_, scale, _) = brickmap
                .debug_meta(slot)
                .unwrap_or_else(|e| panic!("{name}: meta: {e}"));
            let scale = f64::from(scale);
            let half = scale * 0.5;
            let quant_step = scale / 255.0;
            let tolerance = quant_step * 0.5 + 1e-5;

            let cell = (
                (cell % grid) as f64,
                ((cell / grid) % grid) as f64,
                (cell / (grid * grid)) as f64,
            );
            let brick_min = grid_min + Vec3::new(cell.0, cell.1, cell.2) * cell_size;
            let bytes = brickmap
                .debug_atlas_brick(slot)
                .unwrap_or_else(|e| panic!("{name}: atlas: {e}"));
            if checked_bricks == 0 {
                let single = brickmap
                    .debug_atlas_texel(slot, 0, 0, 0)
                    .unwrap_or_else(|e| panic!("{name}: texel: {e}"));
                assert_eq!(
                    single, bytes[0],
                    "{name}: bulk atlas read does not match single-texel read"
                );
            }

            for z in 0..8usize {
                for y in 0..8usize {
                    for x in 0..8usize {
                        let q = f64::from(bytes[x + 8 * (y + 8 * z)]) / 255.0;
                        let decoded = (q - 0.5) * scale;
                        let p = brick_min + Vec3::new(x as f64, y as f64, z as f64) * h;
                        let truth = global.eval(p);

                        if truth.abs() > half + tolerance {
                            // The R8 value saturates at the per-brick clamp.
                            saturated += 1;
                            let clamp = truth.signum() * half;
                            let error = (decoded - clamp).abs();
                            max_error = max_error.max(error);
                            assert!(
                                error <= tolerance,
                                "{name}: slot {slot} sample ({x},{y},{z}) \
                                 saturated decoded {decoded:.6e}, clamp {clamp:.6e}, \
                                 teacher {truth:.6e}, tolerance {tolerance:.3e}"
                            );
                        } else {
                            let error = (decoded - truth).abs();
                            max_error = max_error.max(error);
                            max_error_ratio = max_error_ratio.max(error / tolerance);
                            assert!(
                                error <= tolerance,
                                "{name}: slot {slot} sample ({x},{y},{z}) \
                                 decoded {decoded:.6e}, teacher {truth:.6e}, \
                                 error {error:.3e} > tolerance {tolerance:.3e}"
                            );
                        }

                        if truth.abs() > 2.0 * quant_step && decoded.signum() != truth.signum() {
                            sign_flips += 1;
                        }
                        samples += 1;
                    }
                }
            }
            checked_bricks += 1;
        }

        eprintln!(
            "{name:16} atlas oracle: {checked_bricks} bricks, {samples} samples, \
             {saturated} saturated, max |err| {max_error:.3e}, \
             max err/tol {max_error_ratio:.3}, sign flips {sign_flips}"
        );
        assert!(checked_bricks >= 24, "{name}: sampled too few bricks");
        assert!(samples >= 12_000, "{name}: sampled too few values");
        assert_eq!(sign_flips, 0, "{name}: unexplained sign flips");
        assert!(
            max_error_ratio <= 1.0 + 1e-3,
            "{name}: atlas error exceeds R8 quantization"
        );
    }
}

/// Keep the Linux CI gate honest about which tests need a GPU.
///
/// `ci/gate.sh` runs on ubuntu-latest and skips Metal work with
/// `cargo test --workspace -- --skip gpu_`. That makes the `gpu_` prefix a real
/// contract: a test that needs an adapter but is not named `gpu_*` fails CI on a
/// runner with no GPU instead of being skipped, which is exactly what happened
/// when the counters and false-positive tests were first added. The scan covers
/// every file under `tests/`, so a new file has to be added here too.
#[test]
fn test_names_follow_the_linux_skip_convention() {
    const GPU_FREE: [&str; 3] = [
        "trace_shader_uses_the_shared_scan_window",
        "test_names_follow_the_linux_skip_convention",
        "atlas_side_tracks_the_3d_texture_limit",
    ];

    fn test_names(source: &str) -> Vec<String> {
        let mut names = Vec::new();
        let mut pending = false;
        for line in source.lines() {
            let trimmed = line.trim();
            if trimmed == "#[test]" {
                pending = true;
                continue;
            }
            if !pending {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("fn ") {
                let name = rest.split(['(', '<']).next().unwrap_or("").trim();
                if !name.is_empty() {
                    names.push(name.to_string());
                }
                pending = false;
            } else if !trimmed.is_empty() && !trimmed.starts_with("//") {
                // Attributes may sit between #[test] and the fn.
                pending = trimmed.starts_with('#');
            }
        }
        names
    }

    let files: [(&str, &str); 11] = [
        ("bake_source.rs", include_str!("bake_source.rs")),
        ("brickmap.rs", include_str!("brickmap.rs")),
        ("clipmap.rs", include_str!("clipmap.rs")),
        ("clipmap_edits.rs", include_str!("clipmap_edits.rs")),
        ("clipmap_stream.rs", include_str!("clipmap_stream.rs")),
        ("dense.rs", include_str!("dense.rs")),
        ("gbuffer.rs", include_str!("gbuffer.rs")),
        ("pick.rs", include_str!("pick.rs")),
        ("rebake.rs", include_str!("rebake.rs")),
        ("selective_detail.rs", include_str!("selective_detail.rs")),
        ("teacher.rs", include_str!("teacher.rs")),
    ];
    let mut offenders = Vec::new();
    let mut checked = 0usize;
    for (file, source) in files {
        for name in test_names(source) {
            checked += 1;
            if name.starts_with("gpu_") || GPU_FREE.contains(&name.as_str()) {
                continue;
            }
            offenders.push(format!("{file}::{name}"));
        }
    }
    assert!(checked > 5, "source scan found only {checked} tests");
    assert!(
        offenders.is_empty(),
        "these tests need a GPU but will not be skipped on the Linux CI runner; \
         rename them to gpu_* or add them to GPU_FREE: {offenders:?}"
    );
}
