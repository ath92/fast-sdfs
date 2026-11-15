use sdf_core::{Camera, RenderSettings, golden_scenes};
use sdf_gpu::{BrickmapConfig, DebugView, GpuContext};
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
        brick_grid: 64,
        width: settings.width as u32,
        height: settings.height as u32,
        exact_refine: true,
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
            brick_grid: 64,
            width: settings.width as u32,
            height: settings.height as u32,
            exact_refine: true,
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
        brick_grid: 64,
        width: settings.width as u32,
        height: settings.height as u32,
        exact_refine: true,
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
fn trace_counters_describe_the_frame() {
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
        brick_grid: 64,
        width: settings.width as u32,
        height: settings.height as u32,
        exact_refine: true,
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
