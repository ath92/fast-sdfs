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

    assert!(image.psnr > 20.0, "PSNR {:.2}", image.psnr);
    assert!(geo.hit_iou > 0.90, "IoU {:.4}", geo.hit_iou);
    assert!(brickmap.stats().slots > 0);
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
        assert!(geo.hit_iou > 0.90, "{name}: IoU {:.4}", geo.hit_iou);
        assert!(image.psnr > 20.0, "{name}: PSNR {:.2}", image.psnr);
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
