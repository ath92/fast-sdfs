use sdf_core::{Camera, RenderSettings, golden_scenes};
use sdf_gpu::{DebugView, GpuContext};
use sdf_harness::{compare_gbuffers, compare_images};

fn settings() -> RenderSettings {
    RenderSettings {
        width: 160,
        height: 120,
        max_steps: 128,
        epsilon: 1e-4,
        max_distance: 50.0,
    }
}

fn scene(name: &str) -> sdf_core::Node {
    golden_scenes()
        .into_iter()
        .find(|(candidate, _)| *candidate == name)
        .map(|(_, scene)| scene)
        .unwrap_or_else(|| panic!("missing golden scene {name}"))
}

#[test]
fn gpu_dense_grid_matches_teacher() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let camera = Camera::default();
    let settings = settings();
    let scene = scene("sphere");

    let dense = ctx
        .dense_renderer(&scene, 256, 160, 120, true)
        .expect("dense renderer");
    dense.bake().expect("bake");
    dense
        .render(&camera, &settings, DebugView::Shaded)
        .expect("dense render");
    let dense_frame = dense.read_frame().expect("dense readback");
    let teacher = ctx
        .render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
        .expect("teacher render");

    let image = compare_images(&dense_frame.image, &teacher.image, 24);
    let geometry = compare_gbuffers(&dense_frame.gbuffer, &teacher.gbuffer);
    eprintln!(
        "dense sphere: psnr={:.1} dB ssim={:.4} iou={:.4} depth p95={:.5} normal p95={:.3}°",
        image.psnr, image.ssim, geometry.hit_iou, geometry.depth_p95, geometry.normal_p95_degrees
    );

    assert!(image.psnr > 30.0, "PSNR {:.2}", image.psnr);
    assert!(geometry.hit_iou > 0.98, "IoU {:.4}", geometry.hit_iou);
    assert!(
        geometry.depth_p95 < 0.02,
        "depth p95 {:.5}",
        geometry.depth_p95
    );
    assert!(
        geometry.normal_p95_degrees < 3.0,
        "normal p95 {:.3}°",
        geometry.normal_p95_degrees
    );
}

#[test]
fn gpu_dense_grid_is_deterministic() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let camera = Camera::default();
    let settings = settings();
    let scene = scene("sphere");

    let dense = ctx
        .dense_renderer(&scene, 64, 160, 120, false)
        .expect("dense renderer");
    dense.bake().expect("bake");
    dense
        .render(&camera, &settings, DebugView::Shaded)
        .expect("first render");
    let first = dense.read_frame().expect("first readback");
    dense
        .render(&camera, &settings, DebugView::Shaded)
        .expect("second render");
    let second = dense.read_frame().expect("second readback");

    assert_eq!(first.image.pixels, second.image.pixels);
    assert_eq!(first.gbuffer, second.gbuffer);
}

#[test]
fn gpu_dense_grid_handles_repeat_lattice() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let camera = Camera::default();
    let settings = settings();
    let scene = scene("repeat_lattice");

    let dense = ctx
        .dense_renderer(&scene, 256, 160, 120, true)
        .expect("dense renderer");
    dense.bake().expect("bake");
    dense
        .render(&camera, &settings, DebugView::Shaded)
        .expect("dense render");
    let dense_frame = dense.read_frame().expect("dense readback");
    let teacher = ctx
        .render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
        .expect("teacher render");

    let image = compare_images(&dense_frame.image, &teacher.image, 24);
    let geometry = compare_gbuffers(&dense_frame.gbuffer, &teacher.gbuffer);
    eprintln!(
        "dense repeat_lattice: psnr={:.1} dB ssim={:.4} iou={:.4} depth p95={:.5} normal p95={:.3}°",
        image.psnr, image.ssim, geometry.hit_iou, geometry.depth_p95, geometry.normal_p95_degrees
    );

    assert!(image.psnr > 25.0, "PSNR {:.2}", image.psnr);
    assert!(geometry.hit_iou > 0.96, "IoU {:.4}", geometry.hit_iou);
    assert!(
        geometry.depth_p95 < 0.05,
        "depth p95 {:.5}",
        geometry.depth_p95
    );
    assert!(
        geometry.normal_p95_degrees < 5.0,
        "normal p95 {:.3}°",
        geometry.normal_p95_degrees
    );
}

#[test]
fn gpu_dense_grid_handles_scaled_rings() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let camera = Camera::default();
    let settings = settings();
    let scene = scene("scaled_rings");

    let dense = ctx
        .dense_renderer(&scene, 256, 160, 120, true)
        .expect("dense renderer");
    dense.bake().expect("bake");
    dense
        .render(&camera, &settings, DebugView::Shaded)
        .expect("dense render");
    let dense_frame = dense.read_frame().expect("dense readback");
    let teacher = ctx
        .render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
        .expect("teacher render");

    let image = compare_images(&dense_frame.image, &teacher.image, 24);
    let geometry = compare_gbuffers(&dense_frame.gbuffer, &teacher.gbuffer);
    eprintln!(
        "dense scaled_rings: psnr={:.1} dB ssim={:.4} iou={:.4} depth p95={:.5} normal p95={:.3}°",
        image.psnr, image.ssim, geometry.hit_iou, geometry.depth_p95, geometry.normal_p95_degrees
    );

    assert!(image.psnr > 30.0, "PSNR {:.2}", image.psnr);
    assert!(geometry.hit_iou > 0.94, "IoU {:.4}", geometry.hit_iou);
    assert!(
        geometry.depth_p95 < 0.002,
        "depth p95 {:.5}",
        geometry.depth_p95
    );
    assert!(
        geometry.normal_p95_degrees < 1.0,
        "normal p95 {:.3}°",
        geometry.normal_p95_degrees
    );
}
