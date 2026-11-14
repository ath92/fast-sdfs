use sdf_core::{Camera, RenderSettings, golden_scenes, render_frame};
use sdf_gpu::{DebugView, GpuContext};
use sdf_harness::{compare_gbuffers, compare_images};
use std::time::Instant;

fn settings() -> RenderSettings {
    RenderSettings {
        width: 160,
        height: 120,
        max_steps: 128,
        epsilon: 1e-4,
        max_distance: 50.0,
    }
}

// Metal-only verification. ci/gate.sh skips all gpu_ tests;
// ci/metal_verify.sh runs them and hard-fails if no Metal adapter is available.
#[test]
fn gpu_teacher_matches_cpu_reference() {
    let ctx = GpuContext::new_metal()
        .expect("Metal adapter required for GPU parity verification; no CPU fallback");
    let info = ctx.adapter_info();
    eprintln!(
        "Metal verification adapter: {} ({:?}), driver {}",
        info.name, info.backend, info.driver
    );

    let camera = Camera::default();
    let settings = settings();

    for (name, scene) in golden_scenes() {
        let started = Instant::now();
        let cpu = render_frame(&scene, &camera, &settings).expect("CPU render");
        let gpu = ctx
            .render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
            .expect("GPU render");

        assert_eq!(cpu.image.width, gpu.image.width, "{name}: width");
        assert_eq!(cpu.image.height, gpu.image.height, "{name}: height");

        let image = compare_images(&cpu.image, &gpu.image, 24);
        let geometry = compare_gbuffers(&cpu.gbuffer, &gpu.gbuffer);

        eprintln!(
            "{name}: psnr = {:.1} dB, ssim = {:.5}, iou = {:.5}, \
             depth p95 = {:.5}, normal p95 = {:.3}°, bad = {:.4}, {:.0} ms",
            image.psnr,
            image.ssim,
            geometry.hit_iou,
            geometry.depth_p95,
            geometry.normal_p95_degrees,
            image.bad_pixel_fraction,
            started.elapsed().as_secs_f64() * 1000.0
        );

        assert!(
            image.psnr >= 35.0,
            "{name}: PSNR too low ({:.2} dB)",
            image.psnr
        );
        assert!(
            image.ssim >= 0.98,
            "{name}: SSIM too low ({:.5})",
            image.ssim
        );
        assert!(
            image.bad_pixel_fraction < 0.02,
            "{name}: too many badly different pixels ({:.4})",
            image.bad_pixel_fraction
        );
        assert!(
            geometry.hit_iou >= 0.99,
            "{name}: hit-mask IoU too low ({:.5})",
            geometry.hit_iou
        );
        assert!(
            geometry.depth_p95 <= 0.01,
            "{name}: depth p95 too high ({:.5})",
            geometry.depth_p95
        );
        assert!(
            geometry.normal_p95_degrees <= 1.0,
            "{name}: normal p95 too high ({:.3}°)",
            geometry.normal_p95_degrees
        );
    }
}
