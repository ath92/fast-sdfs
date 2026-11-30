use sdf_core::{
    Aabb, Camera, MaterialRegion, Node, RenderSettings, Vec3, compile, golden_scenes, render_frame,
    render_frame_with_materials,
};
use sdf_gpu::{DebugView, GpuContext, GpuTeacher};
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

#[test]
fn gpu_material_regions_match_cpu_and_leave_debug_intact() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let scene = Node::cuboid(Vec3::ONE);
    let settings = settings();
    let camera = Camera::default();
    let regions = [
        MaterialRegion::from_rgb(Aabb::new(Vec3::splat(-1.1), Vec3::splat(1.1)), 0xfcbf68),
        MaterialRegion::from_rgb(
            Aabb::new(Vec3::new(-1.1, 0.2, -1.1), Vec3::splat(1.1)),
            0xe24c8d,
        ),
    ];
    let teacher = GpuTeacher::new(
        ctx.device(),
        ctx.queue(),
        &compile(&scene).unwrap(),
        settings.width as u32,
        settings.height as u32,
        1.0,
    )
    .unwrap();
    let render = |debug| {
        teacher.render(&camera, &settings, debug).unwrap();
        teacher.read_rgb().unwrap()
    };
    let clay = render(DebugView::Shaded);
    let normals = render(DebugView::Normal);
    teacher.set_materials(&regions).unwrap();
    let painted = render(DebugView::Shaded);
    let cpu = render_frame_with_materials(&scene, &regions, &camera, &settings).unwrap();
    assert_ne!(painted.pixels, clay.pixels);
    assert!(compare_images(&cpu.image, &painted, 24).psnr > 40.0);
    assert_eq!(render(DebugView::Normal).pixels, normals.pixels);
    teacher.set_materials(&[]).unwrap();
    assert_eq!(render(DebugView::Shaded).pixels, clay.pixels);

    // Unpainted surfaces borrow the nearest region's paint. The two bands leave
    // the middle and most of the cube uncovered, so this exercises the fallback
    // on both paths.
    let bands = [
        MaterialRegion::from_rgb(
            Aabb::new(Vec3::new(-0.9, -1.1, -1.1), Vec3::new(-0.4, 1.1, 1.1)),
            0xfcbf68,
        ),
        MaterialRegion::from_rgb(
            Aabb::new(Vec3::new(0.4, -1.1, -1.1), Vec3::new(0.9, 1.1, 1.1)),
            0xe24c8d,
        ),
    ];
    teacher.set_materials(&bands).unwrap();
    let gpu_bands = render(DebugView::Shaded);
    let cpu_bands = render_frame_with_materials(&scene, &bands, &camera, &settings).unwrap();
    assert_ne!(gpu_bands.pixels, clay.pixels);
    assert!(compare_images(&cpu_bands.image, &gpu_bands, 24).psnr > 40.0);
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
