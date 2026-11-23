//! The WGSL fBM interpreter must agree with the CPU field.
//!
//! A shader parse test is not enough here: the opcode packs two registers plus a
//! constant block into one instruction, and an off-by-one in that decoding still
//! compiles. Rendering the same terrain through the CPU tree and the GPU tape
//! catches it at the image level.

use sdf_core::{Camera, FbmTerrain, Node, RenderSettings, Vec3, render_frame};
use sdf_gpu::{DebugView, GpuContext};
use sdf_harness::{compare_gbuffers, compare_images};

// Metal-only verification; ci/gate.sh skips gpu_ tests.
#[test]
fn gpu_fbm_terrain_matches_the_cpu_field() {
    let ctx = GpuContext::new_metal()
        .expect("Metal adapter required for GPU parity verification; no CPU fallback");
    let info = ctx.adapter_info();
    eprintln!(
        "Metal verification adapter: {} ({:?}), driver {}",
        info.name, info.backend, info.driver
    );

    let terrain = FbmTerrain::new(60.0, 30.0, 60.0, 8, 3);
    let scene = Node::translate(Vec3::new(0.0, -4.0, 0.0), Node::fbm_terrain(terrain));
    let camera = Camera::new(
        Vec3::new(0.0, 32.0, 92.0),
        Vec3::ZERO,
        Vec3::Y,
        45.0_f64.to_radians(),
    );
    let settings = RenderSettings {
        width: 160,
        height: 120,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 300.0,
    };

    let cpu = render_frame(&scene, &camera, &settings).expect("CPU render");
    let gpu = ctx
        .render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
        .expect("GPU render");
    let image = compare_images(&cpu.image, &gpu.image, 24);
    let geometry = compare_gbuffers(&cpu.gbuffer, &gpu.gbuffer);
    eprintln!(
        "fbm terrain: psnr = {:.1} dB, ssim = {:.5}, iou = {:.5}, depth p95 = {:.5}, \
         normal p95 = {:.3}°",
        image.psnr, image.ssim, geometry.hit_iou, geometry.depth_p95, geometry.normal_p95_degrees
    );

    assert!(
        geometry.hit_iou >= 0.98,
        "hit-mask IoU {:.5}",
        geometry.hit_iou
    );
    assert!(
        geometry.depth_p95 <= 0.05,
        "depth p95 {:.5}",
        geometry.depth_p95
    );
    assert!(image.psnr >= 28.0, "PSNR {:.2} dB", image.psnr);
}
