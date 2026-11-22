//! Picking reads the G-buffer the last render produced: hit plus ray distance.
//!
//! The viewer turns that into a world position with `Camera::ray`, so this test
//! pins the half that lives in the renderer.

use sdf_core::{Camera, RenderSettings, RenderSettings as Settings, Vec3};
use sdf_gpu::{BakeSource, BrickmapConfig, BrickmapRenderMode, DebugView, GpuContext};

fn settings() -> RenderSettings {
    Settings {
        width: 64,
        height: 48,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    }
}

#[test]
fn gpu_the_gbuffer_reports_the_hit_distance_under_a_pixel() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let scene = sdf_core::Node::sphere(1.0);
    let config = BrickmapConfig {
        bake_source: BakeSource::PrunedTapes,
        brick_grid: 64,
        width: 64,
        height: 48,
        render_mode: BrickmapRenderMode::Lossy,
    };
    let mut renderer = ctx.brickmap_renderer(&scene, config).expect("renderer");
    renderer.build().expect("bake");

    // Camera on the -Z axis, looking at the origin: the centre pixel hits the
    // sphere at distance ~4.6 (5.6 to the centre minus the radius).
    let camera = Camera::new(
        Vec3::new(0.0, 0.6, 5.0),
        Vec3::ZERO,
        Vec3::Y,
        45.0_f64.to_radians(),
    );
    renderer
        .render(&camera, &settings(), DebugView::Shaded)
        .expect("render");

    let frame = renderer.read_frame().expect("read");
    let (w, h) = (frame.gbuffer.width, frame.gbuffer.height);
    let centre = (h / 2) * w + w / 2;
    assert_eq!(frame.gbuffer.hit[centre], 1, "centre pixel should hit");
    let depth = frame.gbuffer.depth[centre];
    let forward_distance = (camera.eye - Vec3::ZERO).length();
    assert!(
        (f64::from(depth) - (forward_distance - 1.0)).abs() < 0.25,
        "depth {depth} should be about {}",
        forward_distance - 1.0
    );

    // The ray through that pixel is the camera's forward ray, so the picked
    // point is on the sphere.
    let ray = camera.ray(0.5, 0.5, w as f64 / h as f64);
    let point = ray.at(f64::from(depth));
    assert!(
        (point.length() - 1.0).abs() < 0.1,
        "picked {point:?}, which is {} from the centre",
        point.length()
    );

    // A corner pixel misses.
    assert_eq!(frame.gbuffer.hit[0], 0);
    assert!(frame.gbuffer.depth[0] <= 0.0);
}
