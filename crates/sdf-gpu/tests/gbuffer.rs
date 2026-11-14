use sdf_core::{Camera, RenderSettings, golden_scenes};
use sdf_gpu::{DebugView, GpuContext};

fn settings() -> RenderSettings {
    RenderSettings {
        width: 160,
        height: 120,
        max_steps: 128,
        epsilon: 1e-4,
        max_distance: 50.0,
    }
}

fn sphere() -> sdf_core::Node {
    golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "sphere")
        .map(|(_, scene)| scene)
        .expect("sphere golden scene")
}

#[test]
fn gpu_gbuffer_is_valid() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let scene = sphere();
    let frame = ctx
        .render_scene_gbuffer(&scene, &Camera::default(), &settings(), DebugView::Shaded)
        .expect("G-buffer render");

    assert_eq!(frame.gbuffer.width, 160);
    assert_eq!(frame.gbuffer.height, 120);
    assert_eq!(frame.gbuffer.pixel_count(), 160 * 120);
    assert!(
        frame.gbuffer.hit_fraction() > 0.01,
        "expected a visible sphere"
    );

    let center = frame.gbuffer.index(80, 60);
    assert_eq!(frame.gbuffer.hit[center], 1, "center pixel should hit");
    assert!(frame.gbuffer.depth[center] > 0.0);
    assert!(frame.gbuffer.sdf[center].abs() < 1e-3);

    let n = frame.gbuffer.normal[center];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    assert!((len - 1.0).abs() < 1e-3, "normal should be unit length");

    let corner = 0;
    assert_eq!(frame.gbuffer.hit[corner], 0, "corner should miss");
    assert_eq!(frame.gbuffer.depth[corner], -1.0);
    assert_eq!(frame.gbuffer.normal[corner], [0.0, 0.0, 0.0]);
}

#[test]
fn gpu_gbuffer_is_deterministic() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let scene = sphere();
    let camera = Camera::default();

    let a = ctx
        .render_scene_gbuffer(&scene, &camera, &settings(), DebugView::Shaded)
        .expect("first G-buffer render");
    let b = ctx
        .render_scene_gbuffer(&scene, &camera, &settings(), DebugView::Shaded)
        .expect("second G-buffer render");

    assert_eq!(a.image.pixels, b.image.pixels);
    assert_eq!(a.gbuffer, b.gbuffer);
}
