use sdf_core::{Camera, RenderSettings, golden_scenes, render};
use sdf_gpu::{DebugView, GpuContext};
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

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).abs())
        .sum::<f64>()
        / a.len().max(1) as f64
}

// Metal-only verification. ci/gate.sh skips this test by name;
// ci/metal_verify.sh runs it and hard-fails if no Metal adapter is available.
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
        let cpu = render(&scene, &camera, &settings).expect("CPU render");
        let gpu = ctx
            .render_scene(&scene, &camera, &settings, DebugView::Shaded)
            .expect("GPU render");

        assert_eq!(cpu.image.pixels.len(), gpu.pixels.len(), "{name}: size");
        let diff = mean_abs_diff(&cpu.image.pixels, &gpu.pixels);
        let bad_fraction = cpu
            .image
            .pixels
            .iter()
            .zip(&gpu.pixels)
            .filter(|(a, b)| (**a as i32 - **b as i32).abs() > 24)
            .count() as f64
            / cpu.image.pixels.len() as f64;

        eprintln!(
            "{name}: mean abs diff = {diff:.2}/255, bad = {bad_fraction:.3}, {:.0} ms",
            started.elapsed().as_secs_f64() * 1000.0
        );
        assert!(diff < 2.0, "{name}: mean abs diff too high ({diff:.2})");
        assert!(
            bad_fraction < 0.02,
            "{name}: too many badly different pixels ({bad_fraction:.3})"
        );
    }
}
