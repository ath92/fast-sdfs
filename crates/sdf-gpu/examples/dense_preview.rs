//! Render one dense-grid scene to a PPM for manual inspection.
//!
//!   cargo run -p sdf-gpu --example dense_preview --release -- <scene> <res> <out.ppm>

use std::env;
use std::fs;

use sdf_core::{Camera, RenderSettings, golden_scenes, thousand_spheres};
use sdf_gpu::{DebugView, GpuContext};

fn main() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let name = args.next().unwrap_or_else(|| "csg".to_string());
    let resolution: u32 = args
        .next()
        .unwrap_or_else(|| "256".to_string())
        .parse()
        .map_err(|_| "resolution must be an integer".to_string())?;
    let out = args.next().unwrap_or_else(|| "dense.ppm".to_string());

    let scene = if name == "1k_spheres" {
        thousand_spheres()
    } else {
        golden_scenes()
            .into_iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("unknown golden scene '{name}'"))?
    };

    let ctx = GpuContext::new_metal().map_err(|e| format!("Metal context: {e}"))?;
    let settings = RenderSettings {
        width: 640,
        height: 480,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    };
    let dense = ctx
        .dense_renderer(
            &scene,
            resolution,
            settings.width as u32,
            settings.height as u32,
            true,
        )
        .map_err(|e| format!("dense renderer: {e}"))?;
    dense.bake().map_err(|e| format!("bake: {e}"))?;
    dense
        .render(&Camera::default(), &settings, DebugView::Shaded)
        .map_err(|e| format!("render: {e}"))?;
    let frame = dense.read_frame().map_err(|e| format!("readback: {e}"))?;
    fs::write(&out, frame.image.to_ppm()).map_err(|e| format!("write {out}: {e}"))?;
    println!("wrote {out} (grid {resolution}^3)");
    Ok(())
}
