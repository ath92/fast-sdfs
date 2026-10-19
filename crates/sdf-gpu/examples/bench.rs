use std::env;
use std::time::Instant;

use sdf_core::{Camera, Preset, RenderSettings, compile, golden_scenes};
use sdf_gpu::{DebugView, GpuContext, GpuTeacher};

fn main() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let width: u32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(1280);
    let height: u32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(720);
    let scene_name = args.next().unwrap_or_else(|| "csg".to_string());

    let scene = if let Some(name) = scene_name.strip_prefix("golden:") {
        golden_scenes()
            .into_iter()
            .find(|(n, _)| *n == name)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("unknown golden scene '{name}'"))?
    } else {
        Preset::from_name(&scene_name)
            .ok_or_else(|| format!("unknown preset '{scene_name}'"))?
            .build()
    };

    let tape = compile(&scene).map_err(|e| e.to_string())?;
    let step_scale = 1.0 / scene.lipschitz().max(1.0);
    let ctx = GpuContext::new()?;
    let teacher = GpuTeacher::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        width,
        height,
        step_scale as f32,
    )?;
    let camera = Camera::default();
    let settings = RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    };

    for _ in 0..10 {
        teacher.render(&camera, &settings, DebugView::Shaded)?;
    }
    ctx.device()
        .poll(wgpu::PollType::Wait)
        .map_err(|e| format!("{e:?}"))?;

    let frames = 60;
    let start = Instant::now();
    for _ in 0..frames {
        teacher.render(&camera, &settings, DebugView::Shaded)?;
    }
    ctx.device()
        .poll(wgpu::PollType::Wait)
        .map_err(|e| format!("{e:?}"))?;
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{}x{}, '{}', {} tape instructions: {:.2} ms/frame ({:.1} fps)",
        width,
        height,
        scene_name,
        tape.instruction_count(),
        elapsed * 1000.0 / frames as f64,
        frames as f64 / elapsed
    );
    Ok(())
}
