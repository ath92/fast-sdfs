use std::time::Instant;

use sdf_core::{Camera, Preset, RenderSettings, compile};
use sdf_gpu::{DebugView, GpuContext, GpuTeacher};

fn main() -> Result<(), String> {
    let scene = Preset::Csg.build();
    let tape = compile(&scene).map_err(|e| e.to_string())?;
    let step_scale = 1.0 / scene.lipschitz().max(1.0);
    let ctx = GpuContext::new()?;
    let teacher = GpuTeacher::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        1280,
        720,
        step_scale as f32,
    )?;
    let camera = Camera::default();
    let settings = RenderSettings {
        width: 1280,
        height: 720,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    };

    for _ in 0..15 {
        teacher.render(&camera, &settings, DebugView::Shaded)?;
    }
    ctx.device()
        .poll(wgpu::PollType::Wait)
        .map_err(|e| format!("{e:?}"))?;

    let frames = 200;
    let start = Instant::now();
    for _ in 0..frames {
        teacher.render(&camera, &settings, DebugView::Shaded)?;
    }
    ctx.device()
        .poll(wgpu::PollType::Wait)
        .map_err(|e| format!("{e:?}"))?;
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "1280x720, {} tape instructions: {:.2} ms/frame ({:.1} fps)",
        tape.instruction_count(),
        elapsed * 1000.0 / frames as f64,
        frames as f64 / elapsed
    );
    Ok(())
}
