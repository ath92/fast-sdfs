//! Phase 3 dense-grid measurement sweep.
//!
//! This is not part of CI: it allocates large 3D textures and bakes naively.
//! Run with:
//!   cargo run -p sdf-gpu --example dense_measure --release

use std::time::Instant;

use sdf_core::{Camera, RenderSettings, compile, golden_scenes, thousand_spheres};
use sdf_gpu::{DebugView, GpuContext};

fn settings() -> RenderSettings {
    RenderSettings {
        width: 640,
        height: 360,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    }
}

struct Case {
    name: &'static str,
    resolution: u32,
    exact_refine: bool,
    scene: sdf_core::Node,
}

fn main() -> Result<(), String> {
    let ctx = GpuContext::new_metal().map_err(|e| format!("Metal context: {e}"))?;
    let info = ctx.adapter_info();
    println!("dense v0 sweep on {} ({:?})", info.name, info.backend);
    println!(
        "{:<18} {:>5} {:>6} {:>10} {:>10} {:>9} {:>8}",
        "scene", "res", "refine", "bake ms", "render ms", "memory MB", "instrs"
    );

    let mut cases = Vec::new();
    let golden = golden_scenes();
    let mut add =
        |name: &'static str, resolution: u32, exact_refine: bool, scene: sdf_core::Node| {
            cases.push(Case {
                name,
                resolution,
                exact_refine,
                scene,
            });
        };
    for (name, resolution) in [
        ("csg", 128),
        ("csg", 256),
        ("csg", 384),
        ("csg", 512),
        ("smooth_cut", 128),
        ("smooth_cut", 256),
        ("smooth_cut", 384),
        ("smooth_gear", 128),
        ("smooth_gear", 256),
        ("repeat_lattice", 128),
        ("repeat_lattice", 256),
        ("repeat_lattice", 384),
        ("menger2", 64),
    ] {
        let scene = golden
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene.clone())
            .unwrap_or_else(|| panic!("missing golden scene {name}"));
        add(name, resolution, true, scene);
    }
    add(
        "csg",
        512,
        false,
        golden.iter().find(|(n, _)| *n == "csg").unwrap().1.clone(),
    );
    add(
        "menger2",
        64,
        false,
        golden
            .iter()
            .find(|(n, _)| *n == "menger2")
            .unwrap()
            .1
            .clone(),
    );
    add("1k_spheres", 64, true, thousand_spheres());
    add("1k_spheres", 64, false, thousand_spheres());

    let camera = Camera::default();
    let settings = settings();

    for case in cases {
        let tape = compile(&case.scene).map_err(|e| format!("{}: compile: {e}", case.name))?;
        let started = Instant::now();
        let dense = ctx
            .dense_renderer(
                &case.scene,
                case.resolution,
                settings.width as u32,
                settings.height as u32,
                true,
            )
            .map_err(|e| format!("{}: dense: {e}", case.name))?;
        let alloc_ms = started.elapsed().as_secs_f64() * 1000.0;

        let started = Instant::now();
        dense
            .bake()
            .map_err(|e| format!("{}: bake: {e}", case.name))?;
        ctx.device()
            .poll(wgpu::PollType::Wait)
            .map_err(|e| format!("{}: bake poll: {e:?}", case.name))?;
        let bake_ms = started.elapsed().as_secs_f64() * 1000.0;

        let mut times = Vec::new();
        for _ in 0..5 {
            let started = Instant::now();
            dense
                .render(&camera, &settings, DebugView::Shaded)
                .map_err(|e| format!("{}: render: {e}", case.name))?;
            ctx.device()
                .poll(wgpu::PollType::Wait)
                .map_err(|e| format!("{}: render poll: {e:?}", case.name))?;
            times.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let render_ms = times[times.len() / 2];
        let memory_mb = (u64::from(case.resolution).pow(3) * 4) as f64 / 1_000_000.0;

        println!(
            "{:<18} {:>5} {:>6} {:>10.1} {:>10.1} {:>9.1} {:>8}  (alloc {:.0} ms)",
            case.name,
            case.resolution,
            if case.exact_refine { "on" } else { "off" },
            bake_ms,
            render_ms,
            memory_mb,
            tape.instruction_count(),
            alloc_ms
        );
    }

    Ok(())
}
