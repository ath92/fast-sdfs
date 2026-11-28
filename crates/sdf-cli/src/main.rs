use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use sdf_core::examples::{example_materials, example_pose};
use sdf_core::{
    Camera, Preset, RenderSettings, compile, example_scenes, golden_scenes,
    render_frame_with_materials,
};
use sdf_gpu::{DebugView, GpuContext};

#[derive(Debug)]
struct Args {
    scene: String,
    width: usize,
    height: usize,
    out: PathBuf,
    max_steps: u32,
    epsilon: f64,
    fov_degrees: f64,
    backend: String,
    debug: String,
    grid: u32,
    bricks: u32,
    brickmap_mode: String,
    list_scenes: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            scene: "csg".to_string(),
            width: 640,
            height: 480,
            out: PathBuf::from("phase0.ppm"),
            max_steps: 256,
            epsilon: 1e-4,
            fov_degrees: 45.0,
            backend: "cpu".to_string(),
            debug: "shaded".to_string(),
            grid: 256,
            bricks: 64,
            brickmap_mode: "exact".to_string(),
            list_scenes: false,
        }
    }
}

fn usage() -> &'static str {
    "sdf-cli — SDF reference and dense renderer

Usage:
  sdf-cli [render] [options]

Options:
  --scene <name>                           Preset, golden:<name>, or example:<name> (default: csg)
  --width <pixels>                         Image width (default: 640)
  --height <pixels>                        Image height (default: 480)
  --out <path>                             Output PPM path (default: phase0.ppm)
  --max-steps <n>                          Sphere-tracing step limit (default: 256)
  --epsilon <f64>                          Hit epsilon (default: 1e-4)
  --fov <degrees>                          Vertical field of view (default: 45)
  --backend <cpu|gpu|dense|brickmap>      Render backend (default: cpu)
  --debug <shaded|depth|normal|steps|hit|sdf|shadow>  GPU/dense/brickmap debug view (default: shaded)
  --grid <n>                               Dense grid resolution, 8..=512 (default: 256)
  --bricks <n>                             Brickmap top-level grid (Phase 4: 64)
  --brickmap-mode <exact|lossy>            Brickmap hit mode (default: exact)
  --list-scenes                            List preset, golden, and example scene names
  -h, --help                               Show this help
"
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = env::args().skip(1);

    if let Some(first) = it.next() {
        match first.as_str() {
            "render" => {}
            "-h" | "--help" => {
                print!("{}", usage());
                std::process::exit(0);
            }
            other if other.starts_with('-') => {
                // Allow `sdf-cli --scene ...` without an explicit `render`.
                parse_option(other, &mut it, &mut args)?;
            }
            other => return Err(format!("unknown command '{other}'")),
        }
    }

    while let Some(arg) = it.next() {
        if arg == "-h" || arg == "--help" {
            print!("{}", usage());
            std::process::exit(0);
        }
        parse_option(&arg, &mut it, &mut args)?;
    }

    if args.width == 0 || args.height == 0 {
        return Err("width and height must be > 0".to_string());
    }
    if args.width > 4096 || args.height > 4096 {
        return Err("width/height above 4096 are not supported in Phase 0".to_string());
    }
    if args.max_steps == 0 {
        return Err("max-steps must be > 0".to_string());
    }
    if !(args.epsilon.is_finite() && args.epsilon > 0.0) {
        return Err("epsilon must be finite and > 0".to_string());
    }
    if !(args.fov_degrees.is_finite() && args.fov_degrees > 0.0 && args.fov_degrees < 179.0) {
        return Err("fov must be in (0, 179) degrees".to_string());
    }
    if args.backend != "cpu"
        && args.backend != "gpu"
        && args.backend != "dense"
        && args.backend != "brickmap"
    {
        return Err("--backend must be cpu, gpu, dense, or brickmap".to_string());
    }
    if args.grid < 8 || args.grid > 512 {
        return Err("--grid must be in 8..=512".to_string());
    }
    if args.bricks != 64 {
        return Err("--bricks must be 64 in Phase 4".to_string());
    }
    if sdf_gpu::BrickmapRenderMode::from_name(&args.brickmap_mode).is_none() {
        return Err("--brickmap-mode must be exact or lossy".to_string());
    }
    if DebugView::from_name(&args.debug).is_none() {
        return Err("--debug must be shaded|depth|normal|steps|hit|sdf|shadow".to_string());
    }

    Ok(args)
}

fn parse_option(
    arg: &str,
    it: &mut impl Iterator<Item = String>,
    args: &mut Args,
) -> Result<(), String> {
    let mut value = || {
        it.next()
            .ok_or_else(|| format!("option '{arg}' needs a value"))
    };
    match arg {
        "--scene" => args.scene = value()?,
        "--width" => {
            args.width = value()?
                .parse()
                .map_err(|_| "--width expects an integer".to_string())?
        }
        "--height" => {
            args.height = value()?
                .parse()
                .map_err(|_| "--height expects an integer".to_string())?
        }
        "--out" => args.out = PathBuf::from(value()?),
        "--max-steps" => {
            args.max_steps = value()?
                .parse()
                .map_err(|_| "--max-steps expects an integer".to_string())?
        }
        "--epsilon" => {
            args.epsilon = value()?
                .parse()
                .map_err(|_| "--epsilon expects a number".to_string())?
        }
        "--fov" => {
            args.fov_degrees = value()?
                .parse()
                .map_err(|_| "--fov expects a number".to_string())?
        }
        "--backend" => args.backend = value()?,
        "--debug" => args.debug = value()?,
        "--grid" => {
            args.grid = value()?
                .parse()
                .map_err(|_| "--grid expects an integer".to_string())?
        }
        "--bricks" => {
            args.bricks = value()?
                .parse()
                .map_err(|_| "--bricks expects an integer".to_string())?
        }
        "--brickmap-mode" => args.brickmap_mode = value()?,
        "--list-scenes" => args.list_scenes = true,
        other => return Err(format!("unknown option '{other}' (try --help)")),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    if args.list_scenes {
        println!("presets: sphere box torus csg smooth");
        print!("golden: ");
        for (name, _) in golden_scenes() {
            print!("{name} ");
        }
        println!();
        print!("examples: ");
        for (name, _) in example_scenes() {
            print!("{name} ");
        }
        println!();
        return Ok(());
    }

    let (label, scene) = if let Some(name) = args.scene.strip_prefix("golden:") {
        let found = golden_scenes()
            .into_iter()
            .find(|(n, _)| *n == name)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("unknown golden scene '{name}' (try --list-scenes)"))?;
        (format!("golden:{name}"), found)
    } else if let Some(name) = args.scene.strip_prefix("example:") {
        let found = example_scenes()
            .into_iter()
            .find(|(n, _)| *n == name)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("unknown example scene '{name}' (try --list-scenes)"))?;
        (format!("example:{name}"), found)
    } else if let Some(preset) = Preset::from_name(&args.scene) {
        (preset.name().to_string(), preset.build())
    } else {
        // Bare golden/example names are accepted for convenience.
        example_scenes()
            .into_iter()
            .find(|(n, _)| *n == args.scene)
            .map(|(n, scene)| (format!("example:{n}"), scene))
            .or_else(|| {
                golden_scenes()
                    .into_iter()
                    .find(|(n, _)| *n == args.scene)
                    .map(|(n, scene)| (format!("golden:{n}"), scene))
            })
            .ok_or_else(|| {
                format!(
                    "unknown scene '{}' (expected a preset, golden:<name>, or example:<name>; try --list-scenes)",
                    args.scene
                )
            })?
    };
    scene
        .validate()
        .map_err(|e| format!("invalid scene '{label}': {e}"))?;
    let tape = compile(&scene).map_err(|e| format!("compile failed: {e}"))?;

    let example = label.strip_prefix("example:").unwrap_or_default();
    let materials = example_materials(example);
    let mut camera = Camera::default();
    let pose = example_pose(example);
    if let Some(pose) = pose {
        camera.eye = pose.eye;
        camera.target = pose.target;
    }
    camera.fov_y = args.fov_degrees.to_radians();
    let settings = RenderSettings {
        width: args.width,
        height: args.height,
        max_steps: args.max_steps,
        epsilon: args.epsilon,
        max_distance: pose.map_or(100.0, |_| {
            let bounds = scene.aabb();
            (camera.eye - bounds.center()).length() + bounds.size().length()
        }),
    };

    println!(
        "scene '{}': {} primitives, {} nodes, Lipschitz {:.3}",
        label,
        scene.primitive_count(),
        scene.node_count(),
        scene.lipschitz()
    );
    println!(
        "tape: {} instructions, {} registers, {} constants",
        tape.instruction_count(),
        tape.register_count(),
        tape.constants().len()
    );

    let start = Instant::now();
    if args.backend == "brickmap" {
        let debug = DebugView::from_name(&args.debug).expect("validated debug view");
        let mode = sdf_gpu::BrickmapRenderMode::from_name(&args.brickmap_mode)
            .expect("validated brickmap mode");
        let ctx = GpuContext::new_metal().map_err(|e| format!("GPU init failed: {e}"))?;
        let config = sdf_gpu::BrickmapConfig {
            bake_source: sdf_gpu::BakeSource::PrunedTapes,
            brick_grid: args.bricks,
            width: settings.width as u32,
            height: settings.height as u32,
            render_mode: mode,
        };
        let mut renderer = ctx
            .brickmap_renderer(&scene, config)
            .map_err(|e| format!("brickmap init failed: {e}"))?;
        if !materials.is_empty() {
            renderer.set_materials(materials)?;
        }
        let build_start = Instant::now();
        renderer
            .build()
            .map_err(|e| format!("brickmap build failed: {e}"))?;
        let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;
        let render_start = Instant::now();
        renderer
            .render(&camera, &settings, debug)
            .map_err(|e| format!("brickmap render failed: {e}"))?;
        ctx.wait()
            .map_err(|e| format!("brickmap render poll failed: {e}"))?;
        let render_ms = render_start.elapsed().as_secs_f64() * 1000.0;
        let frame = renderer
            .read_frame()
            .map_err(|e| format!("brickmap readback failed: {e}"))?;
        let stats = renderer.stats();
        fs::write(&args.out, frame.image.to_ppm())
            .map_err(|e| format!("failed to write '{}': {e}", args.out.display()))?;
        let counters = renderer.read_counters().unwrap_or_default();
        println!(
            "render (brickmap, grid {}, mode {}, {}): {}x{}, build {:.1} ms (plan {:.1} ms, bake {:.1} ms), render {:.1} ms, slots {}/{}, tapes {} ({:.1} MiB{}), persistent {:.1} MiB, peak {:.1} MiB",
            args.bricks,
            mode.short(),
            debug.label(),
            settings.width,
            settings.height,
            build_ms,
            stats.plan_ms,
            stats.bake_ms,
            render_ms,
            stats.slots,
            stats.capacity,
            stats.tape_count,
            stats.tape_bytes as f64 / (1024.0 * 1024.0),
            if stats.tape_budget_exceeded {
                ", tape budget exceeded: global tape"
            } else {
                ""
            },
            stats.persistent_bytes as f64 / (1024.0 * 1024.0),
            stats.peak_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "trace counters: {:.2} bricks/ray, {:.3} bracket scans/ray, {:.3} near-hit scans/ray, {:.3} coverage/field scans/ray",
            counters.bricks_per_ray(),
            counters.brackets_per_ray(),
            counters.near_scans_per_ray(),
            counters.coverage_scans_per_ray()
        );
        println!("wrote {}", args.out.display());
        return Ok(());
    }

    if args.backend == "dense" {
        let debug = DebugView::from_name(&args.debug).expect("validated debug view");
        let ctx = GpuContext::new_metal().map_err(|e| format!("GPU init failed: {e}"))?;
        let dense = ctx
            .dense_renderer(
                &scene,
                args.grid,
                settings.width as u32,
                settings.height as u32,
                true,
            )
            .map_err(|e| format!("dense init failed: {e}"))?;
        if !materials.is_empty() {
            dense.set_materials(materials)?;
        }

        let aabb = scene.aabb();
        println!(
            "dense grid: min {:?}, extent {:?}; scene AABB {:?}..{:?}",
            dense.grid_min(),
            dense.grid_extent(),
            aabb.min,
            aabb.max
        );
        let bake_start = Instant::now();
        dense
            .bake()
            .map_err(|e| format!("dense bake failed: {e}"))?;
        ctx.wait()
            .map_err(|e| format!("dense bake poll failed: {e}"))?;
        let bake_ms = bake_start.elapsed().as_secs_f64() * 1000.0;

        let render_start = Instant::now();
        dense
            .render(&camera, &settings, debug)
            .map_err(|e| format!("dense render failed: {e}"))?;
        ctx.wait()
            .map_err(|e| format!("dense render poll failed: {e}"))?;
        let render_ms = render_start.elapsed().as_secs_f64() * 1000.0;
        let frame = dense
            .read_frame()
            .map_err(|e| format!("dense readback failed: {e}"))?;

        fs::write(&args.out, frame.image.to_ppm())
            .map_err(|e| format!("failed to write '{}': {e}", args.out.display()))?;
        println!(
            "render (dense, grid {}, {}): {}x{}, bake {:.1} ms, render {:.1} ms",
            args.grid,
            debug.label(),
            settings.width,
            settings.height,
            bake_ms,
            render_ms
        );
        println!("wrote {}", args.out.display());
        return Ok(());
    }

    if args.backend == "gpu" {
        let debug = DebugView::from_name(&args.debug).expect("validated debug view");
        let ctx = GpuContext::new().map_err(|e| format!("GPU init failed: {e}"))?;
        let image = ctx
            .render_scene_with_materials(&scene, materials, &camera, &settings, debug)
            .map_err(|e| format!("GPU render failed: {e}"))?;
        let elapsed = start.elapsed();
        fs::write(&args.out, image.to_ppm())
            .map_err(|e| format!("failed to write '{}': {e}", args.out.display()))?;
        println!(
            "render (gpu, {}): {}x{}, {:.1} ms",
            debug.label(),
            settings.width,
            settings.height,
            elapsed.as_secs_f64() * 1000.0
        );
        println!("wrote {}", args.out.display());
        return Ok(());
    }

    let result = render_frame_with_materials(&scene, materials, &camera, &settings)
        .map_err(|e| format!("render failed: {e}"))?;
    let elapsed = start.elapsed();

    fs::write(&args.out, result.image.to_ppm())
        .map_err(|e| format!("failed to write '{}': {e}", args.out.display()))?;

    let hit_rate = if result.stats.rays == 0 {
        0.0
    } else {
        result.stats.hits as f64 / result.stats.rays as f64 * 100.0
    };
    println!(
        "render (cpu): {}x{}, {:.1}% hit, {:.1} steps/ray, {:.1} ms",
        settings.width,
        settings.height,
        hit_rate,
        result.stats.steps as f64 / result.stats.rays.max(1) as f64,
        elapsed.as_secs_f64() * 1000.0
    );
    println!("wrote {}", args.out.display());
    Ok(())
}
