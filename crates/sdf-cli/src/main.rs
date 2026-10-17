use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use sdf_core::{Camera, Preset, RenderSettings, Vec3, compile, render};

#[derive(Debug)]
struct Args {
    scene: String,
    width: usize,
    height: usize,
    out: PathBuf,
    max_steps: u32,
    epsilon: f64,
    fov_degrees: f64,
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
        }
    }
}

fn usage() -> &'static str {
    "sdf-cli — Phase 0 CPU reference renderer

Usage:
  sdf-cli [render] [options]

Options:
  --scene <sphere|box|torus|csg|smooth>   Scene preset (default: csg)
  --width <pixels>                         Image width (default: 640)
  --height <pixels>                        Image height (default: 480)
  --out <path>                             Output PPM path (default: phase0.ppm)
  --max-steps <n>                          Sphere-tracing step limit (default: 256)
  --epsilon <f64>                          Hit epsilon (default: 1e-4)
  --fov <degrees>                          Vertical field of view (default: 45)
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
    let preset = Preset::from_name(&args.scene).ok_or_else(|| {
        format!(
            "unknown scene '{}' (expected sphere|box|torus|csg|smooth)",
            args.scene
        )
    })?;
    let scene = preset.build();
    scene
        .validate()
        .map_err(|e| format!("invalid preset '{}': {e}", preset.name()))?;
    let tape = compile(&scene).map_err(|e| format!("compile failed: {e}"))?;

    let camera = Camera::new(
        Vec3::new(3.0, 2.2, 4.0),
        Vec3::ZERO,
        Vec3::Y,
        args.fov_degrees.to_radians(),
    );
    let settings = RenderSettings {
        width: args.width,
        height: args.height,
        max_steps: args.max_steps,
        epsilon: args.epsilon,
        max_distance: 100.0,
    };

    println!(
        "scene '{}': {} primitives, {} nodes, Lipschitz {:.3}",
        preset.name(),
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
    let result = render(&scene, &camera, &settings).map_err(|e| format!("render failed: {e}"))?;
    let elapsed = start.elapsed();

    fs::write(&args.out, result.image.to_ppm())
        .map_err(|e| format!("failed to write '{}': {e}", args.out.display()))?;

    let hit_rate = if result.stats.rays == 0 {
        0.0
    } else {
        result.stats.hits as f64 / result.stats.rays as f64 * 100.0
    };
    println!(
        "render: {}x{}, {:.1}% hit, {:.1} steps/ray, {:.1} ms",
        settings.width,
        settings.height,
        hit_rate,
        result.stats.steps as f64 / result.stats.rays.max(1) as f64,
        elapsed.as_secs_f64() * 1000.0
    );
    println!("wrote {}", args.out.display());
    Ok(())
}
