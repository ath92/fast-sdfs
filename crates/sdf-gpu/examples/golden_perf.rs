//! Capture and check the Metal performance baseline.
//!
//! Usage:
//!   cargo run -p sdf-gpu --example golden_perf -- capture [path]
//!   cargo run -p sdf-gpu --example golden_perf -- check [path]
//!
//! Performance is hardware-specific. The baseline is tied to the reference
//! Metal adapter and fails when p50/p95 regresses by more than 10%.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use sdf_core::{Camera, RenderSettings, compile, golden_scenes};
use sdf_gpu::{DebugView, GpuContext, GpuTeacher};

const DEFAULT_PATH: &str = "harness/perf/metal_1280x720.json";
const WARMUP: usize = 5;
const SAMPLES: usize = 20;
const REGRESSION: f64 = 1.10;
const FLOOR_MS: f64 = 1.0;

const SCENES: &[&str] = &[
    "csg",
    "smooth_cut",
    "smooth_gear",
    "trefoil_knot",
    "repeat_lattice",
    "helix_tower",
];

fn settings() -> RenderSettings {
    RenderSettings {
        width: 1280,
        height: 720,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 100.0,
    }
}

fn main() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "check".to_string());
    let path = PathBuf::from(args.next().unwrap_or_else(|| DEFAULT_PATH.to_string()));

    match command.as_str() {
        "capture" => {
            let json = capture()?;
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
            }
            fs::write(&path, json).map_err(|e| format!("write {}: {e}", path.display()))?;
            println!("wrote performance baseline {}", path.display());
        }
        "check" => {
            let baseline = fs::read_to_string(&path)
                .map_err(|e| format!("read {}: {e} (run `capture` first)", path.display()))?;
            check(&baseline, &path)?;
        }
        other => {
            return Err(format!(
                "unknown command '{other}'; expected capture or check"
            ));
        }
    }
    Ok(())
}

fn capture() -> Result<String, String> {
    let ctx = GpuContext::new_metal().map_err(|e| format!("Metal context: {e}"))?;
    let info = ctx.adapter_info();
    let camera = Camera::default();
    let settings = settings();
    let mut rows = Vec::new();

    for &name in SCENES {
        let scene = golden_scenes()
            .into_iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("missing golden scene '{name}'"))?;
        let tape = compile(&scene).map_err(|e| format!("{name}: compile: {e}"))?;
        let step_scale = 1.0 / scene.lipschitz().max(1.0);
        let teacher = GpuTeacher::new(
            ctx.device(),
            ctx.queue(),
            &tape,
            settings.width as u32,
            settings.height as u32,
            step_scale as f32,
        )
        .map_err(|e| format!("{name}: teacher: {e}"))?;

        for _ in 0..WARMUP {
            teacher
                .render(&camera, &settings, DebugView::Shaded)
                .map_err(|e| format!("{name}: warmup: {e}"))?;
        }
        ctx.device()
            .poll(wgpu::PollType::Wait)
            .map_err(|e| format!("{name}: warmup poll: {e:?}"))?;

        let mut times = Vec::with_capacity(SAMPLES);
        for _ in 0..SAMPLES {
            let start = Instant::now();
            teacher
                .render(&camera, &settings, DebugView::Shaded)
                .map_err(|e| format!("{name}: render: {e}"))?;
            ctx.device()
                .poll(wgpu::PollType::Wait)
                .map_err(|e| format!("{name}: poll: {e:?}"))?;
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let p50 = times[times.len() / 2];
        let p95 = times[((times.len() - 1) as f64 * 0.95).round() as usize];
        println!("{name}: p50 {p50:.2} ms, p95 {p95:.2} ms");
        rows.push(format!(
            "    {{\"name\": \"{}\", \"p50_ms\": {:.3}, \"p95_ms\": {:.3}}}",
            name, p50, p95
        ));
    }

    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str("  \"generated_by\": \"sdf-gpu/examples/golden_perf.rs\",\n");
    out.push_str(&format!(
        "  \"adapter\": \"{}\",\n",
        json_escape(&info.name)
    ));
    out.push_str(&format!("  \"backend\": \"{:?}\",\n", info.backend));
    out.push_str(&format!("  \"driver\": \"{}\",\n", info.driver));
    out.push_str(&format!("  \"width\": {},\n", settings.width));
    out.push_str(&format!("  \"height\": {},\n", settings.height));
    out.push_str(&format!("  \"warmup\": {WARMUP},\n"));
    out.push_str(&format!("  \"samples\": {SAMPLES},\n"));
    out.push_str("  \"scenes\": [\n");
    out.push_str(&rows.join(",\n"));
    out.push_str("\n  ]\n}\n");
    Ok(out)
}

fn check(baseline: &str, path: &Path) -> Result<(), String> {
    let baseline_adapter = top_level_string(baseline, "adapter").unwrap_or_default();
    let baseline_backend = top_level_string(baseline, "backend").unwrap_or_default();
    let current_adapter = GpuContext::new_metal()
        .map_err(|e| format!("Metal context: {e}"))?
        .adapter_info()
        .name
        .clone();
    if baseline_adapter != current_adapter {
        return Err(format!(
            "performance baseline is for adapter {baseline_adapter:?}, current adapter is {current_adapter:?}"
        ));
    }

    println!(
        "checking performance baseline {} ({}, {})",
        path.display(),
        baseline_adapter,
        baseline_backend
    );
    let mut checked = 0usize;
    for line in baseline.lines().filter(|line| line.contains("\"name\"")) {
        let name = json_string(line, "name").ok_or("baseline scene has no name")?;
        let p50 = json_number(line, "p50_ms").ok_or("baseline scene has no p50_ms")?;
        let p95 = json_number(line, "p95_ms").ok_or("baseline scene has no p95_ms")?;

        let current = measure(name)?;
        let p50_limit = p50 * REGRESSION + FLOOR_MS;
        let p95_limit = p95 * REGRESSION + FLOOR_MS;
        println!(
            "{name}: p50 {:.2} ms (limit {:.2}), p95 {:.2} ms (limit {:.2})",
            current.0, p50_limit, current.1, p95_limit
        );
        if current.0 > p50_limit {
            return Err(format!(
                "{name}: p50 regression {:.2} ms > {:.2} ms",
                current.0, p50_limit
            ));
        }
        if current.1 > p95_limit {
            return Err(format!(
                "{name}: p95 regression {:.2} ms > {:.2} ms",
                current.1, p95_limit
            ));
        }
        checked += 1;
    }
    if checked == 0 {
        return Err("baseline contains no scenes".to_string());
    }
    println!("performance baseline passed");
    Ok(())
}

fn measure(name: &str) -> Result<(f64, f64), String> {
    let ctx = GpuContext::new_metal().map_err(|e| format!("Metal context: {e}"))?;
    let scene = golden_scenes()
        .into_iter()
        .find(|(candidate, _)| *candidate == name)
        .map(|(_, scene)| scene)
        .ok_or_else(|| format!("missing golden scene '{name}'"))?;
    let tape = compile(&scene).map_err(|e| format!("{name}: compile: {e}"))?;
    let settings = settings();
    let step_scale = 1.0 / scene.lipschitz().max(1.0);
    let teacher = GpuTeacher::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        settings.width as u32,
        settings.height as u32,
        step_scale as f32,
    )
    .map_err(|e| format!("{name}: teacher: {e}"))?;

    for _ in 0..WARMUP {
        teacher
            .render(&Camera::default(), &settings, DebugView::Shaded)
            .map_err(|e| format!("{name}: warmup: {e}"))?;
    }
    ctx.device()
        .poll(wgpu::PollType::Wait)
        .map_err(|e| format!("{name}: warmup poll: {e:?}"))?;

    let mut times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        teacher
            .render(&Camera::default(), &settings, DebugView::Shaded)
            .map_err(|e| format!("{name}: render: {e}"))?;
        ctx.device()
            .poll(wgpu::PollType::Wait)
            .map_err(|e| format!("{name}: poll: {e:?}"))?;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    Ok((
        times[times.len() / 2],
        times[((times.len() - 1) as f64 * 0.95).round() as usize],
    ))
}

fn top_level_string(json: &str, key: &str) -> Option<String> {
    json.lines()
        .find(|line| line.trim_start().starts_with(&format!("\"{key}\"")))
        .and_then(|line| json_string(line, key))
        .map(str::to_string)
}

fn json_string<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let marker = format!("\"{key}\": \"");
    let start = line.find(&marker)? + marker.len();
    let rest = &line[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn json_number(line: &str, key: &str) -> Option<f64> {
    let marker = format!("\"{key}\": ");
    let start = line.find(&marker)? + marker.len();
    let rest = &line[start..];
    let end = rest
        .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn json_escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}
