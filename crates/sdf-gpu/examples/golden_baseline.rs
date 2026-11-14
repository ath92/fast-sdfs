//! Capture and check the deterministic Metal golden baseline.
//!
//! Usage:
//!   cargo run -p sdf-gpu --example golden_baseline -- capture [path]
//!   cargo run -p sdf-gpu --example golden_baseline -- check [path]
//!
//! The baseline is a byte-for-byte reproducible JSON manifest at 160x120. It is
//! tied to the reference Metal adapter, so a different GPU/driver is expected to
//! produce a mismatch.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use sdf_core::{Camera, RenderSettings, compile, golden_scenes};
use sdf_gpu::{DebugView, GpuContext};
use sdf_harness::{hash_depth, hash_image, hash_normal, hash_tape, hex};

const DEFAULT_PATH: &str = "harness/baselines/metal_160x120.json";

fn settings() -> RenderSettings {
    RenderSettings {
        width: 160,
        height: 120,
        max_steps: 128,
        epsilon: 1e-4,
        max_distance: 50.0,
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
            println!("wrote baseline {}", path.display());
        }
        "check" => {
            let expected = fs::read_to_string(&path)
                .map_err(|e| format!("read {}: {e} (run `capture` first)", path.display()))?;
            let actual = capture()?;
            if expected == actual {
                println!("Metal baseline matches {}", path.display());
            } else {
                let current = Path::new("target/golden_baseline_current.json");
                let _ = fs::create_dir_all("target");
                let _ = fs::write(current, &actual);
                let line = first_diff(&expected, &actual);
                return Err(format!(
                    "Metal baseline mismatch at {}; current manifest written to {}\nfirst difference: {}",
                    path.display(),
                    current.display(),
                    line
                ));
            }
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

    let mut entries = Vec::new();
    for (name, scene) in golden_scenes() {
        let tape = compile(&scene).map_err(|e| format!("{name}: compile: {e}"))?;
        let frame = ctx
            .render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
            .map_err(|e| format!("{name}: render: {e}"))?;
        let hits = frame.gbuffer.hit.iter().filter(|&&h| h != 0).count();

        entries.push(format!(
            "    {{\"name\": \"{}\", \"tape_hash\": \"{}\", \"rgb_hash\": \"{}\", \"depth_hash\": \"{}\", \"normal_hash\": \"{}\", \"hits\": {}}}",
            json_escape(name),
            hex(hash_tape(&tape)),
            hex(hash_image(&frame.image)),
            hex(hash_depth(&frame.gbuffer)),
            hex(hash_normal(&frame.gbuffer)),
            hits
        ));
    }

    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str("  \"generated_by\": \"sdf-gpu/examples/golden_baseline.rs\",\n");
    out.push_str(&format!(
        "  \"adapter\": \"{}\",\n",
        json_escape(&info.name)
    ));
    out.push_str(&format!("  \"backend\": \"{:?}\",\n", info.backend));
    out.push_str(&format!(
        "  \"driver\": \"{}\",\n",
        json_escape(&info.driver)
    ));
    out.push_str("  \"camera\": \"default\",\n");
    out.push_str(&format!("  \"width\": {},\n", settings.width));
    out.push_str(&format!("  \"height\": {},\n", settings.height));
    out.push_str(&format!("  \"max_steps\": {},\n", settings.max_steps));
    out.push_str(&format!("  \"epsilon\": {:?},\n", settings.epsilon));
    out.push_str(&format!(
        "  \"max_distance\": {:?},\n",
        settings.max_distance
    ));
    out.push_str("  \"scenes\": [\n");
    out.push_str(&entries.join(",\n"));
    out.push_str("\n  ]\n}\n");
    Ok(out)
}

fn first_diff(expected: &str, actual: &str) -> String {
    for (index, (a, b)) in expected.lines().zip(actual.lines()).enumerate() {
        if a != b {
            return format!("line {}: expected {:?}, got {:?}", index + 1, a, b);
        }
    }
    format!(
        "line count differs: expected {}, got {}",
        expected.lines().count(),
        actual.lines().count()
    )
}

fn json_escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}
