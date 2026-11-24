#!/usr/bin/env python3
"""Phase 8 gate: edit freshness and frame budget on the 2 km world.

Runs the two Phase 8 workloads from `docs/phase8-implementation-plan.md`:

- `capsule_walk_control` / `capsule_walk`: a walking camera with one trailing
  hard-subtract capsule cutter. This is the moving-edit path: the edit list is
  constant and one handle is replaced each sample.
- held brush: an additive sphere stamp every `SDF_EDIT_EVERY` frames. At 10 Hz
  (every six frames) this is the gameplay authoring baseline; at one stamp per
  frame it is the stress tier.
- mixed commands: the default add/cut/move/resize/remove sequence, used as the
  correctness gate.

The script builds the release examples, runs each case `--runs` times, parses
the JSON summaries, and prints the median of each run-level metric. It records
the machine and power state next to the raw files because Apple Silicon frame
times are not comparable across power states.

Examples:

    # Iteration: one short run per case.
    python3 scripts/phase8_gate.py --quick

    # Official gate: 10 s warm-up, 60 s measured, three runs per case.
    python3 scripts/phase8_gate.py

    # Only the cutter, on an already-built tree.
    python3 scripts/phase8_gate.py --only cutter --no-build

The script exits non-zero when a gated case misses its threshold. The 1/frame
held brush is reported as a stress tier; it is not a gate yet.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "target" / "release" / "examples"

# From docs/interactive-world-performance-plan.md §5. Phase 8 is graded at
# 720p; native 1080p acceptance is Phase 9.
THRESHOLDS = {
    "frame_p50_ms": 16.67,
    "frame_p95_ms": 20.0,
    "cutter_advance_share": 0.98,
    "cutter_age_p95_ms": 33.3,
    "edit_latency_p95_ms": 100.0,
}


def median(values):
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def fmt(value, digits=2, suffix=""):
    if value is None:
        return "—"
    return f"{value:.{digits}f}{suffix}"


def shell(command):
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=30
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def machine_name():
    return (
        shell(["sysctl", "-n", "machdep.cpu.brand_string"])
        or shell(["sysctl", "-n", "hw.model"])
        or "unknown machine"
    )


def power_state():
    text = shell(["pmset", "-g", "batt"])
    return text or "unknown power state"


def on_ac_power():
    text = power_state()
    return "AC Power" in text


def anim_env(args, scenario):
    env = os.environ.copy()
    # A time-based measurement ignores SDF_ANIM_FRAMES after the first frame,
    # but the example reserves vectors from it. Keep the cap comfortably above
    # the measured duration.
    env.update(
        {
            "SDF_ANIM_SCENARIO": scenario,
            "SDF_ANIM_MODE": "realtime",
            "SDF_ANIM_FRAMES": str(max(600, int(args.cutter_measure * 70))),
            "SDF_ANIM_WARMUP_S": str(args.cutter_warmup),
            "SDF_ANIM_MEASURE_S": str(args.cutter_measure),
            "SDF_ANIM_WIDTH": str(args.width),
            "SDF_ANIM_HEIGHT": str(args.height),
        }
    )
    if args.gpu_spans:
        env["SDF_GPU_TIMESTAMPS"] = "1"
    return env


def brush_env(args, every, held, control=False):
    env = os.environ.copy()
    total = args.brush_frames + args.brush_warmup
    env.update(
        {
            "SDF_EDIT_FRAMES": str(total),
            "SDF_EDIT_WARMUP": str(args.brush_warmup),
            "SDF_EDIT_WIDTH": str(args.width),
            "SDF_EDIT_HEIGHT": str(args.height),
            "SDF_EDIT_EVERY": str(every),
            "SDF_EDIT_PLAN_TIMINGS": "1",
        }
    )
    if args.gpu_spans:
        env["SDF_GPU_TIMESTAMPS"] = "1"
    if control:
        env["SDF_EDIT_CONTROL"] = "1"
        env["SDF_EDIT_STAGE_ALL"] = "1"
        env.pop("SDF_EDIT_HELD_BRUSH", None)
    else:
        env.pop("SDF_EDIT_CONTROL", None)
        env.pop("SDF_EDIT_STAGE_ALL", None)
        if held:
            env["SDF_EDIT_HELD_BRUSH"] = "1"
        else:
            env.pop("SDF_EDIT_HELD_BRUSH", None)
    return env


def case_definitions(args):
    all_cases = [
        {
            "name": "cutter_control",
            "kind": "animation",
            "scenario": "capsule_walk_control",
            "gated": False,
            "description": "walking camera, no cutter",
        },
        {
            "name": "cutter",
            "kind": "animation",
            "scenario": "capsule_walk",
            "gated": True,
            "description": "walking camera + trailing capsule cutter",
        },
        {
            "name": "brush_control",
            "kind": "brush",
            "every": 6,
            "held": False,
            "control": True,
            "gated": False,
            "description": "camera orbit, no edits",
        },
        {
            "name": "brush_10hz",
            "kind": "brush",
            "every": 6,
            "held": True,
            "gated": True,
            "description": "held additive brush at 10 Hz",
        },
        {
            "name": "brush_1frame",
            "kind": "brush",
            "every": 1,
            "held": True,
            "gated": False,
            "stress": True,
            "description": "held brush, one stamp per frame (stress tier)",
        },
        {
            "name": "mixed",
            "kind": "brush",
            "every": 6,
            "held": False,
            "gated": True,
            "description": "add/cut/move/resize/remove every six frames",
        },
    ]
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        known = {case["name"] for case in all_cases}
        unknown = wanted - known
        if unknown:
            raise SystemExit(
                f"unknown case(s): {', '.join(sorted(unknown))}; "
                f"expected {', '.join(sorted(known))}"
            )
        all_cases = [case for case in all_cases if case["name"] in wanted]
    return all_cases


def run_case(case, run, args, out_dir):
    if case["kind"] == "animation":
        command = [
            str(EXAMPLES / "clipmap_animation"),
            str(out_dir / f"{case['name']}_run{run}.json"),
            str(out_dir / f"{case['name']}_run{run}.jsonl"),
        ]
        env = anim_env(args, case["scenario"])
    else:
        command = [
            str(EXAMPLES / "clipmap_edit_stress"),
            str(out_dir / f"{case['name']}_run{run}.json"),
        ]
        env = brush_env(args, case["every"], case["held"], case.get("control", False))

    json_path = Path(command[1])
    if json_path.exists():
        json_path.unlink()

    completed = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True
    )
    log_path = out_dir / f"{case['name']}_run{run}.log"
    log_path.write_text(completed.stdout + completed.stderr)
    if not json_path.exists():
        raise SystemExit(
            f"{case['name']} run {run} wrote no JSON (exit {completed.returncode}); "
            f"see {log_path}"
        )
    return json.loads(json_path.read_text())


def parse_animation(data):
    cutter = data.get("cutter") or {}
    return {
        "frame_p50_ms": data.get("frame_p50_ms"),
        "frame_p95_ms": data.get("frame_p95_ms"),
        "frame_p99_ms": data.get("frame_p99_ms"),
        # The gate is "share of nominal 60 Hz refreshes", not "share of frames
        # the renderer happened to produce". When the renderer falls behind,
        # advance_share over actual frames flatters the result.
        "cutter_advance_share": data.get(
            "nominal_60hz_cutter_advance_share_proxy"
        ),
        "cutter_frame_share": cutter.get("advance_share"),
        "nominal_60hz_refreshes": data.get("nominal_60hz_refreshes"),
        "cutter_advances": cutter.get("advances"),
        "cutter_missing_frames": cutter.get("missing_frames"),
        "cutter_age_p95_ms": cutter.get("age_p95_ms"),
        "publication_rate_hz": data.get("publication_rate_hz"),
        "converged": data.get("converged"),
        "camera_converged": data.get("camera_converged"),
        "drain_failures": data.get("drain_failures"),
        "stages": data.get("stages_ms"),
        "plan_breakdown": data.get("plan_breakdown_ms"),
        "gpu_spans": data.get("gpu_spans"),
        "render_cpu_p95_ms": data.get("render_cpu_p95_ms"),
        "prefetch_p95_ms": data.get("prefetch_p95_ms"),
        "render_wait_p95_ms": data.get("render_wait_p95_ms"),
        "scope_admissions": data.get("scope_admissions"),
        "drain_frames": data.get("drain_frames"),
    }


def parse_brush(data):
    frames_to_publish = data.get("frames_to_publish") or {}
    return {
        "frame_p50_ms": data.get("frame_p50_ms"),
        "frame_p95_ms": data.get("frame_p95_ms"),
        "frame_p99_ms": data.get("frame_p99_ms"),
        "edit_latency_p50_ms": data.get("edit_latency_p50_ms"),
        "edit_latency_p95_ms": data.get("edit_latency_p95_ms"),
        "commands": data.get("commands"),
        "publications": data.get("publications"),
        "edit_publications": data.get("edit_publications"),
        "failures": data.get("failures"),
        "rejected": data.get("rejected"),
        "conservative": data.get("conservative"),
        "max_queued_revisions": data.get("max_queued_revisions"),
        "author_backpressure": data.get("author_backpressure"),
        "frames_to_publish_p95": frames_to_publish.get("p95"),
        "stages": data.get("stages_ms"),
        "plan_breakdown": data.get("plan_breakdown_ms"),
        "edit_worker": data.get("edit_worker"),
        "edit_bake": data.get("edit_bake"),
    }


def judge(case, med):
    """Return a list of failed gate names (empty means pass)."""
    if not case["gated"]:
        return []
    fails = []
    if case["kind"] == "animation":
        share = med.get("cutter_advance_share")
        if share is None or share < THRESHOLDS["cutter_advance_share"]:
            fails.append("cutter advances")
        age = med.get("cutter_age_p95_ms")
        if age is None or age > THRESHOLDS["cutter_age_p95_ms"]:
            fails.append("cutter age p95")
        if (med.get("frame_p50_ms") or 0.0) > THRESHOLDS["frame_p50_ms"]:
            fails.append("frame p50")
        if (med.get("frame_p95_ms") or 0.0) > THRESHOLDS["frame_p95_ms"]:
            fails.append("frame p95")
        if med.get("drain_failures"):
            fails.append("drain failures")
        if med.get("converged") is False:
            fails.append("not converged")
    else:
        if (med.get("edit_latency_p95_ms") or 0.0) > THRESHOLDS["edit_latency_p95_ms"]:
            fails.append("edit p95")
        if (med.get("frame_p95_ms") or 0.0) > THRESHOLDS["frame_p95_ms"]:
            fails.append("frame p95")
        if med.get("failures"):
            fails.append("failures")
        if med.get("rejected"):
            fails.append("rejected")
        if med.get("conservative"):
            fails.append("conservative fallback")
        commands = med.get("commands")
        published = med.get("edit_publications")
        if commands is not None and published is not None and published < commands:
            fails.append("unpublished commands")
    return fails


def aggregate(runs):
    keys = set()
    for run in runs:
        keys.update(run.keys())
    med = {}
    for key in keys:
        if key in {"converged", "camera_converged"}:
            values = [run.get(key) for run in runs]
            med[key] = all(value is not None and bool(value) for value in values)
            continue
        values = [
            run.get(key)
            for run in runs
            if isinstance(run.get(key), (int, float))
            and not isinstance(run.get(key), bool)
        ]
        med[key] = median(values) if values else None
    return med


def main():
    parser = argparse.ArgumentParser(
        description="Run the Phase 8 gate on the 2 km world."
    )
    parser.add_argument("--runs", type=int, default=3, help="runs per case")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="short iteration mode: 2 s/8 s cutter, 90 measured brush frames, one run",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--cutter-warmup", type=float, default=10.0, help="seconds"
    )
    parser.add_argument(
        "--cutter-measure", type=float, default=60.0, help="seconds"
    )
    parser.add_argument(
        "--brush-frames", type=int, default=240, help="measured frames"
    )
    parser.add_argument(
        "--brush-warmup", type=int, default=60, help="unmeasured frames"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="default: harness/perf/experiments/phase8_gate_<date>",
    )
    parser.add_argument(
        "--only", default=None, help="comma-separated case names"
    )
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument(
        "--gpu-spans",
        action="store_true",
        help="enable SDF_GPU_TIMESTAMPS for bake/copy/trace spans (profiling overhead)",
    )
    args = parser.parse_args()

    if args.quick:
        args.runs = 1
        args.cutter_warmup = 2.0
        args.cutter_measure = 8.0
        args.brush_frames = 90
        args.brush_warmup = 30

    if args.out_dir is None:
        args.out_dir = (
            ROOT
            / "harness"
            / "perf"
            / "experiments"
            / f"phase8_gate_{datetime.now().date().isoformat()}"
        )
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_build:
        print("building release examples...", flush=True)
        build = subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "-p",
                "sdf-gpu",
                "--example",
                "clipmap_animation",
                "--example",
                "clipmap_edit_stress",
            ],
            cwd=ROOT,
        )
        if build.returncode != 0:
            raise SystemExit("release build failed")

    for example in ("clipmap_animation", "clipmap_edit_stress"):
        if not (EXAMPLES / example).exists():
            raise SystemExit(f"missing {EXAMPLES / example}; build with --release")

    cases = case_definitions(args)
    machine = machine_name()
    power = power_state()
    print(f"Phase 8 gate — {machine}")
    print(f"power: {power.replace(chr(10), ' | ')}")
    if not on_ac_power():
        print("WARNING: not on AC power; absolute frame times may be degraded")
    print(
        f"{'case':<20} {'runs':>4} {'frame p50':>9} {'frame p95':>9} "
        f"{'advance':>8} {'age p95':>8} {'edit p95':>9} {'pubs':>5}  verdict"
    )

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "machine": machine,
        "power": power,
        "ac_power": on_ac_power(),
        "thresholds": THRESHOLDS,
        "width": args.width,
        "height": args.height,
        "quick": args.quick,
        "runs_requested": args.runs,
        "cutter_warmup_s": args.cutter_warmup,
        "cutter_measure_s": args.cutter_measure,
        "brush_frames": args.brush_frames,
        "brush_warmup_frames": args.brush_warmup,
        "cases": [],
    }

    any_failed = False
    for case in cases:
        runs = []
        for run in range(1, args.runs + 1):
            print(f"  running {case['name']} ({run}/{args.runs})...", flush=True)
            data = run_case(case, run, args, out_dir)
            runs.append(
                parse_animation(data)
                if case["kind"] == "animation"
                else parse_brush(data)
            )
        med = aggregate(runs)
        fails = judge(case, med)
        any_failed = any_failed or bool(fails)
        if case.get("stress"):
            verdict = "stress"
        elif not case["gated"]:
            verdict = "ref"
        elif fails:
            verdict = "FAIL: " + ", ".join(fails)
        else:
            verdict = "PASS"
        summary["cases"].append(
            {
                "name": case["name"],
                "description": case["description"],
                "gated": case["gated"],
                "stress": bool(case.get("stress")),
                "runs": runs,
                "median": med,
                "verdict": verdict,
                "failures": fails,
            }
        )
        print(
            f"{case['name']:<20} {len(runs):>4} {fmt(med.get('frame_p50_ms')):>9} "
            f"{fmt(med.get('frame_p95_ms')):>9} "
            f"{fmt(None if med.get('cutter_advance_share') is None else med['cutter_advance_share'] * 100, 1, '%'):>8} "
            f"{fmt(med.get('cutter_age_p95_ms')):>8} "
            f"{fmt(med.get('edit_latency_p95_ms')):>9} "
            f"{fmt(med.get('edit_publications') or med.get('cutter_advances'), 0):>5}  "
            f"{verdict}"
        )

    (out_dir / "gate_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (out_dir / "power.txt").write_text(power + "\n")
    print(f"\nwrote {out_dir / 'gate_summary.json'}")
    if any_failed:
        print("PHASE 8 GATE: FAIL")
        return 1
    print("PHASE 8 GATE: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
