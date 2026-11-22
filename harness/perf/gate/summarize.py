#!/usr/bin/env python3
"""Summarize the 60 s gate runs and their per-transaction latency.

Usage: python3 harness/perf/gate/summarize.py
"""
import glob
import gzip
import json
import statistics

CASES = ["capsule_fixed_control", "capsule_fixed", "capsule_walk_control", "capsule_walk"]


def pct(values, fraction):
    if not values:
        return None
    values = sorted(values)
    return values[round((len(values) - 1) * fraction)]


def open_trace(path):
    plain = path[:-3] if path.endswith(".gz") else path
    if plain != path:
        return gzip.open(path, "rt")
    return open(path)


def trace_path(case, run):
    base = f"harness/perf/gate/{case}_60s_run{run}_trace.jsonl"
    return base + ".gz" if glob.glob(base + ".gz") else base


def transactions(path):
    """Start frame (recenter_* non-zero) -> next publication, by class."""
    starts = []
    out = []
    for line in open_trace(path):
        t = json.loads(line)
        edited = t["recenter_edit_changes"] > 0
        camera = t["recenter_levels"] > 0 or t["recenter_edge"] > 0
        if edited or camera:
            starts.append(
                (
                    t["completed_wall_ms"],
                    "edit+recenter" if edited and camera else "edit" if edited else "camera",
                )
            )
        if t.get("publication") and starts:
            start, kind = starts[-1]
            out.append((kind, t["completed_wall_ms"] - start))
            starts = []
    return out


def run_summary(case, run):
    j = json.load(open(f"harness/perf/gate/{case}_60s_run{run}.json"))
    c = j["cutter"]
    tr = transactions(trace_path(case, run))
    ages = [t["cutter_age_ms"] for t in map(json.loads, open_trace(trace_path(case, run))) if t["cutter_age_ms"] is not None]
    slow = sum(1 for a in ages if a > 33.3)
    very_slow = sum(1 for a in ages if a > 50.0)
    by_kind = {}
    for kind, ms in tr:
        by_kind.setdefault(kind, []).append(ms)
    return {
        "run": run,
        "frames": j["frames"],
        "frame_p95": j["frame_p95_ms"],
        "frame_p99": j["frame_p99_ms"],
        "advances": c["advances"],
        "advance_share": c["advance_share"],
        "proxy60": j.get("nominal_60hz_cutter_advance_share_proxy"),
        "age_p95": c["age_p95_ms"],
        "age_p99": c["age_p99_ms"],
        "missing": c["missing_frames"],
        "repeat": c["longest_repeated_pose_ms"],
        "ages": len(ages),
        "over33": slow,
        "over50": very_slow,
        "tx": tr,
        "by_kind": by_kind,
        "converged": j["converged"],
        "power": j.get("power_context"),
    }


def main():
    for case in CASES:
        runs = [
            run_summary(case, r)
            for r in (1, 2, 3)
            if glob.glob(f"harness/perf/gate/{case}_60s_run{r}.json")
        ]
        if not runs:
            continue
        print(f"== {case}")
        for r in runs:
            share = "—" if r["advance_share"] is None else f"{r['advance_share'] * 100:.1f}% frames"
            proxy = "—" if r["proxy60"] is None else f"{r['proxy60']:.3f}"
            age = "—" if r["age_p95"] is None else f"{r['age_p95']:.2f}"
            age99 = "—" if r["age_p99"] is None else f"{r['age_p99']:.2f}"
            print(
                f"  run {r['run']}: frames {r['frames']} · frame p95 {r['frame_p95']:.2f} "
                f"p99 {r['frame_p99']:.2f} · advances {r['advances']} ({share}) "
                f"· 60Hz {proxy} · age p95 {age} p99 {age99} "
                f"· >33.3 {r['over33']}/{r['ages']} · >50 {r['over50']} "
                f"· missing {r['missing']} · repeat {r['repeat']}"
            )
        p95s = [r["age_p95"] for r in runs if r["age_p95"] is not None]
        if p95s:
            print(f"  age p95 median {statistics.median(p95s):.2f} ms")
        kinds = {}
        for r in runs:
            for kind, values in r["by_kind"].items():
                kinds.setdefault(kind, []).extend(values)
        for kind, values in sorted(kinds.items()):
            print(
                f"  transaction {kind}: n {len(values)} · p50 {pct(values, 0.5):.0f} "
                f"p95 {pct(values, 0.95):.0f} max {max(values):.0f} ms"
            )
        print()


if __name__ == "__main__":
    main()
