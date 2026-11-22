#!/usr/bin/env python3
"""Summarize clipmap edit-performance traces.

Reads the viewer frame CSV (`SDF_VIEWER_TRACE`), the edit event CSV
(`SDF_EDIT_TRACE`), and the GPU span JSONL (`SDF_GPU_SPANS`) and prints the
numbers the edit-performance work needs: redraw percentiles, edit latency from
stamp to first presented image, per-level bake work, and GPU bake/copy/trace
time.

    scripts/edit_perf.py --before /tmp/before --after /tmp/after
    scripts/edit_perf.py /tmp/run/iso9-1.csv --json /tmp/iso9.json
    scripts/edit_perf.py --frames /tmp/run/frames.csv --events /tmp/run/events.csv

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Any

# The first redraw of a viewer run contains the initial stack build (seconds).
# It is excluded from pacing percentiles and reported separately.
WARMUP_FRAMES = 1


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[min(index, len(ordered) - 1)]


def number(value: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def load_frames(path: str) -> dict[str, Any]:
    rows = read_csv(path)
    redraw = [number(row["redraw_start_us"]) for row in rows]
    redraw = [value for value in redraw if value is not None]
    gaps = [(b - a) / 1000.0 for a, b in zip(redraw, redraw[1:])]
    warmup = gaps[0] if gaps else 0.0
    steady = gaps[WARMUP_FRAMES:]
    published = [
        row
        for row in rows
        if row.get("stream_published_revision") not in ("", None)
    ]
    atlas = [
        int(row["stream_atlas_in_use"])
        for row in rows
        if number(row.get("stream_atlas_in_use")) is not None
    ]
    pending = [
        int(row["stream_pending"])
        for row in rows
        if number(row.get("stream_pending")) is not None
    ]
    edit_publications = [
        row for row in published if number(row.get("stream_visible_bakes")) or True
    ]
    # A revision the viewer presented, in first-presented order.
    presented: list[tuple[float, int]] = []
    seen: set[int] = set()
    for row in rows:
        revision = number(row.get("present_image_revision"))
        at = number(row.get("present_call_us"))
        if revision is None or at is None:
            continue
        revision = int(revision)
        if revision in seen:
            continue
        seen.add(revision)
        presented.append((at / 1000.0, revision))

    return {
        "frames": len(rows),
        "warmup_ms": warmup,
        "redraw_p50": percentile(steady, 0.50),
        "redraw_p95": percentile(steady, 0.95),
        "redraw_p99": percentile(steady, 0.99),
        "redraw_worst": max(steady) if steady else 0.0,
        "redraw_mean": sum(steady) / len(steady) if steady else 0.0,
        "publications": len(published),
        "edit_publications": len(
            [row for row in published if row.get("stream_upload_bytes") not in ("", None)]
        ),
        "edit_publications_per_s": (
            len(published)
            / (sum(steady) / 1000.0)
            if steady and len(published)
            else 0.0
        ),
        "pending_at_release": pending[-1] if pending else 0,
        "peak_atlas_slots": max(atlas) if atlas else 0,
        "baked_total": sum(
            int(row["stream_visible_bakes"])
            for row in rows
            if number(row.get("stream_visible_bakes")) is not None
        ),
        "upload_bytes": sum(
            int(row["stream_upload_bytes"])
            for row in rows
            if number(row.get("stream_upload_bytes")) is not None
        ),
        "presented": presented,
    }


def load_events(path: str) -> dict[str, Any]:
    rows = read_csv(path)
    stamps: dict[int, dict[str, Any]] = {}
    revisions: dict[int, dict[str, Any]] = {}
    bakes: dict[tuple[int, int], dict[str, Any]] = defaultdict(dict)
    for row in rows:
        event = row["event"]
        stamp = number(row.get("stamp"))
        revision = number(row.get("revision"))
        if event == "stamp" and stamp is not None:
            stamps.setdefault(int(stamp), {"t_us": number(row["t_us"]), "t_queued": None})
        elif event == "queued" and stamp is not None:
            entry = stamps.setdefault(int(stamp), {"t_us": None, "t_queued": None})
            entry["t_queued"] = number(row["t_us"])
            entry["revision"] = int(revision) if revision is not None else None
        elif (
            event == "worker"
            and revision is not None
            and row.get("note") == "cpu plan"
        ):
            # Phase rows share the event name; only the summary row is the wall
            # time of the whole worker.
            revisions.setdefault(int(revision), {})["worker_us"] = number(row["host_us"])
            revisions[int(revision)]["worker_bricks"] = number(row.get("bricks"))
            revisions[int(revision)]["worker_threads"] = number(row.get("threads"))
        elif event == "bake" and revision is not None:
            level = int(number(row["level"]) or 0)
            bakes[(int(revision), level)] = {
                "bricks": number(row.get("bricks")),
                "active_refs": number(row.get("active_refs")),
                "chunks": number(row.get("chunks")),
                "host_us": number(row.get("host_us")),
            }
        elif event == "publish" and revision is not None:
            entry = revisions.setdefault(int(revision), {})
            entry["t_publish"] = number(row["t_us"])
            entry["bricks"] = number(row.get("bricks"))
            entry["bytes"] = number(row.get("bytes"))
            entry["backlog"] = number(row.get("backlog"))
        elif event == "present" and revision is not None:
            entry = revisions.setdefault(int(revision), {})
            entry.setdefault("t_present", number(row["t_us"]))
    return {"stamps": stamps, "revisions": revisions, "bakes": bakes}


def load_spans(path: str) -> dict[str, Any]:
    per_level: dict[int, dict[str, float]] = defaultdict(
        lambda: {"bake_ns": 0.0, "copies_ns": 0.0, "jobs": 0.0}
    )
    trace_ns: list[float] = []
    revision = None
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        span = json.loads(line)
        kind = span["kind"]
        if kind.startswith("bake-l"):
            entry = per_level[int(span["level"])]
            entry["bake_ns"] += span["duration_ns"]
            entry["jobs"] = max(entry["jobs"], span["jobs"])
            revision = revision or span["revision"]
        elif kind.startswith("copies-l"):
            per_level[int(span["level"])]["copies_ns"] += span["duration_ns"]
        elif kind == "trace":
            trace_ns.append(span["duration_ns"])
    return {
        "per_level": dict(per_level),
        "trace_p50_ms": percentile([value / 1e6 for value in trace_ns], 0.5),
        "trace_p95_ms": percentile([value / 1e6 for value in trace_ns], 0.95),
        "trace_frames": len(trace_ns),
        "revision": revision,
    }


def summarize(name: str, frames: str | None, events: str | None, spans: str | None) -> dict[str, Any]:
    result: dict[str, Any] = {"run": name}
    if frames:
        result["frames"] = load_frames(frames)
    if events:
        result["events"] = load_events(events)
    if spans:
        result["spans"] = load_spans(spans)
    return result


def edit_latencies(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Stamp → present latency, matched through the authored revision."""
    events = result.get("events")
    frames = result.get("frames")
    if not events or not frames:
        return []
    presented_at = {revision: at for at, revision in frames["presented"]}
    stamps_by_revision = defaultdict(list)
    for stamp_id, stamp in events["stamps"].items():
        stamps_by_revision[stamp.get("revision")].append((stamp_id, stamp))
    out = []
    for revision, entry in sorted(events["revisions"].items()):
        present = entry.get("t_present")
        if present is None:
            present = presented_at.get(revision)
            present = present * 1000.0 if present is not None else None
        if present is None:
            continue
        for stamp_id, stamp in stamps_by_revision.get(revision, [(None, {})]):
            stamp_time = stamp.get("t_us")
            out.append(
                {
                    "revision": revision,
                    "stamp": stamp_id,
                    "latency_ms": (present - stamp_time) / 1000.0 if stamp_time is not None else None,
                    "worker_ms": (entry.get("worker_us") or 0.0) / 1000.0,
                    "bricks": entry.get("bricks"),
                    "backlog": entry.get("backlog"),
                }
            )
    return out


def print_report(results: list[dict[str, Any]]) -> None:
    header = (
        f"{'run':<18}{'frames':>7}{'p50':>8}{'p95':>8}{'p99':>8}{'worst':>8}"
        f"{'pubs':>6}{'pend':>6}{'slots':>8}{'baked':>8}{'trace p50':>11}{'latency':>9}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        frames = result.get("frames") or {}
        spans = result.get("spans") or {}
        latencies = [item["latency_ms"] for item in edit_latencies(result) if item["latency_ms"]]
        latency_text = f"{max(latencies):.0f}" if latencies else "-"
        print(
            f"{result['run']:<18}"
            f"{frames.get('frames', 0):>7}"
            f"{frames.get('redraw_p50', 0.0):>8.2f}"
            f"{frames.get('redraw_p95', 0.0):>8.2f}"
            f"{frames.get('redraw_p99', 0.0):>8.2f}"
            f"{frames.get('redraw_worst', 0.0):>8.2f}"
            f"{frames.get('publications', 0):>6}"
            f"{frames.get('pending_at_release', 0):>6}"
            f"{frames.get('peak_atlas_slots', 0):>8}"
            f"{frames.get('baked_total', 0):>8}"
            f"{spans.get('trace_p50_ms', 0.0):>11.2f}"
            f"{latency_text:>9}"
        )
    print()

    for result in results:
        latencies = edit_latencies(result)
        if not latencies:
            continue
        print(f"{result['run']}: edits (stamp → present)")
        for item in latencies:
            latency = item["latency_ms"]
            stamp = item["stamp"]
            print(
                f"  revision {item['revision']:>3}  "
                f"{f'stamp {stamp}  ' if stamp is not None else ''}"
                f"{'latency %7.1f ms' % latency if latency is not None else 'latency       -'}  "
                f"worker {item['worker_ms']:6.1f} ms  "
                f"bricks {str(item['bricks']):>5}  backlog {item['backlog']}"
            )
        print()

    for result in results:
        spans = result.get("spans")
        if not spans or not spans.get("per_level"):
            continue
        print(f"{result['run']}: GPU bake by level (revision {spans['revision']})")
        total = 0.0
        for level, entry in sorted(spans["per_level"].items()):
            bake = entry["bake_ns"] / 1e6
            copies = entry["copies_ns"] / 1e6
            total += bake + copies
            print(
                f"  level {level:>2}  jobs {int(entry['jobs']):>4}  "
                f"bake {bake:7.2f} ms  copies {copies:6.2f} ms"
            )
        print(f"  total bake+copies {total:.2f} ms · trace p50 {spans['trace_p50_ms']:.2f} ms")
        print()


def collect(paths: list[str]) -> list[dict[str, Any]]:
    results = []
    for path in paths:
        if os.path.isdir(path):
            frames = sorted(glob.glob(os.path.join(path, "*-frames-*.csv")))
            events = sorted(glob.glob(os.path.join(path, "*-events-*.csv")))
            spans = sorted(glob.glob(os.path.join(path, "*-spans-*.jsonl")))
            for frames_path in frames:
                stem = os.path.basename(frames_path).replace("-frames-", "-")
                matching_events = [
                    candidate for candidate in events if stem.split("-")[0] in candidate
                ]
                matching_spans = [
                    candidate for candidate in spans if stem.split("-")[0] in candidate
                ]
                results.append(
                    summarize(
                        os.path.basename(frames_path),
                        frames_path,
                        matching_events[0] if matching_events else None,
                        matching_spans[0] if matching_spans else None,
                    )
                )
            continue
        name = os.path.basename(path)
        events = path.replace("-frames-", "-events-").replace(".csv", ".csv")
        spans = path.replace("-frames-", "-spans-").replace(".csv", ".jsonl")
        results.append(
            summarize(
                name,
                path,
                events if events != path and os.path.exists(events) else None,
                spans if spans != path and os.path.exists(spans) else None,
            )
        )
    return results


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="frame CSV, or a directory of runs")
    parser.add_argument("--frames", help="explicit frame CSV")
    parser.add_argument("--events", help="explicit edit event CSV")
    parser.add_argument("--spans", help="explicit GPU span JSONL")
    parser.add_argument("--json", help="write the summary as JSON here")
    args = parser.parse_args(argv)

    if args.frames:
        results = [summarize(os.path.basename(args.frames), args.frames, args.events, args.spans)]
    else:
        results = collect(args.paths)
    if not results:
        print("no traces found", file=sys.stderr)
        return 1
    print_report(results)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(results, handle, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
