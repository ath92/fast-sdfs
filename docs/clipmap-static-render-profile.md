# Static clipmap render profile

On Apple M4 Pro / Metal, the 1080p clipmap trace misses the plan’s 11–12 ms p95 target in both outdoor views. The default ground-level view took **21.33 ms p95**, the elevated view took **19.00 ms**, and the enclosed cave took **7.65 ms**. Turning off selective detail or switching to field normals did not bring either outdoor view into budget.

## Measurement

This November 20, 2026 release probe ran on battery power, starting at 80%. It used the working tree based on `6497233a95a2973a1001d7f773376a30da9c91e0`, the default seed-0 2 km world with 1,503 edits (fingerprint `0x230757f91b9fab7d`), nine ring levels, and a shared 512³ atlas. The cameras use the committed world poses at 45° vertical field of view. In particular, `hero_eye` uses the world’s ground-level pose. The existing animation `static_control` uses a different eye and target.

Each case rebuilt world resources before 12 warm-up and 72 measured frames. The sample spans render encoding, submission, and a serial GPU completion fence. Build time and the one counter readback per case are outside the timing samples. The run had one sample set per case in a fixed order, with no GPU timestamps, window composition, display timing, or image parity checks. Power source was recorded at run start. GPU clock and thermal state were unrecorded.

| Internal size and setting | `hero_eye` p50 / p95 (ms) | `hero_air` p50 / p95 (ms) | `cave` p50 / p95 (ms) |
| --- | ---: | ---: | ---: |
| 1920×1080, atlas normals and detail | 21.22 / 21.33 | 17.76 / 19.00 | 7.60 / 7.65 |
| 1600×900, atlas normals and detail | 19.23 / 21.39 | 13.89 / 13.95 | 5.10 / 6.37 |
| 1280×720, atlas normals and detail | 12.56 / 13.98 | 8.87 / 10.15 | 3.83 / 5.09 |
| 1920×1080, field normals and detail | 22.73 / 23.98 | 17.69 / 17.75 | 7.60 / 7.65 |
| 1920×1080, atlas normals and detail off | 20.01 / 20.33 | 16.44 / 16.51 | 6.34 / 7.62 |

Full results include build time, estimated persistent memory, detail slots, and counters. The p99 equals the maximum at 72 samples with the nearest-rank estimator. [CSV](../harness/perf/clipmap_static_profile_2026-11-20.csv)

## Implications for the native target

- At 1080p the underlying ray work varies sharply by view. The ground-level, elevated and cave views entered 6.97, 4.30 and 1.61 occupied bricks per ray, respectively, and invoked 2.05, 1.57 and 0.36 grazing scans per ray. These counters rank views for follow-up. They do not measure the time spent in a particular stage or count empty DDA iterations.
- With selective detail off, the ground-level level-segment count fell from 17.51 to 9.00 per ray, and p95 improved by only 0.99 ms. The elevated p95 improved by 2.49 ms in the single-run comparison. This change removes the authoritative fine patches, including their thin-feature coverage. These results support profiling the detail path with its existing geometry intact.
- Field normals saved exactly 512 MiB of estimated persistent memory across all poses. They raised ground-level p95 by 2.66 ms, improved elevated p95 by 1.26 ms, and left cave p95 effectively unchanged. The result supports retaining atlas normals in the timing control.
- At 720p, two views met the static 12 ms work target. The ground-level view still took 13.98 ms p95. Its 900p p95 slightly exceeded its 1080p p95 in this run, so repeat that pair in alternating order before using it to estimate a scaling curve.

Use GPU pass timestamps for the next timing comparison. Keep the scan and detail quality gates for any candidate, including ray-grazing, thin-feature and cave views.

## Traversal and field work at 1080p

An untimed, separately compiled diagnostic pass counted DDA iterations and calls to the trilinear distance sampler on the same Metal device. One coarse occupancy jump counts as one level DDA iteration. March and grazing sample counts exclude the final hit distance and normal calculation. The diagnostic output matched the control's shaded image and all G-buffer channels in each pose. The control fingerprints also matched the pre-instrumentation shader.

| View | Level DDA / ray | Detail DDA / ray | March samples / ray | Grazing samples / ray | Samples / grazing scan |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hero_eye` | 73.06 | 26.43 | 38.60 | 24.72 | 12.05 |
| `hero_air` | 125.90 | 0.93 | 19.82 | 17.59 | 11.17 |
| `cave` | 72.32 | 0.00 | 6.44 | 3.60 | 10.10 |

Grazing scans account for 39% of ground-level and 47% of elevated march and scan distance samples. The elevated view runs 72% more level DDA iterations than the ground-level view, while the ground-level view has more total distance samples and detail DDA iterations. These counts measure logical work. Texture cache traffic and GPU time are separate measurements. [Trace work CSV](../harness/perf/clipmap_static_trace_work_2026-11-20.csv)

Two release binaries tested reusing the first march sample in the grazing fallback. On AC power, each mode ran twice with 12 warm-up and 36 measured frames per pose per run. All frame fingerprints and exact counter totals matched, but ground-level p50 was 22.72–22.78 ms before the change and 22.83–22.84 ms with it. A combined candidate that also reused the first march iteration's sample and hoisted brick coordinates changed both outdoor frame fingerprints. Both candidates were reverted.

## Counter write A/B

The paired follow-up used atlas normals and selective detail at native 1080p. Both modes shared a single renderer and atlas per pose and used the same shader and traversal. The opt-in mode skipped only the final `rgba32uint` counter texture store (16 bytes per pixel, or 31.64 MiB of logical writes per frame). Color, depth, hit mask, step count, SDF and normals were still written. This isolates the counter store from a broader output-layout or trace change.

The same Metal device was on battery power at 75% at the start. For each pose the probe fenced 12 warm-up pairs and 120 measured pairs, reversing the order of modes between pairs. The image bytes and every G-buffer channel matched the standard render in all three poses. A render from a different camera between parity captures verified that color and depth refreshed while the counter texture retained its prior contents.

| View | Counter writes on p50 / p95 (ms) | Counter writes off p50 / p95 (ms) |
| --- | ---: | ---: |
| `hero_eye` | 21.55 / 22.74 | 21.55 / 22.69 |
| `hero_air` | 16.50 / 17.81 | 16.50 / 17.80 |
| `cave` | 6.43 / 9.05 | 6.42 / 7.78 |

The two outdoor controls differed by at most 0.05 ms p95. The cave p95 fell by 1.27 ms while p50 and p99 barely changed and the slowest sample rose from 13.055 to 22.026 ms. The single-run tail lacks a consistent speedup. Counter writes alone are a low priority for native 1080p headroom. [Counter A/B CSV](../harness/perf/clipmap_static_counter_writes_2026-11-20.csv)

## Reproduction

```sh
cargo build --offline --release -p sdf-gpu --example clipmap_static_profile
target/release/examples/clipmap_static_profile > /tmp/clipmap-static-profile.csv
SDF_STATIC_FRAMES=120 target/release/examples/clipmap_static_profile --counter-ab > /tmp/clipmap-counter-ab.csv
target/release/examples/clipmap_static_profile --trace-work > /tmp/clipmap-trace-work.csv
```

Pass committed pose names as arguments to select a subset. `SDF_STATIC_WARMUP` and `SDF_STATIC_FRAMES` override frame counts for timing runs. Use `--native` to time only the 1080p control and print frame fingerprints for comparisons using the same Rust toolchain. Stdout carries the CSV, with device, scene fingerprint and run details on stderr.
