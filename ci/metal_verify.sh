#!/usr/bin/env bash
# Metal verification: full workspace tests, including the CPU/GPU parity test.
# Requires macOS on Apple Silicon with a working Metal adapter; there is no
# CPU-only or software-rasterizer fallback. The CPU smoke gate is ci/gate.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: Metal verification requires macOS, found $(uname -s)" >&2
  exit 1
fi

echo "== Metal workspace tests =="
cargo test --workspace -- --nocapture

echo "== Metal golden baseline =="
cargo run -p sdf-gpu --example golden_baseline -- check

echo "== clipmap no-holes gate (2 km, six poses, 160x90) =="
cargo run -p sdf-gpu --release --example clipmap_no_holes -- 160 90

echo "== Metal performance baseline =="
cargo run -p sdf-gpu --example golden_perf -- check

echo "== headless Metal render =="
mkdir -p artifacts
cargo run -p sdf-cli --release -- \
  --scene golden:helix_tower --backend gpu --width 640 --height 480 \
  --out artifacts/metal_verify.ppm

echo "Metal verification passed."
