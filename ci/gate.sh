#!/usr/bin/env bash
# Phase 0+1 gate: formatting, clippy, tests (including GPU parity when a GPU is
# present), wasm portability, native-API scan, and a headless CPU reference render.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== fmt =="
cargo fmt --all -- --check

echo "== clippy =="
cargo clippy --workspace --all-targets -- -D warnings

echo "== tests =="
cargo test --workspace

echo "== wasm32 check (sdf-core) =="
cargo check -p sdf-core --target wasm32-unknown-unknown

echo "== forbidden native APIs in sdf-core =="
if grep -RInE 'std::(fs|thread|process|net)|std::time::Instant' crates/sdf-core/src; then
  echo "error: native-only API found in sdf-core; move it behind a platform trait" >&2
  exit 1
fi

echo "== headless reference render =="
mkdir -p artifacts
cargo run -p sdf-cli --release -- \
  --scene csg --backend cpu --width 640 --height 480 --out artifacts/phase0_csg.ppm

echo "Phase 0+1 gate passed."
