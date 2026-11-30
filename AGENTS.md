# Project direction

SDF World is a web-first application. Treat the browser viewer (`sdf-web`, Wasm + WebGPU) as the primary product target when prioritizing features, architecture, and performance work.

Use representative browser workloads and measurements to judge product performance. Consider startup, input responsiveness, frame pacing, edit latency, visible streaming coverage, and memory where relevant. The native Rust viewer (`sdf-app`) remains relevant for development, profiling, and renderer verification. Use native results as reference data and validate browser performance claims in the browser.

See [the README](README.md) for the project direction and [the browser viewer notes](docs/web-viewer.md) for profiling and measurements.
