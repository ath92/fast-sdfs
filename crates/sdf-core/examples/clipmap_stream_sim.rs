//! CPU-only streaming simulation: how often does the edge update actually
//! publish at a given flight speed? No atlas is written, so this measures the
//! window/slot/planning machinery, not the bake.
//!
//! ```text
//! cargo run --release -p sdf-core --example clipmap_stream_sim -- [speed_mps]
//! ```

use sdf_core::brickmap::BRICK_GRID;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::clipmap_stream::{ClipmapStream, StreamView};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{EditIndex, Vec3};

fn main() -> Result<(), String> {
    let speed: f64 = std::env::args()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(8.0);
    let seconds: f64 = std::env::args()
        .nth(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(20.0);
    let budget: usize = std::env::args()
        .nth(3)
        .and_then(|value| value.parse().ok())
        .unwrap_or(4096);

    let world = LargeWorld::generate(LargeWorldParams::default());
    let scene = world.edits.to_node();
    let index = EditIndex::build(&world.edits);
    let config = ClipmapConfig {
        base_extent: 16.0,
        levels: 9,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    };
    let start = Vec3::new(0.0, 1.7, 12.0);
    let forward = Vec3::new(0.2, 0.0, -0.98).normalize_or_zero();
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, start).map_err(|error| error.to_string())?,
        atlas_capacity(512),
    )
    .map_err(|error| error.to_string())?;
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .map_err(|error| error.to_string())?
        .with_max_focus_step(1.0);

    let frames = (seconds * 60.0).round() as usize;
    let step = speed / 60.0;
    let mut focus = start;
    let mut updates = 0usize;
    let mut skipped = 0u64;
    let mut max_drift: f64 = 0.0;
    for _frame in 0..frames {
        focus += forward * step;
        if stream.maybe_recenter(focus).is_some() {
            updates += 1;
        }
        let view = StreamView::new(focus, forward, 45.0_f64.to_radians(), 16.0 / 9.0);
        // One budgeted planning call per frame, matching the viewer's
        // per-frame stream step (the GPU bake itself is not modelled).
        let _ = stream
            .plan_pending(&scene, &world.edits, &index, view, budget)
            .map_err(|error| error.to_string())?;
        if stream.ready_to_publish() {
            stream.publish().map_err(|error| error.to_string())?;
        }
        let drift = (focus - stream.clipmap().focus()).length();
        max_drift = max_drift.max(drift);
        skipped = stream.stats().skipped;
    }
    println!(
        "speed {speed:.1} m/s · {frames} frames · budget {budget} · updates {updates} · skipped {skipped} · max drift {max_drift:.1} m · resident {} · pending {}",
        stream.resident_total(),
        stream.pending_bricks()
    );
    Ok(())
}
