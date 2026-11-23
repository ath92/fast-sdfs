//! Content and clipmap-capacity probe for `fbm_world_500m`.
//!
//! Prints the generated world's summary and bounds, then plans the committed
//! clipmap shape at every camera pose. This is the CPU-side check that the
//! 4 m base level really is bought with a 500 m world rather than a larger atlas.
//!
//! ```text
//! cargo run --release --example fbm_world_counts -p sdf-core -- [pose] [ring|full]
//! ```

use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::fbm_world::{CLIPMAP_BASE_EXTENT, CLIPMAP_LEVELS, FbmWorld, FbmWorldParams};

fn main() {
    let mut args = std::env::args().skip(1);
    let pose_filter = args.next();
    let coverage = args
        .next()
        .as_deref()
        .and_then(Coverage::from_name)
        .unwrap_or(Coverage::Ring);

    let world = FbmWorld::generate(FbmWorldParams::default());
    let node = world.scene();
    println!("{}", world.summary());
    println!(
        "aabb {:?}..{:?} · {} poses · level-0 cells {:.4} m",
        world.aabb().min,
        world.aabb().max,
        world.poses.len(),
        CLIPMAP_BASE_EXTENT / 64.0 / 7.0
    );

    let base_extent = std::env::var("SDF_FBM_BASE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(CLIPMAP_BASE_EXTENT);
    let levels = std::env::var("SDF_FBM_LEVELS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(CLIPMAP_LEVELS);
    let config = ClipmapConfig {
        base_extent,
        levels,
        coverage,
        ..ClipmapConfig::default()
    };
    let capacity = atlas_capacity(512);
    println!(
        "clipmap: {} levels, base {:.0} m, {:.0} m draw, 512^3 atlas = {capacity} slots\n",
        config.levels,
        config.base_extent,
        config.base_extent * 2f64.powi(config.levels as i32 - 1) * 0.5,
    );

    for pose in &world.poses {
        if pose_filter.as_deref().is_some_and(|name| name != pose.name) {
            continue;
        }
        let clipmap = Clipmap::around(config, pose.eye).expect("clipmap");
        let started = Instant::now();
        let plan = match ClipmapPlan::plan(&node, clipmap, capacity) {
            Ok(plan) => plan,
            Err(error) => {
                println!("{:<10} {error}", pose.name);
                continue;
            }
        };
        let plan_ms = started.elapsed().as_secs_f64() * 1e3;
        let level_slots: Vec<String> = plan
            .levels
            .iter()
            .map(|level| level.slots().to_string())
            .collect();
        println!(
            "{:<10} {:>7} slots ({:>5.1}% atlas) · {:>7.1} ms · [{}]",
            pose.name,
            plan.total_slots,
            plan.total_slots as f64 / capacity as f64 * 100.0,
            plan_ms,
            level_slots.join(", ")
        );
    }
}
