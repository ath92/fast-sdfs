//! Clipmap capacity probe for `large_world_2km`: slots per level, full nested
//! versus ring ownership, and the planning cost of the stack.
//!
//! This is the measurement Phase 6's atlas budget depends on. It plans the real
//! 1,503-edit world around a committed camera pose for every level. It is a
//! probe, not a gate.
//!
//! ```text
//! cargo run --release --example clipmap_counts -p sdf-core -- [pose] [full|ring|both]
//! ```

use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};

fn main() {
    let mut args = std::env::args().skip(1);
    let pose_index: usize = args.next().and_then(|arg| arg.parse().ok()).unwrap_or(1);
    let mode = args.next().unwrap_or_else(|| "both".to_string());

    let world = LargeWorld::generate(LargeWorldParams::default());
    let fold_started = Instant::now();
    let node = world.edits.to_node();
    println!(
        "{} | folded in {:.0} ms",
        world.summary(),
        fold_started.elapsed().as_secs_f64() * 1e3
    );

    let pose = &world.poses[pose_index.min(world.poses.len() - 1)];
    println!("pose {} eye {:?}", pose.name, pose.eye);
    let capacity = atlas_capacity(512);
    println!("512^3 atlas: {capacity} slots\n");

    let modes: &[Coverage] = match mode.as_str() {
        "full" => &[Coverage::FullNested],
        "ring" => &[Coverage::Ring],
        _ => &[Coverage::FullNested, Coverage::Ring],
    };

    for &coverage in modes {
        let config = ClipmapConfig {
            coverage,
            ..ClipmapConfig::default()
        };
        let clipmap = Clipmap::around(config, pose.eye).expect("clipmap");
        println!(
            "=== {} ({} levels, {:.0} m draw, focus snapped origins)",
            coverage.label(),
            clipmap.level_count(),
            clipmap.draw_distance()
        );
        println!(
            "{:>5} {:>8} {:>8} {:>10} {:>8}",
            "level", "extent", "brick", "candidates", "atlas %"
        );

        let started = Instant::now();
        let plan = ClipmapPlan::plan(&node, clipmap, capacity).expect("plan clipmap");
        let plan_ms = started.elapsed().as_secs_f64() * 1e3;
        let mut total = 0usize;
        for (index, level) in plan.clipmap.levels().iter().enumerate() {
            let bricks = plan.levels[index].slots();
            total += bricks;
            println!(
                "{:>5} {:>8.0} {:>8.2} {:>10} {:>7.2}%",
                level.level(),
                level.extent(),
                level.brick_size(),
                bricks,
                bricks as f64 / capacity as f64 * 100.0
            );
        }
        println!(
            "total {total} bricks = {:.1} MB payload, {:.1}% of the atlas, {plan_ms:.0} ms to plan\n",
            total as f64 * 512.0 / 1e6,
            total as f64 / capacity as f64 * 100.0,
        );
    }
}
