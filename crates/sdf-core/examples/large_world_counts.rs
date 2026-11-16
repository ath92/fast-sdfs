//! Capacity spike for `large_world_2km`: how many bricks does each clipmap level
//! actually need?
//!
//! This is the measurement the atlas budget depends on (see
//! `docs/large-world-scene.md` §6). It plans every level around a camera pose
//! and prints candidate bricks, occupancy of a 512³ atlas, and plan time. It is
//! a probe, not a gate: the pass/fail numbers live in the plan documents until
//! the clipmap exists.
//!
//! ```text
//! cargo run --release --example large_world_counts -p sdf-core -- [density]
//! ```

use std::time::Instant;

use sdf_core::Vec3;
use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain, plan_bricks_in_domain};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};

/// One 512³ R8 atlas holds this many 8³ bricks.
const ATLAS_512_SLOTS: usize = 64 * 64 * 64;

fn main() {
    let density: f64 = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(1.0);

    let started = Instant::now();
    let world = LargeWorld::generate(LargeWorldParams {
        density,
        ..LargeWorldParams::default()
    });
    println!("{}", world.summary());
    println!(
        "generated in {:.0} ms, bounds {:?} .. {:?}",
        started.elapsed().as_secs_f64() * 1e3,
        world.aabb().min,
        world.aabb().max
    );

    let fold_started = Instant::now();
    let node = world.edits.to_node();
    println!(
        "folded to a node in {:.0} ms",
        fold_started.elapsed().as_secs_f64() * 1e3
    );

    let mut per_level_total = [0usize; 8];
    for pose in [&world.poses[1], &world.poses[3]] {
        println!("\npose {} (eye {:?})", pose.name, pose.eye);
        println!(
            "{:>5} {:>7} {:>7} {:>10} {:>8} {:>9}",
            "level", "extent", "brick", "candidates", "atlas %", "plan ms"
        );
        for (level, level_total) in per_level_total.iter_mut().enumerate() {
            let extent = 32.0 * 2f64.powi(level as i32);
            let brick = extent / f64::from(BRICK_GRID);
            let snapped = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, brick)
                .expect("unit brick")
                .snap_origin(pose.eye);
            let domain = BrickmapDomain::new(snapped, BRICK_GRID, brick).expect("domain");

            let plan_started = Instant::now();
            let (plan, _tree, _unique) = plan_bricks_in_domain(&node, domain).expect("plan level");
            let plan_ms = plan_started.elapsed().as_secs_f64() * 1e3;
            *level_total += plan.slots();

            println!(
                "{level:>5} {extent:>7.0} {brick:>7.2} {:>10} {:>7.2}% {plan_ms:>9.0}",
                plan.slots(),
                plan.slots() as f64 / ATLAS_512_SLOTS as f64 * 100.0,
            );
        }
    }

    let total: usize = per_level_total.iter().sum();
    println!("\nper-level brick totals (two poses summed): {per_level_total:?}");
    println!(
        "single pose total {:?}; 512^3 atlas has {} slots",
        per_level_total.map(|count| count / 2),
        ATLAS_512_SLOTS
    );
    println!(
        "one pose: {} bricks = {:.1} MB of brick payload, {:.1}% of a 512^3 atlas",
        total / 2,
        total as f64 / 2.0 * 512.0 / 1e6,
        total as f64 / 2.0 / ATLAS_512_SLOTS as f64 * 100.0
    );
}
