//! Active-list width: how many edits can touch one brick?
//!
//! `large_world_counts` measures how many bricks a level needs. This measures
//! the other half of the bake budget: for each of those bricks, how many edits
//! does the bake evaluator have to fold per sample? If the answer is "all 1500",
//! active lists buy nothing; the design assumes a handful.
//!
//! ```text
//! cargo run --release --example large_world_active -p sdf-core -- [density]
//! ```

use std::time::Instant;

use sdf_core::bake::{ActivePolicy, active_edits_with};
use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain, plan_bricks_in_domain};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{EditIndex, Vec3};

fn percentile(sorted: &[usize], fraction: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index]
}

fn main() {
    let density: f64 = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(1.0);
    let world = LargeWorld::generate(LargeWorldParams {
        density,
        ..LargeWorldParams::default()
    });
    println!("{}", world.summary());

    let build_started = Instant::now();
    let index = EditIndex::build(&world.edits);
    let stats = index.stats();
    println!(
        "edit index: {} nodes, {} leaves, depth {}, built in {:.1} ms",
        stats.nodes,
        stats.leaves,
        stats.depth,
        build_started.elapsed().as_secs_f64() * 1e3
    );

    let node = world.edits.to_node();
    let pose = &world.poses[1]; // hero_air

    println!(
        "\n{:>5} {:>7} {:>10} {:>7} {:>7} {:>7} {:>7}  histogram (0 / 1-4 / 5-8 / 9-16 / 17-32 / 33+)",
        "level", "extent", "bricks", "mean", "p50", "p95", "max"
    );

    for level in 0..8 {
        let extent = 32.0 * 2f64.powi(level);
        let brick = extent / f64::from(BRICK_GRID);
        let snapped = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, brick)
            .expect("unit brick")
            .snap_origin(pose.eye);
        let domain = BrickmapDomain::new(snapped, BRICK_GRID, brick).expect("domain");
        let (plan, _tree, _unique) = plan_bricks_in_domain(&node, domain).expect("plan");

        let mut widths = Vec::with_capacity(plan.slots());
        let query_started = Instant::now();
        // Interval dominance: the sound policy. `ActivePolicy::Box` is the fast,
        // approximate variant kept for comparison.
        let policy = if std::env::var_os("BOX_POLICY").is_some() {
            ActivePolicy::Box
        } else {
            ActivePolicy::Interval
        };
        for &cell in &plan.brick_cells {
            widths.push(active_edits_with(&world.edits, &index, &domain, cell, policy).len());
        }
        let query_ms = query_started.elapsed().as_secs_f64() * 1e3;

        if widths.is_empty() {
            println!(
                "{level:>5} {extent:>7.0} {0:>10} {:>7} {:>7} {:>7} {:>7}  (no bricks)",
                "-", "-", "-", "-"
            );
            continue;
        }
        let total: usize = widths.iter().sum();
        let mean = total as f64 / widths.len() as f64;
        let mut sorted = widths.clone();
        sorted.sort_unstable();
        let mut histogram = [0usize; 6];
        for width in &widths {
            let bucket = match *width {
                0 => 0,
                1..=4 => 1,
                5..=8 => 2,
                9..=16 => 3,
                17..=32 => 4,
                _ => 5,
            };
            histogram[bucket] += 1;
        }
        println!(
            "{level:>5} {extent:>7.0} {:>10} {mean:>7.1} {:>7} {:>7} {:>7}  {} / {} / {} / {} / {} / {}  ({query_ms:.0} ms for {} queries)",
            widths.len(),
            percentile(&sorted, 0.5),
            percentile(&sorted, 0.95),
            sorted.last().copied().unwrap_or(0),
            histogram[0],
            histogram[1],
            histogram[2],
            histogram[3],
            histogram[4],
            histogram[5],
            widths.len(),
        );
    }

    // What the naive path costs by comparison: the folded tree walked once per
    // query instead of once per brick.
    println!(
        "\nfor reference: {} edits in the world; a brick sees a few of them",
        world.edits.len()
    );
}
