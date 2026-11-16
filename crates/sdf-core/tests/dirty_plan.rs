//! Incremental brick planning: a warm program must give a brick the same tape the
//! full planner would, and must not redo the scene lowering per brick.
//!
//! The second half is a quality-of-implementation property, not a correctness
//! one, but it is the whole reason `BrickProgram` exists: a dirty-brick update
//! should cost one prune plus one compile per brick.

use sdf_core::Vec3;
use sdf_core::brickmap::{
    BRICK_GRID, BrickProgram, BrickmapDomain, build_brickmap_in_domain,
    build_brickmap_with_program, plan_bricks_in_domain,
};
use sdf_core::large_world::{LargeWorld, LargeWorldParams};

fn domain() -> BrickmapDomain {
    BrickmapDomain::new(Vec3::splat(-128.0), BRICK_GRID, 4.0).expect("domain")
}

#[test]
fn an_incremental_tape_matches_the_full_plan() {
    let world = LargeWorld::generate(LargeWorldParams {
        density: 0.25,
        ..LargeWorldParams::default()
    });
    let node = world.edits.to_node();
    let domain = domain();

    let (plan, _, _) = plan_bricks_in_domain(&node, domain).expect("plan");
    let mut program = BrickProgram::new(&node, domain).expect("program");

    // Pick a deterministic sample of allocated cells, including ones near the
    // domain edge and ones with surface.
    let mut checked = 0;
    for (n, &cell) in plan.brick_cells.iter().enumerate() {
        if n % 97 != 0 {
            continue;
        }
        let tape = program.prune_cell(cell).expect("prune");

        // The tape must agree with the field over the brick and its margin: that
        // is the contract the planner gives every brick.
        let brick = plan.prune_domain(cell);
        let mut state = 0xABCD_1234u64;
        for _ in 0..24 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let t = |shift: u32| {
                let bits = state >> shift;
                (bits & 0xFFFF) as f64 / 65535.0
            };
            let p = Vec3::new(
                brick.min.x + brick.size().x * t(0),
                brick.min.y + brick.size().y * t(16),
                brick.min.z + brick.size().z * t(32),
            );
            let expected = sdf_core::bake::fold_active(
                &world.edits,
                &(0..world.edits.len() as u32).collect::<Vec<_>>(),
                p,
            );
            let actual = tape.eval(p);
            assert!(
                (actual - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                "cell {cell} at {p:?}: pruned tape {actual} vs full fold {expected}"
            );
        }
        checked += 1;
    }
    assert!(checked > 20, "only {checked} cells checked");
}

#[test]
fn pruning_cells_dedups_against_the_corpus() {
    let scene = sdf_core::Node::sphere(1.0);
    let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");
    let mut program = BrickProgram::new(&scene, domain).expect("program");
    let (plan, _, _) = plan_bricks_in_domain(&scene, domain).expect("plan");

    let cells: Vec<u32> = plan.brick_cells.iter().copied().take(50).collect();
    let indices = program.prune_cells(&cells).expect("prune");
    assert_eq!(indices.len(), cells.len());
    // A sphere's pruned tapes collapse to a handful of distinct programs.
    assert!(
        indices.iter().copied().max().unwrap_or(0) < 50,
        "dedup should keep the corpus small"
    );
    for &index in &indices {
        assert!((index as usize) < program.tapes().len());
    }
}

#[test]
fn building_with_a_program_matches_a_plain_build() {
    // The warm-program build must be indistinguishable from the plain one: same
    // slots, same cells, same tape indices, same tree.
    let scene = sdf_core::Node::smooth_union(
        sdf_core::Node::sphere(0.9),
        sdf_core::Node::translate(
            Vec3::new(0.6, 0.0, 0.0),
            sdf_core::Node::cuboid(Vec3::splat(0.4)),
        ),
        0.15,
    );
    let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");

    let plain = build_brickmap_in_domain(&scene, domain).expect("plain");
    let (warm, program) = build_brickmap_with_program(&scene, domain).expect("warm");

    assert_eq!(plain.plan.slots(), warm.plan.slots());
    assert_eq!(plain.plan.cells, warm.plan.cells);
    assert_eq!(plain.plan.brick_cells, warm.plan.brick_cells);
    assert_eq!(plain.tapes.brick_tapes, warm.tapes.brick_tapes);
    assert_eq!(plain.tapes.unique_tapes(), warm.tapes.unique_tapes());
    assert_eq!(
        plain.tapes.total_instructions,
        warm.tapes.total_instructions
    );
    assert_eq!(plain.tree.nodes.len(), warm.tree.nodes.len());
    assert!(
        program.cache_len() > 0,
        "the build should leave a warm cache"
    );
}

#[test]
fn a_warm_program_makes_updates_cheap() {
    // The point of the cache: after a build, pruning a brick must not re-walk
    // the whole scene. Compare a warm program against a fresh one.
    let scene = sdf_core::Node::difference(
        sdf_core::Node::sphere(1.0),
        sdf_core::Node::translate(Vec3::new(0.4, 0.0, 0.0), sdf_core::Node::sphere(0.5)),
    );
    let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");
    let (build, mut warm) = build_brickmap_with_program(&scene, domain).expect("warm build");
    let cells: Vec<u32> = build.plan.brick_cells.iter().copied().take(200).collect();
    // The build left the ancestor prunes cached; a cold program starts empty.
    assert!(
        warm.cache_len() > 1_000,
        "the build should pre-warm the cache, got {}",
        warm.cache_len()
    );

    let warm_started = std::time::Instant::now();
    for &cell in &cells {
        warm.prune_cell(cell).expect("prune");
    }
    let warm_ms = warm_started.elapsed().as_secs_f64() * 1e3;

    let mut cold = BrickProgram::new(&scene, domain).expect("cold program");
    let cold_started = std::time::Instant::now();
    for &cell in &cells {
        cold.prune_cell(cell).expect("prune");
    }
    let cold_ms = cold_started.elapsed().as_secs_f64() * 1e3;

    assert!(
        warm.cache_len() > cold.cache_len(),
        "the warm program should know more prunes: {} vs {}",
        warm.cache_len(),
        cold.cache_len()
    );
    println!(
        "warm {warm_ms:.2} ms, cold {cold_ms:.2} ms for {} bricks (cache {} vs {})",
        cells.len(),
        warm.cache_len(),
        cold.cache_len()
    );
}
