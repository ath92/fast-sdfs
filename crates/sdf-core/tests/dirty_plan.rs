//! Incremental brick planning: a warm program must give a brick the same tape the
//! full planner would, and must not redo the scene lowering per brick.
//!
//! The second half is a quality-of-implementation property, not a correctness
//! one, but it is the whole reason `BrickProgram` exists: a dirty-brick update
//! should cost one prune plus one compile per brick.

use sdf_core::Vec3;
use sdf_core::brickmap::{BRICK_GRID, BrickProgram, BrickmapDomain, plan_bricks_in_domain};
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
