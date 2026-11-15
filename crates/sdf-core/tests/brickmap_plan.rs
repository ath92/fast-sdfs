use sdf_core::brickmap::{
    BRICK_GRID, EMPTY_SLOT, NODE_LEAF, TREE_NODE_COUNT, compile_pruned_union, plan_brickmap,
    supports_pruned_union,
};
use sdf_core::compile;
use sdf_core::golden_scenes;

#[test]
fn sphere_plan_allocates_compact_slots_and_tree() {
    let scene = sdf_core::Node::sphere(1.0);
    let (plan, tree) = plan_brickmap(&scene, BRICK_GRID).expect("plan");
    let capacity = (BRICK_GRID as usize).pow(3);

    assert_eq!(plan.grid, BRICK_GRID);
    assert_eq!(plan.cells.len(), capacity);
    assert_eq!(plan.slots(), plan.brick_cells.len());
    assert!(plan.slots() > 0);
    assert!(plan.slots() <= capacity);
    assert_eq!(tree.nodes.len(), TREE_NODE_COUNT);
    assert!(!tree.root().aabb.is_empty());

    for (slot, &cell) in plan.brick_cells.iter().enumerate() {
        assert_eq!(plan.cells[cell as usize], slot as u32);
        let (x, y, z) = plan.cell_coords(cell);
        let round_trip = x + plan.grid * (y + plan.grid * z);
        assert_eq!(round_trip, cell);
    }

    let tree_slots: u32 = tree
        .nodes
        .iter()
        .filter(|node| node.flags & NODE_LEAF != 0)
        .map(|node| node.cell_mask.count_ones())
        .sum();
    assert_eq!(tree_slots as usize, plan.slots());
}

#[test]
fn root_aabb_contains_every_allocated_brick() {
    let scene = sdf_core::Node::sphere(1.0);
    let (plan, tree) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    let root = tree.root().aabb;
    for &cell in &plan.brick_cells {
        let brick = plan.brick_aabb(cell);
        assert!(
            root.min.x <= brick.min.x && root.min.y <= brick.min.y && root.min.z <= brick.min.z
        );
        assert!(
            root.max.x >= brick.max.x && root.max.y >= brick.max.y && root.max.z >= brick.max.z
        );
    }
}

#[test]
fn every_golden_scene_plans_without_errors() {
    for (name, scene) in golden_scenes() {
        let (plan, tree) =
            plan_brickmap(&scene, BRICK_GRID).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(plan.slots() > 0, "{name}: no candidate bricks");
        assert!(plan.slots() <= plan.capacity(), "{name}: over capacity");
        assert!(!tree.root().aabb.is_empty(), "{name}: empty root");
        assert_eq!(tree.nodes.len(), TREE_NODE_COUNT);
        assert_eq!(plan.active_offsets.len(), plan.slots() + 1);
        let primitive_count = scene.primitive_count() as u32;
        assert_eq!(plan.active_offsets[0], 0);
        assert_eq!(
            *plan.active_offsets.last().unwrap() as usize,
            plan.active_primitives.len()
        );
        if plan.active_lists_supported {
            for slot in 0..plan.slots() {
                let start = plan.active_offsets[slot] as usize;
                let end = plan.active_offsets[slot + 1] as usize;
                assert!(start < end, "{name}: slot {slot} has no active primitives");
                assert!(end <= plan.active_primitives.len());
                assert!(
                    plan.active_primitives[start..end]
                        .iter()
                        .all(|&id| id < primitive_count)
                );
            }
        } else {
            assert!(plan.active_primitives.is_empty());
            assert!(plan.active_offsets.iter().all(|&offset| offset == 0));
        }
    }
}

#[test]
fn plan_is_deterministic_and_handles_repeat() {
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "repeat_lattice")
        .unwrap()
        .1;
    let (a, _) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    let (b, _) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    assert_eq!(a.cells, b.cells);
    assert_eq!(a.brick_cells, b.brick_cells);
    assert_eq!(a.active_offsets, b.active_offsets);
    assert_eq!(a.active_primitives, b.active_primitives);
    assert_eq!(a.active_lists_supported, b.active_lists_supported);
    assert!(a.slots() > 0);
}

#[test]
fn unsupported_grid_is_rejected() {
    let scene = sdf_core::Node::sphere(1.0);
    assert!(plan_brickmap(&scene, 32).is_err());
}

#[test]
fn empty_mask_slots_are_absent() {
    let scene = sdf_core::Node::sphere(1.0);
    let (plan, tree) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    let mut recovered = vec![false; plan.capacity()];
    for node in tree.nodes.iter().filter(|n| n.flags & NODE_LEAF != 0) {
        let base = node.first_child;
        for bit in 0..64u32 {
            if node.cell_mask & (1u64 << bit) != 0 {
                let lx = bit & 3;
                let ly = (bit >> 2) & 3;
                let lz = (bit >> 4) & 3;
                let cell = base + lx + plan.grid * (ly + plan.grid * lz);
                recovered[cell as usize] = true;
                assert_ne!(plan.cells[cell as usize], EMPTY_SLOT);
            }
        }
    }
    assert_eq!(recovered.iter().filter(|v| **v).count(), plan.slots());
}

#[test]
fn pruned_union_tapes_are_smaller_and_preserve_brick_signs() {
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "menger2")
        .unwrap()
        .1;
    assert!(supports_pruned_union(&scene));
    let global = compile(&scene).unwrap();
    let (plan, _) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    let mut checked = 0usize;
    let mut smaller = 0usize;
    for slot in 0..plan.slots().min(200) {
        let active = plan.active_range(slot as u32);
        let ids = &plan.active_primitives[active];
        let Some(tape) = compile_pruned_union(&scene, ids).unwrap() else {
            panic!("menger2 should support pruned unions");
        };
        assert!(tape.instruction_count() <= global.instruction_count());
        if tape.instruction_count() < global.instruction_count() {
            smaller += 1;
        }
        let cell = plan.brick_cells[slot];
        let brick = plan.brick_aabb(cell);
        let p = brick.center();
        assert_eq!(
            global.eval(p) < 0.0,
            tape.eval(p) < 0.0,
            "slot {slot}: sign mismatch at brick center"
        );
        checked += 1;
    }
    assert!(checked > 0);
    assert!(
        smaller > 0,
        "no pruned tape was smaller than the global tape"
    );
}

#[test]
fn pruned_union_rejects_smooth_csg() {
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "smooth_maze")
        .unwrap()
        .1;
    assert!(!supports_pruned_union(&scene));
    assert!(compile_pruned_union(&scene, &[0]).unwrap().is_none());
}

#[test]
fn deduplicated_pruned_tapes_reuse_shared_active_sets() {
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "menger")
        .unwrap()
        .1;
    let (plan, _) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    let dedup = sdf_core::build_deduplicated_pruned_tapes(&scene, &plan)
        .unwrap()
        .expect("hard union should support deduplicated tapes");
    assert_eq!(dedup.brick_tapes.len(), plan.slots());
    assert!(dedup.unique_tapes() > 0);
    assert!(dedup.unique_tapes() <= plan.slots());
    assert_eq!(
        dedup.total_instructions,
        dedup.tapes.iter().map(|t| t.instruction_count()).sum()
    );
    for slot in 0..plan.slots() {
        assert!(dedup.tape_for_slot(slot as u32).is_some());
    }
}
