//! Fresh occupancy and bake references for ordered scene revisions.

use sdf_core::{
    BRICK_GRID, BRICK_SAMPLES, BrickBake, BrickPlan, BrickmapDomain, CellPlanner, EMPTY_SLOT,
    EditIndex, EditList, EditOp, Node, PRUNE_MARGIN_H, Vec3, active_edits, bake_brick,
};

fn domain() -> BrickmapDomain {
    BrickmapDomain::new(Vec3::splat(-32.0), BRICK_GRID, 1.0).expect("domain")
}

fn sphere(centre: Vec3, radius: f64) -> Node {
    Node::translate(centre, Node::sphere(radius))
}

fn full_plan(list: &EditList, domain: BrickmapDomain) -> BrickPlan {
    CellPlanner::new(&list.to_node(), domain)
        .expect("planner")
        .plan_all()
        .expect("full plan")
}

fn full_bake(list: &EditList, plan: &BrickPlan, cell: u32) -> BrickBake {
    assert_ne!(plan.cells[cell as usize], EMPTY_SLOT, "cell {cell}");
    let index = EditIndex::build(list);
    let active = active_edits(list, &index, &plan.domain, cell);
    bake_brick(list, &active, &plan.domain, cell)
}

fn sample_index(x: u32, y: u32, z: u32) -> usize {
    (x + BRICK_SAMPLES * (y + BRICK_SAMPLES * z)) as usize
}

#[test]
fn ordered_add_cut_move_resize_and_remove_have_fresh_references() {
    let domain = domain();
    let base_centre = Vec3::new(-8.5, 0.5, 0.5);
    let old_centre = Vec3::splat(0.5);
    let new_centre = Vec3::new(8.5, 0.5, 0.5);
    let base_cell = domain.index(23, 32, 32);
    let old_cell = domain.index(32, 32, 32);
    let new_cell = domain.index(40, 32, 32);
    let new_shell_cell = domain.index(41, 32, 32);
    let middle_sample = sample_index(3, 3, 3);

    let base = EditList::new(sphere(base_centre, 0.75));
    let before = full_plan(&base, domain);
    assert_eq!(before.cells[old_cell as usize], EMPTY_SLOT);
    assert_eq!(before.cells[new_cell as usize], EMPTY_SLOT);
    let base_bake = full_bake(&base, &before, base_cell);

    let mut added = base.clone();
    added.push(EditOp::Union, sphere(old_centre, 0.75));
    let add_plan = full_plan(&added, domain);
    assert!(full_bake(&added, &add_plan, old_cell).decode(middle_sample) < 0.0);

    let cutter = sphere(old_centre, 0.32);
    let mut cut = added.clone();
    cut.push(EditOp::Subtract, cutter.clone());
    let cut_plan = full_plan(&cut, domain);
    assert!(full_bake(&cut, &cut_plan, old_cell).decode(middle_sample) > 0.0);

    let mut reversed = base.clone();
    reversed.push(EditOp::Subtract, cutter.clone());
    reversed.push(EditOp::Union, sphere(old_centre, 0.75));
    let reversed_plan = full_plan(&reversed, domain);
    assert!(full_bake(&reversed, &reversed_plan, old_cell).decode(middle_sample) < 0.0);

    // Rebuild lists from their ordered records while the live mutation API is
    // still absent. Moving and resizing preserve the addition's fold position.
    let mut moved = base.clone();
    moved.push(EditOp::Union, sphere(new_centre, 0.75));
    moved.push(EditOp::Subtract, cutter.clone());
    let moved_plan = full_plan(&moved, domain);
    assert_eq!(moved_plan.cells[old_cell as usize], EMPTY_SLOT);
    assert!(full_bake(&moved, &moved_plan, new_cell).decode(middle_sample) < 0.0);
    assert_ne!(moved_plan.cells[new_shell_cell as usize], EMPTY_SLOT);

    let mut resized = base.clone();
    resized.push(EditOp::Union, sphere(new_centre, 0.25));
    resized.push(EditOp::Subtract, cutter.clone());
    let resized_plan = full_plan(&resized, domain);
    assert_eq!(resized_plan.cells[new_shell_cell as usize], EMPTY_SLOT);
    assert!(full_bake(&resized, &resized_plan, new_cell).decode(middle_sample) < 0.0);

    let mut removed = base.clone();
    removed.push(EditOp::Subtract, cutter);
    let removed_plan = full_plan(&removed, domain);
    assert_eq!(removed_plan.cells, before.cells);
    assert_eq!(full_bake(&removed, &removed_plan, base_cell), base_bake);
}

#[test]
fn replacing_a_sphere_with_a_box_changes_samples_at_the_same_bounds() {
    let domain = domain();
    let cell = domain.index(32, 32, 32);
    let centre = Vec3::splat(0.5);
    let radius = 0.45;
    let base = EditList::new(sphere(Vec3::splat(-8.5), 0.75));
    let mut round = base.clone();
    round.push(EditOp::Union, sphere(centre, radius));
    let mut square = base;
    square.push(
        EditOp::Union,
        Node::translate(centre, Node::cuboid(Vec3::splat(radius))),
    );
    assert_eq!(round.edits()[1].aabb, square.edits()[1].aabb);

    let round_plan = full_plan(&round, domain);
    let square_plan = full_plan(&square, domain);
    assert_eq!(round_plan.cells, square_plan.cells);
    let near_corner = sample_index(6, 6, 6);
    assert!(full_bake(&round, &round_plan, cell).decode(near_corner) > 0.0);
    assert!(full_bake(&square, &square_plan, cell).decode(near_corner) < 0.0);
}

#[test]
fn retained_brick_scale_changes_beyond_the_expanded_edit_bounds() {
    let domain = domain();
    let cell = domain.index(32, 32, 32);
    let before = EditList::new(Node::sphere(0.2));
    let before_plan = full_plan(&before, domain);
    let before_bake = full_bake(&before, &before_plan, cell);

    // The added sphere stays outside the brick and its pruning margin, but
    // becomes the nearest surface at the far corner of the original brick.
    let mut after = before.clone();
    after.push(EditOp::Union, sphere(Vec3::new(1.9, 1.0, 1.0), 0.1));
    let brick_bounds = domain.brick_aabb(cell);
    let prune_bounds = brick_bounds.expand(domain.h() * PRUNE_MARGIN_H);
    assert!(!prune_bounds.intersects(&after.edits()[1].aabb));

    let after_plan = full_plan(&after, domain);
    let after_bake = full_bake(&after, &after_plan, cell);
    assert_eq!(before_bake.flags, after_bake.flags);
    assert!(before_bake.scale > after_bake.scale);
    assert_ne!(before_bake.bytes, after_bake.bytes);

    let far_corner = sample_index(7, 7, 7);
    let truth = after.to_node().eval(brick_bounds.max);
    assert!((after_bake.decode(far_corner) - truth).abs() <= after_bake.step() * 0.5 + 1e-6);
    assert!(before_bake.decode(far_corner) - truth > 10.0 * before_bake.step());
}
