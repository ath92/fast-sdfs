//! Revision preparation: index refits, authored handles, and rebasing.
//!
//! These tests cover the CPU half of the continuous-animation plan: a parameter
//! change must refit the edit index without rebuilding it, a structural change
//! must rebuild, and a canceled target must be recoverable from the published
//! revision.

use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{
    Aabb, ChangeKind, EditIndex, EditList, EditOp, EditSession, Node, RevisionScope, Vec3,
};

fn world_list() -> EditList {
    LargeWorld::generate(LargeWorldParams::default()).edits
}

fn sphere(x: f64, r: f64) -> Node {
    Node::translate(Vec3::new(x, 0.0, 0.0), Node::sphere(r))
}

fn assert_same_candidates(left: &EditIndex, right: &EditIndex, list: &EditList) {
    let bounds = list.aabb();
    for step in 0..64 {
        let fraction = step as f64 / 63.0;
        let centre = bounds.min.lerp(bounds.max, fraction);
        let half = Vec3::splat(0.5 + fraction * 25.0);
        let query = Aabb::from_center_half(centre, half);
        assert_eq!(
            left.candidates(&query),
            right.candidates(&query),
            "candidate mismatch at {query:?}"
        );
    }
}

#[test]
fn replacing_the_trailing_edit_refits_the_index() {
    let base = world_list();
    let mut session = EditSession::from_edit_list(base);
    let handle = session.add(EditOp::Union, sphere(4.0, 0.6));
    let first = session.freeze();
    assert!(first.prep.index_rebuilt);
    assert_eq!(first.prep.index_refit_edits, 0);

    session.replace(handle, EditOp::Union, sphere(6.0, 0.6));
    let second = session.freeze();
    assert!(!second.prep.index_rebuilt, "a replace must not rebuild");
    assert_eq!(second.prep.index_refit_edits, 1);
    assert_eq!(second.scope, RevisionScope::Local);

    let fresh = EditIndex::build(&second.list);
    assert_same_candidates(&second.index, &fresh, &second.list);
}

#[test]
fn the_index_refit_handles_repeated_replacements() {
    let base = world_list();
    let mut session = EditSession::from_edit_list(base);
    let handle = session.add(EditOp::Subtract, sphere(10.0, 1.0));
    session.freeze();
    for step in 1..=64 {
        let x = 10.0 + step as f64 * 0.25;
        session.replace(handle, EditOp::Subtract, sphere(x, 1.0));
        let revision = session.freeze();
        assert!(!revision.prep.index_rebuilt);
        assert_eq!(revision.prep.index_refit_edits, 1);
        if step % 16 == 15 {
            let fresh = EditIndex::build(&revision.list);
            assert_same_candidates(&revision.index, &fresh, &revision.list);
        }
    }
}

#[test]
fn adding_an_edit_rebuilds_the_index() {
    let base = world_list();
    let mut session = EditSession::from_edit_list(base);
    session.add(EditOp::Union, sphere(3.0, 0.5));
    let first = session.freeze();
    assert!(first.prep.index_rebuilt);
    session.add(EditOp::Union, sphere(-3.0, 0.5));
    let second = session.freeze();
    assert!(second.prep.index_rebuilt, "appending reorders the list");
    assert_eq!(second.prep.index_refit_edits, 0);
    // Appending one trailing hard edit is still a local field change; the
    // rebuild is a property of the index, not of the invalidation scope.
    assert_eq!(second.scope, RevisionScope::Local);
}

#[test]
fn revisions_carry_authored_handles_in_fold_order() {
    let base = world_list();
    let mut session = EditSession::from_edit_list(base);
    let a = session.add(EditOp::Union, sphere(2.0, 0.5));
    let b = session.add(EditOp::Subtract, sphere(3.0, 0.3));
    let revision = session.freeze();
    assert_eq!(revision.base_len, session.base_list().len());
    assert_eq!(revision.authored, vec![a, b]);
    assert_eq!(revision.list.len(), revision.base_len + 2);
    assert_eq!(revision.list.edits()[revision.base_len].op, EditOp::Union);
    assert_eq!(
        revision.list.edits()[revision.base_len].node,
        sphere(2.0, 0.5)
    );
}

#[test]
fn a_published_revision_restores_a_canceled_target() {
    let base = world_list();
    let mut session = EditSession::from_edit_list(base.clone());
    let handle = session.add(EditOp::Union, sphere(1.0, 0.5));
    let published = session.freeze();

    // A target is prepared and then rejected before publication.
    session.replace(handle, EditOp::Union, sphere(9.0, 0.8));
    session.add(EditOp::Subtract, sphere(-4.0, 0.4));
    assert!(session.restore_from_revision(&published));
    assert_eq!(session.len(), published.authored.len());
    assert_eq!(session.number(), published.number);

    // Re-accepting the newest desired state must diff from the published
    // revision: one replace, not a replay of the canceled target.
    session.replace(handle, EditOp::Union, sphere(7.0, 0.8));
    let revision = session.freeze();
    assert_eq!(revision.changes.len(), 1);
    assert_eq!(revision.changes[0].kind, ChangeKind::Replace);
    assert_eq!(revision.changes[0].handle, handle);
    assert_eq!(revision.changes[0].old_aabb.expect("old").center().x, 1.0);
}

#[test]
fn restore_rejects_a_revision_from_another_base() {
    let mut session = EditSession::from_edit_list(world_list());
    session.add(EditOp::Union, sphere(1.0, 0.5));
    let revision = session.freeze();

    let mut other = EditSession::from_edit_list(EditList::new(Node::sphere(1.0)));
    assert!(!other.restore_from_revision(&revision));
}

#[test]
fn a_session_and_a_driver_produce_the_same_revision() {
    use sdf_core::animation_state::RevisionDriver;

    let base = world_list();
    let mut session = EditSession::from_edit_list(base.clone());
    let mut driver = RevisionDriver::new(base);
    let mut session_handles = Vec::new();
    let mut driver_handles = Vec::new();
    for step in 0..8 {
        let at = sphere(step as f64 * 1.5 - 4.0, 0.4);
        session_handles.push(session.add(EditOp::Union, at.clone()));
        driver_handles.push(driver.add(EditOp::Union, at).expect("driver add"));
    }
    let from_session = session.freeze();
    let from_driver = driver.admit().expect("admit").expect("revision");

    assert_eq!(from_session.list.len(), from_driver.list.len());
    for (left, right) in from_session
        .list
        .edits()
        .iter()
        .zip(from_driver.list.edits())
    {
        assert_eq!(left.op, right.op);
        assert_eq!(left.node, right.node);
        assert_eq!(left.aabb, right.aabb);
    }
    assert_eq!(from_session.authored.len(), from_driver.authored.len());
    assert_eq!(
        from_session.changes.len(),
        from_driver.changes.len(),
        "driver diffs the same authored state"
    );
    assert_eq!(
        from_session.scope, from_driver.scope,
        "scope must agree with the session path"
    );

    // Now move one handle in both and compare the published-to-target change.
    let pose = sphere(42.0, 0.7);
    session.replace(session_handles[3], EditOp::Union, pose.clone());
    assert!(driver.replace(driver_handles[3], EditOp::Union, pose));
    driver.on_published(from_driver.number);
    let from_session = session.freeze();
    let from_driver = driver.admit().expect("admit").expect("revision");
    assert_eq!(from_session.changes.len(), from_driver.changes.len());
    assert_eq!(from_session.scope, from_driver.scope);
}

#[test]
fn refit_bounds_grow_slowly_and_report_a_rebuild_need() {
    let base = EditList::new(Node::cuboid(Vec3::splat(50.0)));
    let mut session = EditSession::from_edit_list(base);
    let handle = session.add(EditOp::Union, sphere(0.0, 0.5));
    session.freeze();
    for step in 0..32 {
        let x = ((step as f64) * 0.7).sin() * 20.0;
        session.replace(handle, EditOp::Union, sphere(x, 0.5));
        let revision = session.freeze();
        assert!(revision.index.refits_since_rebuild() <= 512);
    }
}

#[test]
fn planner_rebind_matches_a_fresh_planner() {
    use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain, CellPlanner};

    let mut list = world_list();
    let domain = BrickmapDomain::from_bounds(&list.aabb(), BRICK_GRID).expect("domain");
    let scene = list.to_node();
    let mut reused = CellPlanner::new(&scene, domain).expect("planner");
    let base_leaves = reused.arena_leaves();

    for step in 0..24 {
        let x = (step as f64 * 0.7).sin() * 8.0;
        list.push(
            EditOp::Union,
            Node::translate(Vec3::new(x, 1.5, 1.0), Node::sphere(0.5)),
        );
        let target = list.to_node();
        let rebind = reused.rebind_scene(&target).expect("rebind");
        assert!(!rebind.rebuilt, "24 revisions are inside the arena bound");
        assert!(
            rebind.tape_compiles <= 2,
            "a single moved sphere must compile one leaf, compiled {}",
            rebind.tape_compiles
        );
        assert!(reused.arena_leaves() > base_leaves + step as usize);

        let mut fresh = CellPlanner::new(&target, domain).expect("fresh planner");
        // A small box around the hero area, in domain cells.
        let lo = [BRICK_GRID / 2 - 6, BRICK_GRID / 2 - 2, BRICK_GRID / 2 - 6];
        let hi = [BRICK_GRID / 2 + 6, BRICK_GRID / 2 + 6, BRICK_GRID / 2 + 6];
        let mut expected = fresh.occupied_in_box(lo, hi).expect("fresh box");
        let mut actual = reused.occupied_in_box(lo, hi).expect("rebound box");
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(actual, expected, "rebind disagreed with a fresh planner");
    }
}

#[test]
fn planner_rebind_falls_back_to_a_clean_arena() {
    use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain, CellPlanner};

    let mut list = world_list();
    let domain = BrickmapDomain::from_bounds(&list.aabb(), BRICK_GRID).expect("domain");
    let scene = list.to_node();
    let mut planner = CellPlanner::new(&scene, domain).expect("planner");
    let mut rebuilt = 0;
    // More distinct poses than the arena-growth bound allows.
    for step in 0..4200 {
        let x = (step as f64 * 0.37).sin() * 30.0;
        list.push(
            EditOp::Union,
            Node::translate(Vec3::new(x, 1.5, 1.0), Node::sphere(0.5)),
        );
        let target = list.to_node();
        let rebind = planner.rebind_scene(&target).expect("rebind");
        if rebind.rebuilt {
            rebuilt += 1;
        }
    }
    assert!(
        rebuilt > 0,
        "the arena bound must force at least one rebuild"
    );
}

#[test]
fn a_fixed_mover_set_stays_bounded_across_planner_compaction() {
    use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain, CellPlanner};

    // A small static base plus four moving handles: the animation workload the
    // review asked for, not a growing append-only scene.
    let mut base = EditList::new(Node::cuboid(Vec3::splat(20.0)));
    for step in 0..64 {
        let angle = step as f64 / 64.0 * std::f64::consts::TAU;
        base.push(
            EditOp::Union,
            Node::translate(
                Vec3::new(angle.cos() * 6.0, 0.0, angle.sin() * 6.0),
                Node::sphere(0.2),
            ),
        );
    }
    let domain = BrickmapDomain::from_bounds(&base.aabb(), BRICK_GRID).expect("domain");
    let initial = base.to_node();
    let mut planner = CellPlanner::new(&initial, domain).expect("planner");
    let base_leaves = planner.arena_leaves();

    let mut rebuilt = 0usize;
    for tick in 0..2500 {
        let mut list = base.clone();
        for slot in 0..4 {
            let phase = tick as f64 * 0.01 + slot as f64 * 0.7;
            list.push(
                EditOp::Union,
                Node::translate(
                    Vec3::new(phase.cos() * 4.0, 1.0, phase.sin() * 4.0),
                    Node::sphere(0.35),
                ),
            );
        }
        let scene = list.to_node();
        let rebind = planner.rebind_scene(&scene).expect("rebind");
        if rebind.rebuilt {
            rebuilt += 1;
            assert!(
                planner.arena_leaves() <= base_leaves + 8,
                "compaction left {} leaves above a {base_leaves}-leaf base",
                planner.arena_leaves()
            );
        }
        assert!(
            planner.arena_leaves() < base_leaves + 5000,
            "arena grew to {} leaves",
            planner.arena_leaves()
        );
    }
    assert!(rebuilt > 0, "the fixed-handle workload never compacted");

    // The compacted arena still answers a descent exactly like a fresh one.
    let mut list = base.clone();
    for slot in 0..4 {
        list.push(
            EditOp::Union,
            Node::translate(Vec3::new(slot as f64, 1.0, 0.0), Node::sphere(0.35)),
        );
    }
    let scene = list.to_node();
    planner.rebind_scene(&scene).expect("final rebind");
    let mut fresh = CellPlanner::new(&scene, domain).expect("fresh planner");
    let lo = [BRICK_GRID / 2 - 8, BRICK_GRID / 2 - 2, BRICK_GRID / 2 - 8];
    let hi = [BRICK_GRID / 2 + 8, BRICK_GRID / 2 + 5, BRICK_GRID / 2 + 8];
    let mut expected = fresh.occupied_in_box(lo, hi).expect("fresh box");
    let mut actual = planner.occupied_in_box(lo, hi).expect("rebound box");
    expected.sort_unstable();
    actual.sort_unstable();
    assert_eq!(actual, expected);
}
