//! Regression coverage for rejected planner state, bounded units and fair camera admission.
use std::sync::Arc;

use sdf_core::brickmap::{BRICK_GRID, EMPTY_SLOT};
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage};
use sdf_core::clipmap_stream::{ClipmapStream, MAX_EDIT_PLAN_CHUNK, StreamView};
use sdf_core::revision::{EditSession, SceneRevision};
use sdf_core::{EditList, EditOp, Node, Vec3};

fn config() -> ClipmapConfig {
    ClipmapConfig {
        base_extent: 8.0,
        levels: 1,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    }
}

fn stream(scene: &Node, spare: usize) -> ClipmapStream {
    stream_with_config(scene, spare, config())
}

fn stream_with_config(scene: &Node, spare: usize, config: ClipmapConfig) -> ClipmapStream {
    let plan =
        ClipmapPlan::plan(scene, Clipmap::around(config, Vec3::ZERO).unwrap(), 262_144).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, plan.total_slots + spare).unwrap();
    stream.set_revision(Arc::new(SceneRevision::from_list(
        0,
        EditList::from_node(scene).unwrap(),
    )));
    stream.set_edit_headroom(0);
    stream.set_max_focus_step(2.0);
    stream.seed_bounds().unwrap();
    stream
}

fn drain(stream: &mut ClipmapStream) {
    let revision = stream
        .pending_revision()
        .or_else(|| stream.published_revision())
        .unwrap()
        .clone();
    let view = StreamView::new(Vec3::ZERO, -Vec3::Z, 1.0, 1.0);
    while stream.pending_bricks() > 0 {
        let before = stream.pending_bricks();
        let jobs = stream
            .plan_pending(&revision.scene, &revision.list, &revision.index, view, 4096)
            .unwrap();
        assert!(stream.pending_bricks() < before);
        stream.acknowledge(&jobs).unwrap();
    }
    stream.publish().unwrap();
}

fn matches_fresh(stream: &ClipmapStream, scene: &Node) {
    let expected = ClipmapPlan::plan(scene, stream.clipmap().clone(), 262_144).unwrap();
    for (level, expected) in expected.levels.iter().enumerate() {
        let actual = stream.published_cells(level).unwrap();
        for (cell, slot) in expected.cells.iter().enumerate() {
            assert_eq!(
                actual[cell] != EMPTY_SLOT,
                *slot != EMPTY_SLOT,
                "level {level}, cell {cell}"
            );
        }
    }
    stream.validate_published().unwrap();
}

#[test]
fn rejected_add_and_cut_do_not_poison_later_camera_planners() {
    for op in [EditOp::SmoothUnion { k: 0.5 }, EditOp::Subtract] {
        // Many resident surface bricks: the oversized edit must exceed the
        // spare capacity and be refused, which is what exercises planner
        // poison/recovery. A single sphere no longer does, now that the proof
        // dirties only the bricks the edit can reach.
        let base = Node::repeat(Vec3::splat(1.0), [6, 6, 6], Node::sphere(0.45));
        let mut stream = stream(&base, 8192);
        // Create a live cached planner before the failed rebind.
        stream.maybe_recenter(Vec3::new(-0.5, 0.0, 0.0)).unwrap();
        drain(&mut stream);
        assert!(stream.stats().planner_builds > 0);
        stream.set_edit_headroom(stream.atlas_capacity());
        let mut session = EditSession::new(base.clone()).unwrap();
        session.add(op, Node::sphere(20.0));
        assert!(stream.queue_revision(session.freeze()));
        let focus = stream.clipmap().focus();
        assert!(stream.maybe_recenter(focus).is_none());
        assert!(
            stream.failed_reason().is_some(),
            "fixture must reject {op:?}"
        );
        stream.clear_failed_edit();
        stream.maybe_recenter(Vec3::new(0.5, 0.0, 0.0)).unwrap();
        drain(&mut stream);
        matches_fresh(&stream, &base);
    }
}

#[test]
fn an_edit_planning_call_caps_total_edit_work_across_all_pieces() {
    let base = Node::sphere(1.0);
    let mut stream = stream(&base, 131_072);
    stream.set_combine_edit_limit(usize::MAX);
    stream.set_max_edge(usize::MAX);
    let mut session = EditSession::new(base).unwrap();
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(0.8, 0.0, 0.0), Node::sphere(0.7)),
    );
    stream.queue_revision(session.freeze());
    stream.maybe_recenter(Vec3::ZERO).unwrap();
    let revision = stream.pending_revision().unwrap().clone();
    let before = stream.pending_bricks();
    assert!(before > MAX_EDIT_PLAN_CHUNK);
    let jobs = stream
        .plan_pending(
            &revision.scene,
            &revision.list,
            &revision.index,
            StreamView::new(Vec3::ZERO, -Vec3::Z, 1.0, 1.0),
            usize::MAX,
        )
        .unwrap();
    let consumed = before - stream.pending_bricks();
    assert!(
        consumed > 0 && consumed <= MAX_EDIT_PLAN_CHUNK,
        "consumed {consumed}"
    );
    assert!(jobs.len() <= MAX_EDIT_PLAN_CHUNK);
}

#[test]
fn camera_work_is_not_throttled_by_the_edit_cap_in_a_combined_call() {
    let base = Node::sphere(1.0);
    let mut stream = stream(&base, 131_072);
    stream.set_combine_edit_limit(usize::MAX);
    stream.set_max_edge(usize::MAX);
    let mut session = EditSession::new(base).unwrap();
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(0.8, 0.0, 0.0), Node::sphere(0.4)),
    );
    stream.queue_revision(session.freeze());
    // A recenter large enough to leave camera boxes pending alongside the edit.
    stream
        .maybe_recenter(Vec3::new(2.0, 0.0, 0.0))
        .expect("combined transaction");
    let revision = stream.pending_revision().unwrap().clone();
    let before = stream.pending_bricks();
    assert!(before > MAX_EDIT_PLAN_CHUNK);
    let _jobs = stream
        .plan_pending(
            &revision.scene,
            &revision.list,
            &revision.index,
            StreamView::new(Vec3::ZERO, -Vec3::Z, 1.0, 1.0),
            4096,
        )
        .unwrap();
    let consumed = before - stream.pending_bricks();
    assert!(
        consumed > MAX_EDIT_PLAN_CHUNK,
        "a combined call planned only {consumed} cells; camera work was throttled"
    );
}

#[test]
fn camera_gets_a_turn_under_an_unbroken_edit_queue() {
    let base = Node::sphere(1.0);
    let mut stream = stream(&base, 131_072);
    stream.set_combine_edit_limit(1);
    stream.set_force_after_skips(1);
    let mut session = EditSession::new(base).unwrap();
    let handle = session.add(EditOp::Union, Node::sphere(0.3));
    stream.queue_revision(session.freeze());
    let focus = Vec3::new(0.5, 0.0, 0.0);
    let first = stream.maybe_recenter(focus).unwrap();
    assert_eq!(first.level_moves, 0, "first turn serves the edit");
    drain(&mut stream);
    session.replace(handle, EditOp::Union, Node::sphere(0.4));
    let edit = session.freeze();
    stream.queue_revision(edit.clone());
    let camera = stream.maybe_recenter(focus).unwrap();
    assert!(camera.level_moves > 0 && camera.edge > 0);
    assert_eq!(
        stream.queued_revisions(),
        1,
        "camera must preserve the queued edit"
    );
    drain(&mut stream);
    assert!((focus - stream.clipmap().focus()).length() < stream.recenter_threshold());
    stream.maybe_recenter(focus).unwrap();
    drain(&mut stream);
    assert_eq!(stream.revision_number(), edit.number);
    matches_fresh(&stream, &edit.scene);
}

#[test]
fn a_cut_can_publish_during_compatible_camera_work() {
    for overlaps_staged_band in [false, true] {
        let base = Node::cuboid(Vec3::new(20.0, 1.1, 20.0));
        let mut stream = stream_with_config(
            &base,
            32_768,
            ClipmapConfig {
                levels: 3,
                ..config()
            },
        );
        stream.set_interleave_camera_edits(true);
        let mut session = EditSession::new(base).unwrap();
        let cutter_at = |x| Node::translate(Vec3::new(x, 1.0, 0.0), Node::sphere(0.4));
        let handle = session.add(EditOp::Subtract, cutter_at(0.0));
        assert!(stream.queue_revision(session.freeze()));
        stream.maybe_recenter(Vec3::ZERO).unwrap();
        drain(&mut stream);
        let before = stream.published_revision().unwrap().clone();

        let focus = Vec3::new(0.25, 0.0, 0.0);
        stream.maybe_recenter(focus).unwrap();
        let jobs = stream
            .plan_pending(
                &before.scene,
                &before.list,
                &before.index,
                StreamView::new(focus, Vec3::X, 1.0, 1.0),
                4096,
            )
            .unwrap();
        assert!(
            !jobs.is_empty(),
            "the camera must have staged surface slots"
        );
        assert!(stream.pending_bricks() > 0);
        stream.acknowledge(&jobs).unwrap();

        let x = if overlaps_staged_band { 4.1 } else { 0.25 };
        session.replace(handle, EditOp::Subtract, cutter_at(x));
        let target = session.freeze();
        assert!(stream.queue_revision(target.clone()));
        let started = stream.maybe_recenter(focus);

        if overlaps_staged_band {
            assert!(started.is_none());
            assert_eq!(stream.parked_camera_bricks(), 0);
            drain(&mut stream);
            assert_eq!(stream.revision_number(), before.number);
            assert_eq!(stream.clipmap().focus(), focus);
            stream.maybe_recenter(focus).unwrap();
            drain(&mut stream);
        } else {
            assert_eq!(started.unwrap().edit_changes, 1);
            assert!(stream.parked_camera_bricks() > 0);
            drain(&mut stream);
            assert_eq!(stream.revision_number(), target.number);
            assert_eq!(stream.clipmap().focus(), Vec3::ZERO);
            matches_fresh(&stream, &target.scene);
            assert!(stream.has_pending_work());

            assert!(stream.maybe_recenter(focus).is_none());
            drain(&mut stream);
            let cells = stream.published_cells(0).unwrap();
            for job in &jobs {
                assert_eq!(cells[job.cell as usize], job.slot, "reuse staged slots");
            }
        }

        assert_eq!(stream.revision_number(), target.number);
        assert_eq!(stream.clipmap().focus(), focus);
        assert_eq!(
            stream.stats().camera_rebases,
            u64::from(!overlaps_staged_band)
        );
        assert!(!stream.has_pending_work());
        matches_fresh(&stream, &target.scene);
    }
}

#[test]
fn cached_base_active_lists_match_a_full_dominance_scan() {
    use sdf_core::bake::dominance_active_edits;

    let base = Node::sphere(1.0);
    let mut stream = stream(&base, 131_072);
    let mut session = EditSession::new(base).unwrap();
    // The added sphere must break the base surface; a sphere wholly inside it
    // proves no brick changed and therefore schedules no bake.
    let handle = session.add(
        EditOp::Union,
        Node::translate(Vec3::new(0.8, 0.0, 0.0), Node::sphere(0.7)),
    );
    stream.queue_revision(session.freeze());
    stream.maybe_recenter(Vec3::ZERO).unwrap();
    let revision = stream.pending_revision().unwrap().clone();
    let view = StreamView::new(Vec3::ZERO, -Vec3::Z, 1.0, 1.0);
    let mut seen = 0usize;
    while stream.pending_bricks() > 0 {
        let jobs = stream
            .plan_pending(&revision.scene, &revision.list, &revision.index, view, 4096)
            .unwrap();
        for job in &jobs {
            let level = stream.clipmap().level(job.level).expect("level");
            let domain = level.domain().expect("domain");
            let expected = dominance_active_edits(&revision.list, &domain, job.cell);
            assert_eq!(job.active, expected, "cached active list disagreed");
            seen += 1;
        }
        stream.acknowledge(&jobs).unwrap();
    }
    assert!(seen > 0);
    stream.publish().unwrap();

    // A second revision moves the same handle: the base prefix must come from
    // the cache and the suffix must still be exact.
    session.replace(
        handle,
        EditOp::Union,
        Node::translate(Vec3::new(1.2, 0.0, 0.0), Node::sphere(0.7)),
    );
    stream.queue_revision(session.freeze());
    stream.maybe_recenter(Vec3::ZERO).unwrap();
    let revision = stream.pending_revision().unwrap().clone();
    while stream.pending_bricks() > 0 {
        let jobs = stream
            .plan_pending(&revision.scene, &revision.list, &revision.index, view, 4096)
            .unwrap();
        for job in &jobs {
            let level = stream.clipmap().level(job.level).expect("level");
            let domain = level.domain().expect("domain");
            let expected = dominance_active_edits(&revision.list, &domain, job.cell);
            assert_eq!(job.active, expected, "cached active list disagreed");
        }
        stream.acknowledge(&jobs).unwrap();
    }
    stream.publish().unwrap();
    assert!(
        stream.stats().base_active_hits > 0,
        "the second revision did not reuse a cached base prefix"
    );
}
