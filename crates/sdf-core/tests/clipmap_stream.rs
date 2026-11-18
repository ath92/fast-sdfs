//! Phase 7 streaming state: recenter diffs, reuse, retirement, and budgets.
//!
//! These run the real planner and the ring ownership rule, so a recenter that
//! would leave a hole shows up as an occupancy mismatch against a fresh stack.

use sdf_core::brickmap::{BRICK_GRID, EMPTY_SLOT};
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::clipmap_stream::{ClipmapStream, StreamView};
use sdf_core::{EditIndex, EditList, Node, Vec3};

fn config(levels: u32) -> ClipmapConfig {
    ClipmapConfig {
        base_extent: 16.0,
        levels,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    }
}

fn scene() -> Node {
    // A bounded ground disk: its surface crosses every level's edge band, so a
    // recenter really does have bricks to plan and bake.
    Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ])
}

fn stack(focus: Vec3, levels: u32) -> ClipmapPlan {
    ClipmapPlan::plan(
        &scene(),
        Clipmap::around(config(levels), focus).expect("clipmap"),
        atlas_capacity(512),
    )
    .expect("plan")
}

fn fresh_at(focus: Vec3, levels: u32) -> Vec<Vec<bool>> {
    let plan = stack(focus, levels);
    plan.levels
        .iter()
        .map(|level| level.cells.iter().map(|slot| *slot != EMPTY_SLOT).collect())
        .collect()
}

fn view() -> StreamView {
    StreamView::new(
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, -1.0),
        45.0_f64.to_radians(),
        1.0,
    )
}

fn drain(
    stream: &mut ClipmapStream,
    scene: &Node,
    list: &EditList,
    index: &EditIndex,
    budget: usize,
) -> Vec<sdf_core::clipmap_stream::StreamJob> {
    let mut jobs = Vec::new();
    for _ in 0..10_000 {
        let before = stream.pending_bricks();
        if before == 0 {
            return jobs;
        }
        let batch = stream
            .plan_pending(scene, list, index, view(), budget)
            .expect("plan pending");
        // Submission on the queue is what makes a bake publishable.
        stream.acknowledge(&batch).expect("acknowledge");
        jobs.extend(batch);
        assert!(
            stream.pending_bricks() < before,
            "plan_pending made no progress with {before} edge bricks queued"
        );
    }
    panic!("stream never drained");
}

#[test]
fn adopting_a_plan_keeps_the_same_windows_and_slots() {
    let plan = stack(Vec3::ZERO, 2);
    let stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);
    assert_eq!(stream.level_count(), 2);
    assert_eq!(stream.resident_total(), plan.total_slots);
    assert_eq!(stream.atlas_in_use(), plan.total_slots);
    for level in 0..2 {
        let expected = plan.levels[level]
            .cells
            .iter()
            .filter(|slot| **slot != EMPTY_SLOT)
            .count();
        assert_eq!(stream.resident_count(level), expected);
        assert_eq!(stream.published_cells(level).unwrap().len(), 262_144);
    }
}

#[test]
fn a_recenter_reuses_bricks_and_matches_a_fresh_stack() {
    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let plan = stack(Vec3::ZERO, 2);
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);

    let focus = Vec3::new(1.3, 0.4, -0.7);
    let started = stream.maybe_recenter(focus).expect("recenter");
    assert!(started.level_moves > 0);
    assert!(started.edge > 0);
    assert!(started.reused > 0);
    // A whole-window rebuild would plan every cell of every level; a recenter
    // only plans the entering band.
    let whole_windows = 2u64 * 262_144;
    assert!(started.edge < whole_windows);

    let jobs = drain(&mut stream, &scene, &list, &index, 4096);
    assert!(!jobs.is_empty());
    assert_eq!(stream.pending_bricks(), 0);
    assert!(stream.ready_to_publish());
    let published = stream.publish().expect("publish");
    assert!(published.dirty_count() > 0);

    let expected = fresh_at(focus, 2);
    for (level, expected_level) in expected.iter().enumerate() {
        let cells = stream.published_cells(level).expect("cells");
        for (cell, &occupied) in expected_level.iter().enumerate() {
            assert_eq!(
                cells[cell] != EMPTY_SLOT,
                occupied,
                "level {level} cell {cell} disagrees with a fresh plan"
            );
        }
    }
    assert_eq!(
        stream.resident_total(),
        expected
            .iter()
            .flatten()
            .filter(|occupied| **occupied)
            .count()
    );
}

#[test]
fn moving_away_and_back_retires_and_reuses_without_slot_collisions() {
    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let plan = stack(Vec3::ZERO, 2);
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);

    for focus in [
        Vec3::new(0.6, 0.0, 0.0),
        Vec3::new(-0.6, 0.0, 0.0),
        Vec3::ZERO,
    ] {
        let t0 = std::time::Instant::now();
        assert!(
            stream.maybe_recenter(focus).is_some(),
            "no update for {focus:?}"
        );
        eprintln!(
            "maybe_recenter {focus:?}: {:?} edge={}",
            t0.elapsed(),
            stream.pending_bricks()
        );
        let t1 = std::time::Instant::now();
        drain(&mut stream, &scene, &list, &index, 2048);
        eprintln!("drain: {:?}", t1.elapsed());
        let t2 = std::time::Instant::now();
        // Publish twice so the allocator's two-epoch retire delay can release.
        stream.publish().expect("publish");
        stream.publish().expect("idle publish");
        eprintln!("publish: {:?}", t2.elapsed());
        let t3 = std::time::Instant::now();
        let expected = fresh_at(focus, 2);
        eprintln!("fresh: {:?}", t3.elapsed());
        for (level, expected_level) in expected.iter().enumerate() {
            let cells = stream.published_cells(level).expect("cells");
            for (cell, &occupied) in expected_level.iter().enumerate() {
                assert_eq!(
                    cells[cell] != EMPTY_SLOT,
                    occupied,
                    "level {level} cell {cell} after returning to {focus:?}"
                );
            }
        }
        // Slots are unique across the resident sets of every level.
        let mut seen = std::collections::BTreeSet::new();
        for level in 0..2 {
            for slot in stream.published_cells(level).unwrap() {
                if *slot != EMPTY_SLOT {
                    assert!(seen.insert(*slot), "slot {slot} appears twice");
                }
            }
        }
    }
}

#[test]
fn hysteresis_and_budget_bound_the_edge_work() {
    let plan = stack(Vec3::ZERO, 2);
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);
    assert!(stream.maybe_recenter(Vec3::new(0.1, 0.0, 0.0)).is_none());
    let started = stream
        .maybe_recenter(Vec3::new(0.6, 0.0, 0.0))
        .expect("recenter");
    assert!(stream.has_pending_update());
    assert!(stream.pending_bricks() > 0);

    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let before = stream.pending_bricks();
    let first = stream
        .plan_pending(&scene, &list, &index, view(), 16)
        .expect("plan");
    assert!(first.len() <= 16);
    assert!(stream.pending_bricks() < before);
    // A whole update cannot start while this one is in flight.
    assert!(stream.maybe_recenter(Vec3::new(2.0, 0.0, 0.0)).is_none());
    let _ = started;
}

#[test]
fn a_jump_beyond_the_edge_cap_keeps_the_published_stack() {
    let plan = stack(Vec3::ZERO, 2);
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);
    assert!(stream.maybe_recenter(Vec3::new(500.0, 0.0, 0.0)).is_none());
    assert!(!stream.has_pending_update());
    assert_eq!(stream.clipmap().focus(), Vec3::ZERO);
    assert_eq!(stream.pending_bricks(), 0);

    // The same stream still accepts a normal step once the camera slows.
    assert!(stream.maybe_recenter(Vec3::new(0.6, 0.0, 0.0)).is_some());
}
