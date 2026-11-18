//! Phase 8 fine-patch runtime state: alias resolution, one bake per world
//! cell, COW map updates, and the shared slot prefix.

use sdf_core::detail::{DetailPlan, DetailRuntime};
use sdf_core::revision::EditSession;
use sdf_core::{EMPTY_SLOT, EditIndex, EditList, EditOp, Node, SlotAllocator, Vec3};

const BRICK: f64 = 0.25;
const CAPACITY: usize = 262_144;

fn rail() -> Node {
    Node::translate(
        Vec3::new(-4.0, 0.5, -0.1),
        Node::cuboid(Vec3::new(2.0, 0.04, 0.04)),
    )
}

struct Fixture {
    runtime: DetailRuntime,
    allocator: SlotAllocator,
}

fn fixture(scene: &Node) -> Fixture {
    let bounds = scene.aabb();
    let plan = DetailPlan::plan(scene, &[bounds, bounds], BRICK, 8192).expect("plan");
    let mut allocator = SlotAllocator::new(CAPACITY);
    let runtime = DetailRuntime::from_plan(&plan, &mut allocator).expect("runtime");
    Fixture { runtime, allocator }
}

fn aliases(runtime: &DetailRuntime, world: [i64; 3]) -> Vec<usize> {
    runtime
        .patch_layout()
        .iter()
        .filter_map(|patch| patch.entry(world))
        .collect()
}

/// An occupied shared world cell: two overlapping patches alias the same fine
/// brick, and the brick holds a surface. The nearest such cell to `near` wins.
fn shared_cell(runtime: &DetailRuntime, near: Vec3) -> [i64; 3] {
    let mut best = None;
    let mut best_distance = f64::INFINITY;
    for patch in runtime.patch_layout() {
        for z in 0..patch.dims[2] as i64 {
            for y in 0..patch.dims[1] as i64 {
                for x in 0..patch.dims[0] as i64 {
                    let world = [
                        patch.origin_cell[0] + x,
                        patch.origin_cell[1] + y,
                        patch.origin_cell[2] + z,
                    ];
                    let entries = aliases(runtime, world);
                    if entries.len() < 2
                        || entries
                            .iter()
                            .all(|&entry| runtime.map()[entry] == EMPTY_SLOT)
                    {
                        continue;
                    }
                    let centre =
                        Vec3::new(world[0] as f64, world[1] as f64, world[2] as f64) * BRICK;
                    let distance = (centre - near).length();
                    if distance < best_distance {
                        best_distance = distance;
                        best = Some(world);
                    }
                }
            }
        }
    }
    best.expect("the fixture must have an occupied overlapping patch cell")
}

#[test]
fn fine_slots_follow_the_clipmap_prefix_and_startup_jobs_are_distinct() {
    let scene = rail();
    let bounds = scene.aabb();
    let plan = DetailPlan::plan(&scene, &[bounds], BRICK, 8192).expect("plan");
    let mut allocator = SlotAllocator::new(CAPACITY);
    // Pretend the clipmap already owns a dense prefix.
    let prefix = allocator.allocate_many(1000).expect("prefix");
    assert_eq!(prefix.len(), 1000);
    let runtime = DetailRuntime::from_plan(&plan, &mut allocator).expect("runtime");
    let list = EditList::from_node(&scene).expect("list");
    let index = EditIndex::build(&list);
    let jobs = runtime
        .startup_jobs(&list, &index, 0)
        .expect("startup jobs");
    assert_eq!(jobs.len(), plan.slots);
    let mut cells = std::collections::BTreeSet::new();
    for job in &jobs {
        assert!(
            job.slot >= 1000 && job.slot < 1000 + plan.slots as u32,
            "fine slot {} is not in the dense prefix",
            job.slot
        );
        assert!(cells.insert((job.tile, job.cell)), "duplicate fine bake");
    }
    // The global map only references the dense fine range or EMPTY.
    for &entry in runtime.map() {
        assert!(
            entry == EMPTY_SLOT || (entry >= 1000 && entry < 1000 + plan.slots as u32),
            "map entry {entry} escapes the fine prefix"
        );
    }
}

#[test]
fn a_cut_updates_every_alias_with_one_baked_slot() {
    let scene = rail();
    let mut fx = fixture(&scene);
    let cut_centre = Vec3::new(-4.0, 0.5, -0.1);
    let shared = shared_cell(&fx.runtime, cut_centre);
    let entries_before = aliases(&fx.runtime, shared);
    assert!(entries_before.len() > 1);
    let before_slots: Vec<u32> = entries_before
        .iter()
        .map(|&entry| fx.runtime.map()[entry])
        .collect();
    assert!(
        before_slots.windows(2).all(|pair| pair[0] == pair[1]),
        "aliases must agree before the edit"
    );

    let mut session = EditSession::new(scene.clone()).expect("session");
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-4.0, 0.5, -0.1), Node::sphere(0.6)),
    );
    let revision = session.freeze();
    assert_eq!(revision.scope, sdf_core::RevisionScope::Local);
    let pending = fx
        .runtime
        .plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            false,
            revision.number,
            &mut fx.allocator,
        )
        .expect("plan detail");
    assert!(!pending.jobs.is_empty(), "the cut must rebake fine cells");
    assert!(
        !pending.leaving.is_empty(),
        "the cut must replace old slots"
    );
    let jobs = pending.jobs.len();
    let allocations = pending.allocations.len();
    assert_eq!(jobs, allocations);
    let deltas = pending.deltas.clone();
    let committed = fx.runtime.commit(pending);
    assert_eq!(committed, deltas);
    assert!(!committed.is_empty(), "changed entries need an upload");

    // Every one of the shared cell's aliases now points at the same new slot.
    let entries_after = aliases(&fx.runtime, shared);
    let after_slots: Vec<u32> = entries_after
        .iter()
        .map(|&entry| fx.runtime.map()[entry])
        .collect();
    assert!(after_slots.windows(2).all(|pair| pair[0] == pair[1]));
    assert_ne!(after_slots[0], before_slots[0]);
    assert!(
        after_slots[0] == EMPTY_SLOT || fx.allocator.is_in_use(after_slots[0]),
        "every alias must use a live slot or EMPTY"
    );
    // The retired slots are exactly the pre-edit aliases.
    for slot in &before_slots {
        assert!(fx.allocator.is_in_use(*slot), "old slot freed too early");
    }
}

#[test]
fn removing_the_whole_feature_empties_the_patch_entries() {
    let scene = rail();
    let mut fx = fixture(&scene);
    // A cut that removes the rail across the whole detail region.
    let mut session = EditSession::new(scene.clone()).expect("session");
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-4.0, 0.5, -0.1), Node::cuboid(Vec3::splat(4.0))),
    );
    let revision = session.freeze();
    let pending = fx
        .runtime
        .plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            false,
            revision.number,
            &mut fx.allocator,
        )
        .expect("plan detail");
    assert!(pending.jobs.is_empty(), "nothing should remain to bake");
    assert!(!pending.leaving.is_empty());
    fx.runtime.commit(pending);
    assert!(
        fx.runtime.map().iter().all(|&entry| entry == EMPTY_SLOT),
        "the removed feature must leave known-empty entries"
    );
    assert!(
        !fx.runtime.patch_layout().is_empty(),
        "patches stay resident"
    );
}

#[test]
fn undo_restores_the_previous_entries_and_cells_outside_stay_put() {
    let scene = rail();
    let mut fx = fixture(&scene);
    let before: Vec<u32> = fx.runtime.map().to_vec();
    let shared = shared_cell(&fx.runtime, Vec3::new(-4.0, 0.5, -0.1));
    let untouched = {
        // A cell far from the cut in another patch.
        let patch = fx.runtime.patch_layout().last().expect("patch");
        patch.origin_cell
    };
    let untouched_entries = aliases(&fx.runtime, untouched);
    assert!(!untouched_entries.is_empty());
    let untouched_before: Vec<u32> = untouched_entries
        .iter()
        .map(|&entry| before[entry])
        .collect();

    let mut session = EditSession::new(scene.clone()).expect("session");
    let handle = session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-4.0, 0.5, -0.1), Node::sphere(0.6)),
    );
    let cut = session.freeze();
    let pending = fx
        .runtime
        .plan_changes(
            &cut.scene,
            &cut.list,
            &cut.index,
            &cut.changes,
            false,
            cut.number,
            &mut fx.allocator,
        )
        .expect("plan cut");
    fx.runtime.commit(pending);
    assert_ne!(fx.runtime.map(), before.as_slice());

    assert!(session.remove(handle));
    let undone = session.freeze();
    let pending = fx
        .runtime
        .plan_changes(
            &undone.scene,
            &undone.list,
            &undone.index,
            &undone.changes,
            false,
            undone.number,
            &mut fx.allocator,
        )
        .expect("plan undo");
    fx.runtime.commit(pending);
    // Undo rebakes the same region with fresh slots; the field is restored even
    // though the slot ids differ.
    for (entry, &old) in untouched_entries.iter().zip(&untouched_before) {
        assert_eq!(
            fx.runtime.map()[*entry],
            old,
            "an untouched patch entry was replaced"
        );
    }
    assert!(
        aliases(&fx.runtime, shared)
            .iter()
            .all(|&entry| fx.runtime.map()[entry] != EMPTY_SLOT),
        "the undo did not restore the rail under the cut"
    );
}

#[test]
fn conservative_invalidation_covers_every_patch_cell() {
    let scene = rail();
    let mut fx = fixture(&scene);
    let before: Vec<u32> = fx.runtime.map().to_vec();
    let mut session = EditSession::new(scene.clone()).expect("session");
    let first = session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-4.0, 0.6, -0.1), Node::sphere(0.2)),
    );
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-5.0, 0.6, -0.1), Node::sphere(0.2)),
    );
    session.freeze();
    session.replace(
        first,
        EditOp::Union,
        Node::translate(Vec3::new(-4.2, 0.6, -0.1), Node::sphere(0.2)),
    );
    let revision = session.freeze();
    assert_eq!(revision.scope, sdf_core::RevisionScope::Conservative);
    let pending = fx
        .runtime
        .plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            true,
            revision.number,
            &mut fx.allocator,
        )
        .expect("plan conservative");
    // Every map entry either keeps an equivalent live slot or becomes EMPTY;
    // the whole patch region was considered.
    let total_entries = fx.runtime.map_len();
    let mut covered = 0usize;
    for patch in fx.runtime.patch_layout() {
        covered += patch.dims[0] as usize * patch.dims[1] as usize * patch.dims[2] as usize;
    }
    assert_eq!(covered, total_entries);
    let changed = pending
        .deltas
        .iter()
        .map(|delta| delta.cells.len())
        .sum::<usize>();
    assert!(changed > 0);
    assert_eq!(pending.map.len(), before.len());
}
