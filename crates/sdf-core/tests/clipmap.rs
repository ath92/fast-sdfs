//! Clipmap geometry, ownership, and multi-level plan layout.
//!
//! These tests are the CPU contract the GPU renderer depends on: a level table
//! that matches PLAN §6, snapped origins that move in whole bricks, ring shells
//! that tile a ray without gaps, and one dense global slot range per level.

use sdf_core::brickmap::{BRICK_CELLS, BRICK_GRID, EMPTY_SLOT};
use sdf_core::{
    Clipmap, ClipmapConfig, ClipmapError, ClipmapPlan, Coverage, Node, Preset, Vec3,
    atlas_capacity, focus_point,
};

fn config(levels: u32, coverage: Coverage) -> ClipmapConfig {
    ClipmapConfig {
        levels,
        coverage,
        ..ClipmapConfig::default()
    }
}

trait WithBaseExtent {
    fn with_base_extent(self, extent: f64) -> Self;
}

impl WithBaseExtent for ClipmapConfig {
    fn with_base_extent(mut self, extent: f64) -> Self {
        self.base_extent = extent;
        self
    }
}

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn is_whole_brick(origin: Vec3, brick: f64) -> bool {
    origin.to_array().iter().all(|component| {
        let steps = component / brick;
        (steps - steps.round()).abs() < 1e-9
    })
}

#[test]
fn level_geometry_matches_the_settled_table() {
    let clipmap = Clipmap::new(config(9, Coverage::FullNested)).expect("clipmap");
    assert_eq!(clipmap.level_count(), 9);
    assert_eq!(clipmap.levels().len(), 9);

    for (index, level) in clipmap.levels().iter().enumerate() {
        let expected_extent = 16.0 * 2f64.powi(index as i32);
        assert!(approx(level.extent(), expected_extent));
        assert_eq!(level.grid(), BRICK_GRID);
        assert!(approx(
            level.cell_size(),
            expected_extent / f64::from(BRICK_GRID * BRICK_CELLS)
        ));
        assert!(approx(
            level.brick_size(),
            expected_extent / f64::from(BRICK_GRID)
        ));
        assert_eq!(level.level(), index as u32);
        assert!(is_whole_brick(level.origin(), level.brick_size()));

        // Centred on the focus to within half a brick.
        let center = level.aabb().center();
        for axis in 0..3 {
            assert!(
                center[axis].abs() <= level.brick_size() * 0.5 + 1e-9,
                "level {index} axis {axis} centre {} is more than half a brick off",
                center[axis]
            );
        }
    }

    assert!(approx(clipmap.draw_distance(), 2048.0));
    assert!(approx(clipmap.aabb().size().max_element(), 4096.0));
}

#[test]
fn snapping_moves_origins_in_whole_bricks_only_when_a_brick_is_crossed() {
    let mut clipmap = Clipmap::new(config(3, Coverage::Ring)).expect("clipmap");
    let finest = clipmap.level(0).expect("level 0").brick_size();
    let origins = |clipmap: &Clipmap| -> Vec<Vec3> {
        clipmap
            .levels()
            .iter()
            .map(|level| level.origin())
            .collect()
    };
    let before = origins(&clipmap);

    // A tenth of a brick cannot change a rounded brick index.
    assert!(!clipmap.recenter(Vec3::new(finest * 0.1, 0.0, 0.0)));
    assert_eq!(origins(&clipmap), before);
    assert!(!clipmap.needs_recenter(Vec3::new(finest * 0.1, 0.0, 0.0)));

    // A full brick does. The finer levels have larger bricks, so only level 0
    // is guaranteed to move; every origin that does move must move in whole
    // bricks of its own size.
    assert!(clipmap.recenter(Vec3::new(finest, 0.0, 0.0)));
    let after = origins(&clipmap);
    assert_ne!(after[0], before[0]);
    for (level, (before, after)) in before.iter().zip(after.iter()).enumerate() {
        let brick = clipmap.level(level as u32).expect("level").brick_size();
        let steps = (*after - *before) / brick;
        assert!(approx(steps.x, steps.x.round()));
        assert!(approx(steps.y, 0.0) && approx(steps.z, 0.0));
        assert!(is_whole_brick(*after, brick));
    }
    assert!(approx(
        (after[0] - before[0]).x / clipmap.level(0).expect("level 0").brick_size(),
        1.0
    ));
    assert!(clipmap.needs_recenter(Vec3::new(finest * 1.9, 0.0, 0.0)));

    // A move larger than the coarsest brick re-snaps every level.
    let before = origins(&clipmap);
    assert!(clipmap.recenter(Vec3::new(finest * 8.0, 0.0, 0.0)));
    let after = origins(&clipmap);
    for (level, (before, after)) in before.iter().zip(after.iter()).enumerate() {
        let brick = clipmap.level(level as u32).expect("level").brick_size();
        assert_ne!(*after, *before, "level {level} should move");
        let steps = (*after - *before) / brick;
        assert!(approx(steps.x, steps.x.round()));
    }
}

#[test]
fn ownership_is_finest_level_for_ring_and_all_levels_for_full() {
    let ring = Clipmap::new(config(9, Coverage::Ring)).expect("ring");
    let full = Clipmap::new(config(9, Coverage::FullNested)).expect("full");
    let direction = Vec3::new(0.3, 0.2, -1.0).normalize();

    for distance in [0.5, 8.0, 20.0, 33.0, 70.0, 300.0, 1500.0] {
        let point = direction * distance;
        let ring_owner = ring.level_for_point(point).expect("inside the stack");
        assert!(
            ring.owns(ring_owner.level(), point),
            "ring owner must own its point at {distance}"
        );
        for level in ring.levels() {
            if level.level() != ring_owner.level() {
                assert!(!ring.owns(level.level(), point), "duplicate owner");
            }
        }

        let full_owner = full.level_for_point(point).expect("inside the stack");
        assert_eq!(full_owner.level(), ring_owner.level());
        for level in full.levels() {
            let contains = level.aabb().contains(point);
            assert_eq!(
                full.owns(level.level(), point),
                contains,
                "full coverage owns every containing level"
            );
        }
    }
}

#[test]
fn ring_ray_segments_tile_the_draw_distance_with_no_gaps() {
    let clipmap = Clipmap::new(config(9, Coverage::Ring)).expect("clipmap");
    let origin = Vec3::new(0.0, 1.7, 0.0);
    let direction = Vec3::new(0.25, 0.05, -0.96).normalize();
    let segments = clipmap.ray_segments(origin, direction, 2500.0);

    assert!(!segments.is_empty());
    assert_eq!(segments[0].level, 0);
    assert_eq!(segments[0].t_enter, 0.0);
    assert_eq!(segments.last().expect("last").level, 8);
    for pair in segments.windows(2) {
        assert_eq!(pair[1].level, pair[0].level + 1, "fine-to-coarse order");
        assert!(
            approx(pair[0].t_exit, pair[1].t_enter),
            "gap between level {} exit {} and level {} enter {}",
            pair[0].level,
            pair[0].t_exit,
            pair[1].level,
            pair[1].t_enter
        );
    }
    let covered: f64 = segments
        .iter()
        .map(|segment| segment.t_exit - segment.t_enter)
        .sum();
    let span = segments.last().expect("last").t_exit;
    assert!(approx(covered, span));

    let full = Clipmap::new(config(9, Coverage::FullNested)).expect("full");
    let full_segments = full.ray_segments(origin, direction, 2500.0);
    assert_eq!(full_segments.len(), 9);
    for segment in &full_segments {
        assert!(segment.t_enter < segment.t_exit);
    }
    // Full nested grids duplicate the centre: every level after 0 starts at 0.
    assert!(
        full_segments[1..]
            .iter()
            .all(|segment| segment.t_enter == 0.0)
    );
}

#[test]
fn ring_ray_segments_split_when_the_ray_starts_outside_the_fine_cube() {
    let clipmap = Clipmap::new(config(4, Coverage::Ring)).expect("clipmap");
    // Eye outside level 0 but inside level 1, looking across the stack.
    let origin = Vec3::new(60.0, 0.0, 0.0);
    let segments = clipmap.ray_segments(origin, Vec3::new(-1.0, 0.0, 0.0), 500.0);
    assert!(!segments.is_empty());

    let level_one = segments.iter().filter(|segment| segment.level == 1).count();
    assert_eq!(level_one, 2, "shell crossing produces two intervals");
    let mut sorted = segments.clone();
    sorted.sort_by(|a, b| a.t_enter.partial_cmp(&b.t_enter).expect("finite"));
    for pair in sorted.windows(2) {
        assert!(pair[0].t_exit <= pair[1].t_enter + 1e-9);
    }
}

#[test]
fn plan_packs_levels_into_one_global_slot_range() {
    let scene = Node::sphere(20.0);
    let clipmap = Clipmap::new(config(3, Coverage::FullNested)).expect("clipmap");
    let capacity = atlas_capacity(512);
    let plan = ClipmapPlan::plan(&scene, clipmap, capacity).expect("plan");

    assert_eq!(plan.slot_base.len(), 3);
    assert_eq!(plan.slot_base[0], 0);
    assert_eq!(plan.total_slots, plan.level_slots().iter().sum::<usize>());
    for level in 0..plan.levels.len() {
        let range = plan.level_range(level as u32);
        assert_eq!(range.start, plan.slot_base[level]);
        assert_eq!(range.len(), plan.levels[level].slots());
        assert!(range.end <= plan.total_slots as u32);

        // Every mapped cell resolves back to itself, and every slot is dense.
        let brick_plan = &plan.levels[level];
        for (cell, &slot) in brick_plan.cells.iter().enumerate() {
            if slot == EMPTY_SLOT {
                continue;
            }
            assert!((slot as usize) < brick_plan.slots());
            assert_eq!(brick_plan.brick_cells[slot as usize], cell as u32);
        }
        assert_eq!(
            brick_plan
                .cells
                .iter()
                .filter(|slot| **slot != EMPTY_SLOT)
                .count(),
            brick_plan.slots()
        );
    }
}

#[test]
fn ring_plan_drops_bricks_owned_by_the_finer_level() {
    // Small enough that level 0 (16 m) has surface bricks of its own.
    let scene = Node::sphere(5.0);
    let capacity = atlas_capacity(512);
    let full = ClipmapPlan::plan(
        &scene,
        Clipmap::new(config(3, Coverage::FullNested)).expect("full"),
        capacity,
    )
    .expect("full plan");
    let ring = ClipmapPlan::plan(
        &scene,
        Clipmap::new(config(3, Coverage::Ring)).expect("ring"),
        capacity,
    )
    .expect("ring plan");

    assert!(
        ring.total_slots < full.total_slots,
        "ring {} should use fewer slots than full {}",
        ring.total_slots,
        full.total_slots
    );

    let inner = ring.clipmap.level(0).expect("level 0").aabb();
    for level in 1..ring.levels.len() {
        let brick_plan = &ring.levels[level];
        for &cell in &brick_plan.brick_cells {
            let brick = brick_plan.brick_aabb(cell);
            let inside = brick.min.x >= inner.min.x
                && brick.min.y >= inner.min.y
                && brick.min.z >= inner.min.z
                && brick.max.x <= inner.max.x
                && brick.max.y <= inner.max.y
                && brick.max.z <= inner.max.z;
            assert!(!inside, "ring level {level} kept an inner brick {cell}");
        }
    }

    // The common case: surfaces near the focus are still present at level 1.
    assert!(ring.level_slots()[0] > 0);
}

#[test]
fn planning_fails_loudly_when_the_atlas_is_too_small() {
    let scene = Node::sphere(20.0);
    let clipmap = Clipmap::new(config(3, Coverage::FullNested)).expect("clipmap");
    let error = ClipmapPlan::plan(&scene, clipmap, 4).expect_err("must not fit");
    match error {
        ClipmapError::AtlasCapacity { needed, capacity } => {
            assert!(needed > capacity);
            assert_eq!(capacity, 4);
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn brick_addressing_is_consistent_at_the_far_face() {
    let clipmap = Clipmap::new(config(3, Coverage::FullNested)).expect("clipmap");
    for level in clipmap.levels() {
        let far = level.origin() + Vec3::splat(level.extent());
        let coords = level.brick_coords(far).expect("far face is inside");
        assert_eq!(coords, (BRICK_GRID - 1, BRICK_GRID - 1, BRICK_GRID - 1));
        assert_eq!(
            level.brick_index(coords),
            BRICK_GRID * BRICK_GRID * BRICK_GRID - 1
        );

        let first = level.brick_coords(level.origin()).expect("near face");
        assert_eq!(first, (0, 0, 0));
        assert!(level.brick_aabb((BRICK_GRID, 0, 0)).is_none());
    }
}

#[test]
fn focus_bias_moves_the_stack_forward_without_rotating_it() {
    let base = ClipmapConfig {
        focus_bias: 0.25,
        ..ClipmapConfig::default()
    };
    let eye = Vec3::new(4.0, 2.0, -6.0);
    let forward = Vec3::new(0.0, 0.0, -1.0);
    let focus = focus_point(base, eye, forward);
    assert!(approx(focus.z, eye.z - 4.0));
    assert!(approx(focus.x, eye.x) && approx(focus.y, eye.y));

    // A zero forward vector leaves the focus at the eye rather than producing NaN.
    assert_eq!(focus_point(base, eye, Vec3::ZERO), eye);
    // The config is still axis-aligned.
    let clipmap = Clipmap::for_camera(base, eye, forward).expect("clipmap");
    assert!(approx(clipmap.focus().z, eye.z - 4.0));
}

#[test]
fn invalid_configs_are_rejected() {
    let bad = ClipmapConfig {
        levels: 0,
        ..ClipmapConfig::default()
    };
    assert!(matches!(
        Clipmap::new(bad),
        Err(ClipmapError::InvalidConfig(_))
    ));

    let bad = ClipmapConfig {
        base_extent: 0.0,
        ..ClipmapConfig::default()
    };
    assert!(matches!(
        Clipmap::new(bad),
        Err(ClipmapError::InvalidConfig(_))
    ));

    let bad = ClipmapConfig {
        grid: 32,
        ..ClipmapConfig::default()
    };
    assert!(matches!(
        Clipmap::new(bad),
        Err(ClipmapError::InvalidConfig(_))
    ));

    let bad = ClipmapConfig {
        focus_bias: 2.0,
        ..ClipmapConfig::default()
    };
    assert!(matches!(
        Clipmap::new(bad),
        Err(ClipmapError::InvalidConfig(_))
    ));
}

#[test]
fn compact_scenes_get_a_fitted_stack_and_the_world_keeps_the_eye_stack() {
    let compact = Node::sphere(1.3).aabb();
    let eye = Vec3::new(3.0, 2.2, 4.0);
    let (config, focus) = sdf_core::fitted(&compact, eye, 9, Coverage::Ring);
    assert!(config.levels == 9 && config.coverage == Coverage::Ring);
    assert!(
        config.base_extent < sdf_core::COMPACT_SCENE_EXTENT,
        "fitted base {}",
        config.base_extent
    );
    assert!(approx(
        config.base_extent,
        compact.size().max_element() * 1.25
    ));
    assert_eq!(focus, compact.center());

    let world = Node::cuboid(Vec3::new(1600.0, 30.0, 1600.0)).aabb();
    let (config, focus) = sdf_core::fitted(&world, eye, 9, Coverage::Ring);
    assert!(approx(
        config.base_extent,
        sdf_core::clipmap::DEFAULT_BASE_EXTENT
    ));
    assert_eq!(focus, eye);
}

#[test]
fn surface_on_a_brick_face_keeps_the_solid_side_brick() {
    // The `csg` preset's box front is at z = 0.5. A 16 m stack centred on the
    // scene puts that face exactly on a brick face, and the solid-side brick's
    // interval reaches zero only at its upper corner. The planner used to round
    // that below zero and drop the brick, leaving a one-brick hole the tracer
    // fell through. This is the CPU half of `gpu_surface_exactly_on_a_brick_face...`.
    let scene = Preset::Csg.build();
    let clipmap = Clipmap::around(
        config(1, Coverage::Ring).with_base_extent(16.0),
        scene.aabb().center(),
    )
    .expect("clipmap");
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512)).expect("plan");
    let level = plan.clipmap.level(0).expect("level 0");

    // A point just inside the front face: solid side of the shared brick face.
    let inside = Vec3::new(1.1, -0.1, 0.49);
    let coords = level.brick_coords(inside).expect("inside the level");
    let cell = level.brick_index(coords) as usize;
    assert_ne!(
        plan.levels[0].cells[cell], EMPTY_SLOT,
        "solid-side brick {coords:?} was dropped"
    );
}

#[test]
fn scaled_rings_keeps_the_edits_inside_the_torus_hole() {
    // `scaled_rings` hides the upright ring and the central sphere inside the
    // flat torus's hole. The torus interval used to report the hole as solid,
    // so the active-list fold dropped both edits and the clipmap rendered the
    // hole as background. The hole must keep every edit that can matter.
    use sdf_core::bake::{ActivePolicy, active_edits_with, fold_active};
    use sdf_core::golden_scenes;

    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "scaled_rings")
        .map(|(_, scene)| scene)
        .expect("scaled_rings");
    let list = sdf_core::EditList::from_node(&scene).expect("flatten");
    let index = sdf_core::EditIndex::build(&list);
    let (config, focus) =
        sdf_core::fitted(&scene.aabb(), Vec3::new(3.0, 2.2, 4.0), 9, Coverage::Ring);
    let clipmap = Clipmap::around(config, focus).expect("clipmap");
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512)).expect("plan");
    let level = plan.clipmap.level(0).expect("level 0");
    let coords = level.brick_coords(Vec3::ZERO).expect("origin brick");
    let domain = level.domain().expect("domain");
    let cell = level.brick_index(coords);
    let active = active_edits_with(&list, &index, &domain, cell, ActivePolicy::Interval);
    assert_eq!(
        active,
        vec![0, 1, 2],
        "torus-hole brick dropped an edit: {active:?}"
    );

    // And the fold agrees with the scene at points around the hole.
    let all: Vec<u32> = (0..list.len() as u32).collect();
    for p in [
        Vec3::new(0.1, 0.1, 0.1),
        Vec3::new(-0.1, -0.1, 0.0),
        Vec3::new(0.0, 0.25, 0.0),
    ] {
        assert!(
            (fold_active(&list, &active, p) - fold_active(&list, &all, p)).abs() < 1e-6,
            "active fold differs at {p:?}"
        );
    }
}

#[test]
fn grazing_and_corner_rays_tile_the_shells_without_gaps() {
    // Rays that run along a level face or exactly through a level corner used
    // to be the risky case for shell subtraction: the entry/exit times tie and
    // a naive interval subtraction can drop or duplicate a shell.
    let clipmap = Clipmap::new(config(4, Coverage::Ring)).expect("clipmap");
    let origin = Vec3::ZERO;

    for (label, direction) in [
        ("corner", Vec3::new(1.0, 1.0, 1.0).normalize()),
        ("face", Vec3::new(1.0, 0.0, 0.0)),
        ("grazing", Vec3::new(1.0, 0.02, 0.0).normalize()),
    ] {
        let segments = clipmap.ray_segments(origin, direction, 500.0);
        assert!(!segments.is_empty(), "{label}: no segments");
        assert_eq!(segments[0].level, 0, "{label}");
        assert_eq!(segments[0].t_enter, 0.0, "{label}");
        assert_eq!(segments.last().expect("last").level, 3, "{label}");
        for pair in segments.windows(2) {
            assert_eq!(pair[1].level, pair[0].level + 1, "{label}: order");
            assert!(
                approx(pair[0].t_exit, pair[1].t_enter),
                "{label}: gap at level {} exit {} / level {} enter {}",
                pair[0].level,
                pair[0].t_exit,
                pair[1].level,
                pair[1].t_enter
            );
        }
        let covered: f64 = segments
            .iter()
            .map(|segment| segment.t_exit - segment.t_enter)
            .sum();
        assert!(
            approx(covered, segments.last().expect("last").t_exit),
            "{label}: segments overlap or leave gaps"
        );
    }

    // A ray starting exactly on the fine cube's face must not lose the level-0
    // shell to a zero-length intersection.
    let face_origin = Vec3::new(8.0, 0.0, 0.0);
    let segments = clipmap.ray_segments(face_origin, Vec3::Z, 500.0);
    assert_eq!(segments.first().expect("first").level, 0);
    for pair in segments.windows(2) {
        assert!(
            pair[0].t_exit <= pair[1].t_enter + 1e-9,
            "face start: overlapping shells"
        );
    }
}
