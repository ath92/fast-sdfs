//! GPU clipmap: bake values against the teacher, and multi-level compositing.
//!
//! These tests run the real WGSL bake and traversal. They are the Phase 6
//! acceptance in miniature: the atlas samples are checked against the CPU f64
//! oracle at the same brick coordinates (PLAN §9.5), and the render is checked
//! for far-field hits that only the coarse levels can provide.

use sdf_core::bake::fold_active;
use sdf_core::brickmap::BRICK_GRID;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::{Camera, EditIndex, EditList, Node, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext};

fn context() -> GpuContext {
    GpuContext::new().expect("GPU context")
}

fn settings(width: u32, height: u32) -> RenderSettings {
    RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 0.002,
        max_distance: 400.0,
    }
}

/// A compact CSG scene: smooth union of a sphere and a box, minus a sphere.
fn compact_scene() -> Node {
    let blob = Node::smooth_union(
        Node::sphere(0.9),
        Node::translate(Vec3::new(0.6, 0.1, -0.2), Node::cuboid(Vec3::splat(0.4))),
        0.15,
    );
    Node::difference(
        blob,
        Node::translate(Vec3::new(0.0, -0.8, 0.0), Node::sphere(0.3)),
    )
}

fn clipmap_config(levels: u32, coverage: Coverage, base_extent: f64) -> ClipmapConfig {
    ClipmapConfig {
        base_extent,
        levels,
        coverage,
        ..ClipmapConfig::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_renderer(
    ctx: &GpuContext,
    list: &EditList,
    index: &EditIndex,
    scene: &Node,
    coverage: Coverage,
    levels: u32,
    base_extent: f64,
    focus: Vec3,
    width: u32,
    height: u32,
) -> ClipmapRenderer {
    let clipmap =
        Clipmap::around(clipmap_config(levels, coverage, base_extent), focus).expect("clipmap");
    let plan = ClipmapPlan::plan(scene, clipmap, atlas_capacity(512)).expect("clipmap plan");
    let config = ClipmapRenderConfig {
        width,
        height,
        atlas_side: 512,
        step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
    };
    let mut renderer = ClipmapRenderer::new(ctx.device(), ctx.queue(), list, index, plan, config)
        .expect("clipmap renderer");
    renderer.build().expect("clipmap bake");
    renderer
}

#[test]
fn gpu_baked_atlas_matches_the_teacher_at_brick_samples() {
    let ctx = context();
    let scene = compact_scene();
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let all_edits: Vec<u32> = (0..list.edits().len() as u32).collect();
    let renderer = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::FullNested,
        2,
        4.0,
        Vec3::ZERO,
        64,
        48,
    );

    let mut checked = 0usize;
    let mut surface_bricks = 0usize;

    // Walk every planned brick of level 0 and level 1 by cell.
    for level in 0..2u32 {
        assert_eq!(renderer.stats().levels, 2);
        assert!(renderer.level_slots()[level as usize] > 0);
        let grid = BRICK_GRID;
        let mut level_checked = 0usize;
        for z in 0..grid {
            for y in 0..grid {
                for x in 0..grid {
                    let Some(slot) = renderer.slot_of(level, (x, y, z)) else {
                        continue;
                    };
                    // Deterministic subset: one brick in four.
                    if (x + y + z) % 4 != 0 {
                        continue;
                    }
                    let (samples, scale) = renderer.read_brick(slot).expect("brick readback");
                    let meta = renderer.read_meta(slot).expect("meta readback");
                    if meta.2 & 1 != 0 {
                        surface_bricks += 1;
                    }
                    let step = f64::from(scale) / 255.0;
                    for k in 0..8u32 {
                        for j in 0..8u32 {
                            for i in 0..8u32 {
                                let p = renderer
                                    .sample_position(level, (x, y, z), (i, j, k))
                                    .expect("sample position");
                                let teacher = fold_active(&list, &all_edits, p);
                                let q = samples[(k * 64 + j * 8 + i) as usize];
                                let decoded = (f64::from(q) / 255.0 - 0.5) * f64::from(scale);
                                if teacher.abs() <= f64::from(scale) * 0.5 {
                                    assert!(
                                        (decoded - teacher).abs() <= 0.5 * step + 1e-4,
                                        "level {level} brick {x},{y},{z} sample {i},{j},{k}: \
                                         decoded {decoded} vs teacher {teacher}, step {step}",
                                    );
                                } else if teacher < 0.0 {
                                    assert_eq!(q, 0, "negative saturation at {p:?}");
                                } else {
                                    assert_eq!(q, 255, "positive saturation at {p:?}");
                                }
                                checked += 1;
                            }
                        }
                    }
                    level_checked += 1;
                }
            }
        }
        assert!(level_checked > 0, "level {level} has no sampled brick");
    }
    assert!(checked > 5_000, "only {checked} samples checked");
    assert!(surface_bricks > 0, "no surface brick was sampled");
}

#[test]
fn gpu_ring_and_full_nested_render_the_same_surface() {
    let ctx = context();
    let scene = compact_scene();
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    // The eye starts outside level 0 and inside level 1, which is exactly the
    // case ring clipping has to get right.
    let camera = Camera {
        eye: Vec3::new(1.6, 1.2, 2.2),
        target: Vec3::new(0.0, 0.0, 0.0),
        ..Camera::default()
    };
    let settings = settings(160, 120);

    let full = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::FullNested,
        2,
        4.0,
        Vec3::ZERO,
        160,
        120,
    );
    full.render(&camera, &settings, DebugView::Shaded)
        .expect("full render");
    let full_frame = full.read_frame().expect("full readback");

    let ring = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        2,
        4.0,
        Vec3::ZERO,
        160,
        120,
    );
    ring.render(&camera, &settings, DebugView::Shaded)
        .expect("ring render");
    let ring_frame = ring.read_frame().expect("ring readback");

    let mut either = 0usize;
    let mut agree = 0usize;
    let mut depth_mismatch = 0usize;
    for index in 0..full_frame.gbuffer.pixel_count() {
        let a = full_frame.gbuffer.hit[index] == 1;
        let b = ring_frame.gbuffer.hit[index] == 1;
        if a || b {
            either += 1;
        }
        if a == b {
            agree += 1;
            if a {
                let da = full_frame.gbuffer.depth[index];
                let db = ring_frame.gbuffer.depth[index];
                if (da - db).abs() > 0.05 {
                    depth_mismatch += 1;
                }
            }
        }
    }
    assert!(either > 1000, "scene should cover a meaningful area");
    let iou = agree as f64 / either as f64;
    assert!(iou > 0.99, "ring/full hit masks disagree at IoU {iou}");
    assert_eq!(
        depth_mismatch, 0,
        "ring and full nested render different depths on the same surface"
    );
}

#[test]
fn gpu_coarse_levels_render_geometry_beyond_the_fine_cube() {
    let ctx = context();
    let ground = Node::translate(
        Vec3::new(0.0, -1.0, 0.0),
        Node::cuboid(Vec3::new(200.0, 1.0, 200.0)),
    );
    let scene = Node::union([
        ground,
        Node::translate(Vec3::new(0.0, 1.0, -6.0), Node::sphere(1.0)),
    ]);
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let eye = Vec3::new(0.0, 3.0, 0.0);
    // Look down gently so the ground crossing lands around 100 m, deep in the
    // coarse levels rather than in the fine level under the camera.
    let camera = Camera {
        eye,
        target: Vec3::new(0.0, 0.0, -100.0),
        ..Camera::default()
    };
    let settings = settings(160, 120);

    let single = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        1,
        32.0,
        eye,
        160,
        120,
    );
    single
        .render(&camera, &settings, DebugView::Shaded)
        .expect("single-level render");
    let single_frame = single.read_frame().expect("single readback");
    let single_hits: usize = single_frame
        .gbuffer
        .hit
        .iter()
        .map(|&h| usize::from(h))
        .sum();

    let stack = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        4,
        32.0,
        eye,
        160,
        120,
    );
    stack
        .render(&camera, &settings, DebugView::Shaded)
        .expect("clipmap render");
    let frame = stack.read_frame().expect("clipmap readback");
    let hits: usize = frame.gbuffer.hit.iter().map(|&h| usize::from(h)).sum();
    // The single level can only reach ~22 m (its cube's far corners); the stack
    // must put real geometry past that.
    let far_hits = frame
        .gbuffer
        .depth
        .iter()
        .filter(|depth| **depth > 32.0)
        .count();
    let single_far = single_frame
        .gbuffer
        .depth
        .iter()
        .filter(|depth| **depth > 32.0)
        .count();
    assert!(
        far_hits > 500 && single_far == 0,
        "stack far hits {far_hits} (single {single_far}); total {hits} vs {single_hits}"
    );

    // The level debug view must show more than one level doing work.
    stack
        .render(&camera, &settings, DebugView::Level)
        .expect("level view");
    let level_frame = stack.read_frame().expect("level readback");
    let mut colors = std::collections::HashSet::new();
    for (index, &hit) in level_frame.gbuffer.hit.iter().enumerate() {
        if hit == 0 {
            continue;
        }
        let i = index * 3;
        colors.insert((
            level_frame.image.pixels[i],
            level_frame.image.pixels[i + 1],
            level_frame.image.pixels[i + 2],
        ));
    }
    assert!(
        colors.len() >= 2,
        "level view shows only {} level colours",
        colors.len()
    );

    let counters = stack.counters().expect("counters");
    assert!(counters.bricks_per_ray() > 0.0);
    assert!(counters.segments_per_ray() > 1.0);
}
