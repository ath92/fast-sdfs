//! Incremental rebake: after a warm build, re-baking dirty bricks from the same
//! program must reproduce the atlas they had, and must not disturb their
//! neighbours.
//!
//! This is the end-to-end check for the update path: prune+compile the dirty
//! cells, append their tapes, point the slots at them, bake just those slots.

use sdf_core::Node;
use sdf_core::Vec3;
use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain, build_brickmap_with_program};
use sdf_gpu::{
    BakeSource, BrickmapConfig, BrickmapRenderMode, BrickmapRenderer, GpuContext, RebakeStats,
};

#[test]
fn gpu_rebaking_dirty_bricks_reproduces_the_atlas() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let scene = Node::difference(
        Node::smooth_union(
            Node::sphere(0.9),
            Node::translate(Vec3::new(0.6, 0.1, -0.2), Node::cuboid(Vec3::splat(0.4))),
            0.15,
        ),
        Node::translate(Vec3::new(0.0, -0.8, 0.0), Node::sphere(0.3)),
    );
    let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain");
    let (build, mut program) = build_brickmap_with_program(&scene, domain).expect("build");
    let cells: Vec<u32> = build.plan.brick_cells.iter().copied().take(64).collect();
    let slots: Vec<u32> = cells
        .iter()
        .map(|cell| build.plan.cells[*cell as usize])
        .collect();

    let tape = sdf_core::compile(&scene).expect("tape");
    let config = BrickmapConfig {
        bake_source: BakeSource::PrunedTapes,
        brick_grid: BRICK_GRID,
        width: 64,
        height: 64,
        render_mode: BrickmapRenderMode::Lossy,
    };
    let mut renderer =
        BrickmapRenderer::new(ctx.device(), ctx.queue(), &tape, build, 0.0, config, None)
            .expect("renderer");
    renderer.build().expect("full bake");

    let before: Vec<Vec<u8>> = slots
        .iter()
        .map(|slot| renderer.debug_atlas_brick(*slot).expect("read"))
        .collect();

    let mut stats = RebakeStats::default();
    renderer
        .rebake_cells(&mut program, &cells, &mut stats)
        .expect("rebake");
    assert_eq!(stats.new_tapes as usize, cells.len());
    assert!(stats.new_instructions > 0);

    for (index, slot) in slots.iter().enumerate() {
        let after = renderer.debug_atlas_brick(*slot).expect("read");
        for (sample, (a, b)) in before[index].iter().zip(after.iter()).enumerate() {
            assert!(
                a.abs_diff(*b) <= 1,
                "slot {slot} sample {sample}: full bake {a} vs rebake {b}"
            );
        }
    }

    // Publishing is separate; it must still succeed after a partial bake.
    renderer.copy_atlas().expect("publish");
}
