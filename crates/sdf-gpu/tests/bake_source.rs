//! The active-list bake must produce the same atlas as the pruned-tape bake.
//!
//! Both sources evaluate the same field by different means: one pruned tape per
//! brick, or a per-brick fold over shared per-edit tapes. Disagreement here means
//! the edit packing, the reference encoding, or the WGSL fold is wrong.

use sdf_core::brickmap::{BRICK_GRID, BrickmapDomain, build_brickmap_in_domain};
use sdf_core::{EditIndex, EditList, Node, Vec3};
use sdf_gpu::{BakeSource, BrickmapConfig, BrickmapRenderMode, BrickmapRenderer, GpuContext};

fn config(source: BakeSource) -> BrickmapConfig {
    BrickmapConfig {
        bake_source: source,
        brick_grid: BRICK_GRID,
        width: 64,
        height: 64,
        render_mode: BrickmapRenderMode::Lossy,
    }
}

fn domain_for(scene: &Node) -> BrickmapDomain {
    BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID).expect("domain")
}

#[test]
fn gpu_edit_bake_matches_the_tape_bake() {
    let ctx = GpuContext::new_metal().expect("Metal adapter required");
    let scene = sdf_core::Node::difference(
        sdf_core::Node::smooth_union(
            sdf_core::Node::sphere(0.9),
            sdf_core::Node::translate(
                Vec3::new(0.6, 0.1, -0.2),
                sdf_core::Node::cuboid(Vec3::splat(0.4)),
            ),
            0.15,
        ),
        sdf_core::Node::translate(Vec3::new(0.0, -0.8, 0.0), sdf_core::Node::sphere(0.3)),
    );
    let domain = domain_for(&scene);
    let tape = sdf_core::compile(&scene).expect("tape");

    // Tape bake.
    let build = build_brickmap_in_domain(&scene, domain).expect("plan");
    let cells = build.plan.brick_cells.clone();
    let mut tapes = BrickmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        build,
        0.0,
        config(BakeSource::PrunedTapes),
        None,
    )
    .expect("tape renderer");
    tapes.build().expect("tape bake");

    // Active-list bake, same plan.
    let build = build_brickmap_in_domain(&scene, domain).expect("plan");
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let mut edits = BrickmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &tape,
        build,
        0.0,
        config(BakeSource::ActiveEdits),
        Some((&list, &index)),
    )
    .expect("edit renderer");
    edits.build().expect("edit bake");

    let mut compared = 0;
    for &cell in cells.iter().take(400) {
        let slot = tapes.debug_slot_for_cell(cell);
        let Some(slot) = slot else { continue };
        let tape_bytes = tapes.debug_atlas_brick(slot).expect("tape atlas");
        let edit_bytes = edits.debug_atlas_brick(slot).expect("edit atlas");
        let (_, tape_scale, _) = tapes.debug_meta(slot).expect("tape meta");
        let (_, edit_scale, _) = edits.debug_meta(slot).expect("edit meta");
        assert!(
            (tape_scale - edit_scale).abs() <= tape_scale * 1e-3,
            "brick {cell}: scale {tape_scale} vs {edit_scale}"
        );
        for (index, (a, b)) in tape_bytes.iter().zip(edit_bytes.iter()).enumerate() {
            assert!(
                a.abs_diff(*b) <= 1,
                "brick {cell} sample {index}: tape {a} vs edits {b}"
            );
        }
        compared += 1;
    }
    assert!(compared > 20, "expected many bricks, compared {compared}");
}
