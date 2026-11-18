//! Phase 8 GPU revisions: live add/cut/undo, fine-patch atomicity, stale-corpus
//! repacking, and the bake-value oracle on dirty bricks.

use sdf_core::brickmap::BRICK_GRID;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::revision::{EditSession, RevisionRef, RevisionScope};
use sdf_core::{Camera, EditIndex, EditList, EditOp, Node, RenderSettings, Vec3, compile};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, GpuFrame, StreamStep};

fn context() -> GpuContext {
    GpuContext::new().expect("GPU context")
}

fn scene() -> Node {
    Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ])
}

fn config(levels: u32, base_extent: f64) -> ClipmapConfig {
    ClipmapConfig {
        base_extent,
        levels,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    }
}

fn render_config(width: u32, height: u32, step_scale: f32) -> ClipmapRenderConfig {
    ClipmapRenderConfig {
        width,
        height,
        atlas_side: 512,
        step_scale,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    }
}

fn settings(width: u32, height: u32) -> RenderSettings {
    RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 60.0,
    }
}

fn camera(eye: Vec3, target: Vec3) -> Camera {
    Camera {
        eye,
        target,
        up: Vec3::Y,
        fov_y: 45.0_f64.to_radians(),
    }
}

fn step_scale(scene: &Node) -> f32 {
    1.0 / scene.lipschitz().max(1.0) as f32
}

fn plan_for(scene: &Node, focus: Vec3, levels: u32, base_extent: f64) -> ClipmapPlan {
    ClipmapPlan::plan(
        scene,
        Clipmap::around(config(levels, base_extent), focus).expect("clipmap"),
        atlas_capacity(512),
    )
    .expect("plan")
}

/// Drive `stream_step` until the queued revision publishes.
fn publish(
    renderer: &mut ClipmapRenderer,
    revision: &RevisionRef,
    eye: Vec3,
    target: Vec3,
    budget: usize,
) -> StreamStep {
    // A revision may already be queued by a caller that observed an earlier
    // step; queueing it again is harmless and returns false.
    let _ = renderer.queue_revision(revision.clone());
    let direction = (target - eye).normalize_or_zero();
    let mut idle = 0;
    for _ in 0..4000 {
        let step = renderer
            .stream_step(
                &revision.scene,
                eye,
                direction,
                45.0_f64.to_radians(),
                budget,
            )
            .expect("stream step");
        if let Some(failed) = &step.failed {
            panic!("edit {} failed: {failed}", revision.number);
        }
        let worked = step.started.is_some()
            || step.planned > 0
            || step.detail_baked > 0
            || step.pending > 0
            || step.queued_revisions > 0
            || step.published.is_some();
        if step.published.is_some() {
            assert_eq!(step.revision, revision.number, "wrong revision published");
            return step;
        }
        if worked {
            idle = 0;
        } else {
            idle += 1;
            assert!(idle < 4, "edit {} made no progress", revision.number);
        }
    }
    panic!("edit {} never published", revision.number);
}

#[allow(clippy::too_many_arguments)]
fn fresh_stream_scene(
    ctx: &GpuContext,
    scene: &Node,
    focus: Vec3,
    levels: u32,
    base_extent: f64,
    width: u32,
    height: u32,
    cam: &Camera,
) -> GpuFrame {
    let plan = plan_for(scene, focus, levels, base_extent);
    let list = EditList::from_node(scene).expect("list");
    let index = EditIndex::build(&list);
    let mut renderer = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &list,
        &index,
        plan,
        render_config(width, height, 1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("fresh renderer");
    renderer.build().expect("fresh bake");
    renderer
        .render(cam, &settings(width, height), DebugView::Shaded)
        .expect("fresh render");
    renderer.read_frame().expect("fresh frame")
}

fn compare_frames(actual: &GpuFrame, expected: &GpuFrame, min_iou: f64) {
    let mut shared = 0usize;
    let mut either = 0usize;
    for (a, b) in actual.gbuffer.hit.iter().zip(&expected.gbuffer.hit) {
        if *a != 0 || *b != 0 {
            either += 1;
        }
        if *a != 0 && *b != 0 {
            shared += 1;
        }
    }
    assert!(either > 0, "both renders missed everything");
    let iou = shared as f64 / either as f64;
    assert!(iou >= min_iou, "hit IoU {iou:.4} < {min_iou}");
    let mut compared = 0usize;
    let mut worst = 0.0f64;
    for ((a, b), (da, db)) in actual
        .gbuffer
        .hit
        .iter()
        .zip(&expected.gbuffer.hit)
        .zip(actual.gbuffer.depth.iter().zip(&expected.gbuffer.depth))
    {
        if *a != 0 && *b != 0 {
            worst = worst.max(f64::from((da - db).abs()));
            compared += 1;
        }
    }
    assert!(compared > 0);
    assert!(worst < 0.05, "depth difference {worst} m");
}

#[test]
fn gpu_add_and_undo_match_a_fresh_build_at_the_same_pose() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (160, 120);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("initial render");

    let mut session = EditSession::new(base.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 2.0), Node::sphere(0.8)),
    );
    let add = session.freeze();
    assert_eq!(add.scope, RevisionScope::Local);
    let step = publish(&mut renderer, &add, eye, target, 4096);
    assert!(step.stream.rebaked > 0, "the add rebaked no brick");
    assert_eq!(step.detail_remaining, 0);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render add");
    let streamed = renderer.read_frame().expect("streamed frame");
    let fresh = fresh_stream_scene(&ctx, &add.scene, eye, 2, 16.0, width, height, &cam);
    compare_frames(&streamed, &fresh, 0.999);

    // Undo the add: the stream must restore the original field.
    assert!(session.undo());
    let undone = session.freeze();
    assert_eq!(undone.scope, RevisionScope::Local);
    publish(&mut renderer, &undone, eye, target, 4096);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render undo");
    let streamed = renderer.read_frame().expect("undo frame");
    let fresh = fresh_stream_scene(&ctx, &undone.scene, eye, 2, 16.0, width, height, &cam);
    compare_frames(&streamed, &fresh, 0.999);
}

#[test]
fn gpu_dirty_bricks_match_the_cpu_quantisation_oracle() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let (width, height) = (96, 64);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 1, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");

    let mut session = EditSession::new(base.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 2.0), Node::sphere(0.8)),
    );
    let revision = session.freeze();
    publish(&mut renderer, &revision, eye, target, 4096);

    let clip = renderer.stream().expect("stream").clipmap().clone();
    let level0 = *clip.level(0).expect("level 0");
    let domain = level0.domain().expect("domain");
    let edit_box = revision.list.edits()[1]
        .aabb
        .expand(domain.brick_size() * 2.0);
    let mut checked = 0usize;
    let mut boundary_pairs = 0usize;
    for z in 0..64u32 {
        for y in 0..64u32 {
            for x in 0..64u32 {
                let cell = domain.index(x, y, z);
                let brick = domain.brick_aabb(cell);
                if !brick.intersects(&edit_box) {
                    continue;
                }
                let Some(slot) = renderer.slot_of(0, (x, y, z)) else {
                    continue;
                };
                let (bytes, scale) = renderer.read_brick(slot).expect("read brick");
                let step = f64::from(scale) / 255.0;
                for sz in 0..8u32 {
                    for sy in 0..8u32 {
                        for sx in 0..8u32 {
                            let p = renderer
                                .sample_position(0, (x, y, z), (sx, sy, sz))
                                .expect("sample position");
                            let teacher = revision.list.eval(p);
                            let index = (sx + 8 * (sy + 8 * sz)) as usize;
                            let decoded =
                                (f64::from(bytes[index]) / 255.0 - 0.5) * f64::from(scale);
                            if teacher.abs() > f64::from(scale) * 0.5 {
                                // Saturated: compare against the stored clamp.
                                let clamp = f64::from(scale) * 0.5;
                                assert!(
                                    (decoded.abs() - clamp).abs() <= step + 1e-6,
                                    "cell {cell} sample {index}: {decoded} not at clamp {clamp}                                      for teacher {teacher}"
                                );
                            } else {
                                assert!(
                                    (decoded - teacher).abs() <= 0.5 * step + 1e-5,
                                    "cell {cell} sample {index}: GPU {decoded} vs teacher                                      {teacher} (step {step})"
                                );
                            }
                            if teacher.abs() > 2.0 * step {
                                assert_eq!(
                                    decoded.signum(),
                                    teacher.signum(),
                                    "cell {cell} sample {index}: sign flip at {decoded} vs                                      {teacher}"
                                );
                            }
                        }
                    }
                }
                // Adjacent bricks must agree on their duplicated face sample.
                if x + 1 < 64 {
                    if let Some(neighbour) = renderer.slot_of(0, (x + 1, y, z)) {
                        let (next_bytes, next_scale) =
                            renderer.read_brick(neighbour).expect("neighbour brick");
                        let a = renderer
                            .sample_position(0, (x, y, z), (7, 2, 2))
                            .expect("face");
                        let b = renderer
                            .sample_position(0, (x + 1, y, z), (0, 2, 2))
                            .expect("face");
                        assert!((a - b).length() < 1e-6, "face samples disagree");
                        let da = (f64::from(bytes[(7 + 8 * (2 + 8 * 2)) as usize]) / 255.0 - 0.5)
                            * f64::from(scale);
                        let db = (f64::from(next_bytes[(8 * (2 + 8 * 2)) as usize]) / 255.0 - 0.5)
                            * f64::from(next_scale);
                        assert!(
                            (da - db).abs() <= step.max(f64::from(next_scale) / 255.0) + 1e-5,
                            "adjacent bricks disagree at the shared face: {da} vs {db}"
                        );
                        boundary_pairs += 1;
                    }
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 4, "only {checked} dirty bricks checked");
    assert!(boundary_pairs > 0, "no adjacent dirty bricks to compare");
}

#[test]
fn gpu_pending_edit_keeps_the_previous_publication_visible() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (128, 96);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("initial render");
    let before = renderer.read_frame().expect("initial frame");

    let mut session = EditSession::new(base).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-3.0, 1.0, 2.0), Node::sphere(0.8)),
    );
    let revision = session.freeze();
    renderer.queue_revision(revision.clone());
    let direction = (target - eye).normalize_or_zero();
    // A one-cell budget cannot finish the revision; the old publication must
    // keep rendering while it prepares.
    let mut pending = None;
    for _ in 0..8 {
        let step = renderer
            .stream_step(&revision.scene, eye, direction, 45.0_f64.to_radians(), 1)
            .expect("step");
        assert!(step.failed.is_none());
        if step.published.is_none() && step.pending > 0 {
            pending = Some(step);
            break;
        }
    }
    assert!(
        pending.is_some(),
        "the edit finished too quickly to observe"
    );
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render pending");
    let still = renderer.read_frame().expect("pending frame");
    assert_eq!(still.gbuffer.hit, before.gbuffer.hit, "pending edit leaked");
    assert_eq!(still.gbuffer.depth, before.gbuffer.depth);
}

#[test]
fn gpu_middle_delete_repacks_the_corpus_and_matches_fresh() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (128, 96);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    let mut session = EditSession::new(base).expect("session");
    let first = session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 2.0), Node::sphere(0.6)),
    );
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-2.0, 1.0, 2.0), Node::sphere(0.6)),
    );
    let both = session.freeze();
    publish(&mut renderer, &both, eye, target, 4096);

    // Removing a non-trailing union ahead of a later union is one homogeneous
    // batch removal: the dominance proof covers the removed operand. The corpus
    // is still repacked per revision and must not leave a stale tape bound to an
    // old id.
    assert!(session.remove(first));
    let removed = session.freeze();
    assert_eq!(removed.scope, RevisionScope::Batch);
    publish(&mut renderer, &removed, eye, target, 8192);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render removed");
    let streamed = renderer.read_frame().expect("streamed frame");
    let fresh = fresh_stream_scene(&ctx, &removed.scene, eye, 2, 16.0, width, height, &cam);
    compare_frames(&streamed, &fresh, 0.999);
}

#[test]
fn gpu_fine_patch_edit_publishes_maps_and_levels_together() {
    let ctx = context();
    let rail = Node::translate(
        Vec3::new(-4.0, 0.5, -0.1),
        Node::cuboid(Vec3::new(2.0, 0.04, 0.04)),
    );
    let regions = [rail.aabb()];
    let eye = Vec3::new(-4.0, 1.6, 3.0);
    let target = Vec3::new(-4.0, 0.5, 0.0);
    let cam = camera(eye, target);
    let (width, height) = (160, 120);
    let plan = plan_for(&rail, eye, 2, 8.0);
    let mut renderer = ClipmapRenderer::new_refined(
        ctx.device(),
        ctx.queue(),
        &rail,
        plan,
        render_config(width, height, step_scale(&rail)),
        &regions,
        true,
    )
    .expect("refined streaming renderer");
    assert!(renderer.detail_map().is_some());
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("initial render");
    let before = renderer.read_frame().expect("initial frame");
    let before_map = renderer.detail_map().unwrap().to_vec();

    let mut session = EditSession::new(rail.clone()).expect("session");
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-4.3, 0.5, -0.1), Node::sphere(0.5)),
    );
    let cut = session.freeze();
    renderer.queue_revision(cut.clone());
    let direction = (target - eye).normalize_or_zero();
    // Catch the transaction half-way: the published map and frame must not move.
    let mut observed_pending = false;
    for _ in 0..4000 {
        let step = renderer
            .stream_step(&cut.scene, eye, direction, 45.0_f64.to_radians(), 64)
            .expect("step");
        assert!(step.failed.is_none());
        if step.published.is_none() && (step.pending > 0 || step.detail_remaining > 0) {
            observed_pending = true;
            renderer
                .render(&cam, &settings(width, height), DebugView::Shaded)
                .expect("render pending");
            let pending = renderer.read_frame().expect("pending frame");
            assert_eq!(pending.gbuffer.hit, before.gbuffer.hit);
            assert_eq!(renderer.detail_map().unwrap(), before_map.as_slice());
            break;
        }
        if step.published.is_some() {
            break;
        }
    }
    assert!(observed_pending, "the cut published in one step");
    let published = publish(&mut renderer, &cut, eye, target, 4096);
    assert_eq!(published.detail_remaining, 0);
    assert_ne!(renderer.detail_map().unwrap(), before_map.as_slice());

    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render cut");
    let streamed = renderer.read_frame().expect("streamed frame");

    // A static refined build of the cut scene is the reference. Both render the
    // same field even though the fine slots live in different atlas ranges.
    let _ = compile(&cut.scene).expect("compile");
    let fresh_plan = plan_for(&cut.scene, eye, 2, 8.0);
    let list = EditList::from_node(&cut.scene).expect("list");
    let index = EditIndex::build(&list);
    let fresh = ClipmapRenderer::new_refined(
        ctx.device(),
        ctx.queue(),
        &cut.scene,
        fresh_plan,
        render_config(width, height, step_scale(&cut.scene)),
        &regions,
        false,
    )
    .expect("fresh refined");
    fresh
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("fresh render");
    let reference = fresh.read_frame().expect("fresh frame");
    compare_frames(&streamed, &reference, 0.99);
    let _ = (list, index);
}

#[test]
fn gpu_refused_edit_keeps_the_published_stack_and_reports_failure() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (96, 64);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    // A conservative revision needs a replacement slot for every resident
    // brick. Demand more headroom than the atlas has so the stream refuses it
    // before staging, with nothing published.
    renderer.set_edit_headroom(1_000_000);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("initial render");
    let before = renderer.read_frame().expect("initial frame");
    let before_revision = renderer.revision_number();

    let mut session = EditSession::new(base).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 2.0), Node::sphere(0.6)),
    );
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-2.0, 1.0, 2.0), Node::sphere(0.6)),
    );
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(0.0, 1.0, 2.0), Node::sphere(0.3)),
    );
    session.freeze();
    let first = session.handles().next().expect("first handle");
    assert!(session.remove(first));
    let revision = session.freeze();
    assert_eq!(
        revision.scope,
        RevisionScope::Conservative,
        "a later subtraction keeps the removal out of the batch tier"
    );

    renderer.queue_revision(revision.clone());
    let direction = (target - eye).normalize_or_zero();
    let mut failed = None;
    for _ in 0..16 {
        let step = renderer
            .stream_step(&revision.scene, eye, direction, 45.0_f64.to_radians(), 256)
            .expect("step");
        if step.failed.is_some() {
            failed = step.failed;
            break;
        }
        if step.published.is_some() {
            break;
        }
    }
    assert!(failed.is_some(), "the undersized edit was not refused");
    assert!(
        renderer.failed_reason().is_some(),
        "the failure should be retryable"
    );
    assert_eq!(renderer.revision_number(), before_revision);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render after refusal");
    let after = renderer.read_frame().expect("after frame");
    assert_eq!(after.gbuffer.hit, before.gbuffer.hit, "refusal leaked");
    assert_eq!(after.gbuffer.depth, before.gbuffer.depth);
    // Once the pressure is gone, the retry can publish.
    renderer.set_edit_headroom(0);
    assert!(renderer.retry_failed_edit());
    let published = publish(&mut renderer, &revision, eye, target, 8192);
    assert_eq!(published.revision, revision.number);
}

#[test]
fn gpu_rejected_target_retry_bakes_the_new_field_not_the_rejected_one() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (128, 96);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    let mut session = EditSession::new(base).expect("session");
    let mover = session.add(
        EditOp::Union,
        Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(0.4)),
    );
    // A later subtraction keeps the mover out of the batch tier, so the retry
    // exercises the conservative replacement path.
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-2.0, 1.0, 2.0), Node::sphere(0.3)),
    );
    let initial = session.freeze();
    publish(&mut renderer, &initial, eye, target, 4096);
    let published = renderer.published_revision_ref().expect("published");

    // Prepare target A, then refuse it before publication.
    session.replace(
        mover,
        EditOp::Union,
        Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(0.8)),
    );
    let rejected = session.freeze();
    assert_eq!(rejected.scope, RevisionScope::Conservative);
    renderer.set_edit_headroom(1_000_000);
    renderer.queue_revision(rejected.clone());
    let direction = (target - eye).normalize_or_zero();
    let mut failed = None;
    for _ in 0..32 {
        let step = renderer
            .stream_step(&rejected.scene, eye, direction, 45.0_f64.to_radians(), 256)
            .expect("step");
        if step.failed.is_some() {
            failed = step.failed;
            break;
        }
    }
    assert!(
        failed.is_some(),
        "the forced-headroom target was not refused"
    );
    assert_eq!(renderer.revision_number(), published.number);

    // Rebase on the published revision and prepare a different target B.
    assert!(session.restore_from_revision(&published), "rebase failed");
    session.replace(
        mover,
        EditOp::Union,
        Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(1.1)),
    );
    let retry = session.freeze();
    assert!(
        retry.number > rejected.number,
        "revision identity was reused"
    );
    assert_eq!(
        session.edit(mover).expect("mover").1,
        &Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(1.1)),
        "the retry did not carry the new field"
    );
    assert_ne!(
        session.edit(mover).expect("mover").1,
        &Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(0.8)),
        "the retry still carried the rejected field"
    );
    renderer.set_edit_headroom(0);
    renderer.clear_failed_reason();
    publish(&mut renderer, &retry, eye, target, 8192);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render retry");
    let streamed = renderer.read_frame().expect("streamed frame");
    let fresh = fresh_stream_scene(&ctx, &retry.scene, eye, 2, 16.0, width, height, &cam);
    compare_frames(&streamed, &fresh, 0.999);
}
