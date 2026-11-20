//! Progressive clipmap recentering on the GPU: edge bakes land in reused atlas
//! slots, and the published stack keeps rendering until the new grid is ready.

use sdf_core::brickmap::BRICK_GRID;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::{Camera, Node, RenderSettings, Tape, Vec3, compile};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, GpuTeacher};

fn context() -> GpuContext {
    GpuContext::new().expect("GPU context")
}

fn scene() -> Node {
    Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ])
}

fn config() -> ClipmapConfig {
    ClipmapConfig {
        base_extent: 16.0,
        levels: 2,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    }
}

fn render_config(step_scale: f32) -> ClipmapRenderConfig {
    ClipmapRenderConfig {
        width: 160,
        height: 120,
        atlas_side: 512,
        step_scale,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    }
}

fn settings() -> RenderSettings {
    RenderSettings {
        width: 160,
        height: 120,
        max_steps: 128,
        epsilon: 0.002,
        max_distance: 60.0,
    }
}

fn camera(eye: Vec3) -> Camera {
    Camera {
        eye,
        target: Vec3::new(0.0, 0.0, 0.0),
        up: Vec3::Y,
        fov_y: 45.0_f64.to_radians(),
    }
}

#[test]
fn gpu_streaming_recenter_matches_a_fresh_stack_and_reuses_slots() {
    let ctx = context();
    let scene = scene();
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;
    let eye0 = Vec3::new(0.0, 5.0, 12.0);
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config(), eye0).expect("clipmap"),
        atlas_capacity(512),
    )
    .expect("plan");
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        render_config(step_scale),
    )
    .expect("streaming renderer");
    assert!(renderer.is_streaming());

    let eye1 = eye0 + Vec3::new(1.2, 0.0, 0.0);
    let cam1 = camera(eye1);
    let forward = (cam1.target - cam1.eye).normalize_or_zero();
    let mut published = None;
    let mut previous = None;
    let mut any_started = None;
    let mut total_baked = 0usize;
    for step in 0..500 {
        let update = renderer
            .stream_step(&scene, eye1, forward, cam1.fov_y, 512)
            .expect("stream step");
        if let Some(before) = previous {
            assert!(
                update.pending < before,
                "step {step} made no progress: {before} -> {} pending",
                update.pending
            );
        }
        if update.started.is_some() {
            any_started = update.started;
        }
        total_baked += update.baked;
        previous = Some(update.pending);
        if update.published.is_some() {
            published = Some(update);
            break;
        }
    }
    let update = published.expect("stream never published");
    let started = any_started.expect("no recenter started");
    assert!(total_baked > 0, "a recenter with no edge bricks");
    assert!(update.stream.reused > 0);
    assert!(update.stream.retired > 0 || started.level_moves > 0);

    assert_render_matches_fresh(
        &ctx,
        &renderer,
        &scene,
        &cam1,
        Clipmap::around(config(), eye1).expect("fresh clipmap"),
    );
}

#[test]
fn gpu_split_recenter_matches_a_fresh_stack_before_outer_catch_up() {
    let ctx = context();
    let scene = Node::intersection([Node::sphere(40.0), Node::plane(Vec3::Y, 0.0)]);
    let config = ClipmapConfig {
        levels: 4,
        ..config()
    };
    let eye0 = Vec3::new(0.0, 5.0, 9.0);
    let initial = Clipmap::around(config, eye0).expect("initial clipmap");
    let plan =
        ClipmapPlan::plan(&scene, initial.clone(), atlas_capacity(512)).expect("initial plan");
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        render_config(1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("streaming renderer");
    renderer.set_split_recenter(true);
    renderer.set_max_focus_step(3.0);
    renderer.set_stream_max_edge(160_000);

    // Look along the strip the old near cube leaves behind. Rays cross its
    // boundary at a range of depths as the outer shell takes over.
    let eye = eye0 + Vec3::new(2.6, 0.0, 0.0);
    let cam = Camera::new(
        eye,
        Vec3::new(-24.0, 0.0, 7.0),
        Vec3::Y,
        45.0_f64.to_radians(),
    );
    let forward = (cam.target - cam.eye).normalize_or_zero();
    let update = (0..128)
        .map(|_| {
            renderer
                .stream_step(&scene, eye, forward, cam.fov_y, 4096)
                .expect("stream step")
        })
        .find(|step| step.published.is_some())
        .expect("near update published");
    assert!(update.camera_pending);
    assert_eq!(update.published.unwrap().dirty_levels, [0, 1, 2]);
    renderer.validate_stream().expect("valid published slots");
    let mixed = renderer.stream().expect("stream").clipmap();
    let target = Clipmap::around(config, eye).expect("target clipmap");
    assert_eq!(&mixed.levels()[..2], &target.levels()[..2]);
    assert_eq!(&mixed.levels()[2..], &initial.levels()[2..]);
    assert_render_matches_fresh(&ctx, &renderer, &scene, &cam, mixed.clone());
}

#[test]
fn gpu_latest_camera_keeps_overlapping_bakes_and_publishes_the_new_target() {
    let ctx = context();
    let scene = Node::intersection([Node::sphere(40.0), Node::plane(Vec3::Y, 0.0)]);
    let config = ClipmapConfig {
        levels: 3,
        ..config()
    };
    let initial = Clipmap::around(config, Vec3::ZERO).expect("initial clipmap");
    let plan =
        ClipmapPlan::plan(&scene, initial.clone(), atlas_capacity(512)).expect("initial plan");
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        render_config(1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("streaming renderer");
    renderer.set_latest_camera(true);
    renderer.set_max_focus_step(2.0);
    renderer.set_stream_max_edge(160_000);

    let cam = camera(Vec3::new(5.5, 5.0, 9.0));
    let first_eye = Vec3::X * 1.5;
    let first = (0..32)
        .map(|_| {
            renderer
                .stream_step(&scene, first_eye, Vec3::X, cam.fov_y, 512)
                .expect("initial stream step")
        })
        .find(|step| step.baked > 0 || step.published.is_some())
        .expect("some bakes submitted");
    assert!(first.baked > 0 && first.published.is_none());
    assert_eq!(renderer.focus(), initial.focus());

    let eye = Vec3::X * 5.5;
    let publication = (0..128)
        .map(|_| {
            renderer
                .stream_step(&scene, eye, Vec3::X, cam.fov_y, 4096)
                .expect("retargeted stream step")
        })
        .find(|step| step.published.is_some())
        .expect("retarget published");
    assert_eq!(publication.stream.camera_retargets, 1);
    assert!(publication.stream.camera_retained_bricks > 0);
    assert!(renderer.focus().x > 2.0);
    renderer.validate_stream().expect("valid published slots");
    let lattice = renderer.stream().expect("stream").clipmap().clone();
    assert_render_matches_fresh(&ctx, &renderer, &scene, &cam, lattice);
}

#[test]
fn gpu_brick_update_colors_follow_publication_and_keep_prior_hues() {
    let ctx = context();
    let scene = Node::intersection([Node::sphere(40.0), Node::plane(Vec3::Y, 0.0)]);
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config(), Vec3::ZERO).expect("initial clipmap"),
        atlas_capacity(512),
    )
    .expect("initial plan");
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        render_config(1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("streaming renderer");
    // Look down across the old edge of L0 and the next two entering bands.
    let camera = Camera::new(
        Vec3::new(9.0, 4.0, 0.0),
        Vec3::new(9.0, 0.0, 0.0),
        Vec3::Z,
        45.0_f64.to_radians(),
    );
    let capture = |renderer: &ClipmapRenderer| {
        renderer
            .render(&camera, &settings(), DebugView::BrickUpdates)
            .expect("render brick updates");
        renderer.read_frame().expect("brick update image").image
    };
    let initial = capture(&renderer);
    assert!(
        initial
            .pixels
            .chunks_exact(3)
            .all(|rgb| rgb[0] == rgb[1] && rgb[1] == rgb[2])
    );
    let eye = Vec3::new(1.25, 0.0, 0.0);
    let pending = renderer
        .stream_step(&scene, eye, -Vec3::Y, camera.fov_y, 512)
        .expect("start recenter");
    assert!(pending.pending > 0 && pending.published.is_none());
    assert_eq!(capture(&renderer).pixels, initial.pixels);

    let mut publish = |eye| {
        assert!((0..128).any(|_| {
            renderer
                .stream_step(&scene, eye, -Vec3::Y, camera.fov_y, 4096)
                .expect("stream step")
                .published
                .is_some()
        }));
        capture(&renderer)
    };
    let first = publish(eye);
    let second = publish(eye * 2.0);
    let blue = |rgb: &[u8]| rgb[2] > rgb[1] && rgb[1] > rgb[0];
    let green = |rgb: &[u8]| rgb[1] > rgb[0] && rgb[0] > rgb[2];
    assert!(first.pixels.chunks_exact(3).any(blue));
    assert!(second.pixels.chunks_exact(3).any(green));
    assert!(
        first
            .pixels
            .chunks_exact(3)
            .zip(second.pixels.chunks_exact(3))
            .any(|(before, after)| blue(before) && blue(after) && after[2] < before[2]),
        "retained bricks should keep the first hue at lower brightness"
    );
}

fn assert_render_matches_fresh(
    ctx: &GpuContext,
    renderer: &ClipmapRenderer,
    scene: &Node,
    camera: &Camera,
    lattice: Clipmap,
) {
    renderer
        .render(camera, &settings(), DebugView::Shaded)
        .expect("render streamed");
    let streamed = renderer.read_frame().expect("streamed frame");

    // A fresh stack on the published lattice is the reference. The stream must agree
    // on both hit coverage and depth.
    let fresh_plan = ClipmapPlan::plan(scene, lattice, atlas_capacity(512)).expect("fresh plan");
    let fresh_list = sdf_core::EditList::from_node(scene).expect("fresh list");
    let fresh_index = sdf_core::EditIndex::build(&fresh_list);
    let mut fresh = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &fresh_list,
        &fresh_index,
        fresh_plan,
        render_config(1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("fresh renderer");
    fresh.build().expect("fresh bake");
    fresh
        .render(camera, &settings(), DebugView::Shaded)
        .expect("render fresh");
    let reference = fresh.read_frame().expect("fresh frame");

    let mut shared = 0usize;
    let mut either = 0usize;
    for (a, b) in streamed.gbuffer.hit.iter().zip(&reference.gbuffer.hit) {
        if *a != 0 || *b != 0 {
            either += 1;
        }
        if *a != 0 && *b != 0 {
            shared += 1;
        }
    }
    assert!(shared > 0, "both renders missed the ground");
    let iou = shared as f64 / either as f64;
    assert!(iou > 0.999, "streamed/fresh hit IoU {iou}");

    let mut compared = 0usize;
    for ((a, b), (da, db)) in streamed
        .gbuffer
        .hit
        .iter()
        .zip(&reference.gbuffer.hit)
        .zip(streamed.gbuffer.depth.iter().zip(&reference.gbuffer.depth))
    {
        if *a != 0 && *b != 0 {
            let diff = (da - db).abs();
            assert!(diff < 0.05, "depth difference {diff} m");
            compared += 1;
        }
    }
    assert!(compared > 0);
}

/// The published stack is the fallback for a camera that outruns the edge bake:
/// it must still cover a camera roughly a kilometre from the built focus, with
/// the coarser levels standing in for the stale fine ones.
#[test]
fn gpu_published_stack_covers_a_camera_that_flew_away() {
    let ctx = context();
    let scene = scene();
    let tape: Tape = compile(&scene).expect("compile");
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;
    let width = 160u32;
    let height = 90u32;
    let settings = RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 512,
        epsilon: 1e-3,
        max_distance: 2200.0,
    };
    let start = Vec3::new(0.0, 5.0, 12.0);
    let far = Vec3::new(-950.0, 5.0, 850.0);
    let camera = Camera {
        eye: far,
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y: 45.0_f64.to_radians(),
    };

    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config(), start).expect("clipmap"),
        atlas_capacity(512),
    )
    .expect("plan");
    let renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        ClipmapRenderConfig {
            width,
            height,
            atlas_side: 512,
            step_scale,
            normals: sdf_gpu::ClipmapNormalSource::default(),
        },
    )
    .expect("streaming renderer");
    renderer
        .render(&camera, &settings, DebugView::Shaded)
        .expect("clipmap render");
    let clip = renderer.read_frame().expect("clipmap frame");

    let teacher = GpuTeacher::new(ctx.device(), ctx.queue(), &tape, width, height, step_scale)
        .expect("teacher");
    teacher
        .render(&camera, &settings, DebugView::Shaded)
        .expect("teacher render");
    let reference = teacher.read_gbuffer().expect("teacher frame");

    const BLOCK: usize = 8;
    let blocks_x = (width as usize).div_ceil(BLOCK);
    let blocks_y = (height as usize).div_ceil(BLOCK);
    let mut covered = 0usize;
    let mut holes = 0usize;
    let mut solid = 0usize;
    let mut shared = 0usize;
    let mut either = 0usize;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut t = 0usize;
            let mut c = 0usize;
            for y in by * BLOCK..((by + 1) * BLOCK).min(height as usize) {
                for x in bx * BLOCK..((bx + 1) * BLOCK).min(width as usize) {
                    let i = y * width as usize + x;
                    if reference.hit[i] == 1 {
                        t += 1;
                    }
                    if clip.gbuffer.hit[i] == 1 {
                        c += 1;
                    }
                }
            }
            if t > 0 {
                covered += 1;
                if c == 0 {
                    holes += 1;
                    if t * 4 >= BLOCK * BLOCK {
                        solid += 1;
                    }
                }
            }
        }
    }
    for (a, b) in clip.gbuffer.hit.iter().zip(&reference.hit) {
        if *a == 1 || *b == 1 {
            either += 1;
        }
        if *a == 1 && *b == 1 {
            shared += 1;
        }
    }
    assert!(covered > 0, "teacher saw no geometry");
    let hole_fraction = holes as f64 / covered as f64;
    let iou = shared as f64 / either as f64;
    assert!(solid == 0, "{solid} region-sized holes");
    assert!(
        hole_fraction <= 0.02,
        "hole blocks {hole_fraction:.3} > 0.02"
    );
    assert!(iou >= 0.97, "hit IoU {iou:.3} < 0.97");
}
