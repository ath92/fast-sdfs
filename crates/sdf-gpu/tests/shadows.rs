//! Clipmap lighting checks for camera fill and sun-shadow visibility.
//! These run the WGSL trace on Metal. The CPU smoke gate skips `gpu_*` tests.

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::{Camera, EditIndex, EditList, Node, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, ShadowSettings};

fn context() -> GpuContext {
    GpuContext::new().expect("GPU context")
}

fn settings(width: u32, height: u32) -> RenderSettings {
    RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 100.0,
    }
}

fn ground() -> Node {
    // Top face at y = 0; the camera looks down at it.
    Node::translate(
        Vec3::new(0.0, -1.0, 0.0),
        Node::cuboid(Vec3::new(4.0, 1.0, 4.0)),
    )
}

fn build_renderer(ctx: &GpuContext, scene: &Node) -> ClipmapRenderer {
    let list = EditList::from_node(scene).expect("flatten");
    let index = EditIndex::build(&list);
    let clipmap = Clipmap::around(
        ClipmapConfig {
            base_extent: 16.0,
            levels: 2,
            coverage: Coverage::FullNested,
            ..ClipmapConfig::default()
        },
        Vec3::ZERO,
    )
    .expect("clipmap");
    let plan = ClipmapPlan::plan(scene, clipmap, atlas_capacity(512)).expect("clipmap plan");
    let config = ClipmapRenderConfig {
        width: 256,
        height: 192,
        atlas_side: 512,
        step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    };
    let mut renderer = ClipmapRenderer::new(ctx.device(), ctx.queue(), &list, &index, plan, config)
        .expect("clipmap renderer");
    renderer.build().expect("clipmap bake");
    renderer
}

fn top_pixels(frame: &sdf_gpu::GpuFrame) -> Vec<(usize, usize, u8)> {
    let mut out = Vec::new();
    for y in 0..frame.image.height {
        for x in 0..frame.image.width {
            let i = y * frame.image.width + x;
            if frame.gbuffer.hit[i] == 0 {
                continue;
            }
            if frame.gbuffer.normal[i][1] <= 0.9 {
                continue;
            }
            out.push((x, y, frame.image.pixel(x, y)[0]));
        }
    }
    out
}

#[test]
fn gpu_camera_fill_brightens_nearby_surfaces_more_than_distant_surfaces() {
    let ctx = context();
    let settings = settings(256, 192);
    let mut renderer = build_renderer(&ctx, &ground());
    renderer.set_shadows(false);
    let near = Camera::new(Vec3::new(0.0, 2.4, 1.8), Vec3::ZERO, Vec3::Y, 0.7);
    let far = Camera::new(near.eye * 4.0, Vec3::ZERO, Vec3::Y, near.fov_y);
    let sample = |renderer: &ClipmapRenderer, camera: &Camera| {
        renderer
            .render(camera, &settings, DebugView::Shaded)
            .unwrap();
        let frame = renderer.read_frame().unwrap();
        let (x, y) = (settings.width / 2, settings.height / 2);
        let i = frame.gbuffer.index(x, y);
        assert_eq!(frame.gbuffer.hit[i], 1);
        assert!(frame.gbuffer.normal[i][1] > 0.9);
        i32::from(frame.image.pixel(x, y)[1])
    };
    let near_unlit = sample(&renderer, &near);
    let far_unlit = sample(&renderer, &far);
    let renderer = renderer.with_camera_fill();
    let near_gain = sample(&renderer, &near) - near_unlit;
    let far_gain = sample(&renderer, &far) - far_unlit;
    assert!((14..=32).contains(&near_gain), "near gain: {near_gain}");
    assert!((0..near_gain).contains(&far_gain), "far gain: {far_gain}");
}

#[test]
fn gpu_visible_sun_matches_the_shadow_direction_and_is_occluded_by_geometry() {
    let ctx = context();
    let settings = settings(256, 192);
    let mut renderer = build_renderer(&ctx, &ground());
    let sun = Vec3::new(-0.35, 0.8, 0.45).normalize();
    let eye = Vec3::Y;
    let camera = Camera::new(eye, eye + sun, Vec3::Y, 45.0_f64.to_radians());
    let (x, y) = (settings.width / 2, settings.height / 2);

    renderer.set_shadows(true);
    renderer
        .render(&camera, &settings, DebugView::Shaded)
        .unwrap();
    let frame = renderer.read_frame().unwrap();
    assert_eq!(frame.gbuffer.hit[frame.gbuffer.index(x, y)], 0);
    let disk = frame.image.pixel(x, y);
    let sky = frame.image.pixel(x + 16, y);
    assert!(disk.iter().all(|&channel| channel >= 245), "{disk:?}");
    assert_eq!(frame.image.pixel(x + 1, y), disk);
    assert!(
        sky[2] > sky[0] && disk[0].saturating_sub(sky[0]) > 50,
        "{sky:?}"
    );

    renderer.set_shadows(false);
    renderer
        .render(&camera, &settings, DebugView::Shaded)
        .unwrap();
    assert_eq!(renderer.read_frame().unwrap().image.pixel(x, y), disk);

    renderer
        .render(&camera, &settings, DebugView::Shadow)
        .unwrap();
    assert_eq!(renderer.read_frame().unwrap().image.pixel(x, y), [0; 3]);

    let eye = -3.0 * Vec3::Y;
    let blocked = Camera::new(eye, eye + sun, Vec3::Y, camera.fov_y);
    renderer
        .render(&blocked, &settings, DebugView::Shaded)
        .unwrap();
    let frame = renderer.read_frame().unwrap();
    assert_eq!(frame.gbuffer.hit[frame.gbuffer.index(x, y)], 1);
    assert_ne!(frame.image.pixel(x, y), disk);
}

#[test]
fn gpu_sun_shadow_is_acne_free_and_blocks_below_a_sphere() {
    let ctx = context();
    let camera = Camera::new(
        Vec3::new(0.0, 5.0, 7.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::Y,
        45.0_f64.to_radians(),
    );
    let settings = settings(256, 192);
    let shadow = ShadowSettings {
        enabled: true,
        ..ShadowSettings::default()
    };

    // A flat, sunlit top must have no self-shadow acne.
    let mut flat = build_renderer(&ctx, &ground());
    flat.set_shadow_settings(shadow);
    flat.render(&camera, &settings, DebugView::Shadow)
        .expect("flat shadow render");
    let flat_frame = flat.read_frame().expect("flat readback");
    let flat_top = top_pixels(&flat_frame);
    assert!(
        flat_top.len() > 1_000,
        "expected a large top-facing ground area, found {} pixels",
        flat_top.len()
    );
    let acne = flat_top.iter().filter(|(_, _, red)| *red < 240).count();
    assert_eq!(
        acne,
        0,
        "flat ground self-shadowed on {acne} of {} top pixels",
        flat_top.len()
    );

    // A sphere above the ground must cast a visible shadow onto that top.
    let scene = Node::union([
        ground(),
        Node::translate(Vec3::new(-1.5, 1.5, 0.0), Node::sphere(1.0)),
    ]);
    let mut shadowed = build_renderer(&ctx, &scene);
    shadowed.set_shadow_settings(shadow);
    shadowed
        .render(&camera, &settings, DebugView::Shadow)
        .expect("sphere shadow render");
    let sphere_frame = shadowed.read_frame().expect("sphere readback");
    let sphere_top = top_pixels(&sphere_frame);
    let dark = sphere_top.iter().filter(|(_, _, red)| *red < 15).count();
    let lit = sphere_top.iter().filter(|(_, _, red)| *red > 240).count();
    assert!(
        dark > 25,
        "expected a visible sphere shadow, found {dark} dark top pixels"
    );
    assert!(
        lit > dark,
        "expected more lit than shadowed top pixels, got {lit} lit / {dark} dark"
    );

    shadowed
        .render(&camera, &settings, DebugView::Shaded)
        .unwrap();
    let full = shadowed.read_frame().unwrap();
    shadowed
        .render_for_presentation(&camera, &settings, DebugView::Shaded)
        .unwrap();
    let presented = shadowed.read_frame().unwrap();
    assert_eq!(full.gbuffer.hit, presented.gbuffer.hit);
    assert_eq!(full.gbuffer.depth, presented.gbuffer.depth);
    assert_eq!(full.image.pixels, presented.image.pixels);
}
