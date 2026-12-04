use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::examples::{
    CAKE_WORLD_NAME, CAKE_WORLD_STREAM_BASE_EXTENT, CAKE_WORLD_STREAM_LEVELS, example_materials,
    example_pose, example_walk_pose,
};
use sdf_core::player::PlayerPhysics;
use sdf_core::{
    Camera, RenderSettings, Vec3, example_scenes, material_at, render_frame,
    render_frame_with_materials,
};

#[test]
fn cake_world_streaming_clipmap_fits_the_web_atlas_at_both_opening_poses() {
    let (_, scene) = example_scenes()
        .into_iter()
        .find(|(name, _)| *name == CAKE_WORLD_NAME)
        .expect("Cake World is in the example catalog");
    let config = ClipmapConfig {
        base_extent: CAKE_WORLD_STREAM_BASE_EXTENT,
        levels: CAKE_WORLD_STREAM_LEVELS,
        coverage: Coverage::RingRegions(1),
        ..ClipmapConfig::default()
    };
    let bounds = scene.aabb();
    let walking = example_walk_pose(CAKE_WORLD_NAME).expect("walking spawn");
    for pose in [
        example_pose(CAKE_WORLD_NAME).expect("overview pose"),
        walking,
    ] {
        let clipmap = Clipmap::around(config, pose.eye).expect("clipmap around the camera");
        let outer = clipmap.level(config.levels - 1).unwrap().aabb();
        assert!(outer.contains(bounds.min) && outer.contains(bounds.max));
        let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(384))
            .expect("Cake World fits the web atlas at full LOD");
        if pose == walking {
            assert!(
                plan.level_slots()[0] > 0,
                "fine bricks at the walking spawn"
            );
        }
    }
}

#[test]
fn cake_world_walking_spawn_lands_on_the_frosting() {
    let (_, scene) = example_scenes()
        .into_iter()
        .find(|(name, _)| *name == CAKE_WORLD_NAME)
        .expect("Cake World is in the example catalog");
    let spawn = example_walk_pose(CAKE_WORLD_NAME).expect("walking spawn");
    let mut player = PlayerPhysics::default();
    let mut eye = spawn.eye;

    for _ in 0..20 {
        eye += player.advance(eye, 0.0, [0.0, 0.0], false, 0.1, &scene);
    }

    assert!(eye.y < spawn.eye.y);
    // The eye settles 1.6 m above the frosting at y = 1.65 m.
    assert!((eye.y - 3.25).abs() < 0.002, "landed at {eye:?}");
    assert!(player.advance(eye, 0.0, [0.0, 0.0], true, 0.1, &scene).y > 0.0);
}

#[test]
fn cake_world_biscuit_can_be_walked_over_without_jumping() {
    let (_, scene) = example_scenes()
        .into_iter()
        .find(|(name, _)| *name == CAKE_WORLD_NAME)
        .expect("Cake World is in the example catalog");
    let center = Vec3::new(-5.0, 3.25, 36.5);
    let dt = 1.0 / 30.0;
    for yaw in [0.0, std::f64::consts::FRAC_PI_2, std::f64::consts::PI] {
        let approach = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        // Start at different offsets to sample the rim at different points
        // in a walking step.
        for (speed, start_distance) in [(0.3, 2.0), (1.0, 2.0), (1.0, 2.02), (1.0, 2.04)] {
            let mut eye = center + approach * start_distance;
            let mut player = PlayerPhysics::default();
            let mut highest_eye = eye.y;
            let frames = (4.0 / (PlayerPhysics::WALK_SPEED * speed * dt)).ceil() as usize;
            for _ in 0..frames {
                eye += player.advance(eye, yaw, [speed, 0.0], false, dt, &scene);
                highest_eye = highest_eye.max(eye.y);
            }
            assert!((eye - center).dot(approach) < -1.9, "stalled at {eye:?}");
            assert!(highest_eye > 3.8, "never reached the biscuit top");
        }
    }
}

#[test]
fn cake_world_exposes_coloured_layers_inside_the_cut() {
    let (_, scene) = example_scenes()
        .into_iter()
        .find(|(name, _)| *name == CAKE_WORLD_NAME)
        .expect("Cake World is in the example catalog");
    scene.validate().expect("valid cake geometry");
    assert_eq!(scene.aabb().size().x, 94.0);
    assert!(scene.eval(Vec3::new(7.0, -5.0, 9.0)) > 0.0);

    let palette = example_materials(CAKE_WORLD_NAME);
    assert!(palette.iter().all(|region| region.depth > 0.0));
    let mut previous = None;
    for radius in [45.0_f64, 39.0, 34.0, 29.0, 23.0, 17.0, 12.0, 8.0] {
        let y = -7.575;
        let point = Vec3::new(4.0, y, (radius * radius - 16.0).sqrt());
        let opposite_face = Vec3::new((radius * radius - 30.25).sqrt(), y, 5.5);
        assert!(
            scene.eval(point).abs() < 1e-9,
            "cut face at radius {radius}"
        );
        assert!(scene.eval(opposite_face).abs() < 1e-9);
        let colour = material_at(palette, point);
        assert!(colour.is_some());
        assert_eq!(colour, material_at(palette, opposite_face));
        assert_ne!(colour, previous);
        previous = colour;
    }

    // The façade and a biscuit both expose several shells on a single face.
    assert!(scene.eval(Vec3::new(-4.3, 2.23, 36.5)).abs() < 1e-9);
    let rim_y = 1.60 + (0.63_f64.powi(2) - (1.04_f64 - 0.75).powi(2)).sqrt();
    for points in [
        [Vec3::new(-28.2, 5.4, 20.3), Vec3::new(-25.5, 5.4, 20.3)],
        [Vec3::new(-5.0, 2.23, 36.5), Vec3::new(-3.96, rim_y, 36.5)],
    ] {
        for point in points {
            assert!(scene.eval(point).abs() < 1e-9, "cross-section at {point:?}");
            assert!(material_at(palette, point).is_some());
        }
        assert_ne!(
            material_at(palette, points[0]),
            material_at(palette, points[1])
        );
    }

    let pose = example_pose(CAKE_WORLD_NAME).expect("opening pose");
    let camera = Camera::new(pose.eye, pose.target, Vec3::Y, 45.0_f64.to_radians());
    let settings = RenderSettings {
        width: 32,
        height: 24,
        max_distance: 220.0,
        ..RenderSettings::default()
    };
    let clay = render_frame(&scene, &camera, &settings).unwrap();
    let painted = render_frame_with_materials(&scene, palette, &camera, &settings).unwrap();
    assert!(painted.stats.hits > 150);
    assert_ne!(painted.image.pixels, clay.image.pixels);
    assert_eq!(painted.gbuffer.depth, clay.gbuffer.depth);
    assert_eq!(painted.gbuffer.normal, clay.gbuffer.normal);
    assert_eq!(painted.gbuffer.hit, clay.gbuffer.hit);
}

#[test]
fn brushed_geometry_above_the_props_borrows_cake_paint() {
    let palette = example_materials(CAKE_WORLD_NAME);
    // Where a brush drops a blob: above every authored volume, so this used to
    // shade as plain clay.
    let points = [
        Vec3::new(-9.0, 6.0, 31.0),
        Vec3::new(-4.0, 9.6, 30.0),
        Vec3::new(0.6, 13.4, 33.5),
    ];
    let borrowed: Vec<_> = points
        .iter()
        .map(|&point| {
            material_at(palette, point).unwrap_or_else(|| panic!("no paint at {point:?}"))
        })
        .collect();
    // Different neighbours lend different paint.
    assert!(borrowed.iter().any(|colour| colour != &borrowed[0]));
}
