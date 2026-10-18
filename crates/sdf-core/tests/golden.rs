use std::collections::HashSet;

use sdf_core::{Camera, GOLDEN_COUNT, RenderSettings, compile, golden_scenes, render};

#[test]
fn golden_set_is_complete_valid_and_compiles() {
    let scenes = golden_scenes();
    assert_eq!(scenes.len(), GOLDEN_COUNT);

    let mut names = HashSet::new();
    for (name, scene) in &scenes {
        assert!(names.insert(*name), "duplicate golden scene name: {name}");
        scene.validate().unwrap_or_else(|e| panic!("{name}: {e}"));
        let tape = compile(scene).unwrap_or_else(|e| panic!("{name}: {e}"));
        tape.validate().unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn golden_scenes_render_on_cpu() {
    let camera = Camera::default();
    let settings = RenderSettings {
        width: 64,
        height: 48,
        max_steps: 96,
        epsilon: 1e-4,
        max_distance: 50.0,
    };

    for (name, scene) in golden_scenes() {
        let result = render(&scene, &camera, &settings).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            result.stats.hits > 0,
            "{name}: expected at least one hit at 64x48"
        );
    }
}
