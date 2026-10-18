use std::collections::HashSet;

use sdf_core::{Camera, GOLDEN_COUNT, RenderSettings, Vec3, compile, golden_scenes, render};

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

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn point(&mut self) -> Vec3 {
        Vec3::new(
            self.next_f64() * 5.0 - 2.5,
            self.next_f64() * 5.0 - 2.5,
            self.next_f64() * 5.0 - 2.5,
        )
    }
}

#[test]
fn golden_tape_matches_tree() {
    let mut rng = Rng::new(0x601D_CAFE);
    for (name, scene) in golden_scenes() {
        let tape = compile(&scene).unwrap_or_else(|e| panic!("{name}: {e}"));
        for i in 0..500 {
            let p = rng.point();
            let tree = scene.eval(p);
            let baked = tape.eval(p);
            let diff = (tree - baked).abs();
            assert!(
                diff < 1e-8,
                "{name} point {i}: tree={tree} tape={baked} diff={diff}"
            );
        }
    }
}
