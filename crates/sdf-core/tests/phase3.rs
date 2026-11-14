use sdf_core::{Camera, RenderSettings, compile, render, thousand_spheres};

#[test]
fn thousand_sphere_scene_compiles_and_renders() {
    let scene = thousand_spheres();
    scene.validate().unwrap();
    assert_eq!(scene.primitive_count(), 1000);
    let tape = compile(&scene).unwrap();
    assert!(
        tape.instruction_count() > 10_000,
        "expected a long tape, got {}",
        tape.instruction_count()
    );

    let settings = RenderSettings {
        width: 64,
        height: 48,
        max_steps: 96,
        epsilon: 1e-4,
        max_distance: 50.0,
    };
    let result = render(&scene, &Camera::default(), &settings).unwrap();
    assert!(result.stats.hits > 0);
}
