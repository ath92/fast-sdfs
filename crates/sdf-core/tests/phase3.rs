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

#[test]
fn smooth_union_aabb_does_not_accumulate_blend_radius() {
    for name in ["orb_cluster", "trefoil_knot"] {
        let scene = sdf_core::golden_scenes()
            .into_iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .unwrap();
        let size = scene.aabb().size();
        assert!(
            size.max_element() < 4.0,
            "{name} AABB should stay near the scene, got {size:?}"
        );
    }
}
