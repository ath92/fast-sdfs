//! The Menger example: same set as the 400-cube sponge, a fraction of the work.

use sdf_core::{Vec3, build_brickmap, compile, golden_scenes, menger_mod, menger_sponge};

const SIZE: f64 = 1.85;

/// Sign agreement between the periodic-repeat sponge and the literal-cube one.
///
/// The two fields are not numerically equal (both are conservative lower bounds
/// built from different primitives), so the contract is the level set.
#[test]
fn menger_mod_matches_the_cube_union() {
    for level in 1..=2 {
        let fast = menger_mod(level, SIZE);
        let literal = menger_sponge(level, SIZE);
        fast.validate().expect("valid mod menger");
        literal.validate().expect("valid cube menger");

        let n = 40;
        let mut disagreements = 0;
        let mut sampled = 0;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let p = Vec3::new(
                        -SIZE * 0.5 + SIZE * (i as f64 + 0.5) / n as f64,
                        -SIZE * 0.5 + SIZE * (j as f64 + 0.5) / n as f64,
                        -SIZE * 0.5 + SIZE * (k as f64 + 0.5) / n as f64,
                    );
                    let a = fast.eval(p);
                    let b = literal.eval(p);
                    // Points within 1e-6 of either surface are not meaningful.
                    if a.abs() < 1e-6 || b.abs() < 1e-6 {
                        continue;
                    }
                    sampled += 1;
                    if (a > 0.0) != (b > 0.0) {
                        disagreements += 1;
                    }
                }
            }
        }
        assert!(sampled > n * n * n / 2, "too few usable samples");
        assert_eq!(disagreements, 0, "level {level} sign disagreements");
    }
}

#[test]
fn menger_mod_tape_is_small() {
    let tape = compile(&menger_mod(2, SIZE)).expect("compile");
    let literal = compile(&menger_sponge(2, SIZE)).expect("compile");
    assert!(
        tape.instruction_count() < 400,
        "mod menger tape grew to {} instructions",
        tape.instruction_count()
    );
    assert!(literal.instruction_count() > 10_000);

    // Level 3 is 8000 cubes in the literal form; the tape barely grows.
    let level3 = compile(&menger_mod(3, SIZE)).expect("compile");
    assert!(level3.instruction_count() < 600);
    // Scaling keeps world-space distances, so the bound stays 1.
    assert_eq!(menger_mod(2, SIZE).lipschitz(), 1.0);
    assert_eq!(menger_mod(3, SIZE).lipschitz(), 1.0);
}

#[test]
fn menger_mod_bakes_and_is_finite() {
    let scene = menger_mod(2, SIZE);
    let bounds = scene.aabb();
    assert!(bounds.is_finite());
    assert!((bounds.max.x - SIZE * 0.5).abs() < 1e-12);

    // The planner must cope with the unbounded repeat inside the intersection.
    let build = build_brickmap(&scene, sdf_core::BRICK_GRID).expect("plan bricks");
    assert!(build.plan.slots() > 0, "no bricks allocated");
    assert!(
        build.plan.slots() < 200_000,
        "suspiciously many bricks: {}",
        build.plan.slots()
    );
}

#[test]
fn golden_set_is_unchanged() {
    // The example lives outside the golden set on purpose: golden scenes are
    // pinned by committed image/perf baselines.
    assert_eq!(golden_scenes().len(), sdf_core::GOLDEN_COUNT);
    assert!(
        !golden_scenes()
            .iter()
            .any(|(name, _)| *name == "menger_mod2")
    );
}
