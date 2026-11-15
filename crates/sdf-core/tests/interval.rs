use sdf_core::{Interval, Vec3, compile, golden_scenes};

#[test]
fn interval_operations_are_conservative() {
    let a = Interval::new(-2.0, 3.0);
    let b = Interval::new(1.5, 4.0);
    for x in [-2.0, -0.5, 0.0, 1.0, 3.0] {
        for y in [1.5, 2.0, 4.0] {
            assert!(a.add(b).contains(x + y));
            assert!(a.sub(b).contains(x - y));
            assert!(a.mul(b).contains(x * y));
            assert!(a.div(b).contains(x / y));
            assert!(a.abs().contains(x.abs()));
            assert!(a.sqrt().contains(x.max(0.0).sqrt()));
            assert!(a.square().contains(x * x));
        }
    }
    assert!(a.contains_zero());
    assert!(Interval::new(1.0, 2.0).is_positive());
    assert!(Interval::new(-2.0, -1.0).is_negative());
}

#[test]
fn tape_interval_contains_point_samples() {
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "menger2")
        .unwrap()
        .1;
    let tape = compile(&scene).unwrap();
    let lo = Vec3::new(-0.3, -0.25, -0.2);
    let hi = Vec3::new(0.35, 0.3, 0.25);
    let bounds = [
        Interval::new(lo.x, hi.x),
        Interval::new(lo.y, hi.y),
        Interval::new(lo.z, hi.z),
    ];
    let bound = tape.eval_interval(bounds);
    assert!(bound.is_finite());
    let mut state = 0x1234_5678_9abc_def0u64;
    for _ in 0..2000 {
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let p = Vec3::new(
            lo.x + (hi.x - lo.x) * next(),
            lo.y + (hi.y - lo.y) * next(),
            lo.z + (hi.z - lo.z) * next(),
        );
        let d = tape.eval(p);
        assert!(bound.contains(d), "bound {bound:?} missed {d} at {p:?}");
    }
}
