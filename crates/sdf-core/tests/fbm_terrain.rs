//! The fBMSDF primitive must be a bounded, conservative field, and the tape
//! must agree with the tree evaluator on it.
//!
//! These tests are the gate the 500 m world relies on: if the interval is not
//! sound the clipmap planner drops surface bricks, and if the tape disagrees
//! with the tree the GPU bake and the CPU oracle drift apart.

use sdf_core::bake::{active_interval, field_bounds};
use sdf_core::fbm_world::{BandCounts, FbmWorld, FbmWorldParams, HALF_EXTENT};
use sdf_core::math::Aabb;
use sdf_core::revision::{EditSession, RevisionScope};
use sdf_core::{EditList, EditOp};
use sdf_core::{FbmTerrain, Node, Vec3, compile};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn point(&mut self, bounds: &Aabb) -> Vec3 {
        Vec3::new(
            self.range(bounds.min.x, bounds.max.x),
            self.range(bounds.min.y, bounds.max.y),
            self.range(bounds.min.z, bounds.max.z),
        )
    }
}

fn terrain() -> FbmTerrain {
    FbmTerrain::new(250.0, 80.0, 250.0, 10, 0)
}

#[test]
fn the_world_is_bounded_and_deterministic() {
    let first = FbmWorld::generate(FbmWorldParams::default());
    let second = FbmWorld::generate(FbmWorldParams::default());
    assert_eq!(first.edits.fingerprint(), second.edits.fingerprint());
    assert_eq!(first.summary(), second.summary());
    assert_eq!(
        first.counts,
        BandCounts {
            terrain: 1,
            structures: 6,
            thin: 18,
            rocks: 362,
        }
    );

    let bounds = first.aabb();
    assert!(
        bounds.is_finite(),
        "world bounds must be finite: {bounds:?}"
    );
    // The 500 m island plus the conservative relief margin.
    assert!(bounds.min.x < -HALF_EXTENT && bounds.max.x > HALF_EXTENT);
    assert!(bounds.min.z < -HALF_EXTENT && bounds.max.z > HALF_EXTENT);

    let other = FbmWorld::generate(FbmWorldParams {
        seed: 1,
        ..FbmWorldParams::default()
    });
    assert_ne!(first.edits.fingerprint(), other.edits.fingerprint());
}

#[test]
fn the_field_is_positive_above_and_negative_below() {
    let terrain = terrain();
    let mut rng = Rng::new(7);
    for _ in 0..500 {
        let x = rng.range(-240.0, 240.0);
        let z = rng.range(-240.0, 240.0);
        let surface = terrain.surface_height(x, z);
        assert!(
            (0.0..=terrain.max_relief()).contains(&surface),
            "surface {surface} outside the proven relief band at ({x}, {z})"
        );
        assert!(terrain.eval(Vec3::new(x, surface + 2.0, z)) > 0.0);
        assert!(terrain.eval(Vec3::new(x, surface - 2.0, z)) < 0.0);
        assert!(terrain.eval(Vec3::new(x, 120.0, z)) > 0.0);
        assert!(terrain.eval(Vec3::new(x, -60.0, z)) < 0.0);
    }
}

#[test]
fn the_interval_contains_every_sampled_point() {
    let terrain = terrain();
    let mut rng = Rng::new(11);
    let mut checked = 0;
    for _ in 0..600 {
        // Mix boxes near the surface with boxes in the empty air above it.
        let x = rng.range(-240.0, 240.0);
        let z = rng.range(-240.0, 240.0);
        let y = if rng.unit() < 0.7 {
            terrain.surface_height(x, z) + rng.range(-12.0, 30.0)
        } else {
            rng.range(10.0, 100.0)
        };
        let half = rng.range(0.05, 9.0);
        let domain = Aabb::from_center_half(
            Vec3::new(x, y, z),
            Vec3::new(half, half * rng.range(0.2, 1.5), half),
        );
        let interval = Node::fbm_terrain(terrain).interval(&domain);
        for _ in 0..48 {
            let p = rng.point(&domain);
            let value = terrain.eval(p);
            assert!(
                interval.contains(value) || value.is_infinite(),
                "interval {interval:?} missed {value} at {p:?} in {domain:?}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 600 * 48);
}

#[test]
fn the_field_is_1_lipschitz() {
    // The planner's tight interval and the renderer's step scale both assume
    // this. Smooth operators can in principle push a gradient slightly past one,
    // so measure it rather than trusting the construction.
    let terrain = terrain();
    let mut rng = Rng::new(31);
    let h = 1e-3;
    let mut worst = 0.0f64;
    for _ in 0..1500 {
        let x = rng.range(-240.0, 240.0);
        let z = rng.range(-240.0, 240.0);
        let y = terrain.surface_height(x, z) + rng.range(-3.0, 3.0);
        let p = Vec3::new(x, y, z);
        let mut gradient = Vec3::ZERO;
        for axis in 0..3 {
            let mut offset = Vec3::ZERO;
            offset[axis] = h;
            let derivative = (terrain.eval(p + offset) - terrain.eval(p - offset)) / (2.0 * h);
            gradient[axis] = derivative;
        }
        worst = worst.max(gradient.length());
    }
    assert!(
        worst <= 1.01,
        "measured gradient {worst} exceeds the 1-Lipschitz bound"
    );
}

#[test]
fn a_terrain_only_brick_has_finite_published_bounds() {
    // The union fold identity is +inf. Seeding it with the whole line left
    // `-inf` in the lower bound, which made every edit-reuse proof fail.
    let list = EditList::new(Node::fbm_terrain(terrain()));
    let domain = Aabb::from_center_half(Vec3::new(0.0, 19.0, 0.0), Vec3::splat(0.1));
    let interval = active_interval(&list, &[0], &domain);
    assert!(
        interval.is_finite(),
        "terrain-only interval must be finite, got {interval:?}"
    );
    let (lo, hi) = field_bounds(&list, &[0], &domain, 1.0);
    assert!(lo.is_finite() && hi.is_finite(), "bounds [{lo}, {hi}]");
}

#[test]
fn terrain_only_field_bounds_still_encloses_samples() {
    // `field_bounds` skips its 27-probe grid when the active list is the fBM
    // terrain alone, because the primitive's interval is already a Lipschitz
    // enclosure. The shortcut must remain conservative.
    let list = EditList::new(Node::fbm_terrain(terrain()));
    let mut rng = Rng::new(41);
    for _ in 0..300 {
        let centre = Vec3::new(
            rng.range(-240.0, 240.0),
            rng.range(-20.0, 80.0),
            rng.range(-240.0, 240.0),
        );
        let half = rng.range(0.02, 8.0);
        let domain = Aabb::from_center_half(centre, Vec3::splat(half));
        let (lo, hi) = field_bounds(&list, &[0], &domain, 1.0);
        for _ in 0..24 {
            let value = list.eval(rng.point(&domain));
            assert!(
                value >= lo && value <= hi,
                "field bounds [{lo}, {hi}] missed {value} in {domain:?}"
            );
        }
    }
}

#[test]
fn adding_a_sphere_is_a_local_revision() {
    let world = FbmWorld::generate(FbmWorldParams::default());
    let mut session = EditSession::from_edit_list(world.edits.clone());
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(15.0, 21.0, 0.0), Node::sphere(0.5)),
    );
    let revision = session.freeze();
    assert_eq!(
        revision.scope,
        RevisionScope::Local,
        "adding a trailing sphere must not mark the whole terrain stack dirty"
    );
    assert_eq!(revision.changes.len(), 1);
}

#[test]
fn the_tape_matches_the_tree_and_its_interval() {
    // A transform matters: the tape op receives local coordinates, and a bug in
    // that mapping would only show up once the terrain is not on the origin.
    let node = Node::translate(Vec3::new(-12.0, 3.5, 44.0), Node::fbm_terrain(terrain()));
    let tape = compile(&node).expect("compile fbm terrain");
    let mut rng = Rng::new(23);
    let bounds = node.aabb();
    let mut worst = 0.0f64;
    for _ in 0..2048 {
        let p = rng.point(&bounds);
        let tree = node.eval(p);
        let taped = tape.eval(p);
        worst = worst.max((tree - taped).abs());
    }
    assert!(worst < 1e-9, "tape/tree difference {worst}");

    // And the tape's own interval must enclose the tape values.
    for _ in 0..200 {
        let centre = rng.point(&bounds);
        let half = rng.range(0.1, 20.0);
        let domain = Aabb::from_center_half(centre, Vec3::splat(half));
        let interval = tape.eval_interval([
            sdf_core::Interval::new(domain.min.x, domain.max.x),
            sdf_core::Interval::new(domain.min.y, domain.max.y),
            sdf_core::Interval::new(domain.min.z, domain.max.z),
        ]);
        for _ in 0..24 {
            let p = rng.point(&domain);
            let value = node.eval(p);
            assert!(
                interval.contains(value) || value.is_infinite(),
                "tape interval {interval:?} missed {value} at {p:?} in {domain:?}"
            );
        }
    }
}

#[test]
fn committed_poses_start_outside_the_terrain() {
    let world = FbmWorld::generate(FbmWorldParams::default());
    for pose in &world.poses {
        let eye = world.terrain.eval(pose.eye);
        assert!(
            eye > 0.2,
            "pose {} starts {eye} m outside/inside the terrain",
            pose.name
        );
        assert!(pose.distance() > 1.0, "pose {} looks at itself", pose.name);
    }
}

#[test]
fn invalid_terrain_parameters_are_rejected() {
    for terrain in [
        FbmTerrain::new(0.0, 80.0, 250.0, 10, 0),
        FbmTerrain::new(250.0, 0.0, 250.0, 10, 0),
        FbmTerrain::new(250.0, 80.0, 0.0, 10, 0),
        FbmTerrain::new(250.0, 80.0, 250.0, 0, 0),
        FbmTerrain::new(250.0, 80.0, 250.0, 17, 0),
        FbmTerrain::new(250.0, 80.0, 250.0, 10, 0x0100_0000),
    ] {
        assert!(Node::fbm_terrain(terrain).validate().is_err());
    }
}
