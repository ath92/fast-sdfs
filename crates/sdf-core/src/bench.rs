//! Benchmark scenes that are not part of the golden correctness set.

use crate::math::Vec3;
use crate::scene::Node;

/// A compact 10x10x10 grid of 1000 spheres.
///
/// The tape is long (~18k instructions) and there is no repeat node, so this
/// scene exposes the O(P) bake cost of the naive dense grid.
pub fn thousand_spheres() -> Node {
    let mut parts = Vec::with_capacity(1000);
    for x in -5..5 {
        for y in -5..5 {
            for z in -5..5 {
                parts.push(Node::translate(
                    Vec3::new(x as f64 * 0.22, y as f64 * 0.22, z as f64 * 0.22),
                    Node::sphere(0.1),
                ));
            }
        }
    }
    Node::union(parts)
}

/// A 22x22x22 grid of 10,648 spheres: the v1 primitive-count target.
///
/// Spacing is tight enough that neighbouring spheres interpenetrate, so the
/// scene is a connected lattice rather than an isolated cluster. This is the
/// case the per-brick culling work has to make bakeable.
pub fn ten_thousand_spheres() -> Node {
    let mut parts = Vec::with_capacity(22 * 22 * 22);
    for x in -11..11 {
        for y in -11..11 {
            for z in -11..11 {
                parts.push(Node::translate(
                    Vec3::new(x as f64 * 0.13, y as f64 * 0.13, z as f64 * 0.13),
                    Node::sphere(0.08),
                ));
            }
        }
    }
    Node::union(parts)
}

/// Named benchmark scenes that are not part of the golden set.
pub fn bench_scenes() -> Vec<(&'static str, Node)> {
    vec![
        ("thousand_spheres", thousand_spheres()),
        ("ten_thousand_spheres", ten_thousand_spheres()),
    ]
}
