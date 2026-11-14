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
