//! Ten committed golden scenes used by CPU/GPU parity and visual checks.

use crate::math::Vec3;
use crate::presets::Preset;
use crate::scene::Node;

pub const GOLDEN_COUNT: usize = 10;

pub fn golden_scenes() -> Vec<(&'static str, Node)> {
    vec![
        ("sphere", Preset::Sphere.build()),
        ("box", Preset::Box.build()),
        ("torus", Preset::Torus.build()),
        ("csg", Preset::Csg.build()),
        ("smooth", Preset::Smooth.build()),
        ("menger", menger(1, 1.8)),
        ("drilled", drilled()),
        ("thin_shell", Node::shell(Node::sphere(0.9), 0.035)),
        ("lattice", lattice()),
        (
            "nonuniform",
            Node::scale(
                Vec3::new(1.6, 0.7, 1.1),
                Node::rotate_y(0.4, Node::torus(0.8, 0.2)),
            ),
        ),
    ]
}

/// One level of a Menger sponge: the 20 sub-cubes that survive the centre cuts.
fn menger(level: u32, size: f64) -> Node {
    if level == 0 {
        return Node::cuboid(Vec3::splat(size * 0.5));
    }
    let child = size / 3.0;
    let mut cubes = Vec::with_capacity(20);
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let zeros = (x == 0) as u32 + (y == 0) as u32 + (z == 0) as u32;
                if zeros >= 2 {
                    continue;
                }
                cubes.push(Node::translate(
                    Vec3::new(x as f64 * child, y as f64 * child, z as f64 * child),
                    menger(level - 1, child),
                ));
            }
        }
    }
    Node::union(cubes)
}

fn drilled() -> Node {
    let block = Node::rounded_box(Vec3::new(1.1, 0.8, 0.8), 0.08);
    let x_hole = Node::rotate_z(std::f64::consts::FRAC_PI_2, Node::cylinder(0.28, 2.0));
    let y_hole = Node::cylinder(0.28, 2.0);
    let z_hole = Node::rotate_x(std::f64::consts::FRAC_PI_2, Node::cylinder(0.28, 2.0));
    Node::difference(
        Node::difference(Node::difference(block, x_hole), y_hole),
        z_hole,
    )
}

fn lattice() -> Node {
    let mut spheres = Vec::with_capacity(8);
    for x in [-0.38, 0.38] {
        for y in [-0.38, 0.38] {
            for z in [-0.38, 0.38] {
                spheres.push(Node::translate(Vec3::new(x, y, z), Node::sphere(0.3)));
            }
        }
    }
    Node::union(spheres)
}
