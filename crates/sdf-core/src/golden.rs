//! Fifteen committed golden scenes used by CPU/GPU parity and visual checks.
//!
//! The set deliberately mixes simple baselines with nested smooth unions,
//! smooth intersections, and smooth subtraction. These are the cases where tape
//! lowering and the WGSL interpreter are most likely to drift.

use std::f64::consts::{FRAC_PI_2, TAU};

use crate::math::Vec3;
use crate::presets::Preset;
use crate::scene::Node;

pub const GOLDEN_COUNT: usize = 15;

pub fn golden_scenes() -> Vec<(&'static str, Node)> {
    vec![
        ("sphere", Preset::Sphere.build()),
        ("box", Preset::Box.build()),
        ("torus", Preset::Torus.build()),
        ("csg", Preset::Csg.build()),
        ("smooth_blob", smooth_blob()),
        ("smooth_cut", smooth_cut()),
        ("smooth_intersect", smooth_intersect()),
        ("smooth_gear", smooth_gear()),
        ("sculpted_block", sculpted_block()),
        ("drilled", drilled()),
        ("menger", menger(1, 1.8)),
        ("thin_shell", thin_shell()),
        ("lattice_smooth", lattice_smooth()),
        ("smooth_ring", smooth_ring()),
        ("nonuniform", nonuniform()),
    ]
}

fn smooth_union_all(nodes: impl IntoIterator<Item = Node>, k: f64) -> Node {
    let mut iter = nodes.into_iter();
    let first = iter
        .next()
        .expect("smooth_union_all needs at least one node");
    iter.fold(first, |acc, node| Node::smooth_union(acc, node, k))
}

/// Several lobes blended into one organic body.
fn smooth_blob() -> Node {
    let core = Node::sphere(0.78);
    let lobe_a = Node::translate(Vec3::new(-0.55, 0.15, 0.0), Node::sphere(0.52));
    let lobe_b = Node::translate(Vec3::new(0.55, -0.1, 0.05), Node::sphere(0.55));
    let lobe_c = Node::translate(
        Vec3::new(0.0, 0.55, 0.1),
        Node::rotate_x(0.4, Node::torus(0.32, 0.1)),
    );
    let lobe_d = Node::translate(
        Vec3::new(0.0, -0.35, -0.4),
        Node::rounded_box(Vec3::new(0.3, 0.22, 0.4), 0.08),
    );

    smooth_union_all([core, lobe_a, lobe_b, lobe_c, lobe_d], 0.22)
}

/// A block with several smooth-subtracted bites and a channel.
fn smooth_cut() -> Node {
    let block = Node::rounded_box(Vec3::new(0.95, 0.7, 0.7), 0.12);
    let bite_a = Node::translate(Vec3::new(-0.55, 0.45, 0.35), Node::sphere(0.45));
    let bite_b = Node::translate(Vec3::new(0.55, -0.25, 0.45), Node::sphere(0.38));
    let channel = Node::translate(
        Vec3::new(0.0, 0.0, 0.55),
        Node::rotate_y(0.35, Node::cylinder(0.22, 2.0)),
    );

    let mut body = Node::smooth_difference(block, bite_a, 0.18);
    body = Node::smooth_difference(body, bite_b, 0.15);
    body = Node::smooth_difference(body, channel, 0.1);
    body = Node::smooth_union(
        body,
        Node::translate(Vec3::new(0.0, -0.55, 0.0), Node::sphere(0.3)),
        0.2,
    );
    body
}

/// Smooth intersection plus a ring and a subtracted cavity.
fn smooth_intersect() -> Node {
    let lens = Node::smooth_intersection(
        Node::sphere(0.95),
        Node::rounded_box(Vec3::new(0.65, 0.8, 0.65), 0.15),
        0.22,
    );
    let ring = Node::smooth_union(lens, Node::rotate_x(1.0, Node::torus(0.9, 0.11)), 0.18);
    Node::smooth_difference(
        ring,
        Node::translate(Vec3::new(0.0, 0.0, 0.9), Node::sphere(0.4)),
        0.12,
    )
}

/// A gear-like object: hub, rim, ten smooth-unioned teeth, a bore and pockets.
fn smooth_gear() -> Node {
    let hub = Node::cylinder(0.32, 0.18);
    let rim = Node::torus(0.7, 0.13);
    let mut gear = Node::smooth_union(hub, rim, 0.12);

    for i in 0..10 {
        let angle = i as f64 * TAU / 10.0;
        let tooth = Node::translate(
            Vec3::new(0.72 * angle.cos(), 0.0, 0.72 * angle.sin()),
            Node::rounded_box(Vec3::new(0.12, 0.15, 0.12), 0.04),
        );
        gear = Node::smooth_union(gear, tooth, 0.06);
    }

    gear = Node::smooth_difference(gear, Node::cylinder(0.18, 0.5), 0.04);

    for i in 0..3 {
        let angle = i as f64 * TAU / 3.0 + 0.4;
        let pocket = Node::translate(
            Vec3::new(0.45 * angle.cos(), 0.16, 0.45 * angle.sin()),
            Node::sphere(0.16),
        );
        gear = Node::smooth_difference(gear, pocket, 0.05);
    }
    gear
}

/// A rounded block with blended bulges, gouges, and a ring.
fn sculpted_block() -> Node {
    let base = Node::rounded_box(Vec3::new(0.9, 0.6, 0.7), 0.15);
    let mut sculpt = base;

    for (position, radius) in [
        (Vec3::new(-0.55, 0.35, 0.45), 0.42),
        (Vec3::new(0.55, 0.2, -0.4), 0.35),
        (Vec3::new(0.0, -0.5, 0.35), 0.32),
    ] {
        sculpt = Node::smooth_union(sculpt, Node::translate(position, Node::sphere(radius)), 0.2);
    }

    for (position, radius) in [
        (Vec3::new(-0.4, 0.5, 0.5), 0.28),
        (Vec3::new(0.4, -0.35, 0.55), 0.25),
        (Vec3::new(0.5, 0.45, -0.2), 0.22),
    ] {
        sculpt = Node::smooth_difference(
            sculpt,
            Node::translate(position, Node::sphere(radius)),
            0.12,
        );
    }

    Node::smooth_union(sculpt, Node::rotate_x(1.2, Node::torus(0.8, 0.09)), 0.15)
}

/// Five vertical holes, one horizontal hole, and a blended boss.
fn drilled() -> Node {
    let block = Node::rounded_box(Vec3::new(1.05, 0.75, 0.75), 0.1);
    let mut body = block;

    for i in 0..5 {
        let angle = i as f64 * TAU / 5.0;
        let hole = Node::translate(
            Vec3::new(0.55 * angle.cos(), 0.0, 0.55 * angle.sin()),
            Node::cylinder(0.16, 2.0),
        );
        body = Node::smooth_difference(body, hole, 0.05);
    }

    let side_hole = Node::rotate_z(FRAC_PI_2, Node::cylinder(0.2, 2.0));
    body = Node::smooth_difference(body, side_hole, 0.06);
    Node::smooth_union(
        body,
        Node::translate(Vec3::new(0.0, 0.65, 0.0), Node::sphere(0.35)),
        0.18,
    )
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

/// A thin shell with four smooth-cut windows and a ring.
fn thin_shell() -> Node {
    let shell = Node::shell(Node::sphere(0.9), 0.04);
    let mut body = shell;

    for i in 0..4 {
        let angle = i as f64 * TAU / 4.0 + 0.2;
        let direction = Vec3::new(angle.cos(), 0.0, angle.sin());
        body = Node::smooth_difference(
            body,
            Node::translate(direction * 0.85, Node::sphere(0.26)),
            0.03,
        );
    }

    Node::smooth_union(body, Node::rotate_x(1.0, Node::torus(0.85, 0.07)), 0.05)
}

/// A 3x3x3 lattice of blended spheres with a central cavity and an outer ring.
fn lattice_smooth() -> Node {
    let mut cells = Vec::with_capacity(27);
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                cells.push(Node::translate(
                    Vec3::new(x as f64 * 0.42, y as f64 * 0.42, z as f64 * 0.42),
                    Node::sphere(0.26),
                ));
            }
        }
    }

    let lattice = smooth_union_all(cells, 0.12);
    let lattice = Node::smooth_difference(lattice, Node::sphere(0.5), 0.1);
    Node::smooth_union(lattice, Node::rotate_x(1.1, Node::torus(0.95, 0.08)), 0.1)
}

/// A ring with six smooth-subtracted scallops and a blended hub.
fn smooth_ring() -> Node {
    let mut body = Node::torus(0.85, 0.22);
    for i in 0..6 {
        let angle = i as f64 * TAU / 6.0;
        let cutter = Node::translate(
            Vec3::new(0.85 * angle.cos(), 0.0, 0.85 * angle.sin()),
            Node::sphere(0.28),
        );
        body = Node::smooth_difference(body, cutter, 0.08);
    }
    Node::smooth_union(body, Node::cylinder(0.25, 0.35), 0.15)
}

/// Non-uniformly scaled torus with a blended boss and a smooth bite.
fn nonuniform() -> Node {
    let body = Node::scale(
        Vec3::new(1.5, 0.65, 1.05),
        Node::rotate_y(0.4, Node::torus(0.8, 0.2)),
    );
    let body = Node::smooth_union(
        body,
        Node::translate(Vec3::new(-0.8, 0.1, 0.0), Node::sphere(0.25)),
        0.15,
    );
    Node::smooth_difference(
        body,
        Node::translate(Vec3::new(0.6, 0.0, 0.5), Node::sphere(0.35)),
        0.1,
    )
}
