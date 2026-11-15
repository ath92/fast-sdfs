//! Committed golden scenes used by CPU/GPU parity and visual checks.
//!
//! The set deliberately mixes simple baselines with nested smooth unions,
//! smooth intersections, smooth subtraction, thin shells, many-primitive
//! clusters, deep CSG hierarchies, and non-uniform scale. These are the cases
//! where tape lowering and the WGSL interpreter are most likely to drift.

use std::f64::consts::{FRAC_PI_2, TAU};

use crate::math::Vec3;
use crate::presets::Preset;
use crate::scene::Node;

pub const GOLDEN_COUNT: usize = 24;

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
        ("menger", menger_sponge(1, 1.8)),
        ("menger2", menger_sponge(2, 1.85)),
        ("menger_cut", menger_cut(2, 1.85)),
        ("thin_shell", thin_shell()),
        ("lattice_smooth", lattice_smooth()),
        ("repeat_lattice", repeat_lattice()),
        ("smooth_ring", smooth_ring()),
        ("nonuniform", nonuniform()),
        ("trefoil_knot", trefoil_knot()),
        ("smooth_maze", smooth_maze()),
        ("orb_cluster", orb_cluster()),
        ("shell_cage", shell_cage()),
        ("scaled_rings", scaled_rings()),
        ("helix_tower", helix_tower()),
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
/// The Menger sponge as a literal union of cubes (20 per level).
///
/// This is the representation that stresses culling: level 2 is 400 separate
/// primitives and its tape is ~16k instructions. [`crate::menger_mod`] builds
/// the same set from a periodic repeat in a few dozen instructions.
pub fn menger_sponge(level: u32, size: f64) -> Node {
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
                    menger_sponge(level - 1, child),
                ));
            }
        }
    }
    Node::union(cubes)
}

/// The level-2 Menger sponge expressed as one large cube with the removed
/// cells cut out. The cutters slightly overshoot the outer faces so the holes
/// are genuinely open rather than capped by a coincident difference surface.
fn menger_cut(level: u32, size: f64) -> Node {
    assert_eq!(level, 2, "menger_cut currently models the level-2 grid");
    let cells = 9usize;
    let cell = size / cells as f64;
    let half = cells as i64 / 2;
    let sub = cells as i64 / 3;
    let overshoot = cell * 0.01;
    let mut cutters = Vec::new();
    for z in 0..cells as i64 {
        for y in 0..cells as i64 {
            for x in 0..cells as i64 {
                let rx = x / sub - 1;
                let ry = y / sub - 1;
                let rz = z / sub - 1;
                let cx = x % sub - 1;
                let cy = y % sub - 1;
                let cz = z % sub - 1;
                let root_zeros = (rx == 0) as u32 + (ry == 0) as u32 + (rz == 0) as u32;
                let child_zeros = (cx == 0) as u32 + (cy == 0) as u32 + (cz == 0) as u32;
                if root_zeros < 2 && child_zeros < 2 {
                    continue;
                }
                let position = Vec3::new(
                    (x - half) as f64 * cell,
                    (y - half) as f64 * cell,
                    (z - half) as f64 * cell,
                );
                cutters.push(Node::translate(
                    position,
                    Node::cuboid(Vec3::splat(cell * 0.5 + overshoot)),
                ));
            }
        }
    }
    Node::difference(Node::cuboid(Vec3::splat(size * 0.5)), Node::union(cutters))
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

/// A 3x3x3 sphere lattice from one finite `Repeat` node, with a cavity and ring.
fn repeat_lattice() -> Node {
    let lattice = Node::repeat(Vec3::splat(1.0), [3, 3, 3], Node::sphere(0.3));
    let lattice = Node::smooth_difference(lattice, Node::sphere(0.8), 0.1);
    Node::smooth_union(lattice, Node::rotate_x(1.1, Node::torus(1.45, 0.06)), 0.08)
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

/// A trefoil knot built from a chain of smooth-unioned spheres.
///
/// This is the long-smooth-union case: dozens of primitives lower into one
/// blend chain, so the tape is long but the register pressure stays flat.
fn trefoil_knot() -> Node {
    const BEADS: usize = 72;
    let mut parts = Vec::with_capacity(BEADS);
    for i in 0..BEADS {
        let t = i as f64 * TAU / BEADS as f64;
        let center = Vec3::new(
            t.sin() + 2.0 * (2.0 * t).sin(),
            t.cos() - 2.0 * (2.0 * t).cos(),
            -(3.0 * t).sin(),
        ) * 0.27;
        let radius = 0.135 + 0.02 * (3.0 * t).cos();
        parts.push(Node::translate(center, Node::sphere(radius)));
    }

    let knot = smooth_union_all(parts, 0.1);
    Node::smooth_union(knot, Node::rotate_x(0.9, Node::torus(1.05, 0.045)), 0.06)
}

/// A block perforated by three orthogonal grids of tunnels.
///
/// Twenty smooth subtractions cross inside the block, leaving thin walls and
/// many curved intersection edges for the diff harness to exercise.
fn smooth_maze() -> Node {
    let mut body = Node::rounded_box(Vec3::new(1.05, 0.8, 0.9), 0.06);
    let lanes = [-0.4, 0.0, 0.4];

    for &u in &lanes {
        for &v in &lanes {
            let along_x = Node::translate(
                Vec3::new(0.0, u, v),
                Node::rotate_z(FRAC_PI_2, Node::cylinder(0.085, 2.4)),
            );
            body = Node::smooth_difference(body, along_x, 0.035);

            let along_z = Node::translate(
                Vec3::new(u, v, 0.0),
                Node::rotate_x(FRAC_PI_2, Node::cylinder(0.085, 2.4)),
            );
            body = Node::smooth_difference(body, along_z, 0.035);
        }
    }

    for &u in &[-0.4, 0.4] {
        let along_y = Node::translate(Vec3::new(u, 0.0, 0.0), Node::cylinder(0.1, 2.4));
        body = Node::smooth_difference(body, along_y, 0.045);
    }

    body
}

/// A bumpy orb: 96 spheres spread over a Fibonacci sphere, smoothly blended.
fn orb_cluster() -> Node {
    const BEADS: usize = 96;
    let mut parts = Vec::with_capacity(BEADS);
    for i in 0..BEADS {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / BEADS as f64;
        let ring = (1.0 - y * y).sqrt();
        let phi = i as f64 * 2.399_963_229_728_653;
        let center = Vec3::new(ring * phi.cos(), y, ring * phi.sin()) * 0.95;
        let radius = 0.17 + 0.045 * ((i * 7 % 13) as f64 / 12.0);
        parts.push(Node::translate(center, Node::sphere(radius)));
    }

    let orb = smooth_union_all(parts, 0.09);
    Node::smooth_union(orb, Node::rotate_x(0.5, Node::torus(1.3, 0.045)), 0.06)
}

/// A hollow rounded box with six window cut-outs and bosses at the corners.
fn shell_cage() -> Node {
    let mut body = Node::shell(Node::rounded_box(Vec3::new(0.95, 0.75, 0.85), 0.18), 0.035);

    let windows = [
        (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.5, 0.3, 0.24)),
        (Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.5, 0.3, 0.24)),
        (Vec3::new(0.0, 0.85, 0.0), Vec3::new(0.3, 0.5, 0.24)),
        (Vec3::new(0.0, -0.85, 0.0), Vec3::new(0.3, 0.5, 0.24)),
        (Vec3::new(0.0, 0.0, 0.95), Vec3::new(0.3, 0.24, 0.5)),
        (Vec3::new(0.0, 0.0, -0.95), Vec3::new(0.3, 0.24, 0.5)),
    ];
    for (center, half_extents) in windows {
        body = Node::smooth_difference(
            body,
            Node::translate(center, Node::cuboid(half_extents)),
            0.02,
        );
    }

    for x in [-0.8, 0.8] {
        for y in [-0.6, 0.6] {
            for z in [-0.7, 0.7] {
                body = Node::smooth_union(
                    body,
                    Node::translate(Vec3::new(x, y, z), Node::sphere(0.13)),
                    0.04,
                );
            }
        }
    }

    body
}

/// Two perpendicular non-uniformly scaled rings plus a small core sphere.
///
/// The composed transforms have a Lipschitz bound of 2.0: the flat ring is
/// scaled down to 0.5 on one axis, so its world-space gradient can grow by
/// `1 / 0.5`. The tracer therefore has to take conservative steps relative to
/// the unit-scale scenes.
fn scaled_rings() -> Node {
    let flat = Node::scale(
        Vec3::new(1.9, 0.5, 1.0),
        Node::rotate_y(0.2, Node::torus(0.8, 0.14)),
    );
    let upright = Node::scale(
        Vec3::new(0.6, 1.7, 0.6),
        Node::rotate_z(0.3, Node::rotate_x(FRAC_PI_2, Node::torus(0.75, 0.12))),
    );
    let body = Node::smooth_union(flat, upright, 0.12);

    Node::smooth_union(body, Node::sphere(0.32), 0.1)
}

/// A spiral staircase: eighteen rotated treads smooth-min attached to a bored column.
fn helix_tower() -> Node {
    let trunk = Node::cylinder(0.2, 1.45);
    let mut treads = Vec::with_capacity(18);

    for i in 0..18 {
        let angle = i as f64 * TAU / 6.0;
        let y = -0.95 + i as f64 * 0.11;
        let tread = Node::translate(
            Vec3::new(0.46 * angle.cos(), y, 0.46 * angle.sin()),
            Node::rotate_y(-angle, Node::rounded_box(Vec3::new(0.3, 0.045, 0.17), 0.02)),
        );
        treads.push(tread);
    }

    // One smooth-min attaches the whole staircase to the trunk. Every tread
    // gets a fillet where it meets the column, while the treads themselves stay
    // hard-unioned so they do not web together.
    let body = Node::smooth_union(trunk, Node::union(treads), 0.12);
    let body = Node::smooth_union(
        body,
        Node::translate(Vec3::new(0.0, -1.45, 0.0), Node::cylinder(0.68, 0.055)),
        0.08,
    );
    Node::smooth_difference(body, Node::cylinder(0.075, 1.6), 0.03)
}
