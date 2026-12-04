//! A cut-open 94 m layer cake with a village on its frosting.

use crate::material::{MaterialShape, ShellColours};
use crate::{CameraPose, MaterialRegion, Node, Vec3};

pub const NAME: &str = "cake_world";
pub const CLIPMAP_EXTENT: f64 = 100.0;
pub const STREAM_BASE_EXTENT: f64 = 16.0;
// The 512 m outer level covers the whole cake from the overview pose.
pub const STREAM_LEVELS: u32 = 6;
pub const FLY_SPEED: f64 = 12.0;
pub const POSE: CameraPose = CameraPose {
    name: "cake_world_overview",
    eye: Vec3::new(55.0, 52.0, 95.0),
    target: Vec3::new(0.0, -6.0, 0.0),
};
pub const WALK_POSE: CameraPose = CameraPose {
    name: "cake_world_walk",
    eye: Vec3::new(-10.0, FROSTING_TOP + 4.0, 34.0),
    target: Vec3::new(-8.0, 5.5, 10.0),
};

const CREAM: u32 = 0xffe5ad;
const VANILLA: u32 = 0xfff1d5;
const CHOCOLATE: u32 = 0x683747;
const WAFER: u32 = 0xe5a060;
const BERRY: u32 = 0xe64872;
const PISTACHIO: u32 = 0x92dcaa;
const FROSTING_TOP: f64 = 1.65;

struct House {
    origin: Vec3,
    half_width: f64,
    half_depth: f64,
    height: f64,
    sponge: u32,
    jam: u32,
    icing: u32,
}

const HOUSES: [House; 4] = [
    House {
        origin: Vec3::new(-22.0, 1.5, 15.0),
        half_width: 7.0,
        half_depth: 5.3,
        height: 10.0,
        sponge: 0xe6959b,
        jam: 0xe74b74,
        icing: 0xff83ab,
    },
    House {
        origin: Vec3::new(17.0, 1.5, -3.0),
        half_width: 6.2,
        half_depth: 5.1,
        height: 9.4,
        sponge: 0xf3bd66,
        jam: 0xeb8746,
        icing: 0xffdb63,
    },
    House {
        origin: Vec3::new(6.0, 1.5, -23.0),
        half_width: 7.5,
        half_depth: 6.2,
        height: 14.7,
        sponge: 0xae95e5,
        jam: 0x8155b9,
        icing: 0xca9afa,
    },
    House {
        origin: Vec3::new(-19.0, 1.5, -14.0),
        half_width: 5.7,
        half_depth: 4.7,
        height: 8.6,
        sponge: 0x72cbd6,
        jam: 0x479bbd,
        icing: 0x90e7e4,
    },
];

fn block(center: Vec3, half: Vec3, rounding: f64) -> Node {
    Node::translate(center, Node::rounded_box(half, rounding))
}

fn sphere(center: Vec3, radius: f64) -> Node {
    Node::translate(center, Node::sphere(radius))
}

fn frosting_disk(center: Vec3, radius: f64, half_height: f64, rounding: f64) -> Node {
    Node::translate(
        center,
        Node::offset(
            Node::cylinder(radius - rounding, half_height - rounding),
            rounding,
        ),
    )
}

// Geometry and paint share dimensions and positions so moving a prop also
// moves its palette. Paint extends slightly past the field for baked hits.
#[derive(Default)]
struct Cake {
    solids: Vec<Node>,
    materials: Vec<MaterialRegion>,
}

fn candy_colours(skin: u32, core: u32) -> ShellColours {
    [skin, skin, VANILLA, skin, CREAM, core, core, core]
}

impl Cake {
    fn add(&mut self, solid: Node, region: MaterialRegion) {
        self.solids.push(solid);
        self.materials.push(region);
    }

    fn block(
        &mut self,
        center: Vec3,
        half: Vec3,
        rounding: f64,
        reveal: Vec3,
        colours: ShellColours,
    ) {
        let reach = reveal * 0.5;
        let mut region = MaterialRegion::shell(
            center + reach,
            half + reach,
            MaterialShape::Box { rounding },
            half.min_element() + reach.min_element(),
            colours,
        );
        region.min_y = FROSTING_TOP + 0.035;
        self.add(block(center, half, rounding), region);
    }

    fn disk(
        &mut self,
        center: Vec3,
        radius: f64,
        half_height: f64,
        rounding: f64,
        cap_reveal: f64,
        colours: ShellColours,
    ) {
        let reach = cap_reveal * 0.5;
        let mut region = MaterialRegion::shell(
            center + Vec3::Y * reach,
            Vec3::new(radius, half_height + reach, radius),
            MaterialShape::Drum { rounding },
            radius,
            colours,
        );
        region.min_y = FROSTING_TOP + 0.035;
        self.add(frosting_disk(center, radius, half_height, rounding), region);
    }

    fn candy_sphere(&mut self, center: Vec3, radius: f64, cut: Option<f64>, colours: ShellColours) {
        let ball = sphere(center, radius);
        let solid = if let Some(offset) = cut {
            let normal = Vec3::new(0.33, 0.83, 0.45).normalize();
            Node::intersection([
                ball,
                Node::plane(normal, normal.dot(center) + radius * offset),
            ])
        } else {
            ball
        };
        let mut region = MaterialRegion::shell(
            center,
            Vec3::splat(radius),
            MaterialShape::Sphere,
            radius,
            colours,
        );
        region.min_y = FROSTING_TOP + 0.035;
        self.add(solid, region);
    }

    fn island(&mut self) {
        let radius = 47.0;
        let bottom = -16.8;
        let center = Vec3::Y * ((bottom + FROSTING_TOP) * 0.5);
        let half_height = (FROSTING_TOP - bottom) * 0.5;
        let rounding = 1.15;
        let uncut = frosting_disk(center, radius, half_height, rounding);
        let missing_slice = block(
            Vec3::new(43.0, -5.0, 46.0),
            Vec3::new(39.0, 25.0, 40.5),
            0.60,
        );
        self.add(
            Node::difference(uncut, missing_slice),
            MaterialRegion::shell(
                center,
                Vec3::new(radius, half_height, radius),
                MaterialShape::Drum { rounding },
                radius * 0.91,
                [
                    PISTACHIO, 0xf4cb87, VANILLA, BERRY, 0xf99cae, VANILLA, 0xa963ab, CHOCOLATE,
                ],
            ),
        );
    }

    fn house(&mut self, house: &House) {
        let House {
            origin,
            half_width: w,
            half_depth: d,
            height: h,
            sponge,
            jam,
            icing,
        } = *house;
        let wall_center = origin + Vec3::Y * (h * 0.5);
        let wall_half = Vec3::new(w, h * 0.5, d);
        let wall_rounding = 0.68;
        let wall = block(wall_center, wall_half, wall_rounding);
        // The front elevation is a section through the cake's uncut walls.
        // Keep the back surface at the same depth as the side cladding.
        let front = Vec3::Z * 1.15;
        let mut wall_material = MaterialRegion::shell(
            wall_center + front,
            wall_half + front,
            MaterialShape::Box {
                rounding: wall_rounding,
            },
            2.65,
            [sponge, sponge, WAFER, VANILLA, jam, CREAM, sponge, jam],
        );
        wall_material.min_y = FROSTING_TOP + 0.035;

        let window_y = h * 0.74;
        let door = origin + Vec3::new(0.0, 1.7, d);
        let opening = |center| block(center, Vec3::new(1.28, 1.53, 1.15), 0.42);
        let front_windows = [
            origin + Vec3::new(-w * 0.49, window_y, d),
            origin + Vec3::new(w * 0.49, window_y, d),
        ];
        let side = origin + Vec3::new(w, window_y, 0.6);
        self.add(
            Node::difference(
                wall,
                Node::union([
                    opening(front_windows[0]),
                    opening(front_windows[1]),
                    block(side, Vec3::new(1.15, 1.53, 1.28), 0.42),
                    block(door, Vec3::new(1.52, 2.4, 1.21), 0.88),
                ]),
            ),
            wall_material,
        );
        for center in front_windows {
            self.window(center, false);
        }
        self.window(side, true);
        self.block(
            door - Vec3::Z * 0.86,
            Vec3::new(1.36, 2.23, 0.23),
            0.23,
            Vec3::Z * 0.16,
            [
                0x834967, 0x834967, 0xb26b82, 0xe7a5a6, 0x89435d, 0x89435d, CHOCOLATE, CHOCOLATE,
            ],
        );
        self.candy_sphere(
            door + Vec3::new(0.76, -0.08, -0.52),
            0.22,
            Some(0.24),
            candy_colours(CREAM, WAFER),
        );
        self.block(
            origin + Vec3::new(0.0, 0.12, d + 0.56),
            Vec3::new(2.25, 0.4, 1.28),
            0.36,
            Vec3::Y * 0.33,
            candy_colours(WAFER, 0xffc680),
        );

        // Intersect two slopes with a bounded slab to form the gable.
        let roof_base = origin + Vec3::Y * (h - 0.1);
        let rise = 4.4;
        let slope = rise / (w + 0.85);
        let slope_length = (1.0 + slope * slope).sqrt();
        let roof = Node::translate(
            roof_base,
            Node::intersection([
                block(Vec3::Y * 2.1, Vec3::new(w + 0.95, 2.37, d + 0.85), 0.24),
                Node::plane(
                    Vec3::new(slope, 1.0, 0.0) / slope_length,
                    rise / slope_length,
                ),
                Node::plane(
                    Vec3::new(-slope, 1.0, 0.0) / slope_length,
                    rise / slope_length,
                ),
            ]),
        );
        let roof_bottom = -0.27;
        let roof_half_y = (rise - roof_bottom) * 0.5;
        self.add(
            roof,
            MaterialRegion::shell(
                roof_base + Vec3::new(0.0, (rise + roof_bottom) * 0.5, 0.84),
                Vec3::new(2.0 * roof_half_y / slope, roof_half_y, d + 0.85 + 0.84),
                MaterialShape::Gable,
                1.85,
                [icing, icing, VANILLA, jam, CREAM, icing, jam, jam],
            ),
        );
        // Sliced icing pearls along the front eave.
        for i in 0..7 {
            let x = (f64::from(i) - 3.0) * (w - 0.38) / 3.0;
            self.candy_sphere(
                roof_base + Vec3::new(x, 0.17, d + 0.93),
                0.47,
                Some(0.42),
                candy_colours(VANILLA, icing),
            );
        }

        let bonbon = roof_base + Vec3::Y * (rise + 0.95);
        self.candy_sphere(bonbon, 1.3, Some(0.26), candy_colours(jam, icing));
        self.disk(
            bonbon + Vec3::new(0.02, 1.36, -0.18),
            0.20,
            0.66,
            0.06,
            0.20,
            [CHOCOLATE, CHOCOLATE, WAFER, WAFER, CREAM, jam, jam, jam],
        );
    }

    fn window(&mut self, center: Vec3, side: bool) {
        let face = if side { Vec3::X } else { Vec3::Z };
        let turn = |v: Vec3| if side { Vec3::new(v.z, v.y, v.x) } else { v };
        self.block(
            center - face * 0.82,
            turn(Vec3::new(1.16, 1.41, 0.22)),
            0.21,
            face * 0.12,
            [
                0x614473, 0x614473, 0x755287, 0x986ca7, 0x755287, 0x50335e, 0x50335e, 0x50335e,
            ],
        );
        let trim_center = center - face * 0.55;
        let trim = candy_colours(VANILLA, CREAM);
        self.block(
            trim_center,
            turn(Vec3::new(0.13, 1.38, 0.16)),
            0.1,
            face * 0.08,
            trim,
        );
        self.block(
            trim_center,
            turn(Vec3::new(1.13, 0.13, 0.16)),
            0.1,
            face * 0.08,
            trim,
        );
        self.block(
            center - Vec3::Y * 1.54 + face * 0.12,
            turn(Vec3::new(1.56, 0.23, 0.54)),
            0.19,
            Vec3::Y * 0.17,
            trim,
        );
    }

    fn meringue(&mut self, x: f64, z: f64, size: f64, icing: u32) {
        let at = |y| Vec3::new(x, 1.5 + y * size, z);
        let colours = [icing, icing, VANILLA, WAFER, CREAM, icing, BERRY, BERRY];
        let start = self.solids.len();
        for (height, radius, half, round) in [
            (0.50, 1.38, 0.64, 0.45),
            (1.30, 1.08, 0.56, 0.44),
            (2.01, 0.76, 0.49, 0.37),
        ] {
            self.disk(
                at(height),
                radius * size,
                half * size,
                round * size,
                0.0,
                colours,
            );
        }
        self.candy_sphere(at(2.57), 0.49 * size, None, colours);
        let dots = Node::union(self.solids.drain(start..));
        let bevel = Vec3::new(0.50, 0.0, 0.866).normalize();
        self.solids.push(Node::intersection([
            dots,
            Node::plane(bevel, bevel.dot(at(0.0)) + 0.30 * size),
        ]));
    }

    fn decorate(&mut self) {
        // Biscuit stepping stones curl from the front of the slice into town.
        let paths: &[&[(f64, f64)]] = &[
            &[
                (-5.0, 36.5),
                (-5.8, 31.7),
                (-6.1, 26.9),
                (-7.1, 22.1),
                (-8.4, 17.4),
                (-8.4, 12.6),
                (-7.2, 8.0),
                (-5.2, 3.8),
                (-2.8, -0.3),
                (-0.3, -4.4),
                (2.2, -8.5),
                (4.0, -12.7),
            ],
            &[
                (-12.9, 22.9),
                (-17.4, 23.7),
                (-21.9, 23.4),
                (-0.8, 5.0),
                (3.4, 2.9),
                (7.8, 3.5),
                (12.2, 3.6),
                (-10.4, -3.4),
                (-14.9, -5.0),
                (-19.0, -6.5),
            ],
        ];
        for &(x, z) in paths.iter().flat_map(|path| path.iter()) {
            // Leave a flat biscuit top and sink the upright rim below the frosting.
            self.disk(
                Vec3::new(x, 1.57, z),
                1.38,
                0.66,
                0.63,
                0.90,
                [CREAM, WAFER, WAFER, VANILLA, BERRY, CREAM, CREAM, CREAM],
            );
        }

        for (x, z, size, icing) in [
            (-31.0, 23.0, 1.65, 0xf49cba),
            (-35.0, 18.0, 1.15, 0xeab1ea),
            (-15.0, 31.5, 1.05, 0xfabb82),
            (-30.0, -5.0, 1.45, 0xce90dc),
            (-29.0, -19.0, 1.10, 0xff99bc),
            (-12.7, -25.0, 1.57, 0xf3b376),
            (19.5, -22.0, 1.4, 0xf5aebc),
            (26.5, -16.5, 1.13, 0xb296e0),
            (31.0, -4.0, 1.43, 0xf29aaa),
            (25.1, 2.7, 1.03, 0xf7ad86),
            (-1.5, 15.9, 0.85, 0xd19bee),
        ] {
            self.meringue(x, z, size, icing);
        }

        // Place sprinkles against the rounded edge and just inside the cut.
        let sprinkle_colors = [BERRY, 0xffcc54, 0xb081de, VANILLA, 0x45becb];
        for (i, (x, z, angle)) in [
            (-17.0, 37.0, 0.3),
            (-12.0, 41.5, 1.4),
            (-8.0, 43.0, -0.35),
            (-2.9, 41.8, 0.7),
            (1.1, 39.5, 1.2),
            (1.3, 33.3, 0.32),
            (2.1, 26.6, -0.9),
            (1.4, 19.3, 0.1),
            (6.8, 0.7, 0.6),
            (14.7, 4.1, -0.5),
            (20.7, 4.0, 0.5),
            (28.4, 3.8, 1.0),
            (33.1, 3.2, -0.85),
            (37.4, 3.7, 0.7),
            (37.9, -1.1, 1.3),
            (-35.6, 3.4, -0.62),
            (-34.2, 9.8, 0.52),
            (-28.6, 28.0, -1.1),
        ]
        .into_iter()
        .enumerate()
        {
            let center = Vec3::new(x, 1.86, z);
            let half = Vec3::new(0.99, 0.34, 0.35);
            let rounding = 0.32;
            let skin = sprinkle_colors[i % sprinkle_colors.len()];
            let shape = Node::rotate_y(angle, Node::rounded_box(half, rounding));
            let mut material = MaterialRegion::shell(
                center + Vec3::Y * 0.14,
                half + Vec3::Y * 0.14,
                MaterialShape::Box { rounding },
                0.38,
                candy_colours(skin, skin),
            );
            material.yaw = angle;
            material.min_y = FROSTING_TOP + 0.035;
            self.add(Node::translate(center, shape), material);
        }
    }
}

pub fn cake_world() -> (Node, Vec<MaterialRegion>) {
    let mut cake = Cake::default();
    cake.island();
    for house in &HOUSES {
        cake.house(house);
    }
    cake.decorate();
    (Node::union(cake.solids), cake.materials)
}
