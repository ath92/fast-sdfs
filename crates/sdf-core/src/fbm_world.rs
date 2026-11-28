//! The `fbm_world_500m` example scene: fractal terrain from iq's fBMSDF.
//!
//! This is the compact counterpart to [`crate::large_world`]. Two choices make
//! it interesting:
//!
//! - **The terrain is one primitive, not thousands of edits.** [`FbmTerrain`]
//!   implements <https://iquilezles.org/articles/fbmsdf/> directly, so a tape
//!   stores ten octaves as one instruction and the CPU, brickmap bake, clipmap
//!   bake, dense grid, and teacher all evaluate the same field.
//! - **The world is 500 m across instead of 2 km.** The clipmap keeps its 512³
//!   atlas, but spends it over a 4 m base level instead of 16 m. Cells at level 0
//!   are 0.89 cm instead of 3.57 cm and every LOD level is four times finer in
//!   world space. That is the detail hypothesis this scene exists to exercise.
//!
//! Content is deliberately small: terrain, a ring of watch towers, a handful of
//! thin survey posts, and rocks. The scene is a terrain/LOD probe, not a second
//! art scene.

use crate::edit::{EditList, EditOp};
use crate::large_world::CameraPose;
use crate::math::{Aabb, Vec3};
use crate::primitive::FbmTerrain;
use crate::scene::Node;

/// Half extent of the square island, in metres (500 m across).
pub const HALF_EXTENT: f64 = 250.0;
/// World size of one fBM base cell. Ten octaves reach a 0.49 m lattice cell.
pub const CELL_SIZE: f64 = 250.0;
/// Additive octaves.
pub const OCTAVES: u8 = 10;
/// How far the island's skirt extends below y = 0.
pub const DEPTH: f64 = 80.0;
/// Clipmap level-0 extent: four times finer than the 2 km world's 16 m.
pub const CLIPMAP_BASE_EXTENT: f64 = 16.0;
/// Nine levels reach a 1024 m cube / 512 m draw, enough for a 500 m island.
pub const CLIPMAP_LEVELS: u32 = 8;

/// Knobs for regenerating the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FbmWorldParams {
    /// Folded to 24 bits: the terrain seed travels through the tape as an f32
    /// constant, and the GPU must see the same integer the CPU does.
    pub seed: u64,
    pub density: f64,
    pub half_extent: f64,
    /// World size of one fBM base cell. Trades broad landforms against detail.
    pub cell_size: f64,
    pub octaves: u8,
}

impl Default for FbmWorldParams {
    fn default() -> Self {
        Self {
            seed: 0,
            density: 1.0,
            half_extent: HALF_EXTENT,
            cell_size: CELL_SIZE,
            octaves: OCTAVES,
        }
    }
}

/// Per-band edit counts for the summary and the determinism tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BandCounts {
    pub terrain: usize,
    pub structures: usize,
    pub thin: usize,
    pub rocks: usize,
}

impl BandCounts {
    pub fn total(&self) -> usize {
        self.terrain + self.structures + self.thin + self.rocks
    }
}

/// The generated compact world.
#[derive(Clone, Debug)]
pub struct FbmWorld {
    pub params: FbmWorldParams,
    pub edits: EditList,
    pub counts: BandCounts,
    pub poses: Vec<CameraPose>,
    /// The terrain primitive, kept for pose/height queries and tests.
    pub terrain: FbmTerrain,
    /// Highest sampled surface point, used by the `summit` pose.
    pub summit: Vec3,
}

impl FbmWorld {
    pub fn generate(params: FbmWorldParams) -> Self {
        let mut params = params;
        params.seed &= 0x00FF_FFFF;
        let half = params.half_extent;
        let seed = params.seed as u32;
        let terrain = FbmTerrain::new(half, DEPTH, params.cell_size, params.octaves, seed);

        // The terrain is the base edit. Everything else unions or subtracts onto
        // it, so the ordered list stays shallow and every later edit is culled by
        // its own box.
        let mut edits = EditList::new(Node::fbm_terrain(terrain));
        let mut counts = BandCounts {
            terrain: 1,
            ..BandCounts::default()
        };

        let anchors = place_anchors(&terrain);
        add_structures(&mut edits, &anchors, &mut counts);
        add_detail_rocks(&mut edits, &anchors, &mut counts);
        add_thin(&mut edits, &terrain, &mut counts);
        add_rocks(&mut edits, &terrain, &anchors, params, &mut counts);

        let summit = highest_point(&terrain, half);
        let poses = poses(&terrain, &anchors, summit, half);

        Self {
            params,
            edits,
            counts,
            poses,
            terrain,
            summit,
        }
    }

    pub fn aabb(&self) -> Aabb {
        self.edits.aabb()
    }

    /// The folded authoring graph. Used by renderers that still consume a
    /// `Node`; the ordered list is the product representation.
    pub fn scene(&self) -> Node {
        self.edits.to_node()
    }

    pub fn summary(&self) -> String {
        format!(
            "fbm_world_500m seed={} density={:.2} edits={} (terrain {} structures {} thin {} \
             rocks {}) fingerprint={:#018x}",
            self.params.seed,
            self.params.density,
            self.counts.total(),
            self.counts.terrain,
            self.counts.structures,
            self.counts.thin,
            self.counts.rocks,
            self.edits.fingerprint(),
        )
    }
}

/// Hard-coded hero anchors. Towers sit on a ring so the spawn view has scale
/// references in every direction; their exact positions are seeded only in the
/// sense that the terrain height under them is.
struct Anchors {
    towers: Vec<Vec3>,
    /// Pinned boulders for the close-up pose: (centre, radius).
    detail_rocks: Vec<(Vec3, f64)>,
}

fn place_anchors(terrain: &FbmTerrain) -> Anchors {
    const TOWERS: usize = 6;
    let radius = 92.0_f64.min(terrain.half_width * 0.4);
    let mut towers = Vec::with_capacity(TOWERS);
    for index in 0..TOWERS {
        let angle = index as f64 / TOWERS as f64 * std::f64::consts::TAU;
        let x = angle.cos() * radius;
        let z = angle.sin() * radius;
        let y = terrain.surface_height(x, z);
        towers.push(Vec3::new(x, y, z));
    }
    // Two pinned boulders give the detail pose a subject whose size is known
    // and whose smooth union with the terrain exercises the blend.
    let detail_rocks = [(12.0, 10.0, 1.2), (16.0, 8.0, 0.55)]
        .into_iter()
        .map(|(x, z, radius)| {
            let y = terrain.surface_height(x, z) + radius * 0.2;
            (Vec3::new(x, y, z), radius)
        })
        .collect();
    Anchors {
        towers,
        detail_rocks,
    }
}

fn add_structures(edits: &mut EditList, anchors: &Anchors, counts: &mut BandCounts) {
    for (index, base) in anchors.towers.iter().enumerate() {
        let height = 14.0 + index as f64 * 1.8;
        let footprint = 1.7 + index as f64 * 0.12;
        let seat = *base + Vec3::new(0.0, height * 0.5 - 0.8, 0.0);
        edits.push(
            EditOp::Union,
            Node::translate(seat, watch_tower(height, footprint)),
        );
        counts.structures += 1;
    }
}

fn add_detail_rocks(edits: &mut EditList, anchors: &Anchors, counts: &mut BandCounts) {
    for &(centre, radius) in &anchors.detail_rocks {
        edits.push(
            EditOp::SmoothUnion { k: radius * 0.35 },
            Node::translate(centre, Node::sphere(radius)),
        );
        counts.rocks += 1;
    }
}

fn add_thin(edits: &mut EditList, terrain: &FbmTerrain, counts: &mut BandCounts) {
    // A ceremonial ring of 0.04 m posts around the spawn. At level 0 one cell is
    // 0.78 cm, so the posts are 5 cells across; coarse levels are expected to
    // lose them and that is the documented thin-feature cut-off.
    const POSTS: usize = 18;
    for index in 0..POSTS {
        let angle = index as f64 / POSTS as f64 * std::f64::consts::TAU;
        let x = angle.cos() * 7.0;
        let z = angle.sin() * 7.0;
        let y = terrain.surface_height(x, z);
        let post = Node::cylinder(0.04, 0.7);
        edits.push(
            EditOp::Union,
            Node::translate(Vec3::new(x, y + 0.7 - 0.05, z), post),
        );
        counts.thin += 1;
    }
}

fn add_rocks(
    edits: &mut EditList,
    terrain: &FbmTerrain,
    anchors: &Anchors,
    params: FbmWorldParams,
    counts: &mut BandCounts,
) {
    let mut rng = Rng::new(params.seed, BAND_ROCKS);
    let wanted = (ROCKS as f64 * params.density).round() as usize;
    let limit = params.half_extent - 4.0;
    let mut placed = 0;
    for _ in 0..(wanted * 4) {
        if placed >= wanted {
            break;
        }
        let x = rng.range(-limit, limit);
        let z = rng.range(-limit, limit);
        // Leave the spawn and tower floors clear.
        if x.hypot(z) < 13.0
            || anchors
                .towers
                .iter()
                .any(|tower| (x - tower.x).hypot(z - tower.z) < 7.0)
            || anchors
                .detail_rocks
                .iter()
                .any(|(centre, radius)| (x - centre.x).hypot(z - centre.z) < radius + 1.0)
        {
            continue;
        }
        let radius = rng.range(0.25, 2.4);
        let y = terrain.surface_height(x, z);
        // Seat most of the sphere below the surface so it reads as embedded and
        // smooth-unions into the terrain instead of floating.
        let centre = Vec3::new(x, y + radius * 0.15, z);
        edits.push(
            EditOp::SmoothUnion { k: radius * 0.35 },
            Node::translate(centre, Node::sphere(radius)),
        );
        placed += 1;
    }
    counts.rocks += placed;
}

/// A hollow watch tower with a door and an arched window.
fn watch_tower(height: f64, footprint: f64) -> Node {
    let half = height * 0.5;
    let outer = Node::rounded_box(Vec3::new(footprint, half, footprint), 0.12);
    let inner = Node::rounded_box(
        Vec3::new(footprint * 0.58, half * 0.82, footprint * 0.58),
        0.1,
    );
    let door = Node::cuboid(Vec3::new(footprint * 0.3, height * 0.16, footprint * 0.2));
    let mut node = Node::difference(outer, inner);
    node = Node::difference(
        node,
        Node::translate(Vec3::new(0.0, -half + height * 0.18, footprint), door),
    );
    let slit = Node::cuboid(Vec3::new(footprint * 0.12, height * 0.12, footprint * 0.2));
    node = Node::difference(
        node,
        Node::translate(Vec3::new(0.0, height * 0.12, footprint), slit),
    );
    node
}

fn poses(terrain: &FbmTerrain, anchors: &Anchors, summit: Vec3, half: f64) -> Vec<CameraPose> {
    let spawn = terrain.surface_height(0.0, 0.0);
    let detail = terrain.surface_height(12.0, 4.0);
    let (rock, _) = anchors.detail_rocks[0];
    let east = anchors.towers[0];
    vec![
        CameraPose {
            name: "hero_eye",
            eye: Vec3::new(0.0, spawn + 1.7, 0.0),
            target: Vec3::new(east.x * 0.7, east.y + 6.0, east.z * 0.7),
        },
        CameraPose {
            name: "hero_air",
            eye: Vec3::new(0.0, spawn + 55.0, 0.0),
            target: Vec3::new(150.0, 8.0, -60.0),
        },
        CameraPose {
            name: "detail_eye",
            eye: Vec3::new(12.0, detail + 1.2, 4.0),
            target: rock,
        },
        CameraPose {
            name: "summit",
            eye: Vec3::new(summit.x, summit.y + 2.5, summit.z),
            target: Vec3::new(summit.x - 60.0, summit.y - 18.0, summit.z - 60.0),
        },
        CameraPose {
            name: "mid_air",
            eye: Vec3::new(0.0, 380.0, 300.0),
            target: Vec3::new(0.0, 8.0, 0.0),
        },
        CameraPose {
            name: "far_eye",
            eye: Vec3::new(-half + 15.0, 55.0, half - 15.0),
            target: Vec3::new(0.0, 18.0, 0.0),
        },
        CameraPose {
            name: "edge_out",
            eye: Vec3::new(170.0, terrain.surface_height(170.0, 170.0) + 25.0, 170.0),
            target: Vec3::new(half, 12.0, half),
        },
        CameraPose {
            name: "top_down",
            eye: Vec3::new(0.0, 330.0, 0.0),
            target: Vec3::new(0.0, 0.0, -1.0),
        },
    ]
}

/// Highest surface point on a coarse grid (48² samples, then a local refinement).
fn highest_point(terrain: &FbmTerrain, half: f64) -> Vec3 {
    let mut best = Vec3::ZERO;
    let mut best_y = f64::NEG_INFINITY;
    let step = 2.0 * half / 48.0;
    for iz in 0..=48 {
        for ix in 0..=48 {
            let x = -half + ix as f64 * step;
            let z = -half + iz as f64 * step;
            let y = terrain.surface_height(x, z);
            if y > best_y {
                best_y = y;
                best = Vec3::new(x, y, z);
            }
        }
    }
    // Refine around the winning coarse cell so the pose is not stuck on a grid
    // point.
    let coarse = best;
    for iz in -4..=4 {
        for ix in -4..=4 {
            let x = coarse.x + ix as f64 * step * 0.125;
            let z = coarse.z + iz as f64 * step * 0.125;
            let y = terrain.surface_height(x, z);
            if y > best_y {
                best_y = y;
                best = Vec3::new(x, y, z);
            }
        }
    }
    best
}

const ROCKS: usize = 360;
const BAND_ROCKS: u64 = 1;

/// splitmix64 keyed by (seed, band). Same contract as `large_world`: no ambient
/// state, so the same seed yields the same world on every platform.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64, band: u64) -> Self {
        let mut state = seed ^ band.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        state = splitmix64(&mut state);
        Self { state }
    }

    fn next(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
