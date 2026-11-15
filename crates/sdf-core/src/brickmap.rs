//! CPU-side brickmap planning for the Phase 4 sparse renderer.
//!
//! This module deliberately has no GPU types. It owns the conservative
//! candidate marking, compact brick-slot allocation, and the fixed 4³ AABB
//! tree that the WGSL bake/trace shaders consume.

use std::collections::HashMap;

use crate::error::CompileError;
use crate::interval::Interval;
use crate::math::{Aabb, Mat4, Vec3};
use crate::scene::Node;
use crate::tape::{Tape, compile};

/// Marker used by the GPU brick map for an empty top-level cell.
pub const EMPTY_SLOT: u32 = u32::MAX;
/// Phase 4 supports a single 64³ brick grid / 448³ effective cascade.
pub const BRICK_GRID: u32 = 64;
/// A brick stores 8³ samples.
pub const BRICK_SAMPLES: u32 = 8;
/// A brick covers 7³ cells; boundary samples are duplicated.
pub const BRICK_CELLS: u32 = 7;
/// Fixed tree branching: 4³ children per node.
pub const TREE_BRANCH: u32 = 4;
/// Number of internal nodes in the fixed tree (root + 64 + 4096).
pub const TREE_NODE_COUNT: usize = 1 + 64 + 4096;
/// Leaf flag used by the GPU tree traversal.
pub const NODE_LEAF: u32 = 1;

/// A conservative brickmap plan with compact slot allocation.
#[derive(Clone, Debug)]
pub struct BrickPlan {
    pub grid: u32,
    pub grid_min: Vec3,
    pub side: f64,
    /// World-space size of one top-level cell (7h).
    pub cell_size: f64,
    /// cell index -> slot, or EMPTY_SLOT.
    pub cells: Vec<u32>,
    /// slot -> cell index.
    pub brick_cells: Vec<u32>,
    /// Flat per-brick active primitive index lists.
    pub active_primitives: Vec<u32>,
    /// `active_offsets[slot]..active_offsets[slot + 1]` is the active range.
    /// All ranges are empty when `active_lists_supported` is false.
    pub active_offsets: Vec<u32>,
    /// True when the scene tree is union/smooth-union only, so AABB-based
    /// primitive culling is sound. Intersection/difference scenes currently
    /// fall back to evaluating every primitive.
    pub active_lists_supported: bool,
    pub candidate_count: usize,
}

impl BrickPlan {
    pub fn capacity(&self) -> usize {
        (self.grid as usize).pow(3)
    }

    pub fn slots(&self) -> usize {
        self.brick_cells.len()
    }

    pub fn h(&self) -> f64 {
        self.cell_size / BRICK_CELLS as f64
    }

    pub fn cell_coords(&self, cell: u32) -> (u32, u32, u32) {
        let g = self.grid;
        (cell % g, (cell / g) % g, cell / (g * g))
    }

    pub fn cell_origin(&self, cell: u32) -> Vec3 {
        let (x, y, z) = self.cell_coords(cell);
        self.grid_min + Vec3::new(x as f64, y as f64, z as f64) * self.cell_size
    }

    pub fn brick_aabb(&self, cell: u32) -> Aabb {
        let origin = self.cell_origin(cell);
        Aabb::new(origin, origin + Vec3::splat(self.cell_size))
    }

    pub fn active_range(&self, slot: u32) -> std::ops::Range<usize> {
        let start = self.active_offsets[slot as usize] as usize;
        let end = self.active_offsets[slot as usize + 1] as usize;
        start..end
    }
}

/// One node in the fixed 4³ tree.
#[derive(Clone, Copy, Debug)]
pub struct BrickTreeNode {
    pub aabb: Aabb,
    /// First child node index for internal nodes; base cell index for leaves.
    pub first_child: u32,
    pub flags: u32,
    /// 64-bit leaf occupancy mask, bit = lx + 4*ly + 16*lz.
    pub cell_mask: u64,
}

/// Fixed 4³ tree over the 64³ brick grid.
#[derive(Clone, Debug)]
pub struct BrickTree {
    pub nodes: Vec<BrickTreeNode>,
}

impl BrickTree {
    pub fn root(&self) -> &BrickTreeNode {
        &self.nodes[0]
    }
}

/// Errors that can stop a brickmap build before GPU work starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BrickmapError {
    UnsupportedGrid(u32),
    EmptySceneBounds,
    InfiniteSceneBounds,
    CapacityExceeded { candidates: usize, capacity: usize },
}

impl std::fmt::Display for BrickmapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedGrid(grid) => {
                write!(f, "brick grid must be {BRICK_GRID}, got {grid}")
            }
            Self::EmptySceneBounds => write!(f, "scene has empty bake bounds"),
            Self::InfiniteSceneBounds => write!(f, "scene has infinite bake bounds"),
            Self::CapacityExceeded {
                candidates,
                capacity,
            } => write!(
                f,
                "brick candidate count {candidates} exceeds atlas capacity {capacity}"
            ),
        }
    }
}

impl std::error::Error for BrickmapError {}

/// Build a conservative plan and its fixed tree.
pub fn plan_brickmap(scene: &Node, grid: u32) -> Result<(BrickPlan, BrickTree), BrickmapError> {
    if grid != BRICK_GRID {
        return Err(BrickmapError::UnsupportedGrid(grid));
    }

    let bounds = scene.aabb();
    if bounds.is_empty() {
        return Err(BrickmapError::EmptySceneBounds);
    }
    if !bounds.is_finite() {
        return Err(BrickmapError::InfiniteSceneBounds);
    }

    let size = bounds.size();
    let side = size.max_element() * 1.05;
    if !(side.is_finite() && side > 0.0) {
        return Err(BrickmapError::EmptySceneBounds);
    }
    let grid_min = bounds.center() - Vec3::splat(side * 0.5);
    // Top-level brick-cell size is 7h; cell_size = side / G.
    let cell_size = side / grid as f64;

    // Stage 1: conservative AABB prefilter. This may include the entire
    // interior of a large primitive.
    let mut rough = CellBits::new(grid);
    collect_candidate_aabbs(scene, Mat4::IDENTITY, 0.0, 0.0, &mut |aabb| {
        rough.mark_aabb(aabb, grid_min, cell_size, grid);
    });

    // Stage 2: keep only cells that could contain the surface. A cell center
    // farther than roughly one cell diagonal from the surface cannot contain a
    // 1-Lipschitz surface; use the scene Lipschitz bound for non-uniform scale.
    // We keep a little extra margin so thin features are not filtered out.
    let threshold = cell_size * scene.lipschitz().max(1.0);
    let mut candidates = CellBits::new(grid);
    let mut candidate_count = 0usize;
    for cell in 0..rough.words.len() * 64 {
        if !rough.get(cell) {
            continue;
        }
        let (x, y, z) = (
            cell % grid as usize,
            (cell / grid as usize) % grid as usize,
            cell / (grid as usize * grid as usize),
        );
        let p = grid_min
            + Vec3::new(
                (x as f64 + 0.5) * cell_size,
                (y as f64 + 0.5) * cell_size,
                (z as f64 + 0.5) * cell_size,
            );
        if scene.eval(p).abs() <= threshold {
            candidates.set(cell);
            candidate_count += 1;
        }
    }

    let capacity = (grid as usize).pow(3);
    if candidate_count > capacity {
        return Err(BrickmapError::CapacityExceeded {
            candidates: candidate_count,
            capacity,
        });
    }

    let mut cells = vec![EMPTY_SLOT; capacity];
    let mut brick_cells = Vec::with_capacity(candidate_count);
    for (cell, entry) in cells.iter_mut().enumerate() {
        if candidates.get(cell) {
            let slot = brick_cells.len() as u32;
            *entry = slot;
            brick_cells.push(cell as u32);
        }
    }

    // Prototype per-brick active lists. These are sound for union/smooth-union
    // trees; intersection/difference fall back to all primitives until the
    // CSG-aware pruning lands.
    let primitive_aabbs = {
        let mut aabbs = Vec::new();
        collect_primitive_aabbs(scene, Mat4::IDENTITY, 0.0, 0.0, &mut aabbs);
        // Normal evaluation samples a small neighbourhood around the hit.
        // Keep primitives just outside the brick so the pruned tape still
        // reproduces the finite-difference normal.
        aabbs
            .iter()
            .map(|aabb| aabb.expand(cell_size * 0.05))
            .collect::<Vec<_>>()
    };
    let union_only = is_union_only(scene);
    let mut active_offsets = Vec::with_capacity(brick_cells.len() + 1);
    let mut active_primitives = Vec::new();
    active_offsets.push(0u32);
    for &cell in &brick_cells {
        let brick = Aabb::new(
            grid_min
                + Vec3::new(
                    (cell % grid) as f64 * cell_size,
                    ((cell / grid) % grid) as f64 * cell_size,
                    (cell / (grid * grid)) as f64 * cell_size,
                ),
            grid_min
                + Vec3::new(
                    (cell % grid + 1) as f64 * cell_size,
                    ((cell / grid) % grid + 1) as f64 * cell_size,
                    (cell / (grid * grid) + 1) as f64 * cell_size,
                ),
        );
        let start = active_primitives.len();
        if union_only {
            for (id, aabb) in primitive_aabbs.iter().enumerate() {
                if !aabb.intersection(&brick).is_empty() {
                    active_primitives.push(id as u32);
                }
            }
            // A conservative surface candidate should touch at least one
            // primitive; keep the list non-empty if rounding disagrees.
            if active_primitives.len() == start {
                for id in 0..primitive_aabbs.len() as u32 {
                    active_primitives.push(id);
                }
            }
        }
        active_offsets.push(active_primitives.len() as u32);
    }

    let plan = BrickPlan {
        grid,
        grid_min,
        side,
        cell_size,
        cells,
        brick_cells,
        active_primitives,
        active_offsets,
        active_lists_supported: union_only,
        candidate_count,
    };
    let tree = build_tree(&plan);
    Ok((plan, tree))
}

/// Build the fixed tree from a plan. Full brick AABBs are used for internal
/// nodes; tight leaf AABBs are added by the GPU bake metadata.
pub fn build_tree(plan: &BrickPlan) -> BrickTree {
    let g = plan.grid as usize;
    let mut nodes = vec![
        BrickTreeNode {
            aabb: Aabb::empty(),
            first_child: 0,
            flags: 0,
            cell_mask: 0,
        };
        TREE_NODE_COUNT
    ];

    let level1_base = 1usize;
    let level2_base = 1 + 64usize;

    // Level 2: 16³ nodes, each covering a 4³ block of cells. Nodes are stored
    // block-major so a level-1 node's 64 children are contiguous in memory.
    for nz in 0..16usize {
        for ny in 0..16usize {
            for nx in 0..16usize {
                let bx = nx / 4;
                let lx = nx % 4;
                let by = ny / 4;
                let ly = ny % 4;
                let bz = nz / 4;
                let lz = nz % 4;
                let block = bx + 4 * (by + 4 * bz);
                let within = lx + 4 * (ly + 4 * lz);
                let node_index = level2_base + block * 64 + within;
                let base_x = bx * 16 + lx * 4;
                let base_y = by * 16 + ly * 4;
                let base_z = bz * 16 + lz * 4;
                let base_cell = base_x + g * (base_y + g * base_z);
                let mut mask = 0u64;
                let mut aabb = Aabb::empty();
                for lz in 0..4usize {
                    for ly in 0..4usize {
                        for lx in 0..4usize {
                            let cell = base_cell + lx + g * (ly + g * lz);
                            if plan.cells[cell] != EMPTY_SLOT {
                                let bit = lx as u32 + 4 * (ly as u32 + 4 * lz as u32);
                                mask |= 1u64 << bit;
                                aabb = aabb.union(&plan.brick_aabb(cell as u32));
                            }
                        }
                    }
                }
                nodes[node_index] = BrickTreeNode {
                    aabb,
                    first_child: base_cell as u32,
                    flags: NODE_LEAF,
                    cell_mask: mask,
                };
            }
        }
    }

    // Level 1: 4³ nodes over the 16³ level-2 nodes.
    for nz in 0..4usize {
        for ny in 0..4usize {
            for nx in 0..4usize {
                let node_index = level1_base + nx + 4 * (ny + 4 * nz);
                let block = nx + 4 * (ny + 4 * nz);
                let first_child = level2_base + block * 64;
                let mut aabb = Aabb::empty();
                for i in 0..64usize {
                    let child = &nodes[first_child + i];
                    if !child.aabb.is_empty() {
                        aabb = aabb.union(&child.aabb);
                    }
                }
                nodes[node_index] = BrickTreeNode {
                    aabb,
                    first_child: first_child as u32,
                    flags: 0,
                    cell_mask: 0,
                };
            }
        }
    }

    // Root.
    let mut root_aabb = Aabb::empty();
    for i in 0..64usize {
        let child = &nodes[level1_base + i];
        if !child.aabb.is_empty() {
            root_aabb = root_aabb.union(&child.aabb);
        }
    }
    nodes[0] = BrickTreeNode {
        aabb: root_aabb,
        first_child: level1_base as u32,
        flags: 0,
        cell_mask: 0,
    };

    BrickTree { nodes }
}

fn is_union_only(node: &Node) -> bool {
    match node {
        Node::Primitive(_) => true,
        Node::Transform { child, .. } => is_union_only(child),
        Node::Union(children) => children.iter().all(is_union_only),
        Node::SmoothUnion { a, b, .. } => is_union_only(a) && is_union_only(b),
        Node::Offset { child, .. } | Node::Shell { child, .. } => is_union_only(child),
        Node::Repeat { .. } => false,
        _ => false,
    }
}

fn collect_primitive_aabbs(
    node: &Node,
    parent: Mat4,
    smooth_margin: f64,
    path_margin: f64,
    out: &mut Vec<Aabb>,
) {
    match node {
        Node::Primitive(primitive) => {
            let aabb = primitive.aabb().transform(&parent);
            out.push(aabb.expand(smooth_margin + path_margin));
        }
        Node::Transform { transform, child } => {
            collect_primitive_aabbs(
                child,
                parent * transform.to_mat4(),
                smooth_margin,
                path_margin,
                out,
            );
        }
        Node::Union(children) | Node::Intersection(children) => {
            for child in children {
                collect_primitive_aabbs(child, parent, smooth_margin, path_margin, out);
            }
        }
        Node::Difference { a, b } => {
            collect_primitive_aabbs(a, parent, smooth_margin, path_margin, out);
            collect_primitive_aabbs(b, parent, smooth_margin, path_margin, out);
        }
        Node::SmoothUnion { a, b, k }
        | Node::SmoothIntersection { a, b, k }
        | Node::SmoothDifference { a, b, k } => {
            let margin = smooth_margin.max(*k);
            collect_primitive_aabbs(a, parent, margin, path_margin, out);
            collect_primitive_aabbs(b, parent, margin, path_margin, out);
        }
        Node::Offset { child, distance } => {
            collect_primitive_aabbs(
                child,
                parent,
                smooth_margin,
                path_margin + distance.max(0.0),
                out,
            );
        }
        Node::Shell { child, thickness } => {
            collect_primitive_aabbs(
                child,
                parent,
                smooth_margin,
                path_margin + thickness.max(0.0),
                out,
            );
        }
        Node::Repeat { child, .. } => {
            collect_primitive_aabbs(child, parent, smooth_margin, path_margin, out);
        }
    }
}

/// Collect world-space primitive/subtree AABBs, with conservative margins.
fn collect_candidate_aabbs(
    node: &Node,
    parent: Mat4,
    smooth_margin: f64,
    path_margin: f64,
    out: &mut impl FnMut(Aabb),
) {
    match node {
        Node::Primitive(primitive) => {
            let aabb = primitive.aabb().transform(&parent);
            out(aabb.expand(smooth_margin + path_margin));
        }
        Node::Transform { transform, child } => {
            collect_candidate_aabbs(
                child,
                parent * transform.to_mat4(),
                smooth_margin,
                path_margin,
                out,
            );
        }
        Node::Union(children) | Node::Intersection(children) => {
            for child in children {
                collect_candidate_aabbs(child, parent, smooth_margin, path_margin, out);
            }
        }
        Node::Difference { a, b } => {
            collect_candidate_aabbs(a, parent, smooth_margin, path_margin, out);
            collect_candidate_aabbs(b, parent, smooth_margin, path_margin, out);
        }
        Node::SmoothUnion { a, b, k }
        | Node::SmoothIntersection { a, b, k }
        | Node::SmoothDifference { a, b, k } => {
            let margin = smooth_margin.max(*k);
            collect_candidate_aabbs(a, parent, margin, path_margin, out);
            collect_candidate_aabbs(b, parent, margin, path_margin, out);
        }
        Node::Offset { child, distance } => {
            collect_candidate_aabbs(
                child,
                parent,
                smooth_margin,
                path_margin + distance.max(0.0),
                out,
            );
        }
        Node::Shell { child, thickness } => {
            collect_candidate_aabbs(
                child,
                parent,
                smooth_margin,
                path_margin + thickness.max(0.0),
                out,
            );
        }
        Node::Repeat { .. } => {
            // A finite repeat is a grid of copies. Mark its full world AABB;
            // this is conservative and avoids expanding every copy here.
            let aabb = node
                .aabb()
                .transform(&parent)
                .expand(smooth_margin + path_margin);
            out(aabb);
        }
    }
}

struct CellBits {
    words: Vec<u64>,
    grid: u32,
}

impl CellBits {
    fn new(grid: u32) -> Self {
        let cells = (grid as usize).pow(3);
        Self {
            words: vec![0; cells.div_ceil(64)],
            grid,
        }
    }

    fn set(&mut self, cell: usize) {
        self.words[cell / 64] |= 1u64 << (cell % 64);
    }

    fn get(&self, cell: usize) -> bool {
        self.words[cell / 64] & (1u64 << (cell % 64)) != 0
    }

    fn mark_aabb(&mut self, aabb: Aabb, grid_min: Vec3, cell_size: f64, grid: u32) {
        if aabb.is_empty() || !aabb.is_finite() {
            return;
        }
        let g = grid as i64;
        let inv = 1.0 / cell_size;
        let min = ((aabb.min - grid_min) * inv).floor();
        let max = ((aabb.max - grid_min) * inv).ceil();
        let rx0 = min.x as i64;
        let ry0 = min.y as i64;
        let rz0 = min.z as i64;
        let rx1 = max.x as i64;
        let ry1 = max.y as i64;
        let rz1 = max.z as i64;
        if rx1 < 0 || ry1 < 0 || rz1 < 0 || rx0 >= g || ry0 >= g || rz0 >= g {
            return;
        }
        let x0 = rx0.clamp(0, g - 1);
        let y0 = ry0.clamp(0, g - 1);
        let z0 = rz0.clamp(0, g - 1);
        let x1 = rx1.clamp(0, g - 1);
        let y1 = ry1.clamp(0, g - 1);
        let z1 = rz1.clamp(0, g - 1);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }
        for z in z0..=z1 {
            for y in y0..=y1 {
                let row = x0 as usize
                    + self.grid as usize * (y as usize + self.grid as usize * z as usize);
                for x in x0..=x1 {
                    let cell = row + (x - x0) as usize;
                    self.set(cell);
                }
            }
        }
    }
}

/// Return true when the scene is a hard union tree whose primitive leaves can
/// be pruned independently. Smooth unions and non-union nodes are excluded
/// because removing one operand changes the blend/CSG result.
pub fn supports_pruned_union(scene: &Node) -> bool {
    match scene {
        Node::Primitive(_) => true,
        Node::Transform { child, .. } => supports_pruned_union(child),
        Node::Union(children) => children.iter().all(supports_pruned_union),
        _ => false,
    }
}

fn prune_union_node(node: &Node, active: &[bool], next: &mut usize) -> Option<Node> {
    match node {
        Node::Primitive(_) => {
            let id = *next;
            *next += 1;
            active
                .get(id)
                .copied()
                .unwrap_or(false)
                .then(|| node.clone())
        }
        Node::Transform { transform, child } => {
            prune_union_node(child, active, next).map(|child| Node::Transform {
                transform: *transform,
                child: Box::new(child),
            })
        }
        Node::Union(children) => {
            let mut kept: Vec<Node> = children
                .iter()
                .filter_map(|child| prune_union_node(child, active, next))
                .collect();
            match kept.len() {
                0 => None,
                1 => kept.pop(),
                _ => Some(Node::union(kept)),
            }
        }
        _ => None,
    }
}

/// Build a pruned version of a hard-union scene containing only the primitives
/// listed for a brick. Returns `None` when the scene is not a hard union.
pub fn prune_union_scene(scene: &Node, active: &[u32]) -> Option<Node> {
    if !supports_pruned_union(scene) {
        return None;
    }
    let mut flags = vec![false; scene.primitive_count()];
    for &id in active {
        if let Some(flag) = flags.get_mut(id as usize) {
            *flag = true;
        }
    }
    let mut next = 0usize;
    prune_union_node(scene, &flags, &mut next)
}

/// Compile a per-brick union tape. `Ok(None)` means the scene is not a hard
/// union; `Err` is a tape-compilation failure.
pub fn compile_pruned_union(scene: &Node, active: &[u32]) -> Result<Option<Tape>, CompileError> {
    let Some(pruned) = prune_union_scene(scene, active) else {
        return Ok(None);
    };
    compile(&pruned).map(Some)
}

/// Deduplicated union-only pruned tapes for a brick plan.
///
/// The tape is stored once per unique active primitive set; `brick_tapes`
/// maps a brick slot to that tape index. This is a CPU-side prototype for
/// deciding whether materialized per-brick tapes are viable at all.
#[derive(Clone, Debug)]
pub struct DeduplicatedPrunedTapes {
    pub tapes: Vec<Tape>,
    pub brick_tapes: Vec<u32>,
    pub total_instructions: usize,
}

impl DeduplicatedPrunedTapes {
    pub fn unique_tapes(&self) -> usize {
        self.tapes.len()
    }

    pub fn tape_for_slot(&self, slot: u32) -> Option<&Tape> {
        let index = *self.brick_tapes.get(slot as usize)?;
        self.tapes.get(index as usize)
    }
}

/// Build deduplicated pruned tapes. Returns `None` for non-hard-union scenes.
pub fn build_deduplicated_pruned_tapes(
    scene: &Node,
    plan: &BrickPlan,
) -> Result<Option<DeduplicatedPrunedTapes>, CompileError> {
    if !supports_pruned_union(scene) {
        return Ok(None);
    }
    let mut by_key: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut tapes = Vec::new();
    let mut brick_tapes = Vec::with_capacity(plan.slots());
    let mut total_instructions = 0usize;
    for slot in 0..plan.slots() {
        let range = plan.active_range(slot as u32);
        let key = plan.active_primitives[range].to_vec();
        let index = if let Some(&index) = by_key.get(&key) {
            index
        } else {
            let tape = compile_pruned_union(scene, &key)?
                .ok_or_else(|| CompileError::InvalidTape("non-union pruned tape".into()))?;
            let index = tapes.len() as u32;
            total_instructions += tape.instruction_count();
            tapes.push(tape);
            by_key.insert(key, index);
            index
        };
        brick_tapes.push(index);
    }
    Ok(Some(DeduplicatedPrunedTapes {
        tapes,
        brick_tapes,
        total_instructions,
    }))
}

/// Prune a CSG tree to the part that can affect a brick. Returns `None` when
/// the subtree cannot contribute inside the brick; callers fall back to the
/// global tape for that brick.
pub fn prune_scene_for_brick(scene: &Node, brick: Aabb, margin: f64) -> Option<Node> {
    let overlaps = |node: &Node, extra: f64| {
        !node
            .aabb()
            .expand(margin + extra)
            .intersection(&brick)
            .is_empty()
    };
    if !overlaps(scene, 0.0) {
        return None;
    }
    match scene {
        Node::Primitive(_) => Some(scene.clone()),
        Node::Transform { transform, child } => {
            prune_scene_for_brick(child, brick, margin).map(|child| Node::Transform {
                transform: *transform,
                child: Box::new(child),
            })
        }
        Node::Union(children) => {
            let mut kept: Vec<Node> = children
                .iter()
                .filter_map(|child| prune_scene_for_brick(child, brick, margin))
                .collect();
            match kept.len() {
                0 => None,
                1 => kept.pop(),
                _ => Some(Node::union(kept)),
            }
        }
        Node::SmoothUnion { a, b, k } => {
            let a = prune_scene_for_brick(a, brick, margin.max(*k));
            let b = prune_scene_for_brick(b, brick, margin.max(*k));
            match (a, b) {
                (None, None) => None,
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (Some(a), Some(b)) => Some(Node::smooth_union(a, b, *k)),
            }
        }
        Node::Intersection(children) => {
            let mut kept = Vec::with_capacity(children.len());
            for child in children {
                kept.push(prune_scene_for_brick(child, brick, margin)?);
            }
            Some(Node::intersection(kept))
        }
        Node::Difference { a, b } => {
            let a = prune_scene_for_brick(a, brick, margin)?;
            match prune_scene_for_brick(b, brick, margin) {
                Some(b) => Some(Node::difference(a, b)),
                None => Some(a),
            }
        }
        Node::SmoothIntersection { a, b, k } => {
            let a = prune_scene_for_brick(a, brick, margin.max(*k))?;
            let b = prune_scene_for_brick(b, brick, margin.max(*k))?;
            Some(Node::smooth_intersection(a, b, *k))
        }
        Node::SmoothDifference { a, b, k } => {
            let a = prune_scene_for_brick(a, brick, margin.max(*k))?;
            match prune_scene_for_brick(b, brick, margin.max(*k)) {
                Some(b) => Some(Node::smooth_difference(a, b, *k)),
                None => Some(a),
            }
        }
        Node::Offset { child, distance } => {
            prune_scene_for_brick(child, brick, margin + distance.max(0.0)).map(|child| {
                Node::Offset {
                    child: Box::new(child),
                    distance: *distance,
                }
            })
        }
        Node::Shell { child, thickness } => {
            prune_scene_for_brick(child, brick, margin + thickness.max(0.0)).map(|child| {
                Node::Shell {
                    child: Box::new(child),
                    thickness: *thickness,
                }
            })
        }
        Node::Repeat { .. } => Some(scene.clone()),
    }
}

fn tape_key(tape: &Tape) -> Vec<u8> {
    let mut key = Vec::with_capacity(tape.instrs().len() * 16 + tape.constants().len() * 8);
    for i in tape.instrs() {
        key.extend_from_slice(&(i.op as u16).to_le_bytes());
        key.extend_from_slice(&i.dst.to_le_bytes());
        key.extend_from_slice(&i.a.to_le_bytes());
        key.extend_from_slice(&i.b.to_le_bytes());
        key.extend_from_slice(&i.imm.to_le_bytes());
    }
    for c in tape.constants() {
        key.extend_from_slice(&c.to_bits().to_le_bytes());
    }
    key
}

/// Build deduplicated pruned tapes for any CSG tree by pruning each brick's
/// subtree and falling back to the global tape when the prune is empty.
pub fn build_deduplicated_csg_tapes(
    scene: &Node,
    plan: &BrickPlan,
) -> Result<DeduplicatedPrunedTapes, CompileError> {
    let global = compile(scene)?;
    let mut tapes = vec![global.clone()];
    let mut total_instructions = global.instruction_count();
    let mut by_key: HashMap<Vec<u8>, u32> = HashMap::new();
    by_key.insert(tape_key(&global), 0);
    let mut brick_tapes = Vec::with_capacity(plan.slots());
    let mut cache = SubtreeIntervalCache::new();
    for slot in 0..plan.slots() {
        let brick = plan.brick_aabb(plan.brick_cells[slot]);
        let pruned = prune_scene_intervals(scene, brick, plan.h() * 2.0, &mut cache);
        let tape = match pruned {
            Some(node) => {
                let candidate = compile(&node)?;
                let origin = brick.min;
                let step = (brick.max - brick.min) / 7.0;
                let mut valid = true;
                'samples: for z in 0..8 {
                    for y in 0..8 {
                        for x in 0..8 {
                            let p = origin + step * Vec3::new(x as f64, y as f64, z as f64);
                            let a = global.eval(p);
                            let b = candidate.eval(p);
                            if (a < 0.0) != (b < 0.0) || (a - b).abs() > 1e-4 {
                                valid = false;
                                break 'samples;
                            }
                        }
                    }
                }
                if valid { candidate } else { global.clone() }
            }
            None => global.clone(),
        };
        let key = tape_key(&tape);
        let index = if let Some(&index) = by_key.get(&key) {
            index
        } else {
            let index = tapes.len() as u32;
            total_instructions += tape.instruction_count();
            tapes.push(tape);
            by_key.insert(key, index);
            index
        };
        brick_tapes.push(index);
    }
    Ok(DeduplicatedPrunedTapes {
        tapes,
        brick_tapes,
        total_instructions,
    })
}

/// True when the tree contains a hard difference. Generic CSG pruning keeps
/// the global tape for those trees because a subtractor can reach a brick
/// through a rotated primitive.
pub fn has_hard_difference(scene: &Node) -> bool {
    match scene {
        Node::Difference { .. } => true,
        Node::Transform { child, .. }
        | Node::Offset { child, .. }
        | Node::Shell { child, .. }
        | Node::Repeat { child, .. } => has_hard_difference(child),
        Node::Union(children) | Node::Intersection(children) => {
            children.iter().any(has_hard_difference)
        }
        Node::SmoothUnion { a, b, .. }
        | Node::SmoothIntersection { a, b, .. }
        | Node::SmoothDifference { a, b, .. } => has_hard_difference(a) || has_hard_difference(b),
        Node::Primitive(_) => false,
    }
}

struct SubtreeIntervalCache {
    tapes: HashMap<usize, Tape>,
}

impl SubtreeIntervalCache {
    fn new() -> Self {
        Self {
            tapes: HashMap::new(),
        }
    }

    fn interval(&mut self, node: &Node, brick: Aabb) -> Option<Interval> {
        let key = node as *const Node as usize;
        if !self.tapes.contains_key(&key) {
            self.tapes.insert(key, compile(node).ok()?);
        }
        let tape = self.tapes.get(&key)?;
        Some(tape.eval_interval([
            Interval::new(brick.min.x, brick.max.x),
            Interval::new(brick.min.y, brick.max.y),
            Interval::new(brick.min.z, brick.max.z),
        ]))
    }
}

fn prune_scene_intervals(
    node: &Node,
    brick: Aabb,
    margin: f64,
    cache: &mut SubtreeIntervalCache,
) -> Option<Node> {
    if node.aabb().expand(margin).intersection(&brick).is_empty() {
        return None;
    }
    let interval = cache.interval(node, brick)?;
    match node {
        Node::Primitive(_) => {
            if interval.is_positive() {
                None
            } else {
                Some(node.clone())
            }
        }
        Node::Transform { transform, child } => prune_scene_intervals(child, brick, margin, cache)
            .map(|child| Node::Transform {
                transform: *transform,
                child: Box::new(child),
            }),
        Node::Union(children) => {
            let mut kept = Vec::new();
            for child in children {
                let ci = cache.interval(child, brick)?;
                if ci.is_positive() {
                    continue;
                }
                if ci.is_negative() {
                    kept.push(child.clone());
                } else if let Some(pruned) = prune_scene_intervals(child, brick, margin, cache) {
                    kept.push(pruned);
                }
            }
            match kept.len() {
                0 => None,
                1 => kept.pop(),
                _ => Some(Node::union(kept)),
            }
        }
        Node::SmoothUnion { a, b, k } => {
            let mut kept = Vec::new();
            for child in [a, b] {
                let ci = cache.interval(child, brick)?;
                if ci.is_positive() {
                    if ci.lo > *k {
                        continue;
                    }
                    // A nearby positive operand still participates in the blend.
                    kept.push((**child).clone());
                } else if ci.is_negative() {
                    kept.push((**child).clone());
                } else if let Some(pruned) = prune_scene_intervals(child, brick, margin + *k, cache)
                {
                    kept.push(pruned);
                }
            }
            match kept.len() {
                0 => None,
                1 => kept.pop(),
                _ => Some(Node::smooth_union(kept.remove(0), kept.remove(0), *k)),
            }
        }
        Node::Intersection(children) => {
            for child in children {
                if cache.interval(child, brick)?.is_positive() {
                    return None;
                }
            }
            Some(Node::intersection(children.iter().cloned()))
        }
        Node::SmoothIntersection { a, b, k } => {
            let ai = cache.interval(a, brick)?;
            let bi = cache.interval(b, brick)?;
            if ai.lo > *k || bi.lo > *k {
                return None;
            }
            Some(node.clone())
        }
        Node::Difference { a, b } => {
            let ai = cache.interval(a, brick)?;
            if ai.is_positive() {
                return None;
            }
            let a = prune_scene_intervals(a, brick, margin, cache)?;
            let bi = cache.interval(b, brick)?;
            if bi.is_positive() {
                Some(a)
            } else {
                Some(Node::difference(a, (**b).clone()))
            }
        }
        Node::SmoothDifference { a, b, k } => {
            let ai = cache.interval(a, brick)?;
            if ai.is_positive() {
                return None;
            }
            let a = prune_scene_intervals(a, brick, margin + *k, cache)?;
            let bi = cache.interval(b, brick)?;
            if bi.lo > *k {
                Some(a)
            } else {
                Some(Node::smooth_difference(a, (**b).clone(), *k))
            }
        }
        Node::Offset { child, distance } => {
            prune_scene_intervals(child, brick, margin + distance.max(0.0), cache).map(|child| {
                Node::Offset {
                    child: Box::new(child),
                    distance: *distance,
                }
            })
        }
        Node::Shell { child, thickness } => {
            prune_scene_intervals(child, brick, margin + thickness.max(0.0), cache).map(|child| {
                Node::Shell {
                    child: Box::new(child),
                    thickness: *thickness,
                }
            })
        }
        Node::Repeat { .. } => {
            if interval.is_positive() {
                None
            } else {
                Some(node.clone())
            }
        }
    }
}
