//! World-anchored fine patches and their runtime state (Phase 8).
//!
//! Patches replace the complete local field, not individual edits, and remain
//! resident independently of clipmap recenters. [`DetailPlan`] is the immutable
//! startup layout; [`DetailRuntime`] retains it together with the authoritative
//! per-patch map entries (including entries that are currently empty) and the
//! world-cell -> alias mapping that an edit revision needs.
//!
//! A changed fine lattice cell is planned and baked once per world cell; every
//! overlapping patch entry is then updated with the same global slot (or
//! `EMPTY_SLOT`) at commit. The patch BVH layout and map offsets never change
//! during field edits, so the renderer only uploads the touched map spans.

use crate::atlas::SlotAllocator;
use crate::bake::{ActivePolicy, active_edits_with, field_bounds};
use crate::brickmap::{BrickmapDomain, EMPTY_SLOT};
use crate::dirty_region::project_dirty_regions;
use crate::edit::EditList;
use crate::edit_index::EditIndex;
use crate::math::{Aabb, Vec3};
use crate::revision::{EditChange, RevisionScope};
use crate::scene::Node;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Bricks per axis in one fine patch tile.
pub const DETAIL_TILE_CELLS: u32 = 64;

#[derive(Clone, Debug)]
pub struct DetailPatch {
    pub origin: Vec3,
    pub dims: [u32; 3],
    /// Local fine slots, or EMPTY_SLOT (known empty, not coarse fallback).
    pub cells: Vec<u32>,
}
impl DetailPatch {
    pub fn bounds(&self, brick: f64) -> Aabb {
        Aabb::new(
            self.origin,
            self.origin
                + Vec3::new(
                    self.dims[0] as f64,
                    self.dims[1] as f64,
                    self.dims[2] as f64,
                ) * brick,
        )
    }
}

#[derive(Clone, Debug)]
pub struct DetailBatch {
    pub domain: BrickmapDomain,
    /// (domain-local cell, detail-local slot). Shared bricks are baked once.
    pub cells: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub struct DetailPlan {
    pub brick_size: f64,
    pub patches: Vec<DetailPatch>,
    pub batches: Vec<DetailBatch>,
    pub slots: usize,
}

impl DetailPlan {
    /// `max_slots` is a hard reservation limit. Fail before allocating GPU
    /// resources rather than silently dropping visible features under pressure.
    pub fn plan(
        scene: &Node,
        regions: &[Aabb],
        brick: f64,
        max_slots: usize,
    ) -> Result<Self, String> {
        if !brick.is_finite() || brick <= 0.0 {
            return Err("invalid detail brick size".into());
        }
        let mut result = Self {
            brick_size: brick,
            ..Self::default()
        };
        if regions.is_empty() {
            return Ok(result);
        }
        let tile = brick * f64::from(DETAIL_TILE_CELLS);
        let mut planner = CellPlannerCache::new();
        let mut slots = HashMap::<[i64; 3], u32>::new();
        for region in regions {
            if region.is_empty() || !region.min.is_finite() || !region.max.is_finite() {
                return Err("invalid detail region".into());
            }
            // One brick of padding keeps the feature away from replacement seams.
            let bounds = region.expand(brick);
            let lo = (bounds.min / tile).floor().as_i64vec3().to_array();
            let hi = (bounds.max / tile).floor().as_i64vec3().to_array();
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let origin = Vec3::new(x as f64, y as f64, z as f64) * tile;
                        let domain = BrickmapDomain::new(origin, DETAIL_TILE_CELLS, brick)
                            .map_err(|e| e.to_string())?;
                        let planner = planner.get(scene, domain)?;
                        let min = ((bounds.min - origin) / brick)
                            .floor()
                            .clamp(Vec3::ZERO, Vec3::splat(f64::from(DETAIL_TILE_CELLS - 1)))
                            .as_uvec3()
                            .to_array();
                        let max = ((bounds.max - origin) / brick)
                            .floor()
                            .clamp(Vec3::ZERO, Vec3::splat(f64::from(DETAIL_TILE_CELLS - 1)))
                            .as_uvec3()
                            .to_array();
                        let dims = [
                            max[0] - min[0] + 1,
                            max[1] - min[1] + 1,
                            max[2] - min[2] + 1,
                        ];
                        let mut patch = DetailPatch {
                            origin: origin
                                + Vec3::new(min[0] as f64, min[1] as f64, min[2] as f64) * brick,
                            dims,
                            cells: vec![EMPTY_SLOT; (dims[0] * dims[1] * dims[2]) as usize],
                        };
                        let mut batch = DetailBatch {
                            domain,
                            cells: Vec::new(),
                        };
                        for cell in planner
                            .occupied_in_box(min, max)
                            .map_err(|e| e.to_string())?
                        {
                            let c = [cell % 64, (cell / 64) % 64, cell / 4096];
                            let key = [
                                x * 64 + c[0] as i64,
                                y * 64 + c[1] as i64,
                                z * 64 + c[2] as i64,
                            ];
                            let slot = if let Some(&slot) = slots.get(&key) {
                                slot
                            } else {
                                if slots.len() >= max_slots {
                                    return Err(format!(
                                        "detail needs more than {max_slots} reserved bricks"
                                    ));
                                }
                                let slot = slots.len() as u32;
                                slots.insert(key, slot);
                                batch.cells.push((cell, slot));
                                slot
                            };
                            let local = (c[0] - min[0])
                                + dims[0] * ((c[1] - min[1]) + dims[1] * (c[2] - min[2]));
                            patch.cells[local as usize] = slot;
                        }
                        result.patches.push(patch);
                        if !batch.cells.is_empty() {
                            result.batches.push(batch);
                        }
                    }
                }
            }
        }
        result.slots = slots.len();
        Ok(result)
    }
}

/// One patch's retained layout. `map_offset` is the entry's index in the flat
/// map that the GPU detail BVH leaves address.
#[derive(Clone, Debug)]
pub struct DetailPatchState {
    /// World fine-cell coordinate of the patch's first entry.
    pub origin_cell: [i64; 3],
    pub dims: [u32; 3],
    pub map_offset: usize,
}

impl DetailPatchState {
    /// Flat-map index of a patch entry, including entries that are empty.
    pub fn local_entry(&self, world: [i64; 3]) -> Option<usize> {
        self.contains(world)
    }

    /// Map-buffer index of a patch entry, including entries that are empty.
    pub fn entry(&self, world: [i64; 3]) -> Option<usize> {
        self.contains(world).map(|local| self.map_offset + local)
    }

    fn contains(&self, world: [i64; 3]) -> Option<usize> {
        let local = [
            world[0] - self.origin_cell[0],
            world[1] - self.origin_cell[1],
            world[2] - self.origin_cell[2],
        ];
        if (0..3).any(|axis| local[axis] < 0 || local[axis] >= self.dims[axis] as i64) {
            return None;
        }
        Some(
            (local[0] as usize)
                + self.dims[0] as usize
                    * ((local[1] as usize) + self.dims[1] as usize * local[2] as usize),
        )
    }
}

/// One fine brick that a revision needs baked.
#[derive(Clone, Debug, PartialEq)]
pub struct DetailBakeJob {
    /// Tile origin in fine cells, `world / 64`.
    pub tile: [i64; 3],
    /// Tile-local brick cell.
    pub cell: u32,
    /// Global atlas slot.
    pub slot: u32,
    /// Active edit ids in authoring order.
    pub active: Vec<u32>,
    /// Scene revision the active ids index.
    pub revision: u64,
    /// Conservative field interval over the baked brick, used by the
    /// outside-seed reuse proof on later revisions.
    pub bounds: (f64, f64),
}

/// A contiguous span of changed map entries, ready for a buffer upload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetailDelta {
    pub map_offset: usize,
    pub cells: Vec<u32>,
}

/// Planned edit work for the fine patches. The published map is untouched
/// until [`DetailRuntime::commit`].
#[derive(Clone, Debug, Default)]
pub struct PendingDetail {
    pub jobs: Vec<DetailBakeJob>,
    /// Next map state (published map with this revision's entries applied).
    pub map: Vec<u32>,
    pub deltas: Vec<DetailDelta>,
    /// Slots reserved from the shared allocator by this transaction.
    pub allocations: Vec<u32>,
    /// Slots this transaction replaces and retires at commit.
    pub leaving: Vec<u32>,
    /// Field intervals for the slots this transaction bakes.
    pub bounds: Vec<(u32, (f64, f64))>,
}

/// Retained fine-patch layout plus its authoritative map state.
pub struct DetailRuntime {
    brick_size: f64,
    tile_side: f64,
    patches: Vec<DetailPatchState>,
    /// Tile -> patches that cover it.
    tiles: HashMap<[i64; 3], Vec<usize>>,
    map: Vec<u32>,
    /// Slots the runtime owns at startup (the dense fine prefix).
    slots: usize,
    /// Startup bake work: (tile, cell, global slot) per distinct fine brick.
    initial: Vec<([i64; 3], u32, u32)>,
    /// Conservative field interval per baked fine slot.
    slot_bounds: HashMap<u32, (f64, f64)>,
    /// Every lattice cell a patch covers, with one map entry that aliases it.
    /// Used by the outside-seed proof to visit cells that no influence box
    /// reaches.
    cells: Vec<([i64; 3], usize)>,
}

impl DetailRuntime {
    /// Adopt a planned layout and reserve its fine slots from the shared pool.
    ///
    /// Call this immediately after the clipmap stream has allocated its dense
    /// slots: the allocator then hands out the fine slots as one contiguous
    /// prefix, which is what keeps the startup map dense.
    pub fn from_plan(plan: &DetailPlan, allocator: &mut SlotAllocator) -> Result<Self, String> {
        let base = allocator
            .allocate_many(plan.slots)
            .map_err(|error| format!("detail slots: {error}"))?;
        let tile_side = plan.brick_size * f64::from(DETAIL_TILE_CELLS);
        let mut patches = Vec::with_capacity(plan.patches.len());
        let mut tiles: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        let mut map = Vec::new();
        for patch in &plan.patches {
            let origin_cell = [
                (patch.origin.x / plan.brick_size).round() as i64,
                (patch.origin.y / plan.brick_size).round() as i64,
                (patch.origin.z / plan.brick_size).round() as i64,
            ];
            let state = DetailPatchState {
                origin_cell,
                dims: patch.dims,
                map_offset: map.len(),
            };
            let tile = [
                origin_cell[0].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                origin_cell[1].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                origin_cell[2].div_euclid(i64::from(DETAIL_TILE_CELLS)),
            ];
            for &local in &patch.cells {
                map.push(if local == EMPTY_SLOT {
                    EMPTY_SLOT
                } else {
                    base[local as usize]
                });
            }
            tiles.entry(tile).or_default().push(patches.len());
            patches.push(state);
        }
        // A patch can start inside a tile; also index every tile it spans.
        for (index, patch) in patches.iter().enumerate() {
            let lo = [
                patch.origin_cell[0].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                patch.origin_cell[1].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                patch.origin_cell[2].div_euclid(i64::from(DETAIL_TILE_CELLS)),
            ];
            let hi = [
                (patch.origin_cell[0] + patch.dims[0] as i64 - 1)
                    .div_euclid(i64::from(DETAIL_TILE_CELLS)),
                (patch.origin_cell[1] + patch.dims[1] as i64 - 1)
                    .div_euclid(i64::from(DETAIL_TILE_CELLS)),
                (patch.origin_cell[2] + patch.dims[2] as i64 - 1)
                    .div_euclid(i64::from(DETAIL_TILE_CELLS)),
            ];
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let entry = tiles.entry([x, y, z]).or_default();
                        if !entry.contains(&index) {
                            entry.push(index);
                        }
                    }
                }
            }
        }
        let mut initial = Vec::new();
        for batch in &plan.batches {
            let origin = batch.domain.origin();
            let tile = [
                (origin.x / tile_side).round() as i64,
                (origin.y / tile_side).round() as i64,
                (origin.z / tile_side).round() as i64,
            ];
            for &(cell, local) in &batch.cells {
                initial.push((tile, cell, base[local as usize]));
            }
        }
        let mut unique = BTreeMap::<[i64; 3], usize>::new();
        for (patch_index, patch) in patches.iter().enumerate() {
            let _ = patch_index;
            for z in 0..patch.dims[2] as i64 {
                for y in 0..patch.dims[1] as i64 {
                    for x in 0..patch.dims[0] as i64 {
                        let world = [
                            patch.origin_cell[0] + x,
                            patch.origin_cell[1] + y,
                            patch.origin_cell[2] + z,
                        ];
                        if let Some(entry) = patch.entry(world) {
                            unique.entry(world).or_insert(entry);
                        }
                    }
                }
            }
        }
        Ok(Self {
            brick_size: plan.brick_size,
            tile_side,
            patches,
            tiles,
            map,
            slots: plan.slots,
            initial,
            slot_bounds: HashMap::new(),
            cells: unique.into_iter().collect(),
        })
    }

    pub fn brick_size(&self) -> f64 {
        self.brick_size
    }

    pub fn tile_side(&self) -> f64 {
        self.tile_side
    }

    pub fn patch_count(&self) -> usize {
        self.patches.len()
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn map(&self) -> &[u32] {
        &self.map
    }

    pub fn map_len(&self) -> usize {
        self.map.len()
    }

    pub fn patch_layout(&self) -> &[DetailPatchState] {
        &self.patches
    }

    /// Startup bake jobs, one per distinct fine brick.
    pub fn startup_jobs(
        &self,
        list: &EditList,
        index: &EditIndex,
        revision: u64,
        lipschitz: f64,
    ) -> Result<Vec<DetailBakeJob>, String> {
        let mut jobs = Vec::with_capacity(self.initial.len());
        for &(tile, cell, slot) in &self.initial {
            let domain = self.tile_domain(tile)?;
            let active = active_edits_with(list, index, &domain, cell, ActivePolicy::Interval);
            let bounds = field_bounds(list, &active, &domain.brick_aabb(cell), lipschitz);
            jobs.push(DetailBakeJob {
                tile,
                cell,
                slot,
                active,
                revision,
                bounds,
            });
        }
        Ok(jobs)
    }

    /// Record the intervals of baked fine slots so later revisions can prove a
    /// retained cell unchanged outside the edit's influence box.
    pub fn record_bounds(&mut self, jobs: &[DetailBakeJob]) {
        for job in jobs {
            self.slot_bounds.insert(job.slot, job.bounds);
        }
    }

    /// Baked fine slots and their retained intervals, for tests and diagnostics.
    pub fn tracked_bounds(&self) -> usize {
        self.slot_bounds.len()
    }

    /// Add one world cell to the per-tile dirty set.
    fn mark_world(world: [i64; 3], cells: &mut BTreeMap<[i64; 3], BTreeSet<u32>>) {
        let tile = [
            world[0].div_euclid(i64::from(DETAIL_TILE_CELLS)),
            world[1].div_euclid(i64::from(DETAIL_TILE_CELLS)),
            world[2].div_euclid(i64::from(DETAIL_TILE_CELLS)),
        ];
        let local = [
            world[0] - tile[0] * i64::from(DETAIL_TILE_CELLS),
            world[1] - tile[1] * i64::from(DETAIL_TILE_CELLS),
            world[2] - tile[2] * i64::from(DETAIL_TILE_CELLS),
        ];
        let cell = local[0] as u32
            + DETAIL_TILE_CELLS * (local[1] as u32 + DETAIL_TILE_CELLS * local[2] as u32);
        cells.entry(tile).or_default().insert(cell);
    }

    /// Resolve which patch entries an edit revision changes, bake each changed
    /// world cell once, and stage every alias update.
    ///
    /// A conservative scope invalidates every patch cell. A local or batch
    /// scope seeds from the changes' old/new influence boxes and then proves
    /// every other resident fine cell unchanged with the same interval
    /// dominance the clipmap levels use: a union operand farther than the
    /// stored maximum cannot be the minimum, and a subtraction operand below
    /// the stored minimum cannot be the maximum. Cells without a recorded
    /// interval are conservatively rebound.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_changes(
        &self,
        scene: &Node,
        list: &EditList,
        index: &EditIndex,
        changes: &[EditChange],
        scope: RevisionScope,
        lipschitz: f64,
        revision: u64,
        allocator: &mut SlotAllocator,
    ) -> Result<PendingDetail, String> {
        let next_map = self.map.clone();
        let mut cells: BTreeMap<[i64; 3], BTreeSet<u32>> = BTreeMap::new();
        if scope == RevisionScope::Unchanged {
            return Ok(PendingDetail {
                map: next_map,
                ..Default::default()
            });
        }
        let homogeneous_hard =
            !changes.is_empty() && changes.iter().all(|change| change.op.blend() == 0.0);
        let conservative = scope == RevisionScope::Conservative || !homogeneous_hard;

        if conservative {
            for patch in &self.patches {
                for z in 0..patch.dims[2] {
                    for y in 0..patch.dims[1] {
                        for x in 0..patch.dims[0] {
                            let world = [
                                patch.origin_cell[0] + x as i64,
                                patch.origin_cell[1] + y as i64,
                                patch.origin_cell[2] + z as i64,
                            ];
                            let tile = [
                                world[0].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                                world[1].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                                world[2].div_euclid(i64::from(DETAIL_TILE_CELLS)),
                            ];
                            let local = [
                                world[0] - tile[0] * i64::from(DETAIL_TILE_CELLS),
                                world[1] - tile[1] * i64::from(DETAIL_TILE_CELLS),
                                world[2] - tile[2] * i64::from(DETAIL_TILE_CELLS),
                            ];
                            let cell = local[0] as u32
                                + DETAIL_TILE_CELLS
                                    * (local[1] as u32 + DETAIL_TILE_CELLS * local[2] as u32);
                            cells.entry(tile).or_default().insert(cell);
                        }
                    }
                }
            }
        } else {
            let influences: Vec<Aabb> = changes
                .iter()
                .flat_map(|change| change.old_aabb.into_iter().chain(change.new_aabb))
                .collect();
            if influences.is_empty() {
                return Ok(PendingDetail {
                    map: next_map,
                    ..Default::default()
                });
            }
            let lo = influences
                .iter()
                .fold(Vec3::splat(f64::INFINITY), |acc, b| acc.min(b.min));
            let hi = influences
                .iter()
                .fold(Vec3::splat(f64::NEG_INFINITY), |acc, b| acc.max(b.max));
            let tile_lo = (lo / self.tile_side).floor().as_i64vec3().to_array();
            let tile_hi = (hi / self.tile_side).floor().as_i64vec3().to_array();
            for z in tile_lo[2]..=tile_hi[2] {
                for y in tile_lo[1]..=tile_hi[1] {
                    for x in tile_lo[0]..=tile_hi[0] {
                        let tile = [x, y, z];
                        if !self.tiles.contains_key(&tile) {
                            continue;
                        }
                        let domain = self.tile_domain(tile)?;
                        let projected = project_dirty_regions(&domain, &influences)
                            .map_err(|error| error.to_string())?;
                        for region in projected {
                            for cz in region.min[2]..=region.max[2] {
                                for cy in region.min[1]..=region.max[1] {
                                    for cx in region.min[0]..=region.max[0] {
                                        let cell =
                                            cx + DETAIL_TILE_CELLS * (cy + DETAIL_TILE_CELLS * cz);
                                        cells.entry(tile).or_default().insert(cell);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if !conservative {
            let influences: Vec<Aabb> = changes
                .iter()
                .flat_map(|change| change.old_aabb.into_iter().chain(change.new_aabb))
                .collect();
            let subtract = changes
                .first()
                .is_some_and(|change| change.op.is_subtract());
            for &(world, entry) in &self.cells {
                let slot = next_map[entry];
                let origin =
                    Vec3::new(world[0] as f64, world[1] as f64, world[2] as f64) * self.brick_size;
                let brick = Aabb::new(origin, origin + Vec3::splat(self.brick_size));
                let distance = influences
                    .iter()
                    .map(|influence| brick.distance_to(influence))
                    .fold(f64::INFINITY, f64::min);
                let clean = if slot == EMPTY_SLOT {
                    // A positive-distance hard operand cannot create or remove
                    // a surface in a brick that had none.
                    distance > 0.0
                } else {
                    match self.slot_bounds.get(&slot).copied() {
                        Some((lo, _)) if subtract => distance > -lo,
                        Some((_, hi)) => distance > hi,
                        None => false,
                    }
                };
                if !clean {
                    Self::mark_world(world, &mut cells);
                }
            }
        }

        // Drop cells that no patch covers; they belong to the coarse clipmap.
        for (tile, set) in &mut cells {
            let patches = match self.tiles.get(tile) {
                Some(patches) => patches,
                None => {
                    set.clear();
                    continue;
                }
            };
            set.retain(|cell| {
                let local = [
                    (cell % DETAIL_TILE_CELLS) as i64,
                    ((cell / DETAIL_TILE_CELLS) % DETAIL_TILE_CELLS) as i64,
                    (cell / (DETAIL_TILE_CELLS * DETAIL_TILE_CELLS)) as i64,
                ];
                let world = [
                    tile[0] * i64::from(DETAIL_TILE_CELLS) + local[0],
                    tile[1] * i64::from(DETAIL_TILE_CELLS) + local[1],
                    tile[2] * i64::from(DETAIL_TILE_CELLS) + local[2],
                ];
                patches
                    .iter()
                    .any(|&patch| self.patches[patch].contains(world).is_some())
            });
        }
        cells.retain(|_, set| !set.is_empty());

        let mut pending = PendingDetail {
            map: next_map,
            ..Default::default()
        };
        let mut planner = CellPlannerCache::new();
        for (tile, set) in cells {
            let domain = self.tile_domain(tile)?;
            let planner = planner.get(scene, domain)?;
            let min = [
                set.iter().map(|c| c % DETAIL_TILE_CELLS).min().unwrap_or(0),
                set.iter()
                    .map(|c| (c / DETAIL_TILE_CELLS) % DETAIL_TILE_CELLS)
                    .min()
                    .unwrap_or(0),
                set.iter()
                    .map(|c| c / (DETAIL_TILE_CELLS * DETAIL_TILE_CELLS))
                    .min()
                    .unwrap_or(0),
            ];
            let max = [
                set.iter().map(|c| c % DETAIL_TILE_CELLS).max().unwrap_or(0),
                set.iter()
                    .map(|c| (c / DETAIL_TILE_CELLS) % DETAIL_TILE_CELLS)
                    .max()
                    .unwrap_or(0),
                set.iter()
                    .map(|c| c / (DETAIL_TILE_CELLS * DETAIL_TILE_CELLS))
                    .max()
                    .unwrap_or(0),
            ];
            let occupied: BTreeSet<u32> = planner
                .occupied_in_box(min, max)
                .map_err(|error| error.to_string())?
                .into_iter()
                .filter(|cell| set.contains(cell))
                .collect();
            let needed = occupied.len();
            let slots = allocator
                .allocate_many(needed)
                .map_err(|error| format!("detail edit slots: {error}"))?;
            pending.allocations.extend_from_slice(&slots);
            let mut slot_for = HashMap::new();
            for (cell, slot) in occupied.iter().copied().zip(slots.iter().copied()) {
                slot_for.insert(cell, slot);
                let active = active_edits_with(list, index, &domain, cell, ActivePolicy::Interval);
                let bounds = field_bounds(list, &active, &domain.brick_aabb(cell), lipschitz);
                pending.bounds.push((slot, bounds));
                pending.jobs.push(DetailBakeJob {
                    tile,
                    cell,
                    slot,
                    active,
                    revision,
                    bounds,
                });
            }

            for &cell in &set {
                let local = [
                    (cell % DETAIL_TILE_CELLS) as i64,
                    ((cell / DETAIL_TILE_CELLS) % DETAIL_TILE_CELLS) as i64,
                    (cell / (DETAIL_TILE_CELLS * DETAIL_TILE_CELLS)) as i64,
                ];
                let world = [
                    tile[0] * i64::from(DETAIL_TILE_CELLS) + local[0],
                    tile[1] * i64::from(DETAIL_TILE_CELLS) + local[1],
                    tile[2] * i64::from(DETAIL_TILE_CELLS) + local[2],
                ];
                let new_slot = slot_for.get(&cell).copied().unwrap_or(EMPTY_SLOT);
                let patches = self.tiles.get(&tile).cloned().unwrap_or_default();
                for patch_index in patches {
                    let patch = &self.patches[patch_index];
                    let Some(local_index) = patch.contains(world) else {
                        continue;
                    };
                    let entry = patch.map_offset + local_index;
                    let old = pending.map[entry];
                    if old == new_slot {
                        continue;
                    }
                    if old != EMPTY_SLOT {
                        pending.leaving.push(old);
                    }
                    pending.map[entry] = new_slot;
                }
            }
        }
        pending.leaving.sort_unstable();
        pending.leaving.dedup();
        pending.deltas = self.diff(&pending.map);
        Ok(pending)
    }

    /// Apply a pending revision and return the map spans the GPU must upload.
    pub fn commit(&mut self, pending: PendingDetail) -> Vec<DetailDelta> {
        for slot in &pending.leaving {
            self.slot_bounds.remove(slot);
        }
        for (slot, bounds) in &pending.bounds {
            self.slot_bounds.insert(*slot, *bounds);
        }
        self.map = pending.map;
        pending.deltas
    }

    /// Retire every slot a failed transaction reserved.
    pub fn abort(&self, pending: PendingDetail, allocator: &mut SlotAllocator) -> usize {
        let mut reclaimed = 0;
        for slot in pending.allocations {
            if allocator.is_in_use(slot) && allocator.retire(slot).is_ok() {
                reclaimed += 1;
            }
        }
        reclaimed
    }

    fn diff(&self, next: &[u32]) -> Vec<DetailDelta> {
        let mut deltas = Vec::new();
        for patch in &self.patches {
            let start = patch.map_offset;
            let end =
                start + patch.dims[0] as usize * patch.dims[1] as usize * patch.dims[2] as usize;
            let mut first = None;
            let mut last = 0usize;
            for (index, (&a, &b)) in self.map[start..end]
                .iter()
                .zip(&next[start..end])
                .enumerate()
            {
                if a != b {
                    first.get_or_insert(index);
                    last = index;
                }
            }
            if let Some(first) = first {
                let offset = start + first;
                let count = last - first + 1;
                deltas.push(DetailDelta {
                    map_offset: offset,
                    cells: next[offset..offset + count].to_vec(),
                });
            }
        }
        deltas
    }

    fn tile_domain(&self, tile: [i64; 3]) -> Result<BrickmapDomain, String> {
        BrickmapDomain::new(
            Vec3::new(tile[0] as f64, tile[1] as f64, tile[2] as f64) * self.tile_side,
            DETAIL_TILE_CELLS,
            self.brick_size,
        )
        .map_err(|error| error.to_string())
    }
}

/// One planner re-seated per tile, so a revision lowers its scene once.
struct CellPlannerCache {
    planner: Option<crate::brickmap::CellPlanner>,
}

impl CellPlannerCache {
    fn new() -> Self {
        Self { planner: None }
    }

    fn get(
        &mut self,
        scene: &Node,
        domain: BrickmapDomain,
    ) -> Result<&mut crate::brickmap::CellPlanner, String> {
        match &mut self.planner {
            Some(planner) => planner.reseat(domain).map_err(|error| error.to_string())?,
            None => {
                self.planner = Some(
                    crate::brickmap::CellPlanner::new(scene, domain)
                        .map_err(|error| error.to_string())?,
                )
            }
        }
        Ok(self.planner.as_mut().expect("planner installed"))
    }
}
