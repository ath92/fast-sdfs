//! Camera-following clipmap streaming (Phase 7).
//!
//! A [`ClipmapStream`] owns the *published* clipmap and a single in-flight
//! recenter. A recenter is atomic: the renderer keeps tracing the published
//! origins and pointer grids until every brick that entered the new windows has
//! been planned and baked. That is what lets a move drop or add edge bricks
//! without ever exposing a hole.
//!
//! Bricks are identified by their **world lattice coordinate** (brick index on
//! their level's own lattice), not by a window-local cell. A recenter shifts
//! the window but leaves a reused brick on the same atlas slot and the same
//! world AABB; only its cell index changes. Slots come from the shared
//! [`SlotAllocator`], so a brick that leaves a window is retired rather than
//! silently overwritten while a frame can still reference it.
//!
//! The stream is deliberately GPU-free: planning, ownership, retirement, and
//! budget accounting are unit-testable against [`ClipmapPlan`] and the planner
//! without an adapter.

use std::collections::{BTreeMap, BTreeSet};

use crate::atlas::SlotAllocator;
use crate::bake::{ActivePolicy, active_edits_with};
use crate::brickmap::{BRICK_GRID, CellPlanner, EMPTY_SLOT};
use crate::clipmap::{Clipmap, ClipmapError, ClipmapLevel, ClipmapPlan};
use crate::edit::EditList;
use crate::edit_index::EditIndex;
use crate::math::Vec3;
use crate::scene::Node;

/// A brick index on its level's world lattice. `i64` keeps the coordinate
/// meaningful well outside the ±2 km world.
pub type BrickLattice = [i64; 3];

/// The camera used to order edge work. Priority is coarse-to-fine by level,
/// then in-frustum before offscreen, then nearest first.
#[derive(Clone, Copy, Debug)]
pub struct StreamView {
    pub eye: Vec3,
    pub forward: Vec3,
    pub fov_y: f64,
    pub aspect: f64,
}

impl StreamView {
    pub fn new(eye: Vec3, forward: Vec3, fov_y: f64, aspect: f64) -> Self {
        Self {
            eye,
            forward: forward.normalize_or_zero(),
            fov_y,
            aspect: aspect.max(0.01),
        }
    }
}

/// Orthonormal basis and half-angle tangents for the frustum test.
#[derive(Clone, Copy, Debug)]
struct Frustum {
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    tan_x: f64,
    tan_y: f64,
}

impl Frustum {
    fn new(view: StreamView) -> Self {
        let forward = view.forward.normalize_or_zero();
        let right = forward.cross(Vec3::Y);
        let right = if right.length() < 1e-9 {
            Vec3::X
        } else {
            right.normalize()
        };
        let up = right.cross(forward).normalize_or_zero();
        let tan_y = (view.fov_y * 0.5).tan().max(0.01);
        Self {
            eye: view.eye,
            forward,
            right,
            up,
            tan_x: tan_y * view.aspect,
            tan_y,
        }
    }

    /// Conservative sphere/frustum test; `radius` covers the brick's corners.
    fn contains(&self, centre: Vec3, radius: f64) -> bool {
        let to = centre - self.eye;
        let depth = to.dot(self.forward);
        if depth + radius <= 0.0 {
            return false;
        }
        let x = to.dot(self.right).abs();
        let y = to.dot(self.up).abs();
        x <= depth * self.tan_x + radius && y <= depth * self.tan_y + radius
    }
}

/// One brick that still needs planning or baking for the in-flight recenter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamJob {
    pub level: u32,
    /// Window-local cell at the time the job was planned.
    pub cell: u32,
    /// Global atlas slot assigned to this brick.
    pub slot: u32,
    /// Active edit ids in authoring order.
    pub active: Vec<u32>,
}

impl StreamJob {
    pub fn active_count(&self) -> usize {
        self.active.len()
    }
}

/// Counters for the HUD and perf JSON.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamStats {
    /// Recenters that moved at least one level.
    pub updates: u64,
    /// Level origins moved by those recenters, summed.
    pub level_moves: u64,
    /// Bricks reused from the published window, summed.
    pub reused: u64,
    /// New edge bricks planned, summed.
    pub edge: u64,
    /// Edge bricks that turned out empty and therefore got no slot.
    pub empty: u64,
    /// Bricks baked (edge bricks with a surface).
    pub baked: u64,
    /// Bricks retired because they left the window or lost ring ownership.
    pub retired: u64,
    /// Recenters refused because the entering band was over `max_edge`.
    pub skipped: u64,
    /// Oversized recenters started after a run of skips, to catch up.
    pub forced: u64,
}

/// What a started recenter changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecenterStats {
    pub level_moves: u32,
    pub reused: u64,
    pub edge: u64,
}

/// What a publish changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PublishStats {
    /// Levels whose pointer grid must be re-uploaded.
    pub dirty_levels: Vec<u32>,
    pub retired: u64,
}

impl PublishStats {
    pub fn dirty_count(&self) -> usize {
        self.dirty_levels.len()
    }
}

struct LevelState {
    /// Published window origin on this level's brick lattice.
    published_origin: BrickLattice,
    /// Published cell -> global slot.
    published_cells: Vec<u32>,
    /// Bricks resident in the current (published or in-flight) window, keyed by
    /// world lattice coordinate. A brick keeps its slot across recenters.
    resident: BTreeMap<BrickLattice, u32>,
}

struct PendingLevel {
    /// Window origin of the in-flight recenter.
    origin: BrickLattice,
    /// Next cell -> global slot. `None` when this level's window and ring
    /// ownership are unchanged, in which case the published grid stays valid.
    cells: Option<Vec<u32>>,
    /// Edge bricks still to plan, keyed by world lattice coordinate.
    pending: BTreeSet<BrickLattice>,
}

struct PendingUpdate {
    /// The clipmap the stream is moving to. The renderer does not use it until
    /// [`ClipmapStream::publish`].
    clipmap: Clipmap,
    levels: Vec<PendingLevel>,
}

/// A clipmap with an atomic, budgeted recenter.
pub struct ClipmapStream {
    published: Clipmap,
    levels: Vec<LevelState>,
    pending: Option<PendingUpdate>,
    /// One interned planner per level, rebuilt only when that level's window
    /// moves. Edge planning then costs one octant path per brick, not one scene
    /// lowering per frame.
    planners: Vec<Option<CellPlanner>>,
    allocator: SlotAllocator,
    /// Largest entering band a recenter may plan. A faster camera keeps the
    /// published stack instead of starting an update that cannot finish.
    max_edge: usize,
    /// Consecutive skipped recenters after which one oversized catch-up update
    /// is allowed; without it a fast camera can stay skipped forever. Half a
    /// second at 60 fps is short enough to feel responsive.
    force_after_skips: u64,
    /// Largest focus move one recenter may chase. A fast camera then publishes
    /// several small windows instead of one multi-second window.
    max_focus_step: f64,
    skipped_run: u64,
    stats: StreamStats,
}

impl ClipmapStream {
    /// Adopt a freshly planned stack.
    ///
    /// The plan's dense slots become the resident set; the pool starts after
    /// them, and every later brick is allocated from the remaining capacity.
    /// This keeps the proven full build as the initial state instead of paying
    /// a second, subtly different planner at startup.
    pub fn from_plan(plan: &ClipmapPlan, atlas_capacity: usize) -> Result<Self, ClipmapError> {
        if plan.total_slots > atlas_capacity {
            return Err(ClipmapError::AtlasCapacity {
                needed: plan.total_slots,
                capacity: atlas_capacity,
            });
        }
        let mut allocator = SlotAllocator::new(atlas_capacity);
        allocator
            .allocate_many(plan.total_slots)
            .map_err(|_| ClipmapError::AtlasCapacity {
                needed: plan.total_slots,
                capacity: atlas_capacity,
            })?;

        let grid = plan
            .clipmap
            .level(0)
            .map(ClipmapLevel::grid)
            .unwrap_or(BRICK_GRID) as usize;
        let cells_per_level = grid.pow(3);
        let mut levels = Vec::with_capacity(plan.levels.len());
        for (index, level_plan) in plan.levels.iter().enumerate() {
            let level = plan
                .clipmap
                .level(index as u32)
                .ok_or(ClipmapError::InvalidConfig(
                    "plan has more levels than its clipmap",
                ))?;
            let mut cells = vec![EMPTY_SLOT; cells_per_level];
            let mut resident = BTreeMap::new();
            let base = plan.slot_base[index];
            for (cell, &local) in level_plan.cells.iter().enumerate() {
                if local == EMPTY_SLOT {
                    continue;
                }
                let slot = base + local;
                cells[cell] = slot;
                resident.insert(cell_lattice(level, cell as u32), slot);
            }
            levels.push(LevelState {
                published_origin: origin_lattice(level),
                published_cells: cells,
                resident,
            });
        }

        Ok(Self {
            published: plan.clipmap.clone(),
            planners: (0..levels.len()).map(|_| None).collect(),
            levels,
            pending: None,
            allocator,
            max_edge: 60_000,
            force_after_skips: 30,
            max_focus_step: 2.0,
            skipped_run: 0,
            stats: StreamStats::default(),
        })
    }

    pub fn clipmap(&self) -> &Clipmap {
        &self.published
    }

    /// The clipmap the in-flight recenter is moving to, if any. Edge bake jobs
    /// use its origins; the tracer keeps using [`Self::clipmap`] until publish.
    pub fn pending_clipmap(&self) -> Option<&Clipmap> {
        self.pending.as_ref().map(|update| &update.clipmap)
    }

    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    pub fn published_cells(&self, level: usize) -> Option<&[u32]> {
        self.levels
            .get(level)
            .map(|state| state.published_cells.as_slice())
    }

    pub fn published_origin(&self, level: usize) -> Option<BrickLattice> {
        self.levels.get(level).map(|state| state.published_origin)
    }

    pub fn resident_count(&self, level: usize) -> usize {
        self.levels
            .get(level)
            .map(|state| state.resident.len())
            .unwrap_or(0)
    }

    pub fn resident_total(&self) -> usize {
        self.levels.iter().map(|state| state.resident.len()).sum()
    }

    pub fn stats(&self) -> StreamStats {
        self.stats
    }

    pub fn atlas_in_use(&self) -> usize {
        self.allocator.in_use()
    }

    pub fn atlas_capacity(&self) -> usize {
        self.allocator.capacity()
    }

    /// True while a recenter is in flight. The published map stays visible.
    pub fn has_pending_update(&self) -> bool {
        self.pending.is_some()
    }

    /// Edge bricks still waiting for planning or baking.
    pub fn pending_bricks(&self) -> usize {
        self.pending
            .as_ref()
            .map(|update| update.levels.iter().map(|level| level.pending.len()).sum())
            .unwrap_or(0)
    }

    /// Hysteresis: start a new recenter only after the focus has moved this far
    /// from the published focus. One fine brick is enough to make a whole-brick
    /// shift worth its edge band, and it stops a jittering camera from
    /// restarting the same recenter every frame.
    /// Override the entering-band cap (mostly for tests and tuning).
    pub fn with_max_edge(mut self, max_edge: usize) -> Self {
        self.max_edge = max_edge.max(1);
        self
    }

    /// Change the entering-band cap while a renderer is live.
    pub fn set_max_edge(&mut self, max_edge: usize) {
        self.max_edge = max_edge.max(1);
    }

    /// Consecutive skips before one oversized catch-up update.
    pub fn set_force_after_skips(&mut self, skips: u64) {
        self.force_after_skips = skips.max(1);
    }

    /// Largest focus move one recenter may chase, in metres.
    pub fn set_max_focus_step(&mut self, step: f64) {
        self.max_focus_step = step.max(0.05);
    }

    /// Builder form of [`Self::set_max_focus_step`].
    pub fn with_max_focus_step(mut self, step: f64) -> Self {
        self.set_max_focus_step(step);
        self
    }

    pub fn max_edge(&self) -> usize {
        self.max_edge
    }

    pub fn recenter_threshold(&self) -> f64 {
        self.published
            .level(0)
            .map(ClipmapLevel::brick_size)
            .unwrap_or(0.25)
    }

    /// Start a recenter if the focus moved far enough and no update is already
    /// in flight. Returns the work the update will need.
    pub fn maybe_recenter(&mut self, focus: Vec3) -> Option<RecenterStats> {
        if self.pending.is_some() {
            return None;
        }
        if (focus - self.published.focus()).length() < self.recenter_threshold() {
            return None;
        }
        // Chase in bounded steps. A stale camera that is a kilometre behind
        // would otherwise start a multi-second atomic update; several small
        // windows publish progressively instead.
        let delta = focus - self.published.focus();
        let target = if delta.length() > self.max_focus_step {
            self.published.focus() + delta * (self.max_focus_step / delta.length())
        } else {
            focus
        };
        let mut next = self.published.clone();
        if !next.recenter(target) {
            // The snap did not move a level. Keep the published focus: moving it
            // without re-uploading the level descriptors would desynchronise the
            // tracer's focus-relative coordinates.
            return None;
        }

        let grid = self.published.level(0)?.grid() as usize;
        let cells_per_level = grid.pow(3);

        // A fast flight can make the entering band larger than the whole stack.
        // Cap it: the published stack keeps covering the view with coarser
        // levels until the camera slows, instead of spending a frame rebuilding
        // windows that will be stale before they publish.
        let mut estimate = 0usize;
        for index in 0..self.levels.len() {
            let level = next.level(index as u32)?;
            let delta = [
                origin_lattice(level)[0] - self.levels[index].published_origin[0],
                origin_lattice(level)[1] - self.levels[index].published_origin[1],
                origin_lattice(level)[2] - self.levels[index].published_origin[2],
            ];
            let overlap = delta
                .iter()
                .map(|d| (grid as i64 - d.unsigned_abs().min(grid as u64) as i64).max(0) as usize)
                .product::<usize>();
            estimate += cells_per_level - overlap;
        }
        if estimate > self.max_edge {
            self.stats.skipped += 1;
            self.skipped_run += 1;
            if self.skipped_run < self.force_after_skips {
                return None;
            }
            // A long skip run means the camera has left the published window
            // behind. Allow one oversized update rather than staying stuck.
            self.stats.forced += 1;
            self.skipped_run = 0;
        }

        let mut levels = Vec::with_capacity(self.levels.len());
        let mut stats = RecenterStats::default();

        for index in 0..self.levels.len() {
            let level = next.level(index as u32)?;
            let origin = origin_lattice(level);
            let state = &self.levels[index];
            let moved = origin != state.published_origin;
            // Ownership of level `index` also changes when the next finer level
            // moves, because ring coverage subtracts that level's cube.
            let finer_moved = index > 0
                && next.level(index as u32 - 1).is_some_and(|finer| {
                    origin_lattice(finer) != self.levels[index - 1].published_origin
                });

            if !moved && !finer_moved {
                stats.reused += state.resident.len() as u64;
                levels.push(PendingLevel {
                    origin,
                    cells: None,
                    pending: BTreeSet::new(),
                });
                continue;
            }

            if moved {
                stats.level_moves += 1;
            }

            let unowned = unowned_box(level, index, &next);
            let old_origin = state.published_origin;
            let old_unowned =
                unowned_box(self.published.level(index as u32)?, index, &self.published);

            // Reuse every brick whose lattice coordinate is still in the new
            // window and still owned by this level. A brick that left either
            // stays resident until publish because the published grid can still
            // reference it.
            let mut cells = vec![EMPTY_SLOT; cells_per_level];
            let mut pending = BTreeSet::new();
            for (&lattice, &slot) in &state.resident {
                let [x, y, z] = offset_in_window(lattice, origin);
                if in_unowned_box([x, y, z], unowned) {
                    continue;
                }
                if let Some(cell) = cell_in_window(lattice, origin, grid) {
                    cells[cell as usize] = slot;
                }
            }

            // The entering band is the new window minus the overlap with the
            // published one. Only those cells (plus ownership changes) need a
            // plan; every vacant overlap cell is already known to be empty.
            let delta = [
                origin[0] - old_origin[0],
                origin[1] - old_origin[1],
                origin[2] - old_origin[2],
            ];
            for_each_entering(grid, delta, |x, y, z| {
                if in_unowned_box([x as i64, y as i64, z as i64], unowned) {
                    return;
                }
                let lattice = lattice_in_window([x as i64, y as i64, z as i64], origin);
                pending.insert(lattice);
            });

            // A moving finer cube changes which shell cells this level owns.
            // Only the symmetric difference of the two unowned boxes can change
            // state, so scan their union rather than the whole window.
            if finer_moved {
                for_each_ownership_change(grid, delta, old_unowned, unowned, |x, y, z| {
                    let new_owned = !in_unowned_box([x as i64, y as i64, z as i64], unowned);
                    if !new_owned {
                        return;
                    }
                    let lattice = lattice_in_window([x as i64, y as i64, z as i64], origin);
                    if !state.resident.contains_key(&lattice) {
                        pending.insert(lattice);
                    }
                });
            }

            stats.reused += cells.iter().filter(|slot| **slot != EMPTY_SLOT).count() as u64;
            stats.edge += pending.len() as u64;
            levels.push(PendingLevel {
                origin,
                cells: Some(cells),
                pending,
            });
        }

        self.skipped_run = 0;
        self.stats.updates += 1;
        self.stats.level_moves += u64::from(stats.level_moves);
        self.stats.reused += stats.reused;
        self.stats.edge += stats.edge;
        self.pending = Some(PendingUpdate {
            clipmap: next,
            levels,
        });
        Some(stats)
    }

    /// Plan and return at most `budget` edge bricks, finest level first and
    /// front-facing before behind-camera work.
    ///
    /// Occupied bricks are added to the resident set and get a slot; empty
    /// bricks never allocate one. The returned jobs are ready for the GPU bake;
    /// callers must bake them before calling [`Self::publish`].
    pub fn plan_pending(
        &mut self,
        scene: &Node,
        list: &EditList,
        index: &EditIndex,
        view: StreamView,
        budget: usize,
    ) -> Result<Vec<StreamJob>, ClipmapError> {
        if budget == 0 {
            return Ok(Vec::new());
        }
        let Some(update) = self.pending.as_mut() else {
            return Ok(Vec::new());
        };

        // Take a bounded sample from each level, finest first, and sort only
        // that sample. A fast flight can leave >100k edge bricks queued; sorting
        // all of them every frame is the difference between a frame budget and
        // a stall. Unchosen bricks stay queued for the next call.
        let frustum = Frustum::new(view);
        let mut candidates: Vec<(u32, BrickLattice)> = Vec::with_capacity(budget);
        for (level_index, level) in update.levels.iter().enumerate() {
            let remaining = budget.saturating_sub(candidates.len());
            if remaining == 0 {
                break;
            }
            let sample = level.pending.len().min(remaining.saturating_mul(4));
            let mut scored: Vec<(bool, f64, BrickLattice)> = level
                .pending
                .iter()
                .take(sample)
                .map(|&lattice| {
                    let (_, offscreen, distance) =
                        priority_key(&update.clipmap, level_index as u32, lattice, frustum);
                    (offscreen, distance, lattice)
                })
                .collect();
            scored.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            for (_, _, lattice) in scored.into_iter().take(remaining) {
                candidates.push((level_index as u32, lattice));
            }
        }
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        // Group the chosen bricks by level so each level pays one descent setup.
        let mut by_level: BTreeMap<u32, Vec<BrickLattice>> = BTreeMap::new();
        for (level, lattice) in candidates {
            by_level.entry(level).or_default().push(lattice);
        }

        let mut jobs = Vec::new();
        for (level_index, lattices) in by_level {
            let level = update
                .clipmap
                .level(level_index)
                .ok_or(ClipmapError::InvalidConfig("bad level index"))?;
            let domain = level.domain()?;
            let pending_origin = update.levels[level_index as usize].origin;
            let planner_slot = &mut self.planners[level_index as usize];
            let stale = match planner_slot {
                Some(planner) => planner.domain() != domain,
                None => true,
            };
            if stale {
                *planner_slot = Some(CellPlanner::new(scene, domain)?);
            }
            for chunk in lattices.chunks(512) {
                let mut cells = Vec::with_capacity(chunk.len());
                for &lattice in chunk {
                    let [x, y, z] = offset_in_window(lattice, pending_origin);
                    cells
                        .push((x + i64::from(BRICK_GRID) * (y + i64::from(BRICK_GRID) * z)) as u32);
                }
                let occupied = planner_slot
                    .as_mut()
                    .expect("planner was just installed")
                    .occupied(&cells)?;

                for (position, (lattice, cell)) in chunk.iter().zip(&cells).enumerate() {
                    update.levels[level_index as usize].pending.remove(lattice);
                    if !occupied[position] {
                        self.stats.empty += 1;
                        continue;
                    }
                    let slot = self
                        .allocator
                        .allocate()
                        .ok_or(ClipmapError::AtlasCapacity {
                            needed: self.allocator.in_use() + 1,
                            capacity: self.allocator.capacity(),
                        })?;
                    if let Some(next_cells) = update.levels[level_index as usize].cells.as_mut() {
                        next_cells[*cell as usize] = slot;
                    }
                    self.levels[level_index as usize]
                        .resident
                        .insert(*lattice, slot);
                    let active =
                        active_edits_with(list, index, &domain, *cell, ActivePolicy::Interval);
                    self.stats.baked += 1;
                    jobs.push(StreamJob {
                        level: level_index,
                        cell: *cell,
                        slot,
                        active,
                    });
                }
            }
        }
        Ok(jobs)
    }

    /// True when every edge brick of the in-flight recenter has been baked.
    pub fn ready_to_publish(&self) -> bool {
        self.pending
            .as_ref()
            .is_some_and(|update| update.levels.iter().all(|level| level.pending.is_empty()))
    }

    /// Swap the in-flight window in and return the levels whose pointer grids
    /// the renderer must upload.
    ///
    /// Only call this after the edge bricks have been baked. Leaving bricks are
    /// retired here, after the new map replaces the old one; the allocator's
    /// two-epoch delay covers frames already in flight.
    pub fn publish(&mut self) -> Result<PublishStats, ClipmapError> {
        let Some(update) = self.pending.take() else {
            return Ok(PublishStats::default());
        };
        let PendingUpdate {
            clipmap: next_clipmap,
            levels: next_levels,
        } = update;
        let grid = self
            .published
            .level(0)
            .ok_or(ClipmapError::InvalidConfig("clipmap has no level 0"))?
            .grid() as usize;
        let mut stats = PublishStats::default();
        let mut dirty = Vec::new();
        let mut leaving = Vec::new();

        for (index, pending) in next_levels.into_iter().enumerate() {
            let state = &mut self.levels[index];
            let moved = state.published_origin != pending.origin;
            if let Some(next_cells) = pending.cells {
                // Resident bricks that the new grid does not reference left the
                // window (or lost ring ownership).
                let leaving_level: Vec<u32> = state
                    .resident
                    .iter()
                    .filter(|(lattice, slot)| {
                        let lattice = **lattice;
                        let slot = **slot;
                        cell_in_window(lattice, pending.origin, grid)
                            .is_none_or(|cell| next_cells[cell as usize] != slot)
                    })
                    .map(|(_, &slot)| slot)
                    .collect();
                if !leaving_level.is_empty() {
                    let leaving_set: std::collections::BTreeSet<u32> =
                        leaving_level.iter().copied().collect();
                    state.resident.retain(|_, slot| !leaving_set.contains(slot));
                    leaving.extend(leaving_level);
                }
                dirty.push(index as u32);
                state.published_cells = next_cells;
            } else if moved {
                // A level cannot move without a new grid.
                return Err(ClipmapError::InvalidConfig(
                    "a recentered level has no pointer grid",
                ));
            }
            state.published_origin = pending.origin;
        }

        for slot in leaving {
            self.allocator
                .retire(slot)
                .map_err(|_| ClipmapError::InvalidConfig("retired an unknown slot"))?;
            stats.retired += 1;
        }
        self.allocator.advance_epoch();
        self.stats.retired += stats.retired;
        self.published = next_clipmap;
        stats.dirty_levels = dirty;
        Ok(stats)
    }
}

/// Visit every cell of the new window that was not in the published window.
fn for_each_entering<F: FnMut(usize, usize, usize)>(grid: usize, delta: [i64; 3], mut visit: F) {
    let g = grid as i64;
    let lo = |d: i64| (-d).clamp(0, g) as usize;
    let hi = |d: i64| (g - d).clamp(0, g) as usize;
    let (xl, xh) = (lo(delta[0]), hi(delta[0]));
    let (yl, yh) = (lo(delta[1]), hi(delta[1]));
    let (zl, zh) = (lo(delta[2]), hi(delta[2]));
    // Cells outside the old window on x, then on y with x inside, then on z
    // with x and y inside. The three slabs do not overlap.
    for x in (0..xl).chain(xh..grid) {
        for y in 0..grid {
            for z in 0..grid {
                visit(x, y, z);
            }
        }
    }
    for x in xl..xh {
        for y in (0..yl).chain(yh..grid) {
            for z in 0..grid {
                visit(x, y, z);
            }
        }
    }
    for x in xl..xh {
        for y in yl..yh {
            for z in (0..zl).chain(zh..grid) {
                visit(x, y, z);
            }
        }
    }
}

/// Visit the overlap cells whose ring ownership differs between the published
/// and pending windows.
fn for_each_ownership_change<F: FnMut(usize, usize, usize)>(
    grid: usize,
    delta: [i64; 3],
    old: Option<([i64; 3], [i64; 3])>,
    new: Option<([i64; 3], [i64; 3])>,
    mut visit: F,
) {
    let g = grid as i64;
    let mut lo = [g; 3];
    let mut hi = [-1i64; 3];
    let mut add = |bounds: ([i64; 3], [i64; 3]), shift: [i64; 3]| {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(bounds.0[axis] - shift[axis]);
            hi[axis] = hi[axis].max(bounds.1[axis] - shift[axis]);
        }
    };
    if let Some(bounds) = old {
        add(bounds, delta);
    }
    if let Some(bounds) = new {
        add(bounds, [0, 0, 0]);
    }
    if hi[0] < lo[0] || hi[1] < lo[1] || hi[2] < lo[2] {
        return;
    }
    for z in lo[2].max(0)..=hi[2].min(g - 1) {
        for y in lo[1].max(0)..=hi[1].min(g - 1) {
            for x in lo[0].max(0)..=hi[0].min(g - 1) {
                // Entering cells are handled by `for_each_entering`; only the
                // overlap can change ownership without being re-planned.
                let old_cell = [x + delta[0], y + delta[1], z + delta[2]];
                if old_cell.iter().any(|value| *value < 0 || *value >= g) {
                    continue;
                }
                let old_owned = !in_unowned_box(old_cell, old);
                let new_owned = !in_unowned_box([x, y, z], new);
                if old_owned != new_owned {
                    visit(x as usize, y as usize, z as usize);
                }
            }
        }
    }
}

fn priority_key(
    clipmap: &Clipmap,
    level: u32,
    lattice: BrickLattice,
    frustum: Frustum,
) -> (u32, bool, f64) {
    let Some(level_desc) = clipmap.level(level) else {
        return (level, false, f64::INFINITY);
    };
    let size = level_desc.brick_size();
    let centre = Vec3::new(
        (lattice[0] as f64 + 0.5) * size,
        (lattice[1] as f64 + 0.5) * size,
        (lattice[2] as f64 + 0.5) * size,
    );
    let to = centre - frustum.eye;
    let distance = to.length();
    let radius = size * 0.866_025_403_784_438_6; // half the brick diagonal
    (level, !frustum.contains(centre, radius), distance)
}

fn origin_lattice(level: &ClipmapLevel) -> BrickLattice {
    let size = level.brick_size();
    let origin = level.origin();
    [
        (origin.x / size).round() as i64,
        (origin.y / size).round() as i64,
        (origin.z / size).round() as i64,
    ]
}

fn lattice_in_window(cell: BrickLattice, origin: BrickLattice) -> BrickLattice {
    [
        origin[0] + cell[0],
        origin[1] + cell[1],
        origin[2] + cell[2],
    ]
}

fn offset_in_window(lattice: BrickLattice, origin: BrickLattice) -> BrickLattice {
    [
        lattice[0] - origin[0],
        lattice[1] - origin[1],
        lattice[2] - origin[2],
    ]
}

fn cell_in_window(lattice: BrickLattice, origin: BrickLattice, grid: usize) -> Option<u32> {
    let [x, y, z] = offset_in_window(lattice, origin);
    let grid = grid as i64;
    if x < 0 || y < 0 || z < 0 || x >= grid || y >= grid || z >= grid {
        return None;
    }
    Some((x + grid * (y + grid * z)) as u32)
}

fn cell_lattice(level: &ClipmapLevel, cell: u32) -> BrickLattice {
    let grid = level.grid() as i64;
    let x = i64::from(cell) % grid;
    let y = (i64::from(cell) / grid) % grid;
    let z = i64::from(cell) / (grid * grid);
    let origin = origin_lattice(level);
    [origin[0] + x, origin[1] + y, origin[2] + z]
}

/// The inclusive cell box on `level` whose bricks are wholly inside the next
/// finer level's cube. Those bricks are not owned by this level under ring
/// coverage; every other cell is.
fn in_unowned_box(cell: BrickLattice, unowned: Option<([i64; 3], [i64; 3])>) -> bool {
    unowned.is_some_and(|([lx, ly, lz], [hx, hy, hz])| {
        cell[0] >= lx
            && cell[0] <= hx
            && cell[1] >= ly
            && cell[1] <= hy
            && cell[2] >= lz
            && cell[2] <= hz
    })
}

fn unowned_box(
    level: &ClipmapLevel,
    index: usize,
    clipmap: &Clipmap,
) -> Option<([i64; 3], [i64; 3])> {
    if index == 0 {
        return None;
    }
    let inner = clipmap.level(index as u32 - 1)?.aabb();
    let size = level.brick_size();
    let origin = level.origin();
    let axis = |min: f64, max: f64, origin: f64| {
        let lo = ((min - origin) / size - 1e-9).ceil() as i64;
        let hi = (((max - origin) / size) - 1.0 + 1e-9).floor() as i64;
        (lo, hi)
    };
    let (lx, hx) = axis(inner.min.x, inner.max.x, origin.x);
    let (ly, hy) = axis(inner.min.y, inner.max.y, origin.y);
    let (lz, hz) = axis(inner.min.z, inner.max.z, origin.z);
    if hx < lx || hy < ly || hz < lz {
        return None;
    }
    Some(([lx, ly, lz], [hx, hy, hz]))
}
