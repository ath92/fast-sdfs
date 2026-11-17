//! Camera-following clipmap streaming (Phase 7).
//!
//! A [`ClipmapStream`] owns the *published* clipmap and a single in-flight
//! recenter. A recenter is atomic: the renderer keeps tracing the published
//! origins and pointer grids until every brick that entered the new windows has
//! been planned and baked. That is what lets a move drop or add edge bricks
//! without ever exposing a hole.
//!
//! The window is a dense 64³ grid, so the stream stores it as one `Vec<u32>` per
//! level. A recenter is a strided copy: an old cell `c` becomes new cell
//! `c − delta`, and only the cells that fall outside the copy (the entering
//! slabs, plus ring-ownership changes) need planning. Planning those slabs is a
//! **box descent** over the scene octree, not a per-cell query, so empty space
//! is pruned in blocks instead of visited cell by cell.
//!
//! Bricks keep their atlas slot across a recenter; a brick that leaves the
//! window or loses ring ownership is retired through the shared
//! [`SlotAllocator`], whose two-epoch delay covers frames still in flight.
//!
//! The stream is deliberately GPU-free: planning, ownership, retirement, and
//! budget accounting are unit-testable against [`ClipmapPlan`] and the planner
//! without an adapter.

use crate::atlas::SlotAllocator;
use crate::bake::{ActivePolicy, active_edits_with};
use crate::brickmap::{BRICK_GRID, CellPlanner, EMPTY_SLOT};
use crate::clipmap::{Clipmap, ClipmapError, ClipmapLevel, ClipmapPlan, Coverage};
use crate::edit::EditList;
use crate::edit_index::EditIndex;
use crate::math::Vec3;
use crate::scene::Node;

/// A brick index on its level's world lattice. `i64` keeps the coordinate
/// meaningful well outside the ±2 km world.
pub type BrickLattice = [i64; 3];

/// The camera used to order edge work. Priority is fine-to-coarse by level,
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

    /// Conservative sphere/frustum test; `radius` covers the box's corners.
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

/// An inclusive box of window-local cells.
///
/// The entering band of a window shift is one to three thin slabs; ring
/// ownership can split a slab into up to six boxes. Keeping this explicit is
/// what lets planning stay a box descent instead of a cell list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CellBox {
    min: [u32; 3],
    max: [u32; 3],
}

impl CellBox {
    fn new(min: [u32; 3], max: [u32; 3]) -> Option<Self> {
        if min.iter().zip(max.iter()).any(|(lo, hi)| lo > hi) {
            return None;
        }
        Some(Self { min, max })
    }

    fn volume(&self) -> usize {
        (0..3)
            .map(|axis| (self.max[axis] - self.min[axis] + 1) as usize)
            .product()
    }

    fn centre(&self) -> Vec3 {
        Vec3::new(
            (f64::from(self.min[0]) + f64::from(self.max[0]) + 1.0) * 0.5,
            (f64::from(self.min[1]) + f64::from(self.max[1]) + 1.0) * 0.5,
            (f64::from(self.min[2]) + f64::from(self.max[2]) + 1.0) * 0.5,
        )
    }

    fn radius(&self) -> f64 {
        let half = Vec3::new(
            f64::from(self.max[0] - self.min[0] + 1) * 0.5,
            f64::from(self.max[1] - self.min[1] + 1) * 0.5,
            f64::from(self.max[2] - self.min[2] + 1) * 0.5,
        );
        half.length()
    }
}

struct LevelState {
    /// Published window origin on this level's brick lattice.
    published_origin: BrickLattice,
    /// Published cell -> global slot.
    published_cells: Vec<u32>,
    /// Cached count of non-empty cells in `published_cells`.
    published_count: usize,
}

struct PendingLevel {
    /// Window origin of the in-flight recenter.
    origin: BrickLattice,
    /// Next cell -> global slot. `None` when this level's window and ring
    /// ownership are unchanged, in which case the published grid stays valid.
    cells: Option<Vec<u32>>,
    /// Slots that left the window or lost ring ownership; retired at publish.
    leaving: Vec<u32>,
    /// Unplanned boxes of the new window, in window-local cell coordinates.
    /// They are disjoint and cover exactly the entering band plus ownership
    /// changes, so the sum of their volumes is the work left.
    boxes: Vec<CellBox>,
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
    /// One interned planner per level, re-seated to the new window on every
    /// recenter. The CSG arena is independent of the grid origin and the prune
    /// cache is world-keyed, so a move costs a box descent, not a scene
    /// lowering.
    planners: Vec<Option<CellPlanner>>,
    allocator: SlotAllocator,
    /// Largest entering band a recenter may plan. A faster camera keeps the
    /// published stack instead of starting an update that cannot finish.
    max_edge: usize,
    /// Consecutive skipped recenters after which one oversized catch-up update
    /// is allowed; without it a fast camera can stay skipped forever.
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
            let base = plan.slot_base[index];
            let mut count = 0usize;
            for (cell, &local) in level_plan.cells.iter().enumerate() {
                if local == EMPTY_SLOT {
                    continue;
                }
                cells[cell] = base + local;
                count += 1;
            }
            levels.push(LevelState {
                published_origin: origin_lattice(level),
                published_cells: cells,
                published_count: count,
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
            .map(|state| state.published_count)
            .unwrap_or(0)
    }

    pub fn resident_total(&self) -> usize {
        self.levels.iter().map(|state| state.published_count).sum()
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

    /// Edge cells still waiting for planning, summed over the pending boxes.
    pub fn pending_bricks(&self) -> usize {
        self.pending
            .as_ref()
            .map(|update| {
                update
                    .levels
                    .iter()
                    .flat_map(|level| &level.boxes)
                    .map(CellBox::volume)
                    .sum()
            })
            .unwrap_or(0)
    }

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
        let mut origins = Vec::with_capacity(self.levels.len());
        for index in 0..self.levels.len() {
            origins.push(origin_lattice(next.level(index as u32)?));
        }
        let deltas: Vec<BrickLattice> = (0..self.levels.len())
            .map(|index| {
                [
                    origins[index][0] - self.levels[index].published_origin[0],
                    origins[index][1] - self.levels[index].published_origin[1],
                    origins[index][2] - self.levels[index].published_origin[2],
                ]
            })
            .collect();

        // A fast flight can make the entering band larger than the whole stack.
        // Cap it: the published stack keeps covering the view with coarser
        // levels until the camera slows, instead of spending a frame rebuilding
        // windows that will be stale before they publish.
        let mut estimate = 0usize;
        for delta in &deltas {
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

        let ring = next.coverage() == Coverage::Ring;
        let mut levels = Vec::with_capacity(self.levels.len());
        let mut stats = RecenterStats::default();

        for index in 0..self.levels.len() {
            let level = next.level(index as u32)?;
            let origin = origins[index];
            let delta = deltas[index];
            let state = &self.levels[index];
            let moved = delta != [0, 0, 0];
            // Ownership of level `index` also changes when the next finer level
            // moves, because ring coverage subtracts that level's cube.
            let finer_moved = index > 0 && deltas[index - 1] != [0, 0, 0];

            if !moved && !finer_moved {
                stats.reused += state.published_count as u64;
                levels.push(PendingLevel {
                    origin,
                    cells: None,
                    leaving: Vec::new(),
                    boxes: Vec::new(),
                });
                continue;
            }

            if moved {
                stats.level_moves += 1;
            }

            let unowned = ring.then(|| unowned_box(level, index, &next)).flatten();
            let old_unowned = if ring {
                unowned_box(self.published.level(index as u32)?, index, &self.published)
            } else {
                None
            };

            // Reuse every brick whose world lattice is still in the new window
            // and still owned. This is the strided shift; anything that falls
            // outside is collected for retirement at publish.
            let mut cells = vec![EMPTY_SLOT; cells_per_level];
            let mut leaving = Vec::new();
            let mut reused = 0u64;
            let old_cells = &state.published_cells;
            let mut cell = 0usize;
            for z in 0..grid {
                for y in 0..grid {
                    for x in 0..grid {
                        let slot = old_cells[cell];
                        cell += 1;
                        if slot == EMPTY_SLOT {
                            continue;
                        }
                        let target = [
                            x as i64 - delta[0],
                            y as i64 - delta[1],
                            z as i64 - delta[2],
                        ];
                        if target
                            .iter()
                            .any(|value| *value < 0 || *value >= grid as i64)
                            || in_unowned_box(target, unowned)
                        {
                            leaving.push(slot);
                            continue;
                        }
                        let target = [target[0] as usize, target[1] as usize, target[2] as usize];
                        cells[grid_index(target[0], target[1], target[2], grid)] = slot;
                        reused += 1;
                    }
                }
            }

            // The entering band in the new window, minus whatever the finer
            // level owns. These boxes are outside the old window, so none of
            // their cells were copied above.
            let mut boxes = Vec::new();
            for slab in entering_boxes(delta, grid) {
                boxes.extend(subtract_box(
                    slab,
                    unowned.map(|b| clamp_box(b, grid)).flatten(),
                ));
            }

            // A moving finer cube changes which shell cells this level owns.
            // Only old-unowned minus new-unowned can become newly owned; the
            // reverse is already handled by the copy above.
            if finer_moved && ring {
                let old_shifted =
                    old_unowned.and_then(|bounds| shift_clamp_box(bounds, delta, grid));
                if let Some(old_shifted) = old_shifted {
                    let cut = unowned.and_then(|b| clamp_box(b, grid));
                    boxes.extend(subtract_box(old_shifted, cut));
                }
            }

            let edge: u64 = boxes.iter().map(|b| b.volume() as u64).sum();
            stats.reused += reused;
            stats.edge += edge;
            levels.push(PendingLevel {
                origin,
                cells: Some(cells),
                leaving,
                boxes,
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

    /// Plan at most `budget` edge cells, finest level first.
    ///
    /// Each level's pending work is a list of disjoint boxes. A box that is
    /// larger than the remaining budget is split; the rest goes back on the
    /// level's queue. The chosen piece is planned with one hierarchical box
    /// descent, so empty parts of the entering slab are pruned in blocks rather
    /// than visited as individual cells.
    ///
    /// Occupied cells get a slot and become bake jobs; empty cells consume
    /// budget but never allocate. The returned jobs are ready for the GPU bake;
    /// callers must bake them before [`Self::publish`].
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
        let frustum = Frustum::new(view);
        let Self {
            pending,
            planners,
            allocator,
            stats,
            ..
        } = self;
        let Some(update) = pending.as_mut() else {
            return Ok(Vec::new());
        };

        let mut remaining = budget;
        let mut jobs = Vec::new();
        for level_index in 0..update.levels.len() {
            if remaining == 0 {
                break;
            }
            if update.levels[level_index].boxes.is_empty() {
                continue;
            }
            let level = update
                .clipmap
                .level(level_index as u32)
                .ok_or(ClipmapError::InvalidConfig("bad level index"))?;
            let domain = level.domain()?;
            let shifted = update.levels[level_index].origin != origin_lattice(level);
            debug_assert!(!shifted, "pending level origin disagrees with clipmap");
            let planner_slot = &mut planners[level_index];
            match planner_slot {
                Some(planner) => planner.reseat(domain)?,
                None => *planner_slot = Some(CellPlanner::new(scene, domain)?),
            }
            let planner = planner_slot.as_mut().expect("planner was just installed");

            // Prefer front-facing/near boxes, but keep the work box-shaped. The
            // old code sorted individual cells, which scattered each 512-cell
            // batch and defeated the shared descent.
            let size = level.brick_size();
            let level_origin = level.origin();
            update.levels[level_index].boxes.sort_unstable_by(|a, b| {
                let a = box_priority(a, level_origin, size, frustum);
                let b = box_priority(b, level_origin, size, frustum);
                // Descending, so `pop` takes the nearest front-facing box.
                b.0.cmp(&a.0).then(b.1.total_cmp(&a.1))
            });

            while remaining > 0 {
                let Some(queued) = update.levels[level_index].boxes.pop() else {
                    break;
                };
                let Some((piece, rest)) = take_prefix(queued, remaining) else {
                    break;
                };
                update.levels[level_index].boxes.extend(rest);
                let volume = piece.volume();
                remaining = remaining.saturating_sub(volume);
                let occupied = planner.occupied_in_box(piece.min, piece.max)?;
                let Some(next_cells) = update.levels[level_index].cells.as_mut() else {
                    stats.empty += volume as u64;
                    continue;
                };
                let mut allocated = 0usize;
                for cell in occupied {
                    let slot = next_cells[cell as usize];
                    if slot != EMPTY_SLOT {
                        // Only entering cells are planned, so a hit here means
                        // two boxes overlapped. Never bake a slot twice.
                        continue;
                    }
                    let slot = allocator.allocate().ok_or(ClipmapError::AtlasCapacity {
                        needed: allocator.in_use() + 1,
                        capacity: allocator.capacity(),
                    })?;
                    next_cells[cell as usize] = slot;
                    let active =
                        active_edits_with(list, index, &domain, cell, ActivePolicy::Interval);
                    stats.baked += 1;
                    allocated += 1;
                    jobs.push(StreamJob {
                        level: level_index as u32,
                        cell,
                        slot,
                        active,
                    });
                }
                stats.empty += volume.saturating_sub(allocated) as u64;
            }
        }
        Ok(jobs)
    }

    /// True when every edge brick of the in-flight recenter has been baked.
    pub fn ready_to_publish(&self) -> bool {
        self.pending
            .as_ref()
            .is_some_and(|update| update.levels.iter().all(|level| level.boxes.is_empty()))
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
        let mut stats = PublishStats::default();
        let mut dirty = Vec::new();
        let mut leaving = Vec::new();

        for (index, pending) in next_levels.into_iter().enumerate() {
            let state = &mut self.levels[index];
            let moved = state.published_origin != pending.origin;
            if let Some(next_cells) = pending.cells {
                if !pending.boxes.is_empty() {
                    return Err(ClipmapError::InvalidConfig(
                        "publishing a recenter with edge cells unplanned",
                    ));
                }
                let count = next_cells
                    .iter()
                    .filter(|slot| **slot != EMPTY_SLOT)
                    .count();
                state.published_cells = next_cells;
                state.published_count = count;
                dirty.push(index as u32);
                leaving.extend(pending.leaving);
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

/// The raw slabs of the new window that were not in the published window.
///
/// `delta` is `new_origin − old_origin` in bricks. In new coordinates the old
/// window covers `[−delta, grid − delta)`, so the complement is the three
/// standard slabs below.
fn entering_boxes(delta: BrickLattice, grid: usize) -> Vec<CellBox> {
    let g = grid as i64;
    let lo = |d: i64| (-d).clamp(0, g) as u32;
    let hi = |d: i64| (g - d).clamp(0, g) as u32;
    let (xl, xh) = (lo(delta[0]), hi(delta[0]));
    let (yl, yh) = (lo(delta[1]), hi(delta[1]));
    let (zl, zh) = (lo(delta[2]), hi(delta[2]));
    let high = grid as u32 - 1;
    let mut out = Vec::new();
    let mut push = |min: [u32; 3], max: [u32; 3]| {
        if let Some(b) = CellBox::new(min, max) {
            out.push(b);
        }
    };
    // x outside, y/z full.
    for (from, to) in [(0, xl), (xh, grid as u32)] {
        if from < to {
            push([from, 0, 0], [to - 1, high, high]);
        }
    }
    // x inside, y outside, z full.
    for (from, to) in [(0, yl), (yh, grid as u32)] {
        if from < to && xl < xh {
            push([xl, from, 0], [xh - 1, to - 1, high]);
        }
    }
    // x/y inside, z outside.
    for (from, to) in [(0, zl), (zh, grid as u32)] {
        if from < to && xl < xh && yl < yh {
            push([xl, yl, from], [xh - 1, yh - 1, to - 1]);
        }
    }
    out
}

/// Remove `cut` from `b`, returning up to six disjoint boxes.
fn subtract_box(b: CellBox, cut: Option<CellBox>) -> Vec<CellBox> {
    let Some(cut) = cut else {
        return vec![b];
    };
    let inter_min = [
        b.min[0].max(cut.min[0]),
        b.min[1].max(cut.min[1]),
        b.min[2].max(cut.min[2]),
    ];
    let inter_max = [
        b.max[0].min(cut.max[0]),
        b.max[1].min(cut.max[1]),
        b.max[2].min(cut.max[2]),
    ];
    if inter_min
        .iter()
        .zip(inter_max.iter())
        .any(|(lo, hi)| lo > hi)
    {
        return vec![b];
    }
    let mut out = Vec::new();
    let mut push = |min: [u32; 3], max: [u32; 3]| {
        if let Some(b) = CellBox::new(min, max) {
            out.push(b);
        }
    };
    // Slabs on the x faces.
    if b.min[0] < inter_min[0] {
        push(
            [b.min[0], b.min[1], b.min[2]],
            [inter_min[0] - 1, b.max[1], b.max[2]],
        );
    }
    if inter_max[0] < b.max[0] {
        push(
            [inter_max[0] + 1, b.min[1], b.min[2]],
            [b.max[0], b.max[1], b.max[2]],
        );
    }
    // Slabs on the y faces within the x range.
    if b.min[1] < inter_min[1] {
        push(
            [inter_min[0], b.min[1], b.min[2]],
            [inter_max[0], inter_min[1] - 1, b.max[2]],
        );
    }
    if inter_max[1] < b.max[1] {
        push(
            [inter_min[0], inter_max[1] + 1, b.min[2]],
            [inter_max[0], b.max[1], b.max[2]],
        );
    }
    // Slabs on the z faces within the x/y range.
    if b.min[2] < inter_min[2] {
        push(
            [inter_min[0], inter_min[1], b.min[2]],
            [inter_max[0], inter_max[1], inter_min[2] - 1],
        );
    }
    if inter_max[2] < b.max[2] {
        push(
            [inter_min[0], inter_min[1], inter_max[2] + 1],
            [inter_max[0], inter_max[1], b.max[2]],
        );
    }
    out
}

/// Clamp an inclusive lattice box to the window, or `None` if it misses.
fn clamp_box(bounds: ([i64; 3], [i64; 3]), grid: usize) -> Option<CellBox> {
    let high = grid as i64 - 1;
    let min = [
        bounds.0[0].max(0).min(high),
        bounds.0[1].max(0).min(high),
        bounds.0[2].max(0).min(high),
    ];
    let max = [
        bounds.1[0].max(0).min(high),
        bounds.1[1].max(0).min(high),
        bounds.1[2].max(0).min(high),
    ];
    if bounds.1[0] < 0
        || bounds.1[1] < 0
        || bounds.1[2] < 0
        || bounds.0[0] > high
        || bounds.0[1] > high
        || bounds.0[2] > high
    {
        return None;
    }
    CellBox::new(
        [min[0] as u32, min[1] as u32, min[2] as u32],
        [max[0] as u32, max[1] as u32, max[2] as u32],
    )
}

/// Shift a cell box from old-window coordinates to new-window coordinates by
/// `−delta`, intersect with the window, and clamp.
fn shift_clamp_box(
    bounds: ([i64; 3], [i64; 3]),
    delta: BrickLattice,
    grid: usize,
) -> Option<CellBox> {
    clamp_box(
        (
            [
                bounds.0[0] - delta[0],
                bounds.0[1] - delta[1],
                bounds.0[2] - delta[2],
            ],
            [
                bounds.1[0] - delta[0],
                bounds.1[1] - delta[1],
                bounds.1[2] - delta[2],
            ],
        ),
        grid,
    )
}

/// Split `b` into a prefix of at most `max_cells` cells and the remainder.
///
/// The prefix is chosen by binary-splitting along the longest axis, so it can be
/// a box rather than a cell list even when the budget is smaller than one slab.
fn take_prefix(b: CellBox, max_cells: usize) -> Option<(CellBox, Vec<CellBox>)> {
    if max_cells == 0 {
        return None;
    }
    if b.volume() <= max_cells {
        return Some((b, Vec::new()));
    }
    let axis = (0..3)
        .max_by_key(|axis| b.max[*axis] - b.min[*axis])
        .unwrap_or(0);
    let len = b.max[axis] - b.min[axis] + 1;
    debug_assert!(
        len > 1,
        "a box larger than the budget needs a splittable axis"
    );
    let mid = b.min[axis] + len / 2;
    let mut first = b;
    first.max[axis] = mid - 1;
    let mut second = b;
    second.min[axis] = mid;
    let (piece, mut rest) = take_prefix(first, max_cells)?;
    rest.push(second);
    Some((piece, rest))
}

fn grid_index(x: usize, y: usize, z: usize, grid: usize) -> usize {
    x + grid * (y + grid * z)
}

fn box_priority(b: &CellBox, level_origin: Vec3, brick_size: f64, frustum: Frustum) -> (bool, f64) {
    let centre = level_origin + b.centre() * brick_size;
    let distance = (centre - frustum.eye).length();
    (!frustum.contains(centre, b.radius() * brick_size), distance)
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
