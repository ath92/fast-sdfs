//! Global atlas slot allocator.
//!
//! Every 8³ brick lives in one slot of a shared R8 atlas (512 bytes), and every
//! consumer — each clipmap level, each dirty-region rebake, later eviction —
//! draws from the same pool. Making that pool a type instead of an implicit
//! `0..n` index is what lets the renderer answer three questions it cannot
//! answer today:
//!
//! - **Is there room?** [`SlotAllocator::allocate_many`] is all-or-nothing, so a
//!   bake either gets every slot it needs or fails cleanly. PLAN §5.2 forbids
//!   silently dropping bricks when the atlas is full, and there is no partial
//!   `Vec` of slots to reason about afterwards.
//! - **Which slots are safe to reuse?** A slot that a frame in flight may still
//!   be sampling must not be handed to a new brick. [`SlotAllocator::retire`]
//!   parks it; [`SlotAllocator::advance_epoch`] releases it once the delay has
//!   elapsed. That is the retire list in PLAN §5.3, and it is the mechanism the
//!   dynamic-edit path (Phase 8) depends on.
//! - **How close to the ceiling are we?** Occupancy, high-water mark, reuse
//!   count, and free/retired counts are counters rather than inferences
//!   ([`SlotAllocator::stats`]).
//!
//! Allocation is ascending while the pool is untouched, so a fresh allocator
//! still hands out `0..n`; that keeps the current dense-slot plan layout and the
//! GPU buffers that are sized from it unchanged.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fmt;

/// One brick's footprint in the atlas: 8³ samples of `R8`.
pub const SLOT_BYTES: u64 = 512;

/// Slots in a cubic atlas of `side` texels per axis.
pub const fn slots_for_atlas_side(side: u32) -> usize {
    let per_axis = (side / 8) as usize;
    per_axis * per_axis * per_axis
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    InUse,
    Retired,
    /// Claimed by a transaction's run set, before the summary says how many
    /// slots the classifier actually used. Neither allocatable nor renderable.
    Reserved,
}

/// One contiguous free range of atlas slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotRun {
    pub base: u32,
    pub len: u32,
}

/// A transaction's reserved atlas slots: at most a handful of contiguous runs.
///
/// The GPU classifier assigns slots by walking these runs in table order with
/// its global compact ordinal, so a transaction needs no per-brick slot
/// allocation and no readback. Only the occupied prefix of the set is ever
/// baked; [`SlotAllocator::commit_runs`] releases the unused tail once the
/// deferred summary reports the used count.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunSet {
    runs: Vec<SlotRun>,
}

impl RunSet {
    pub fn runs(&self) -> &[SlotRun] {
        &self.runs
    }

    /// Total slots reserved, including the tail the transaction may not use.
    pub fn slots(&self) -> u32 {
        self.runs.iter().map(|run| run.len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Slot for a global compact ordinal, walking runs in table order.
    ///
    /// This is the CPU mirror of the shader's `lookup_run`; it is deterministic
    /// and needs no atomic.
    pub fn lookup(&self, ordinal: u32) -> Option<u32> {
        let mut o = ordinal;
        for run in &self.runs {
            if o < run.len {
                return Some(run.base + o);
            }
            o -= run.len;
        }
        None
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AtlasError {
    /// The request needs more slots than the pool can hand out right now.
    /// `retired` slots are not counted as available: they are waiting for the
    /// retire delay.
    Full {
        requested: usize,
        available: usize,
        retired: usize,
    },
    /// Freeing or retiring a slot that is not currently in use.
    NotInUse { slot: u32 },
    /// A slot index outside `0..capacity`.
    OutOfRange { slot: u32, capacity: usize },
    /// A run-set commit claimed more slots than the set reserved.
    ReserveOverrun { used: u32, reserved: u32 },
}

impl fmt::Display for AtlasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full {
                requested,
                available,
                retired,
            } => write!(
                f,
                "atlas is full: needed {requested} slots, {available} available, {retired} retired"
            ),
            Self::NotInUse { slot } => write!(f, "atlas slot {slot} is not in use"),
            Self::OutOfRange { slot, capacity } => {
                write!(f, "atlas slot {slot} is outside 0..{capacity}")
            }
            Self::ReserveOverrun { used, reserved } => write!(
                f,
                "run set committed {used} slots but only reserved {reserved}"
            ),
        }
    }
}

impl std::error::Error for AtlasError {}

/// Snapshot of pool state, for the perf JSON and the HUD.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AtlasStats {
    pub capacity: usize,
    pub in_use: usize,
    pub free: usize,
    pub retired: usize,
    /// Slots claimed by an in-flight run set and not yet committed.
    pub reserved: usize,
    pub high_water: usize,
    pub allocations: u64,
    pub reuses: u64,
}

impl AtlasStats {
    /// Fraction of the atlas holding live bricks.
    pub fn occupancy(&self) -> f64 {
        if self.capacity == 0 {
            0.0
        } else {
            self.in_use as f64 / self.capacity as f64
        }
    }

    /// Bytes of atlas held by live bricks.
    pub fn used_bytes(&self) -> u64 {
        self.in_use as u64 * SLOT_BYTES
    }
}

/// Fixed-size pool of atlas slots with a free list and a retire list.
#[derive(Clone, Debug)]
pub struct SlotAllocator {
    capacity: usize,
    state: Vec<SlotState>,
    /// Slots ready for reuse, lowest first.
    ///
    /// A min-heap rather than a stack: reuse then fills the bottom of the atlas
    /// before the top, which keeps live bricks compact (better cache behaviour)
    /// and makes a fully drained pool hand out `0..n` again.
    free: BinaryHeap<Reverse<u32>>,
    /// Slots waiting out the retire delay: `(slot, epoch_when_released)`.
    retired: Vec<(u32, u64)>,
    /// Next never-used slot, so a fresh pool allocates ascending.
    next: u32,
    epoch: u64,
    retire_delay: u64,
    in_use: usize,
    reserved: usize,
    high_water: usize,
    allocations: u64,
    reuses: u64,
}

impl SlotAllocator {
    /// Default retire delay: a slot is reusable two epochs after it is retired.
    ///
    /// The renderer advances one epoch per submitted frame, so a slot retired in
    /// frame `n` is handed out again no earlier than frame `n + 2` — by which
    /// time every frame that could have sampled it has completed.
    pub const DEFAULT_RETIRE_DELAY: u64 = 2;

    /// A pool of `capacity` brick slots, all free.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: vec![SlotState::Free; capacity],
            free: BinaryHeap::new(),
            retired: Vec::new(),
            next: 0,
            epoch: 0,
            retire_delay: Self::DEFAULT_RETIRE_DELAY,
            in_use: 0,
            reserved: 0,
            high_water: 0,
            allocations: 0,
            reuses: 0,
        }
    }

    /// Pool matching a cubic atlas of `side` texels per axis.
    pub fn for_atlas_side(side: u32) -> Self {
        Self::new(slots_for_atlas_side(side))
    }

    pub fn with_retire_delay(mut self, delay: u64) -> Self {
        self.retire_delay = delay;
        self
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// True when no slot has ever been handed out.
    ///
    /// A full build assigns slots densely from zero and the GPU buffers are
    /// sized from that count. A drained pool is *not* pristine (its bump
    /// pointer is spent) but still hands out `0..n`, because reuse takes the
    /// lowest free slot first; [`crate::brickmap::build_brickmap_in_atlas`]
    /// checks the slots it actually got rather than this flag. Shared, sparse
    /// placement across levels is what lifts the constraint (Phase 6).
    pub fn is_pristine(&self) -> bool {
        self.next == 0 && self.in_use == 0 && self.retired.is_empty() && self.reserved == 0
    }

    pub fn in_use(&self) -> usize {
        self.in_use
    }

    /// Slots that can be handed out right now.
    pub fn available(&self) -> usize {
        self.free.len() + (self.capacity - self.next as usize)
    }

    pub fn retired(&self) -> usize {
        self.retired.len()
    }

    /// Slots claimed by an in-flight run set but not yet committed.
    pub fn reserved(&self) -> usize {
        self.reserved
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn stats(&self) -> AtlasStats {
        AtlasStats {
            capacity: self.capacity,
            in_use: self.in_use,
            free: self.available(),
            retired: self.retired.len(),
            reserved: self.reserved,
            high_water: self.high_water,
            allocations: self.allocations,
            reuses: self.reuses,
        }
    }

    /// One slot, or `None` when the pool is exhausted.
    ///
    /// Always the lowest available slot: never-used slots and freed slots are
    /// compared, so a drained pool starts again at zero instead of walking off
    /// the end of the atlas.
    pub fn allocate(&mut self) -> Option<u32> {
        let unused = if (self.next as usize) < self.capacity {
            Some(self.next)
        } else {
            None
        };
        let reused = self.free.peek().map(|slot| slot.0);
        let slot = match (unused, reused) {
            (Some(unused), Some(reused)) if reused < unused => {
                self.reuses += 1;
                self.free.pop().expect("peeked above").0
            }
            (Some(unused), _) => {
                self.next += 1;
                unused
            }
            (None, Some(_)) => {
                self.reuses += 1;
                self.free.pop().expect("peeked above").0
            }
            (None, None) => return None,
        };
        debug_assert_eq!(self.state[slot as usize], SlotState::Free);
        self.state[slot as usize] = SlotState::InUse;
        self.in_use += 1;
        self.allocations += 1;
        self.high_water = self.high_water.max(self.in_use);
        Some(slot)
    }

    /// All-or-nothing allocation of `count` slots.
    ///
    /// Nothing is consumed when the request cannot be met, so a failed bake
    /// cannot leave the pool partially claimed.
    pub fn allocate_many(&mut self, count: usize) -> Result<Vec<u32>, AtlasError> {
        let available = self.available();
        if count > available {
            return Err(AtlasError::Full {
                requested: count,
                available,
                retired: self.retired.len(),
            });
        }
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(self.allocate().expect("availability checked above"));
        }
        Ok(slots)
    }

    /// Reserve `count` contiguous slots in at most `max_runs` free runs.
    ///
    /// Scans the slot table, takes maximal free runs in ascending order until
    /// their sum covers `count`, and marks them [`SlotState::Reserved`]. This is
    /// the classifier's slot supply: it is known before classification, so the
    /// GPU can map a compact ordinal to a slot without a per-brick decision.
    ///
    /// All-or-nothing: a fragmented or full pool returns `None` and leaves the
    /// allocator unchanged. Retired slots are not available (their epoch has not
    /// elapsed), so a run never includes a tile the tracer may still sample.
    ///
    /// The whole selected run is reserved even when only `count` slots are
    /// needed; `commit_runs` returns the unused tail in one step.
    pub fn reserve_runs(&mut self, count: usize, max_runs: usize) -> Option<RunSet> {
        if count == 0 {
            return Some(RunSet::default());
        }
        // Collect every maximal free run, then take the largest first. Taking
        // runs in address order would burn the run cap on tiny holes while a
        // huge never-used tail sits above them; largest-first covers the request
        // with the fewest runs and therefore the fewest atlas copy segments.
        let mut free_runs: Vec<SlotRun> = Vec::new();
        let mut run_start: Option<u32> = None;
        for slot in 0..=self.capacity {
            let free = slot < self.capacity && self.state[slot] == SlotState::Free;
            match (free, run_start) {
                (true, None) => run_start = Some(slot as u32),
                (false, Some(start)) => {
                    free_runs.push(SlotRun {
                        base: start,
                        len: slot as u32 - start,
                    });
                    run_start = None;
                }
                _ => {}
            }
        }
        free_runs.sort_unstable_by(|a, b| b.len.cmp(&a.len).then(a.base.cmp(&b.base)));
        let mut selected: Vec<SlotRun> = Vec::new();
        let mut covered = 0usize;
        for run in free_runs {
            if covered >= count || selected.len() == max_runs {
                break;
            }
            selected.push(run);
            covered += run.len as usize;
        }
        // Fast lookup and atlas copies both prefer the table in address order.
        selected.sort_unstable_by_key(|run| run.base);
        if covered < count {
            return None;
        }
        // Take only the prefix the transaction can occupy: a fresh 512³ atlas
        // must not reserve all 262,144 slots for an 847-brick edit, or the run
        // copy would mirror the whole atlas instead of ~20 strips.
        let excess = (covered - count) as u32;
        if let Some(last) = selected.last_mut() {
            last.len -= excess;
        }
        // Mark the chosen prefix reserved and rebuild the free heap: a run may
        // contain slots the heap still offered, and the bump pointer may now
        // point into a reserved range.
        for run in &selected {
            for slot in run.base..run.base + run.len {
                debug_assert_eq!(self.state[slot as usize], SlotState::Free);
                self.state[slot as usize] = SlotState::Reserved;
            }
            self.reserved += run.len as usize;
        }
        while (self.next as usize) < self.capacity
            && self.state[self.next as usize] != SlotState::Free
        {
            self.next += 1;
        }
        // The heap holds only *freed* slots below the bump pointer; slots above
        // it are never-used and `available` counts them separately.
        self.free = (0..self.next as usize)
            .filter(|slot| self.state[*slot] == SlotState::Free)
            .map(|slot| Reverse(slot as u32))
            .collect();
        Some(RunSet { runs: selected })
    }

    /// Commit a reserved set: keep its `used`-slot prefix, release the tail.
    ///
    /// `used` counts slots in run-table order (the classifier's global compact
    /// ordinals), so the CPU never needs the per-brick slot list to work out
    /// which reserved slots became live. Committing a failed transaction with
    /// `used = 0` returns the whole set to the pool.
    pub fn commit_runs(&mut self, set: &RunSet, used: u32) -> Result<(), AtlasError> {
        let total = set.slots();
        if used > total {
            return Err(AtlasError::ReserveOverrun {
                used,
                reserved: total,
            });
        }
        let mut remaining = used;
        for run in &set.runs {
            let used_here = remaining.min(run.len);
            remaining -= used_here;
            for offset in 0..run.len {
                let slot = run.base + offset;
                debug_assert_eq!(
                    self.state[slot as usize],
                    SlotState::Reserved,
                    "commit_runs on a set this allocator did not reserve"
                );
                if offset < used_here {
                    self.state[slot as usize] = SlotState::InUse;
                    self.in_use += 1;
                    self.allocations += 1;
                    self.high_water = self.high_water.max(self.in_use);
                } else {
                    self.state[slot as usize] = SlotState::Free;
                    self.free.push(Reverse(slot));
                }
            }
            self.reserved = self.reserved.saturating_sub(run.len as usize);
        }
        Ok(())
    }

    /// Release a whole reserved set (a transaction that failed before commit).
    pub fn abort_runs(&mut self, set: &RunSet) -> Result<(), AtlasError> {
        self.commit_runs(set, 0)
    }

    /// Release a slot immediately. Only for slots no frame can reference — use
    /// [`Self::retire`] for anything the GPU may still be sampling.
    pub fn free(&mut self, slot: u32) -> Result<(), AtlasError> {
        self.check_in_use(slot)?;
        self.state[slot as usize] = SlotState::Free;
        self.in_use -= 1;
        self.free.push(Reverse(slot));
        Ok(())
    }

    /// Park a slot until the retire delay has passed.
    pub fn retire(&mut self, slot: u32) -> Result<(), AtlasError> {
        self.check_in_use(slot)?;
        self.state[slot as usize] = SlotState::Retired;
        self.in_use -= 1;
        let due = self.epoch + self.retire_delay;
        self.retired.push((slot, due));
        Ok(())
    }

    /// Advance one epoch and release every slot whose delay has elapsed.
    ///
    /// Returns the number of slots that became available.
    pub fn advance_epoch(&mut self) -> usize {
        self.epoch += 1;
        let now = self.epoch;
        let mut released = 0;
        self.retired.retain(|(slot, due)| {
            if *due <= now {
                self.state[*slot as usize] = SlotState::Free;
                self.free.push(Reverse(*slot));
                released += 1;
                false
            } else {
                true
            }
        });
        released
    }

    /// True when `slot` currently holds a brick.
    pub fn is_in_use(&self, slot: u32) -> bool {
        self.state
            .get(slot as usize)
            .is_some_and(|state| *state == SlotState::InUse)
    }

    fn check_in_use(&self, slot: u32) -> Result<(), AtlasError> {
        let Some(&state) = self.state.get(slot as usize) else {
            return Err(AtlasError::OutOfRange {
                slot,
                capacity: self.capacity,
            });
        };
        if state != SlotState::InUse {
            return Err(AtlasError::NotInUse { slot });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_pool_allocates_ascending() {
        let mut atlas = SlotAllocator::new(4);
        assert_eq!(atlas.allocate(), Some(0));
        assert_eq!(atlas.allocate(), Some(1));
        assert_eq!(atlas.in_use(), 2);
        assert_eq!(atlas.available(), 2);
        assert_eq!(atlas.stats().high_water, 2);
    }

    #[test]
    fn freed_slots_are_reused_lowest_first() {
        let mut atlas = SlotAllocator::new(3);
        assert_eq!(atlas.allocate_many(3).unwrap(), vec![0, 1, 2]);
        atlas.free(2).unwrap();
        atlas.free(0).unwrap();
        assert_eq!(atlas.allocate(), Some(0));
        assert_eq!(atlas.allocate(), Some(2));
        assert_eq!(atlas.allocate(), None);
        assert_eq!(atlas.stats().reuses, 2);
    }

    #[test]
    fn a_drained_pool_hands_out_zero_upwards_again() {
        let mut atlas = SlotAllocator::new(4);
        atlas.allocate_many(4).unwrap();
        for slot in 0..4 {
            atlas.retire(slot).unwrap();
        }
        while atlas.advance_epoch() == 0 {}
        assert_eq!(atlas.allocate_many(4).unwrap(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn retirement_delays_reuse() {
        let mut atlas = SlotAllocator::new(2).with_retire_delay(2);
        let slots = atlas.allocate_many(2).unwrap();
        atlas.retire(slots[0]).unwrap();
        assert_eq!(atlas.retired(), 1);
        // Not available yet: one live slot plus one retired.
        assert_eq!(atlas.available(), 0);
        assert_eq!(atlas.allocate(), None);

        assert_eq!(atlas.advance_epoch(), 0);
        assert_eq!(atlas.advance_epoch(), 1);
        assert_eq!(atlas.retired(), 0);
        assert_eq!(atlas.available(), 1);
        assert_eq!(atlas.allocate(), Some(slots[0]));
    }

    #[test]
    fn allocate_many_is_all_or_nothing() {
        let mut atlas = SlotAllocator::new(3);
        assert_eq!(
            atlas.allocate_many(4),
            Err(AtlasError::Full {
                requested: 4,
                available: 3,
                retired: 0
            })
        );
        assert_eq!(atlas.in_use(), 0, "a failed request must not claim slots");
        assert_eq!(atlas.available(), 3);
    }

    #[test]
    fn retired_slots_do_not_count_as_available() {
        let mut atlas = SlotAllocator::new(2);
        atlas.allocate_many(2).unwrap();
        atlas.retire(0).unwrap();
        let error = atlas.allocate_many(1).unwrap_err();
        assert_eq!(
            error,
            AtlasError::Full {
                requested: 1,
                available: 0,
                retired: 1
            }
        );
        assert!(error.to_string().contains("1 retired"));
    }

    #[test]
    fn invalid_slots_are_rejected() {
        let mut atlas = SlotAllocator::new(2);
        assert_eq!(atlas.free(0), Err(AtlasError::NotInUse { slot: 0 }));
        assert_eq!(atlas.retire(0), Err(AtlasError::NotInUse { slot: 0 }));
        assert_eq!(
            atlas.free(9),
            Err(AtlasError::OutOfRange {
                slot: 9,
                capacity: 2
            })
        );
        atlas.allocate().unwrap();
        atlas.free(0).unwrap();
        assert_eq!(atlas.free(0), Err(AtlasError::NotInUse { slot: 0 }));
    }

    #[test]
    fn a_retired_slot_cannot_be_retired_twice() {
        let mut atlas = SlotAllocator::new(1);
        atlas.allocate().unwrap();
        atlas.retire(0).unwrap();
        assert_eq!(atlas.retire(0), Err(AtlasError::NotInUse { slot: 0 }));
    }

    #[test]
    fn pristine_tracks_first_use() {
        let mut atlas = SlotAllocator::new(2);
        assert!(atlas.is_pristine());
        atlas.allocate().unwrap();
        assert!(!atlas.is_pristine());
        atlas.free(0).unwrap();
        assert!(!atlas.is_pristine(), "a reused slot is not a pristine pool");
    }

    #[test]
    fn occupancy_matches_the_atlas_math() {
        assert_eq!(slots_for_atlas_side(512), 262_144);
        assert_eq!(slots_for_atlas_side(256), 32_768);
        assert_eq!(slots_for_atlas_side(8), 1);

        let mut atlas = SlotAllocator::for_atlas_side(8);
        atlas.allocate().unwrap();
        let stats = atlas.stats();
        assert_eq!(stats.occupancy(), 1.0);
        assert_eq!(stats.used_bytes(), SLOT_BYTES);
    }

    #[test]
    fn a_fresh_pool_reserves_one_run() {
        let mut atlas = SlotAllocator::new(1024);
        let set = atlas.reserve_runs(847, 8).expect("fresh pool has room");
        assert_eq!(set.runs(), &[SlotRun { base: 0, len: 847 }]);
        assert_eq!(set.slots(), 847);
        assert_eq!(set.lookup(0), Some(0));
        assert_eq!(set.lookup(846), Some(846));
        assert_eq!(set.lookup(847), None);
        assert_eq!(atlas.reserved(), 847);
        assert_eq!(atlas.available(), 1024 - 847);
    }

    #[test]
    fn committing_a_run_set_keeps_the_used_prefix_and_frees_the_tail() {
        let mut atlas = SlotAllocator::new(1024);
        let set = atlas.reserve_runs(847, 8).expect("reserve");
        atlas.commit_runs(&set, 600).expect("commit");
        assert_eq!(atlas.reserved(), 0);
        assert_eq!(atlas.in_use(), 600);
        assert_eq!(atlas.available(), 1024 - 600);
        // The released tail is the lowest free slot, so it is handed out next.
        assert_eq!(atlas.allocate(), Some(600));
        assert_eq!(atlas.allocate(), Some(601));
    }

    #[test]
    fn aborting_a_run_set_returns_every_slot() {
        let mut atlas = SlotAllocator::new(64);
        let set = atlas.reserve_runs(32, 2).expect("reserve");
        atlas.abort_runs(&set).expect("abort");
        assert_eq!(atlas.reserved(), 0);
        assert_eq!(atlas.in_use(), 0);
        assert_eq!(atlas.available(), 64);
        assert_eq!(atlas.allocate(), Some(0));
    }

    #[test]
    fn a_fragmented_pool_supplies_multiple_runs_in_ascending_order() {
        let mut atlas = SlotAllocator::new(16);
        let keep = atlas.allocate_many(16).unwrap();
        // Free 2..5 and 10..13: two runs with room for six slots total.
        for slot in keep
            .iter()
            .filter(|slot| (2..5).contains(*slot) || (10..13).contains(*slot))
        {
            atlas.free(*slot).unwrap();
        }
        let set = atlas.reserve_runs(5, 2).expect("two runs cover five");
        assert_eq!(
            set.runs(),
            &[SlotRun { base: 2, len: 3 }, SlotRun { base: 10, len: 2 }],
            "the last run is trimmed to the requested count"
        );
        // Ordinals walk the run table, so the second run supplies the fifth.
        assert_eq!(set.lookup(1), Some(3));
        assert_eq!(set.lookup(2), Some(4));
        assert_eq!(set.lookup(3), Some(10));
        assert_eq!(set.lookup(4), Some(11));
        assert_eq!(set.lookup(5), None);
        atlas.commit_runs(&set, 4).expect("commit");
        assert_eq!(atlas.in_use(), 10 + 4);
    }

    #[test]
    fn a_run_set_honours_the_run_cap_and_is_all_or_nothing() {
        let mut atlas = SlotAllocator::new(16);
        let keep = atlas.allocate_many(16).unwrap();
        for slot in keep.iter().filter(|slot| **slot % 2 == 0) {
            atlas.free(*slot).unwrap();
        }
        // Eight one-slot runs are needed for five slots; a cap of four fails.
        assert!(atlas.reserve_runs(5, 4).is_none());
        assert_eq!(
            atlas.reserved(),
            0,
            "a failed reservation must change nothing"
        );
        assert_eq!(atlas.in_use(), 8);
        let set = atlas.reserve_runs(5, 8).expect("eight runs are enough");
        assert_eq!(set.runs().len(), 5);
    }

    #[test]
    fn retired_slots_are_not_reserved() {
        let mut atlas = SlotAllocator::new(6).with_retire_delay(2);
        atlas.allocate_many(4).unwrap();
        atlas.retire(1).unwrap();
        atlas.free(2).unwrap();
        // Slots 2, 4 and 5 are free; slot 1 is retired and must not appear.
        // The largest-first policy takes the two-slot run at 4 for a two-slot
        // request, which is both fewer runs and fewer copy segments.
        let set = atlas.reserve_runs(2, 4).expect("slots 4 and 5 are free");
        assert_eq!(set.runs(), &[SlotRun { base: 4, len: 2 }]);
        assert!(!set.runs().iter().any(|run| run.base == 1));
    }

    #[test]
    fn reserving_more_than_the_pool_holds_fails() {
        let mut atlas = SlotAllocator::new(8);
        assert!(atlas.reserve_runs(9, 8).is_none());
        assert!(atlas.reserve_runs(0, 0).unwrap().is_empty());
    }

    #[test]
    fn a_commit_cannot_exceed_its_reservation() {
        let mut atlas = SlotAllocator::new(8);
        let set = atlas.reserve_runs(4, 1).expect("reserve");
        assert_eq!(
            atlas.commit_runs(&set, 5),
            Err(AtlasError::ReserveOverrun {
                used: 5,
                reserved: 4
            })
        );
        assert_eq!(atlas.reserved(), 4, "a rejected commit changes nothing");
    }

    #[test]
    fn churn_stays_inside_capacity() {
        // Allocate, retire and reclaim in a loop: the pool must never leak or
        // hand out a slot twice.
        let mut atlas = SlotAllocator::new(16).with_retire_delay(1);
        let mut live: Vec<u32> = Vec::new();
        for round in 0..100 {
            for _ in 0..8 {
                let slot = atlas.allocate().expect("churn should always fit");
                assert!(!live.contains(&slot));
                live.push(slot);
            }
            for _ in 0..4 {
                let slot = live.remove(0);
                atlas.retire(slot).unwrap();
            }
            atlas.advance_epoch();
            if round % 2 == 1 {
                for slot in live.drain(..) {
                    atlas.free(slot).unwrap();
                }
            }
            assert!(atlas.in_use() + atlas.available() + atlas.retired() == atlas.capacity());
        }
        assert!(atlas.stats().high_water <= 16);
        assert_eq!(atlas.in_use(), 0);
    }
}
