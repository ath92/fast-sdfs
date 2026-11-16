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
        self.next == 0 && self.in_use == 0 && self.retired.is_empty()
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

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn stats(&self) -> AtlasStats {
        AtlasStats {
            capacity: self.capacity,
            in_use: self.in_use,
            free: self.available(),
            retired: self.retired.len(),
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
