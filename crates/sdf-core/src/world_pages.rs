//! Bounded world-keyed residency for the two finest regional levels.
//! Cells brought back into a window are projected into its pointer grid before
//! planning. A cached slot stays allocated until publication adopts it or
//! eviction retires it.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use crate::UNRESOLVED_SLOT;
use crate::clipmap_stream::BrickLattice;

const SIDE: i64 = 4;
const CELLS: usize = (SIDE * SIDE * SIDE) as usize;
const MAX_PAGES: usize = 2048;
const MAX_SLOTS: usize = 16_384;
const STREAM_RESERVE: usize = 16_384;
pub(crate) const LEVELS: usize = 2;

type Key = (usize, BrickLattice);

#[derive(Default)]
pub(crate) struct WorldPageCache {
    pages: HashMap<Key, [u32; CELLS]>,
    oldest: VecDeque<Key>,
    slots: HashSet<u32>,
}

impl WorldPageCache {
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn contains_slot(&self, slot: u32) -> bool {
        self.slots.contains(&slot)
    }

    pub fn overlay(
        &self,
        level: usize,
        origin: BrickLattice,
        grid: usize,
        cells: &mut [u32],
    ) -> u64 {
        self.overlay_filtered(level, origin, grid, cells, |_, _| true)
    }

    pub fn overlay_filtered(
        &self,
        level: usize,
        origin: BrickLattice,
        grid: usize,
        cells: &mut [u32],
        mut accept: impl FnMut(BrickLattice, u32) -> bool,
    ) -> u64 {
        let mut reused = 0;
        for (&(page_level, page), entries) in &self.pages {
            if page_level != level {
                continue;
            }
            let base = std::array::from_fn(|axis| page[axis] * SIDE - origin[axis]);
            if base.iter().any(|&n| n <= -SIDE || n >= grid as i64) {
                continue;
            }
            for (i, &slot) in entries.iter().enumerate() {
                if slot == UNRESOLVED_SLOT {
                    continue;
                }
                let local = world_cell(base, i, SIDE as usize);
                if let Some(index) = window_index(local, [0; 3], grid) {
                    if cells[index] == UNRESOLVED_SLOT
                        && accept(std::array::from_fn(|axis| origin[axis] + local[axis]), slot)
                    {
                        cells[index] = slot;
                        reused += u64::from(slot < UNRESOLVED_SLOT);
                    }
                }
            }
        }
        reused
    }

    /// Retain surface-bearing pages that are leaving the active window.
    /// Include authoritative empty cells on those pages when available.
    pub fn retain_departing(
        &mut self,
        level: usize,
        old_origin: BrickLattice,
        new_origin: BrickLattice,
        grid: usize,
        old_cells: &[u32],
        evicted: &mut Vec<u32>,
    ) {
        self.retain_departing_cells(
            level,
            old_origin,
            new_origin,
            grid,
            old_cells,
            0..old_cells.len(),
            true,
            evicted,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn retain_departing_cells(
        &mut self,
        level: usize,
        old_origin: BrickLattice,
        new_origin: BrickLattice,
        grid: usize,
        old_cells: &[u32],
        departing_cells: impl Iterator<Item = usize>,
        keep_empty: bool,
        evicted: &mut Vec<u32>,
    ) {
        let departing: BTreeSet<_> = departing_cells
            .filter(|&i| old_cells[i] < UNRESOLVED_SLOT)
            .map(|i| world_cell(old_origin, i, grid))
            .filter(|&cell| window_index(cell, new_origin, grid).is_none())
            .map(|cell| cell.map(|axis| axis.div_euclid(SIDE)))
            .collect();
        for page in departing {
            let key = (level, page);
            let entries = self.pages.entry(key).or_insert_with(|| {
                self.oldest.push_back(key);
                [UNRESOLVED_SLOT; CELLS]
            });
            let base = page.map(|coord| coord * SIDE);
            for (i, entry) in entries.iter_mut().enumerate() {
                let cell = world_cell(base, i, SIDE as usize);
                if window_index(cell, new_origin, grid).is_some() {
                    continue;
                }
                let Some(index) = window_index(cell, old_origin, grid) else {
                    continue;
                };
                let slot = old_cells[index];
                if slot == UNRESOLVED_SLOT
                    || (!keep_empty && slot > UNRESOLVED_SLOT)
                    || slot == *entry
                {
                    continue;
                }
                if self.slots.remove(entry) {
                    evicted.push(*entry);
                }
                *entry = slot;
                if slot < UNRESOLVED_SLOT {
                    self.slots.insert(slot);
                }
            }
        }
    }

    /// The new published map now owns these projected pointers.
    pub fn adopt(&mut self, mut published: impl FnMut(u32) -> bool) {
        for entries in self.pages.values_mut() {
            for slot in entries {
                if *slot < UNRESOLVED_SLOT && published(*slot) {
                    self.slots.remove(slot);
                    *slot = UNRESOLVED_SLOT;
                }
            }
        }
    }

    pub fn trim(&mut self, capacity: usize, free: usize, evicted: &mut Vec<u32>) {
        self.trim_to(MAX_SLOTS.min(capacity / 8), STREAM_RESERVE, free, evicted);
    }

    pub fn trim_to(
        &mut self,
        max_slots: usize,
        reserve: usize,
        free: usize,
        evicted: &mut Vec<u32>,
    ) {
        let limit = max_slots.min(
            self.slots
                .len()
                .saturating_sub(reserve.saturating_sub(free)),
        );
        while self.pages.len() > MAX_PAGES || self.slots.len() > limit {
            let key = self
                .oldest
                .pop_front()
                .expect("nonempty cache has an oldest page");
            for slot in self.pages.remove(&key).expect("cached page") {
                if self.slots.remove(&slot) {
                    evicted.push(slot);
                }
            }
        }
    }

    pub fn clear(&mut self, evicted: &mut Vec<u32>) {
        self.pages.clear();
        self.oldest.clear();
        evicted.extend(self.slots.drain());
    }
}

fn world_cell(origin: BrickLattice, index: usize, grid: usize) -> BrickLattice {
    let xyz = [index % grid, (index / grid) % grid, index / (grid * grid)];
    std::array::from_fn(|axis| origin[axis] + xyz[axis] as i64)
}

fn window_index(cell: BrickLattice, origin: BrickLattice, grid: usize) -> Option<usize> {
    let [x, y, z] = std::array::from_fn(|axis| cell[axis] - origin[axis]);
    let bound = 0..grid as i64;
    if !bound.contains(&x) || !bound.contains(&y) || !bound.contains(&z) {
        return None;
    }
    Some(x as usize + grid * (y as usize + grid * z as usize))
}
