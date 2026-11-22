//! AABB tree over an edit list: which edits can affect a brick?
//!
//! The bake evaluator's job is to fold ~1500 edits per sample, and its cost is
//! the whole scene unless each brick can ask for a short list of the edits that
//! reach it. [`EditIndex`] answers exactly that:
//!
//! ```text
//! candidates(brick_aabb) -> [edit ids, ascending]
//! ```
//!
//! Two properties matter more than raw speed:
//!
//! - **Ascending order.** The list is folded in authoring order, so a query that
//!   returned edits out of order would change the field. Leaves cover contiguous
//!   ranges of the edit array and are visited left to right, so the result is
//!   ascending without a sort.
//! - **Conservative coverage.** A query must never miss an edit whose box
//!   overlaps the query box; a missed edit is a hole in the baked surface. The
//!   tree only prunes on box disjointness, and `Node::aabb` already expands by
//!   the subtree's blend radius, so the boxes are the safe ones.
//!
//! The tree is built once per edit-list revision. Refit-in-place for small
//! transform edits is the Phase 8 refinement; a rebuild is fine at ~1500 edits
//! (a few hundred microseconds) and keeps the invariants obvious.

use crate::edit::{EditId, EditList};
use crate::math::Aabb;

/// Edits per leaf. Small enough that a leaf test is cheap, large enough that the
/// tree stays shallow (1500 edits -> ~9 levels).
const LEAF_EDITS: usize = 4;

/// A node of the edit tree.
#[derive(Clone, Copy, Debug)]
pub struct EditNode {
    pub aabb: Aabb,
    /// First edit index covered by this node.
    start: u32,
    /// One past the last edit index covered by this node.
    end: u32,
    /// Internal nodes: child indices. Leaves: both `u32::MAX`.
    left: u32,
    right: u32,
}

impl EditNode {
    pub fn is_leaf(&self) -> bool {
        self.left == u32::MAX
    }

    /// Edit range covered by a leaf, or `None` for an internal node.
    pub fn edits(&self) -> Option<std::ops::Range<usize>> {
        self.is_leaf()
            .then_some(self.start as usize..self.end as usize)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EditIndexStats {
    pub nodes: usize,
    pub leaves: usize,
    pub depth: usize,
    /// Largest number of edits any single leaf holds.
    pub leaf_max: usize,
}

/// What one [`EditIndex::refit`] touched.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EditRefitStats {
    /// Changed edits supplied by the caller.
    pub edited: usize,
    /// Number of leaves whose box was recomputed.
    pub leaves: usize,
    /// Number of tree nodes (leaves included) whose box was recomputed.
    pub nodes: usize,
    /// Sum of leaf-area growth, in world units squared. A refit keeps the
    /// spatial partition, so repeated moves slowly loosen leaves; this is the
    /// signal the caller uses to decide whether a rebuild is worthwhile.
    pub growth: f64,
}

/// A binary AABB tree over the edits of one [`EditList`].
///
/// The edit order is the list order: leaves cover contiguous ranges of the list
/// and are visited left to right, so a query returns ascending ids with no sort.
#[derive(Clone, Debug, Default)]
pub struct EditIndex {
    nodes: Vec<EditNode>,
    /// The edits' boxes, indexed by id, so a leaf can filter its own members.
    boxes: Vec<Aabb>,
    /// Edit ids in tree-leaf order. Leaves cover contiguous ranges of this
    /// array; a query sorts its hits, because the fold needs ascending ids.
    order: Vec<EditId>,
    /// Node index of the leaf holding each edit id.
    leaf_of: Vec<u32>,
    /// Parent node index, or `u32::MAX` for the root.
    parent: Vec<u32>,
    root: u32,
    stats: EditIndexStats,
    refits_since_rebuild: u64,
    refit_growth: f64,
}

impl EditIndex {
    /// Build the tree over an edit list.
    pub fn build(list: &EditList) -> Self {
        let edits = list.edits();
        if edits.is_empty() {
            return Self::default();
        }
        let boxes: Vec<Aabb> = edits.iter().map(|edit| edit.aabb).collect();
        let mut order: Vec<EditId> = (0..edits.len() as EditId).collect();

        let mut builder = Builder {
            nodes: Vec::with_capacity(2 * (edits.len() / LEAF_EDITS) + 4),
            stats: EditIndexStats::default(),
        };
        let root = builder.node(&boxes, &mut order, 0, 1);
        let nodes = builder.nodes;
        let mut parent = vec![u32::MAX; nodes.len()];
        let mut leaf_of = vec![u32::MAX; boxes.len()];
        for (index, node) in nodes.iter().enumerate() {
            if node.is_leaf() {
                for position in node.start as usize..node.end as usize {
                    leaf_of[order[position] as usize] = index as u32;
                }
            } else {
                parent[node.left as usize] = index as u32;
                parent[node.right as usize] = index as u32;
            }
        }
        Self {
            stats: EditIndexStats {
                nodes: nodes.len(),
                ..builder.stats
            },
            boxes,
            order,
            leaf_of,
            parent,
            root,
            nodes,
            refits_since_rebuild: 0,
            refit_growth: 0.0,
        }
    }

    /// Update the boxes of edits that moved, keeping the spatial partition.
    ///
    /// Leaves are not re-split: a changed edit stays in the leaf it belonged to,
    /// the leaf's box grows to cover its members, and ancestors recompute their
    /// union. Queries stay correct because every node's box is still a
    /// conservative bound on its members. Query quality degrades as leaves
    /// loosen, which [`Self::should_rebuild`] reports.
    ///
    /// `changed` holds edit-list positions (dense ids). Positions outside the
    /// tree or duplicated are ignored. The list length must match the tree.
    pub fn refit(&mut self, list: &EditList, changed: &[usize]) -> EditRefitStats {
        if self.nodes.is_empty() || list.len() != self.boxes.len() {
            return EditRefitStats::default();
        }
        let edits = list.edits();
        let mut leaves: Vec<u32> = Vec::new();
        let mut edited = 0;
        for position in changed {
            let position = *position;
            if position >= self.boxes.len() {
                continue;
            }
            let leaf = self.leaf_of[position];
            if leaf == u32::MAX {
                continue;
            }
            let fresh = edits[position].aabb;
            if self.boxes[position] != fresh {
                self.boxes[position] = fresh;
                edited += 1;
            }
            leaves.push(leaf);
        }
        if leaves.is_empty() {
            return EditRefitStats::default();
        }
        leaves.sort_unstable();
        leaves.dedup();

        // Every node index on a path from a dirty leaf to the root. Nodes are
        // emitted parent-first, so descending order recomputes children before
        // their parents.
        let mut touched: Vec<u32> = Vec::new();
        for leaf in &leaves {
            let mut node = *leaf;
            while node != u32::MAX {
                touched.push(node);
                node = self.parent[node as usize];
            }
        }
        touched.sort_unstable();
        touched.dedup();
        let mut growth = 0.0;
        for index in touched.iter().rev() {
            let node = self.nodes[*index as usize];
            let fresh = if node.is_leaf() {
                let mut aabb = Aabb::empty();
                for position in node.start as usize..node.end as usize {
                    aabb = aabb.union(&self.boxes[self.order[position] as usize]);
                }
                aabb
            } else {
                let left = self.nodes[node.left as usize].aabb;
                let right = self.nodes[node.right as usize].aabb;
                left.union(&right)
            };
            if node.is_leaf() && fresh != node.aabb {
                growth += (fresh.surface_area() - node.aabb.surface_area()).max(0.0);
            }
            self.nodes[*index as usize].aabb = fresh;
        }
        self.refits_since_rebuild += 1;
        self.refit_growth += growth;
        EditRefitStats {
            edited,
            leaves: leaves.len(),
            nodes: touched.len(),
            growth,
        }
    }

    /// True when accumulated refits have loosened the partition enough that a
    /// rebuild is likely to pay for itself.
    pub fn should_rebuild(&self) -> bool {
        self.refits_since_rebuild > 512 || self.refit_growth > self.root_area()
    }

    /// Total surface area of the root box, the scale for [`Self::should_rebuild`].
    fn root_area(&self) -> f64 {
        if self.nodes.is_empty() {
            0.0
        } else {
            self.nodes[self.root as usize].aabb.surface_area().max(1.0)
        }
    }

    pub fn refits_since_rebuild(&self) -> u64 {
        self.refits_since_rebuild
    }

    pub fn len(&self) -> usize {
        self.boxes.len()
    }

    pub fn stats(&self) -> EditIndexStats {
        self.stats
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Edits whose boxes overlap `domain`, in ascending id order, appended to
    /// `out`. `out` is cleared first so callers can reuse one buffer per bake.
    pub fn candidates_into(&self, domain: &Aabb, out: &mut Vec<EditId>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        self.visit(self.root as usize, domain, out);
        // Leaves are spatial, not id-ordered, so hits arrive shuffled. The fold
        // needs authoring order; sorting a handful of ids is cheaper than
        // visiting the whole list.
        out.sort_unstable();
    }

    /// Convenience wrapper for one-off queries.
    pub fn candidates(&self, domain: &Aabb) -> Vec<EditId> {
        let mut out = Vec::new();
        self.candidates_into(domain, &mut out);
        out
    }

    fn visit(&self, index: usize, domain: &Aabb, out: &mut Vec<EditId>) {
        let node = &self.nodes[index];
        if !node.aabb.intersects(domain) {
            return;
        }
        match node.edits() {
            Some(range) => {
                // A leaf shares one box; only some of its edits actually
                // intersect, and a shorter list is the whole point.
                for id in &self.order[range] {
                    if self.boxes[*id as usize].intersects(domain) {
                        out.push(*id);
                    }
                }
            }
            None => {
                self.visit(node.left as usize, domain, out);
                self.visit(node.right as usize, domain, out);
            }
        }
    }
}

struct Builder {
    nodes: Vec<EditNode>,
    stats: EditIndexStats,
}

impl Builder {
    /// Emit the subtree for `order` and return its node index.
    ///
    /// `offset` is where this slice starts in the full permutation, which is
    /// what a leaf records so queries can index the original array.
    fn node(&mut self, boxes: &[Aabb], order: &mut [EditId], offset: usize, depth: usize) -> u32 {
        self.stats.depth = self.stats.depth.max(depth);
        let len = order.len();
        let aabb = order
            .iter()
            .fold(Aabb::empty(), |acc, id| acc.union(&boxes[*id as usize]));

        let index = self.nodes.len() as u32;
        if len <= LEAF_EDITS {
            self.stats.leaves += 1;
            self.stats.leaf_max = self.stats.leaf_max.max(len);
            self.nodes.push(EditNode {
                aabb,
                start: offset as u32,
                end: (offset + len) as u32,
                left: u32::MAX,
                right: u32::MAX,
            });
            return index;
        }

        // Median split on the widest centroid axis, partitioning in place:
        // `select_nth_unstable_by` is O(n) and leaves the low half spatially
        // below the high half.
        let extent = aabb.size();
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let mid = len / 2;
        order.select_nth_unstable_by(mid, |a, b| {
            boxes[*a as usize].center()[axis].total_cmp(&boxes[*b as usize].center()[axis])
        });

        // Reserve this node's slot before the children so the parent index is
        // stable, then patch the child links in.
        self.nodes.push(EditNode {
            aabb,
            start: offset as u32,
            end: (offset + len) as u32,
            left: u32::MAX,
            right: u32::MAX,
        });
        let (low, high) = order.split_at_mut(mid);
        let left = self.node(boxes, low, offset, depth + 1);
        let right = self.node(boxes, high, offset + mid, depth + 1);
        self.nodes[index as usize].left = left;
        self.nodes[index as usize].right = right;
        index
    }
}
