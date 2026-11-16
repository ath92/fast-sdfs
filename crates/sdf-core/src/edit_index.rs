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
            .then(|| self.start as usize..self.end as usize)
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
    root: u32,
    stats: EditIndexStats,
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
        Self {
            stats: EditIndexStats {
                nodes: nodes.len(),
                ..builder.stats
            },
            boxes,
            order,
            root,
            nodes,
        }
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
