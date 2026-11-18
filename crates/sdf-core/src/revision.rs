//! Ordered, revisioned edit sessions.
//!
//! The viewer and the scripted workloads mutate a *session* rather than a
//! scene graph: an immutable base plus an ordered list of authored edits that
//! keep a stable handle. A [`SceneRevision`] is the frozen snapshot the
//! renderer publishes: one scene, one dense [`EditList`], one [`EditIndex`],
//! and the ordered changes since the previous revision.
//!
//! The important property for streaming is that an appended edit keeps the base
//! fold untouched. Re-flattening the composed scene (`base ∪ a − b`) can turn a
//! cut nested under a later union into one opaque subtree, which repackages the
//! base tapes and defeats local invalidation. [`EditSession::freeze`] therefore
//! flattens the base once and appends the authored suffix, so a revision's
//! leading edits (and GPU tapes) stay at the same ids.

use std::sync::Arc;

use crate::edit::{EditError, EditList, EditOp};
use crate::edit_index::EditIndex;
use crate::math::Aabb;
use crate::scene::Node;

/// Stable identity of one authored edit.
///
/// Handles are independent of the dense [`crate::edit::EditId`] that indexes a
/// particular [`EditList`]; removing an edit renumbers the list but keeps every
/// surviving handle.
pub type EditHandle = u64;

/// A frozen revision shared by the stream, the GPU corpus, and the viewer.
pub type RevisionRef = Arc<SceneRevision>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeKind {
    Add,
    Remove,
    Replace,
}

/// One ordered change between two published revisions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EditChange {
    pub kind: ChangeKind,
    pub handle: EditHandle,
    /// Fold position in the new list (or the removed position).
    pub position: usize,
    /// Operator after the change; for a removal, the removed operator.
    pub op: EditOp,
    /// Operator before the change, for a replacement.
    pub old_op: Option<EditOp>,
    /// World influence box before the change, blend-expanded.
    pub old_aabb: Option<Aabb>,
    /// World influence box after the change, blend-expanded.
    pub new_aabb: Option<Aabb>,
    /// True when this was the last edit of the composed list.
    pub last: bool,
}

impl EditChange {
    pub fn kind_name(self) -> &'static str {
        match self.kind {
            ChangeKind::Add => "add",
            ChangeKind::Remove => "remove",
            ChangeKind::Replace => "replace",
        }
    }

    /// Bounded hard operators on the trailing edit are the only changes whose
    /// influence outside the geometric seed can be proven with interval
    /// dominance. Everything else gets conservative invalidation.
    pub fn is_local(self) -> bool {
        self.last
            && self.op.blend() == 0.0
            && matches!(self.op, EditOp::Union | EditOp::Subtract)
            && self.old_op.is_none_or(|op| op == self.op)
    }
}

/// How much of the published field a revision can disturb.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RevisionScope {
    /// The ordered list is unchanged.
    Unchanged,
    /// One bounded hard change to the trailing edit; the seed is the old/new
    /// influence boxes plus an interval-dominance proof outside them.
    Local,
    /// Any resident brick may hold a different value.
    Conservative,
}

/// Snapshot of the composed scene at one revision.
#[derive(Clone, Debug)]
pub struct SceneRevision {
    pub number: u64,
    pub scene: Node,
    pub list: EditList,
    pub index: EditIndex,
    /// Number of flattened base edits; authored edit `i` is at `base_len + i`.
    pub base_len: usize,
    pub scope: RevisionScope,
    /// Changes since the previous revision, oldest first.
    pub changes: Vec<EditChange>,
    pub lipschitz: f64,
}

impl SceneRevision {
    /// Build a revision from an already flattened list, as a static backend does.
    pub fn from_list(number: u64, list: EditList) -> Self {
        let scene = list.to_node();
        let index = EditIndex::build(&list);
        let base_len = list.len();
        let lipschitz = scene.lipschitz();
        Self {
            number,
            scene,
            list,
            index,
            base_len,
            scope: RevisionScope::Unchanged,
            changes: Vec::new(),
            lipschitz,
        }
    }
}

struct AuthoredEdit {
    handle: EditHandle,
    op: EditOp,
    node: Node,
}

enum UndoAction {
    /// Undo of an add: drop the handle.
    Remove(EditHandle),
    /// Undo of a remove: put the edit back at its old position.
    Reinsert { index: usize, edit: AuthoredEdit },
    /// Undo of a replace: restore the previous operator and node.
    Restore {
        handle: EditHandle,
        op: EditOp,
        node: Node,
    },
}

/// An immutable base with an ordered, handle-addressed authored suffix.
pub struct EditSession {
    base: Node,
    /// The base flattened once. Its edit ids never move.
    base_list: EditList,
    edits: Vec<AuthoredEdit>,
    history: Vec<UndoAction>,
    pending: Vec<EditChange>,
    next_handle: EditHandle,
    number: u64,
}

impl EditSession {
    /// Start a session over `base`, flattening it once.
    pub fn new(base: Node) -> Result<Self, EditError> {
        let base_list = EditList::from_node(&base)?;
        Ok(Self {
            base,
            base_list,
            edits: Vec::new(),
            history: Vec::new(),
            pending: Vec::new(),
            next_handle: 1,
            number: 0,
        })
    }

    /// Start a session from an already flattened ordered base.
    ///
    /// This is the path for generated worlds and any caller that already owns
    /// the product representation: re-flattening the composed scene can turn a
    /// cut nested under a union into an opaque subtree and widen every interval.
    pub fn from_edit_list(base_list: EditList) -> Self {
        let base = base_list.to_node();
        Self {
            base,
            base_list,
            edits: Vec::new(),
            history: Vec::new(),
            pending: Vec::new(),
            next_handle: 1,
            number: 0,
        }
    }

    pub fn base(&self) -> &Node {
        &self.base
    }

    /// The flattened base list, with its stable edit ids.
    pub fn base_list(&self) -> &EditList {
        &self.base_list
    }

    /// The composed list (base plus authored suffix) without freezing a
    /// revision. Renderers use this so a build never re-flattens the scene.
    pub fn composed_list(&self) -> EditList {
        let mut list = self.base_list.clone();
        for edit in &self.edits {
            list.push(edit.op, edit.node.clone());
        }
        list
    }

    pub fn handles(&self) -> impl Iterator<Item = EditHandle> + '_ {
        self.edits.iter().map(|edit| edit.handle)
    }

    pub fn len(&self) -> usize {
        self.edits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.edits.is_empty()
    }

    /// Operator and node of an authored handle.
    pub fn edit(&self, handle: EditHandle) -> Option<(EditOp, &Node)> {
        self.edits
            .iter()
            .find(|edit| edit.handle == handle)
            .map(|edit| (edit.op, &edit.node))
    }

    /// True when a change to `handle` is the last one the fold applies.
    pub fn is_last(&self, handle: EditHandle) -> bool {
        self.edits.last().is_some_and(|edit| edit.handle == handle)
    }

    /// Append an edit and return its stable handle.
    pub fn add(&mut self, op: EditOp, node: Node) -> EditHandle {
        let handle = self.next_handle;
        self.next_handle += 1;
        let aabb = influence(op, &node);
        let position = self.edits.len();
        self.edits.push(AuthoredEdit { handle, op, node });
        self.history.push(UndoAction::Remove(handle));
        self.record(EditChange {
            kind: ChangeKind::Add,
            handle,
            position,
            op,
            old_op: None,
            old_aabb: None,
            new_aabb: Some(aabb),
            last: true,
        });
        handle
    }

    /// Remove a handle. Its former fold position is ignored: the fold is a
    /// sequence, so dropping one edit applies the rest in their original order.
    pub fn remove(&mut self, handle: EditHandle) -> bool {
        let Some(index) = self.edits.iter().position(|edit| edit.handle == handle) else {
            return false;
        };
        let edit = self.edits.remove(index);
        self.history.push(UndoAction::Reinsert {
            index,
            edit: AuthoredEdit {
                handle,
                op: edit.op,
                node: edit.node.clone(),
            },
        });
        self.record(EditChange {
            kind: ChangeKind::Remove,
            handle,
            position: index,
            op: edit.op,
            old_op: Some(edit.op),
            old_aabb: Some(influence(edit.op, &edit.node)),
            new_aabb: None,
            last: index == self.edits.len(),
        });
        true
    }

    /// Replace an edit's operator and node in place, keeping its fold position.
    /// Moving an edit is a replace with a translated node.
    pub fn replace(&mut self, handle: EditHandle, op: EditOp, node: Node) -> bool {
        let Some(index) = self.edits.iter().position(|edit| edit.handle == handle) else {
            return false;
        };
        let old_op = self.edits[index].op;
        let old_node = self.edits[index].node.clone();
        let old_aabb = influence(old_op, &old_node);
        self.history.push(UndoAction::Restore {
            handle,
            op: old_op,
            node: old_node,
        });
        self.edits[index].op = op;
        self.edits[index].node = node.clone();
        self.record(EditChange {
            kind: ChangeKind::Replace,
            handle,
            position: index,
            op,
            old_op: Some(old_op),
            old_aabb: Some(old_aabb),
            new_aabb: Some(influence(op, &node)),
            last: index + 1 == self.edits.len(),
        });
        true
    }

    /// Translate an edit's whole subtree. Convenience over [`Self::replace`].
    pub fn translate(&mut self, handle: EditHandle, by: crate::math::Vec3) -> bool {
        let Some((op, node)) = self.edit(handle) else {
            return false;
        };
        let node = Node::translate(by, node.clone());
        self.replace(handle, op, node)
    }

    /// Undo the most recent command by applying its inverse.
    pub fn undo(&mut self) -> bool {
        let Some(action) = self.history.pop() else {
            return false;
        };
        match action {
            UndoAction::Remove(handle) => {
                self.remove_internal(handle, false);
            }
            UndoAction::Reinsert { index, edit } => {
                let handle = edit.handle;
                let op = edit.op;
                let node = edit.node.clone();
                self.edits.insert(index, edit);
                self.record(EditChange {
                    kind: ChangeKind::Add,
                    handle,
                    position: index,
                    op,
                    old_op: None,
                    old_aabb: None,
                    new_aabb: Some(influence(op, &node)),
                    last: index + 1 == self.edits.len(),
                });
            }
            UndoAction::Restore { handle, op, node } => {
                let Some(index) = self.edits.iter().position(|edit| edit.handle == handle) else {
                    return false;
                };
                let current = influence(self.edits[index].op, &self.edits[index].node);
                self.edits[index].op = op;
                self.edits[index].node = node.clone();
                self.record(EditChange {
                    kind: ChangeKind::Replace,
                    handle,
                    position: index,
                    op,
                    old_op: None,
                    old_aabb: Some(current),
                    new_aabb: Some(influence(op, &node)),
                    last: index + 1 == self.edits.len(),
                });
            }
        }
        true
    }

    fn remove_internal(&mut self, handle: EditHandle, record_undo: bool) -> bool {
        let Some(index) = self.edits.iter().position(|edit| edit.handle == handle) else {
            return false;
        };
        let edit = self.edits.remove(index);
        if record_undo {
            self.history.push(UndoAction::Reinsert {
                index,
                edit: AuthoredEdit {
                    handle,
                    op: edit.op,
                    node: edit.node.clone(),
                },
            });
        }
        self.record(EditChange {
            kind: ChangeKind::Remove,
            handle,
            position: index,
            op: edit.op,
            old_op: Some(edit.op),
            old_aabb: Some(influence(edit.op, &edit.node)),
            new_aabb: None,
            last: index == self.edits.len(),
        });
        true
    }

    /// Merge a change for the same handle, so a dragged brush produces one
    /// old-to-final box instead of the space between every intermediate pose.
    fn record(&mut self, change: EditChange) {
        let Some(index) = self
            .pending
            .iter()
            .position(|pending| pending.handle == change.handle)
        else {
            self.pending.push(change);
            return;
        };
        let existing = self.pending[index];
        if existing.kind == ChangeKind::Add && change.kind == ChangeKind::Remove {
            // The edit never published; there is no net field change.
            self.pending.remove(index);
            return;
        }
        self.pending[index] = EditChange {
            kind: if existing.kind == ChangeKind::Add {
                ChangeKind::Add
            } else if change.kind == ChangeKind::Remove {
                ChangeKind::Remove
            } else {
                ChangeKind::Replace
            },
            handle: change.handle,
            position: change.position,
            op: change.op,
            old_op: existing.old_op.or(change.old_op),
            old_aabb: existing.old_aabb.or(change.old_aabb),
            new_aabb: change.new_aabb,
            last: change.last,
        };
    }

    /// Freeze the current state into a revision and start a new change batch.
    ///
    /// The base list is cloned and the authored suffix appended in order, so
    /// base edit ids and their packed tapes stay stable across revisions.
    pub fn freeze(&mut self) -> RevisionRef {
        let list = self.composed_list();
        let scene = list.to_node();
        let index = EditIndex::build(&list);
        let lipschitz = scene.lipschitz();
        let changes = std::mem::take(&mut self.pending);
        let scope = match changes.as_slice() {
            [] => RevisionScope::Unchanged,
            [change] if change.is_local() => RevisionScope::Local,
            _ => RevisionScope::Conservative,
        };
        self.number += 1;
        Arc::new(SceneRevision {
            number: self.number,
            scene,
            list,
            index,
            base_len: self.base_list.len(),
            scope,
            changes,
            lipschitz,
        })
    }

    /// Freeze only if a command is waiting; returns `None` otherwise.
    pub fn freeze_if_changed(&mut self) -> Option<RevisionRef> {
        if self.pending.is_empty() {
            None
        } else {
            Some(self.freeze())
        }
    }

    /// The composed authoring graph, for static backends and validation.
    pub fn scene(&self) -> Node {
        let mut list = self.base_list.clone();
        for edit in &self.edits {
            list.push(edit.op, edit.node.clone());
        }
        list.to_node()
    }
}

/// Blend-expanded world influence of one edit, matching [`crate::edit::Edit`].
pub fn influence(op: EditOp, node: &Node) -> Aabb {
    node.aabb().expand(op.blend())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    fn sphere(at: Vec3, r: f64) -> Node {
        Node::translate(at, Node::sphere(r))
    }

    #[test]
    fn appended_edits_keep_base_ids_and_fold_order() {
        let base = sphere(Vec3::ZERO, 1.0);
        let mut session = EditSession::new(base.clone()).expect("session");
        let add = session.add(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.5));
        let cut = session.add(EditOp::Subtract, sphere(Vec3::new(2.0, 0.0, 0.0), 0.2));
        let revision = session.freeze();
        assert_eq!(revision.base_len, 1);
        assert_eq!(revision.list.len(), 3);
        assert_eq!(revision.changes.len(), 2);
        assert_eq!(revision.scope, RevisionScope::Conservative);
        assert_eq!(revision.changes[0].handle, add);
        assert_eq!(revision.changes[1].handle, cut);
        assert_eq!(revision.list.edits()[1].op, EditOp::Union);
        assert_eq!(revision.list.edits()[2].op, EditOp::Subtract);
        // The base edit is unchanged, so its id and bounds survive.
        assert_eq!(
            revision.list.edits()[0].aabb,
            EditList::from_node(&base).unwrap().edits()[0].aabb
        );
    }

    #[test]
    fn a_single_trailing_change_is_local() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Union, sphere(Vec3::new(4.0, 0.0, 0.0), 0.5));
        session.freeze();
        session.replace(handle, EditOp::Union, sphere(Vec3::new(5.0, 0.0, 0.0), 0.5));
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes.len(), 1);
        let change = revision.changes[0];
        assert_eq!(change.kind, ChangeKind::Replace);
        assert_eq!(change.old_aabb.unwrap().center().x, 4.0);
        assert_eq!(change.new_aabb.unwrap().center().x, 5.0);
    }

    #[test]
    fn dragging_one_handle_coalesces_to_old_and_final_boxes() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Union, sphere(Vec3::new(3.0, 0.0, 0.0), 0.5));
        session.freeze();
        for x in [4.0, 5.0, 6.0] {
            session.replace(handle, EditOp::Union, sphere(Vec3::new(x, 0.0, 0.0), 0.5));
        }
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes.len(), 1);
        let change = revision.changes[0];
        assert_eq!(change.old_aabb.unwrap().center().x, 3.0);
        assert_eq!(change.new_aabb.unwrap().center().x, 6.0);
    }

    #[test]
    fn removing_the_last_edit_is_local_and_undo_restores_it() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Subtract, sphere(Vec3::new(2.0, 0.0, 0.0), 0.5));
        session.freeze();
        assert!(session.remove(handle));
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes[0].kind, ChangeKind::Remove);
        assert_eq!(revision.list.len(), 1);
        assert!(session.undo());
        let revision = session.freeze();
        assert_eq!(revision.list.len(), 2);
        assert_eq!(revision.list.edits()[1].op, EditOp::Subtract);
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes[0].kind, ChangeKind::Add);
    }

    #[test]
    fn changing_an_earlier_edit_is_conservative() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let first = session.add(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.4));
        session.add(EditOp::Union, sphere(Vec3::new(-2.0, 0.0, 0.0), 0.4));
        session.freeze();
        session.replace(first, EditOp::Union, sphere(Vec3::new(2.5, 0.0, 0.0), 0.4));
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Conservative);
        assert!(!revision.changes[0].last);
    }

    #[test]
    fn smooth_and_intersect_changes_are_conservative() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.5));
        session.freeze();
        session.replace(
            handle,
            EditOp::SmoothUnion { k: 0.5 },
            sphere(Vec3::new(2.0, 0.0, 0.0), 0.5),
        );
        assert_eq!(session.freeze().scope, RevisionScope::Conservative);
        session.replace(handle, EditOp::Intersect, sphere(Vec3::ONE, 0.5));
        assert_eq!(session.freeze().scope, RevisionScope::Conservative);
    }

    #[test]
    fn add_then_remove_before_freeze_has_no_net_change() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Union, sphere(Vec3::ONE, 0.3));
        assert!(session.remove(handle));
        let revision = session.freeze();
        assert!(revision.changes.is_empty());
        assert_eq!(revision.scope, RevisionScope::Unchanged);
        assert_eq!(revision.list.len(), 1);
        // Undo still walks the command history: the removal is undone first.
        assert!(session.undo());
        assert_eq!(session.len(), 1);
        let revision = session.freeze();
        assert_eq!(revision.list.len(), 2);
    }

    #[test]
    fn a_frozen_revision_keeps_commands_that_arrive_later() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        session.add(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.4));
        let first = session.freeze();
        session.add(EditOp::Union, sphere(Vec3::new(-2.0, 0.0, 0.0), 0.4));
        let second = session.freeze();
        assert_eq!(first.list.len(), 2);
        assert_eq!(second.list.len(), 3);
        assert_eq!(second.number, first.number + 1);
        assert_eq!(second.changes.len(), 1);
        assert_eq!(second.changes[0].handle, 2);
    }
}
