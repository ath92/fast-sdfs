use sdf_core::animation_state::{AuthoredState, RevisionDriver};
use sdf_core::{EditList, EditOp, EditSession, Node, SceneRevision, Vec3};

fn base() -> EditList {
    EditList::new(Node::cuboid(Vec3::splat(100.0)))
}

fn sphere(x: f64, radius: f64) -> Node {
    Node::translate(Vec3::new(x, 0.0, 0.0), Node::sphere(radius))
}

#[test]
fn rejected_targets_never_recycle_a_revision_generation() {
    let mut session = EditSession::from_edit_list(base());
    let handle = session.add(EditOp::Union, sphere(1.0, 0.4));
    let published = session.freeze();
    session.replace(handle, EditOp::Union, sphere(1.0, 0.6));
    let rejected = session.freeze();
    assert!(session.restore_from_revision(&published));
    session.replace(handle, EditOp::Union, sphere(1.0, 0.8));
    let retry = session.freeze();
    assert!(retry.number > rejected.number);
    assert_ne!(
        retry.list.edits().last().unwrap().node,
        rejected.list.edits().last().unwrap().node
    );

    // More than one restore must retain the same high-water mark.
    assert!(session.restore_from_revision(&published));
    assert!(session.restore_from_revision(&published));
    session.replace(handle, EditOp::Union, sphere(1.0, 0.9));
    assert!(session.freeze().number > retry.number);

    let mut fresh = EditSession::from_edit_list(base());
    assert!(fresh.restore_from_revision(&retry));
    fresh.replace(handle, EditOp::Union, sphere(1.0, 1.0));
    assert!(fresh.freeze().number > retry.number);
}

#[test]
fn restored_and_reset_handles_are_unique_and_never_reallocated() {
    let mut source = EditSession::from_edit_list(base());
    let existing = source.add(EditOp::Union, Node::sphere(0.4));
    let revision = source.freeze();
    let mut restored = EditSession::from_edit_list(base());
    assert!(restored.restore_from_revision(&revision));
    let added = restored.add(EditOp::Union, Node::sphere(0.5));
    assert!(added > existing);
    assert!(restored.restore_from_revision(&revision));
    let next = restored.add(EditOp::Union, Node::sphere(0.6));
    assert!(next > added);
    assert!(restored.set_authored(source.authored()));
    assert!(restored.add(EditOp::Union, Node::sphere(0.7)) > next);
}

#[test]
fn restore_rejects_equal_length_different_base_and_malformed_snapshots_atomically() {
    let mut source = EditSession::from_edit_list(base());
    source.add(EditOp::Union, Node::sphere(0.4));
    source.add(EditOp::Union, Node::sphere(0.5));
    let revision = source.freeze();
    let mut other = EditSession::from_edit_list(EditList::new(Node::sphere(100.0)));
    assert_eq!(other.base_list().len(), revision.base_len);
    assert!(!other.restore_from_revision(&revision));
    assert!(other.is_empty());

    let mut destination = EditSession::from_edit_list(base());
    let keep = destination.add(EditOp::Subtract, Node::sphere(0.2));
    let before = destination.authored();
    for handles in [vec![1, 1], vec![0, 2], vec![1, u64::MAX], vec![1]] {
        let mut malformed = (*revision).clone();
        malformed.authored = handles;
        assert!(!destination.restore_from_revision(&malformed));
        assert_eq!(destination.authored(), before);
        assert_eq!(destination.edit(keep).unwrap().0, EditOp::Subtract);
    }
    let mut malformed = (*revision).clone();
    malformed.base_len = malformed.list.len() + 1;
    assert!(!destination.restore_from_revision(&malformed));
    assert_eq!(destination.authored(), before);
    assert!(!destination.set_authored(vec![
        (1, EditOp::Union, Node::sphere(1.0)),
        (1, EditOp::Union, Node::sphere(2.0))
    ]));
    assert_eq!(destination.authored(), before);
}

#[test]
fn identical_replacement_neither_publishes_nor_consumes_undo() {
    let mut session = EditSession::from_edit_list(base());
    let node = sphere(2.0, 0.4);
    let handle = session.add(EditOp::Union, node.clone());
    let first = session.freeze();
    assert!(!session.replace(handle, EditOp::Union, node.clone()));
    assert!(!session.replace_transient(handle, EditOp::Union, node));
    assert_eq!(session.history_len(), 1);
    assert!(session.freeze_if_changed().is_none());
    assert_eq!(session.number(), first.number);
    assert!(session.undo());
    assert!(session.is_empty());
}

#[test]
fn ten_thousand_simulation_samples_preserve_user_undo_without_history_growth() {
    let mut session = EditSession::from_edit_list(base());
    let user = session.add(EditOp::Subtract, sphere(0.0, 0.3));
    session.replace(user, EditOp::Subtract, sphere(1.0, 0.3));
    let movers: Vec<_> = (0..4)
        .map(|slot| session.add(EditOp::Union, sphere(slot as f64, 0.4)))
        .collect();
    session.freeze();
    let history_len = session.history_len();
    for tick in 1..=10_000 {
        for (slot, handle) in movers.iter().enumerate() {
            assert!(session.replace_transient(
                *handle,
                EditOp::Union,
                sphere(slot as f64 + tick as f64 * 0.001, 0.4)
            ));
        }
        let revision = session.freeze_if_changed().expect("new sample");
        assert_eq!(revision.changes.len(), movers.len());
        assert_eq!(session.len(), 5);
        assert_eq!(session.history_len(), history_len);
    }
    // Undo the four authored mover additions, then the user's own change.
    for _ in &movers {
        assert!(session.undo());
    }
    assert!(session.undo());
    assert_eq!(session.edit(user).unwrap().1, &sphere(0.0, 0.3));
}

#[test]
fn driver_rebuilds_an_aged_refit_index_and_transient_samples_preserve_undo() {
    let mut driver = RevisionDriver::new(base());
    let handle = driver.add(EditOp::Union, sphere(1.0, 0.4)).unwrap();
    let revision = driver.admit().unwrap().unwrap();
    assert!(driver.on_published(revision.number));
    let mut rebuilds = 0;
    for tick in 1..=600 {
        driver.replace_transient(
            handle,
            EditOp::Union,
            sphere(1.0 + tick as f64 * 0.001, 0.4),
        );
        let revision = driver.admit().unwrap().unwrap();
        rebuilds += usize::from(revision.prep.index_rebuilt);
        assert!(driver.on_published(revision.number));
        assert_eq!(driver.desired().history_len(), 1);
    }
    assert!(rebuilds > 0, "an index with over 512 refits must rebuild");
    assert!(rebuilds < 10, "ordinary poses should usually refit");
    assert!(driver.undo());
    assert!(driver.desired().is_empty());
}

#[test]
fn driver_adoption_rejects_wrong_base_and_duplicate_handles() {
    let revision = SceneRevision::from_list(5, base());
    assert!(
        std::panic::catch_unwind(|| RevisionDriver::from_published(
            EditList::new(Node::sphere(2.0)),
            &revision
        ))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| AuthoredState::from_edits(vec![
            (1, EditOp::Union, Node::sphere(1.0)),
            (1, EditOp::Subtract, Node::sphere(0.5))
        ]))
        .is_err()
    );

    // Default is a usable empty state; handle zero remains reserved.
    let mut state = AuthoredState::default();
    assert_eq!(state.add(EditOp::Union, Node::sphere(0.5), 1), Some(1));
}
