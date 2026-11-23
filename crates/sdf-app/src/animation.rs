//! Viewer-side continuous-animation demo.
//!
//! The demo drives the same [`AnimationScenario`] generator as
//! `clipmap_animation`, through a dedicated [`EditSession`] forked from the
//! authored scene. Undo history and recovery are isolated from the user; the
//! revision, coalescing, and publication machinery is the ordinary streaming
//! path.
//!
//! Publication is one-at-a-time: the demo freezes a target only when the
//! previous one published, which keeps the renderer's queue bounded. If a
//! target is rejected, [`AnimationDemo::on_failure`] restores the session from
//! the published revision, so the next target diffs published-to-latest instead
//! of replaying a change the renderer never showed.

use std::collections::VecDeque;

use sdf_core::PublishStats;
use sdf_core::animation_workload::{
    AnimationInstance, AnimationScenario, CameraSample, FIXED_STEP_S, sample_time, sequence_at,
};
use sdf_core::revision::{EditSession, RevisionRef, SceneRevision};

/// How many recent publication timestamps the HUD rate uses.
const RATE_WINDOW_S: f64 = 2.0;

pub struct AnimationDemo {
    pub scenario: AnimationScenario,
    instance: AnimationInstance,
    pub session: EditSession,
    /// Simulation time of the desired pose.
    pub time: f64,
    pub playing: bool,
    pub speed: f64,
    pub follow_camera: bool,
    pub overlay: bool,
    /// Advance one fixed sample while paused.
    step_once: bool,
    /// App seconds since start, for the publication-rate window.
    elapsed: f64,
    in_flight: bool,
    queued_revision: Option<u64>,
    prepared_revision: Option<RevisionRef>,
    /// One target prepared while the current target is in flight.
    ahead_revision: Option<RevisionRef>,
    ahead_time: f64,
    /// A reset must not be prepared ahead of an already-admitted pose.
    reset_pending: bool,
    stopping: bool,
    stopped: bool,
    pending_removal: bool,
    pending_time: f64,
    published_time: f64,
    pub published_cutter_sequence: Option<u64>,
    publication_events: VecDeque<f64>,
    pub last_dirty_cells: Vec<(u32, [u32; 3])>,
    pub last_dirty_total: u64,
    pub rebases: u64,
    pub publications: u64,
    pub queue_rejections: u64,
}

impl AnimationDemo {
    /// Install `scenario` on top of the session's current authored edits.
    pub fn new(scenario: AnimationScenario, authored: &EditSession, generation: u64) -> Self {
        let baseline = SceneRevision::build(
            generation,
            authored.composed_list(),
            authored.base_list().len(),
            Vec::new(),
            authored.handles().collect(),
        );
        let mut session = EditSession::from_edit_list(authored.base_list().clone());
        assert!(session.restore_from_revision(&baseline));
        let instance = AnimationInstance::install(scenario, &mut session);
        Self {
            scenario,
            instance,
            session,
            time: 0.0,
            playing: true,
            speed: 1.0,
            follow_camera: true,
            overlay: true,
            step_once: false,
            elapsed: 0.0,
            in_flight: false,
            queued_revision: None,
            prepared_revision: None,
            ahead_revision: None,
            ahead_time: 0.0,
            reset_pending: false,
            stopping: false,
            stopped: false,
            pending_removal: false,
            pending_time: 0.0,
            published_time: 0.0,
            published_cutter_sequence: None,
            publication_events: VecDeque::new(),
            last_dirty_cells: Vec::new(),
            last_dirty_total: 0,
            rebases: 0,
            publications: 0,
            queue_rejections: 0,
        }
    }

    pub fn objects(&self) -> usize {
        self.scenario.mover_count() + self.scenario.cutter_count()
    }

    pub fn camera(&self) -> CameraSample {
        self.instance.camera_at(self.desired_sample_time())
    }

    fn desired_sample_time(&self) -> f64 {
        sample_time(self.desired_sequence())
    }

    pub fn desired_sequence(&self) -> u64 {
        sequence_at(self.time)
    }

    pub fn prepared_cutter_sequence(&self) -> Option<u64> {
        (self.instance.cutter.is_some() && !self.pending_removal)
            .then(|| sequence_at(self.pending_time))
    }

    /// Cutter sequence for the target just handed to the renderer, which may be
    /// the prepared-ahead one rather than the currently displayed target.
    pub fn queued_cutter_sequence(&self) -> Option<u64> {
        let time = if self.ahead_revision.is_some() {
            self.ahead_time
        } else {
            self.pending_time
        };
        (self.instance.cutter.is_some() && !self.pending_removal).then(|| sequence_at(time))
    }

    /// Advance the clock before the frame samples the camera or cutter.
    ///
    /// `dt` is app seconds. Simulation time advances even while a target bakes:
    /// slowing the desired motion to the publication rate would make overload
    /// look smooth. Only the *latest* sample is applied, so there is no
    /// unbounded catch-up burst after a stall.
    pub fn advance(&mut self, dt: f64) {
        // Caller clocks can pause or receive invalid input; never fabricate a
        // minimum step or discard a long frame's elapsed wall time.
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        self.elapsed += dt;
        while self
            .publication_events
            .front()
            .is_some_and(|at| self.elapsed - *at > RATE_WINDOW_S)
        {
            self.publication_events.pop_front();
        }
        if self.playing && !self.stopping {
            self.time += dt * self.speed;
        }
        if self.step_once {
            self.time += FIXED_STEP_S;
            self.step_once = false;
        }
    }

    /// Freeze one target for the same source sample the frame camera used.
    pub fn prepare(&mut self) -> Option<RevisionRef> {
        if self.in_flight {
            if self.stopping || self.reset_pending || self.ahead_revision.is_some() {
                return None;
            }
            let sample = self.instance.sample_at(self.desired_sample_time());
            self.instance.apply(&mut self.session, &sample);
            let revision = self.session.freeze_if_changed()?;
            self.ahead_time = self.desired_sample_time();
            self.ahead_revision = Some(revision.clone());
            return Some(revision);
        }
        // A queue refusal did not undo freeze(): retry that exact immutable
        // target rather than waiting for another pose to create pending edits.
        if let Some(revision) = &self.prepared_revision {
            self.in_flight = true;
            self.queued_revision = Some(revision.number);
            return Some(revision.clone());
        }
        if self.stopped {
            return None;
        }
        self.pending_removal = self.stopping;
        if self.stopping {
            self.remove_movers();
        } else {
            let sample = self.instance.sample_at(self.desired_sample_time());
            self.instance.apply(&mut self.session, &sample);
        }
        let Some(revision) = self.session.freeze_if_changed() else {
            // After rejection, the published snapshot may already contain none
            // of our handles. That is a completed stop, requiring no new work.
            self.stopped = self.stopping;
            return None;
        };
        self.pending_time = self.desired_sample_time();
        self.in_flight = true;
        self.queued_revision = Some(revision.number);
        self.prepared_revision = Some(revision.clone());
        Some(revision)
    }

    /// Record a publication, releasing the one-in-flight slot.
    pub fn observe_published(&mut self, published: &PublishStats) {
        self.last_dirty_cells.clone_from(&published.dirty_cells);
        self.last_dirty_total = published.dirty_cells_total;
        let Some(queued) = self.queued_revision else {
            return;
        };
        if published.revision != queued {
            return;
        }
        let published_time = self.pending_time;
        let published_sequence = self.prepared_cutter_sequence();
        self.reset_pending = false;
        if let Some(ahead) = self.ahead_revision.take() {
            self.pending_time = self.ahead_time;
            self.in_flight = true;
            self.queued_revision = Some(ahead.number);
            self.prepared_revision = Some(ahead);
        } else {
            self.in_flight = false;
            self.queued_revision = None;
            self.prepared_revision = None;
        }
        self.stopped = self.pending_removal && !self.in_flight;
        self.published_time = published_time;
        self.published_cutter_sequence = published_sequence;
        self.publications += 1;
        self.publication_events.push_back(self.elapsed);
    }

    /// A rebuild reuses an immutable prepared target if it includes one.
    pub fn rebuild_revision(&mut self) -> RevisionRef {
        self.prepared_revision
            .clone()
            .unwrap_or_else(|| self.session.freeze())
    }

    /// A full rebuild adopted the session's current authored state. The old
    /// stream no longer owns an admitted target, so release its slot as well.
    pub fn observe_rebuilt(&mut self) {
        self.ahead_revision = None;
        self.reset_pending = false;
        if let Some(revision) = &self.prepared_revision {
            let revision = revision.number;
            self.queued_revision = Some(revision);
            self.observe_published(&PublishStats {
                revision,
                ..PublishStats::default()
            });
        } else if let Some(cutter) = self.instance.cutter {
            // Installation (including after a rejected initial target)
            // creates pose zero before the first prepared sample.
            self.published_cutter_sequence = self
                .session
                .edit(cutter.handle)
                .map(|_| self.published_cutter_sequence.unwrap_or(0));
        }
    }

    /// The renderer rejected or canceled the in-flight target.
    ///
    /// Restore the session from the published revision, so the next [`Self::prepare`]
    /// computes a published-to-latest difference. Returns true when a published
    /// revision was available and restored.
    pub fn on_failure(&mut self, published: Option<&SceneRevision>) -> bool {
        self.in_flight = false;
        self.queued_revision = None;
        self.prepared_revision = None;
        self.ahead_revision = None;
        self.reset_pending = false;
        let Some(published) = published else {
            return false;
        };
        if !self.session.restore_from_revision(published) {
            return false;
        }
        self.rebases += 1;
        // A failure before the movers ever published restores a revision that
        // does not contain their handles. Re-install them so the demo can make
        // progress instead of replacing handles that no longer exist.
        if !self.stopping
            && (self
                .instance
                .handles()
                .any(|handle| self.session.edit(handle).is_none())
                || self
                    .instance
                    .suffix
                    .iter()
                    .any(|(handle, _, _)| self.session.edit(*handle).is_none()))
        {
            self.remove_movers();
            // Reinstall the whole ordered scenario. Dropping the later cut
            // would silently change MoversThenCut into a trailing union.
            self.instance = AnimationInstance::install(self.scenario, &mut self.session);
        }
        true
    }

    /// The renderer's queue refused the revision (rare: queue missing).
    /// The prepared-ahead target could not be queued. The current in-flight
    /// target is untouched; restore the session to it so the next prepare
    /// recomputes the true published-to-latest difference.
    pub fn on_ahead_rejected(&mut self) {
        self.queue_rejections += 1;
        self.ahead_revision = None;
        if let Some(current) = self.prepared_revision.clone() {
            let _ = self.session.restore_from_revision(&current);
        }
    }

    pub fn on_queue_rejected(&mut self) {
        self.queue_rejections += 1;
        self.in_flight = false;
        self.queued_revision = None;
        self.ahead_revision = None;
    }

    pub fn step_once(&mut self) {
        if self.stopping {
            return;
        }
        self.playing = false;
        self.step_once = true;
    }

    /// Request removal after the admitted target publishes or fails. Keep
    /// ownership of its handles until the removal itself is acknowledged.
    pub fn request_stop(&mut self) {
        self.stopping = true;
        self.playing = false;
        self.step_once = false;
        self.ahead_revision = None;
    }

    pub fn is_stopping(&self) -> bool {
        self.stopping
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    fn remove_movers(&mut self) {
        for (handle, _, _) in self.instance.suffix.iter().rev() {
            self.session.remove(*handle);
        }
        let handles: Vec<_> = self.instance.handles().collect();
        for handle in handles.into_iter().rev() {
            self.session.remove(handle);
        }
    }

    /// Return to simulation time zero without removing the movers.
    pub fn reset(&mut self) {
        if self.stopping {
            return;
        }
        self.time = 0.0;
        self.step_once = false;
        self.ahead_revision = None;
        self.reset_pending = self.in_flight;
    }

    pub fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    /// Simulation age of the displayed geometry, in milliseconds.
    pub fn geometry_age_ms(&self) -> f64 {
        (self.time - self.published_time).max(0.0) * 1000.0
    }

    pub fn publication_rate_hz(&self) -> f64 {
        self.publication_events.len() as f64 / RATE_WINDOW_S
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdf_core::{Node, Vec3};
    use std::sync::Arc;

    fn session() -> EditSession {
        EditSession::new(Node::sphere(1.0)).unwrap()
    }

    fn step(demo: &mut AnimationDemo, dt: f64) -> Option<RevisionRef> {
        demo.advance(dt);
        demo.prepare()
    }

    fn publish(demo: &mut AnimationDemo, revision: &RevisionRef) {
        demo.observe_published(&PublishStats {
            revision: revision.number,
            ..PublishStats::default()
        });
    }

    #[test]
    fn paused_demo_drains_then_stays_idle_and_single_steps_once() {
        let session = session();
        let mut demo =
            AnimationDemo::new(AnimationScenario::FourMovers, &session, session.number());
        let revision = step(&mut demo, FIXED_STEP_S).unwrap();
        demo.playing = false;
        assert!(step(&mut demo, 1.0).is_none());
        publish(&mut demo, &revision);
        for _ in 0..20 {
            assert!(step(&mut demo, 1.0).is_none());
        }
        let history = demo.session.history_len();
        demo.step_once();
        let stepped = step(&mut demo, 1.0).unwrap();
        publish(&mut demo, &stepped);
        assert!(step(&mut demo, 1.0).is_none());
        assert_eq!(demo.session.history_len(), history);
    }

    #[test]
    fn stop_before_first_publication_keeps_removal_until_acknowledged() {
        let session = session();
        let mut demo =
            AnimationDemo::new(AnimationScenario::FourMovers, &session, session.number());
        let target = step(&mut demo, FIXED_STEP_S).unwrap();
        demo.request_stop();
        assert!(step(&mut demo, 0.5).is_none());
        assert!(!demo.is_stopped());
        assert_eq!(demo.session.len(), 4, "in-flight handles remain owned");
        publish(&mut demo, &target);
        let removal = step(&mut demo, 0.0).unwrap();
        assert!(removal.authored.is_empty());
        assert!(!demo.is_stopped());
        assert!(step(&mut demo, 0.5).is_none());
        publish(&mut demo, &removal);
        assert!(demo.is_stopped());
    }

    #[test]
    fn stop_during_later_pose_and_scenario_switch_wait_for_removal() {
        let session = session();
        let mut old =
            AnimationDemo::new(AnimationScenario::TrailingUnion, &session, session.number());
        let first = step(&mut old, FIXED_STEP_S).unwrap();
        publish(&mut old, &first);
        let second = step(&mut old, FIXED_STEP_S).unwrap();
        old.request_stop();
        assert!(step(&mut old, 1.0).is_none());
        publish(&mut old, &second);
        let removal = step(&mut old, 0.0).unwrap();
        assert!(removal.number > second.number);
        assert!(!old.is_stopped());
        publish(&mut old, &removal);
        assert!(old.is_stopped());
        let mut next = AnimationDemo::new(AnimationScenario::FourMovers, &session, removal.number);
        let installed = step(&mut next, 0.0).unwrap();
        assert_eq!(installed.authored.len(), 4);
        assert!(installed.number > removal.number);
    }

    #[test]
    fn initial_failure_restores_complete_ordered_scenario_suffix() {
        let mut session = session();
        let baseline = session.freeze();
        let mut demo =
            AnimationDemo::new(AnimationScenario::MoversThenCut, &session, session.number());
        let intended = demo.session.composed_list();
        assert!(step(&mut demo, 0.0).is_some());
        assert!(demo.on_failure(Some(&baseline)));
        assert_eq!(demo.instance.suffix.len(), 1);
        let recovered = step(&mut demo, 0.0).unwrap();
        assert_eq!(intended.len(), recovered.list.len());
        for (a, b) in intended.edits().iter().zip(recovered.list.edits()) {
            assert_eq!(a.op, b.op);
            assert_eq!(a.node, b.node);
        }
        for p in [Vec3::ZERO, Vec3::new(0.0, 20.0, 0.0)] {
            assert_eq!(intended.eval(p), recovered.list.eval(p));
        }
    }

    #[test]
    fn stop_after_initial_rejection_does_not_reinstall_movers() {
        let mut session = session();
        let baseline = session.freeze();
        let mut demo =
            AnimationDemo::new(AnimationScenario::MoversThenCut, &session, session.number());
        step(&mut demo, 0.0).unwrap();
        demo.request_stop();
        assert!(demo.on_failure(Some(&baseline)));
        assert!(step(&mut demo, 0.0).is_none());
        assert!(demo.is_stopped());
        assert!(demo.session.is_empty());
    }

    #[test]
    fn queue_refusal_retries_same_target_even_while_paused_or_stopping() {
        let session = session();
        let mut demo =
            AnimationDemo::new(AnimationScenario::TrailingUnion, &session, session.number());
        demo.playing = false;
        let target = step(&mut demo, 0.0).unwrap();
        demo.on_queue_rejected();
        demo.request_stop();
        let retried = step(&mut demo, 1.0).unwrap();
        assert!(Arc::ptr_eq(&target, &retried));
        publish(&mut demo, &retried);
        let removal = step(&mut demo, 0.0).unwrap();
        assert!(removal.authored.is_empty());
    }

    #[test]
    fn one_ahead_target_promotes_after_publication() {
        let session = session();
        let mut demo =
            AnimationDemo::new(AnimationScenario::TrailingUnion, &session, session.number());
        let first = step(&mut demo, FIXED_STEP_S).unwrap();
        let ahead = step(&mut demo, FIXED_STEP_S).unwrap();
        assert!(ahead.number > first.number);
        assert!(demo.is_in_flight());
        publish(&mut demo, &first);
        assert_eq!(demo.publications, 1);
        assert!(demo.is_in_flight(), "the ahead target is now in flight");
        publish(&mut demo, &ahead);
        assert_eq!(demo.publications, 2);
        assert!(!demo.is_in_flight());
    }

    #[test]
    fn reset_waits_for_admitted_pose_and_does_not_fake_publication() {
        let session = session();
        let mut demo =
            AnimationDemo::new(AnimationScenario::TrailingUnion, &session, session.number());
        let admitted = step(&mut demo, 1.0).unwrap();
        demo.playing = false;
        demo.reset();
        assert!(step(&mut demo, 0.0).is_none());
        publish(&mut demo, &admitted);
        assert_eq!(demo.published_time, 1.0);
        let reset = step(&mut demo, 0.0).unwrap();
        assert_ne!(reset.list.edits()[1].node, admitted.list.edits()[1].node);
        publish(&mut demo, &reset);
        assert_eq!(demo.published_time, 0.0);
        assert!(step(&mut demo, 0.0).is_none());
    }

    #[test]
    fn continuous_samples_do_not_grow_undo_and_clock_uses_full_elapsed_time() {
        let session = session();
        let mut demo =
            AnimationDemo::new(AnimationScenario::FourMovers, &session, session.number());
        let history = demo.session.history_len();
        for _ in 0..600 {
            let revision = step(&mut demo, FIXED_STEP_S).unwrap();
            publish(&mut demo, &revision);
        }
        assert_eq!(demo.session.history_len(), history);
        let before = demo.time;
        let revision = step(&mut demo, 2.0).unwrap();
        assert!((demo.time - before - 2.0).abs() < 1e-9);
        publish(&mut demo, &revision);
        assert!(step(&mut demo, f64::NAN).is_none());
        assert!(step(&mut demo, -1.0).is_none());
        assert!(demo.time.is_finite());
    }

    #[test]
    fn rebuild_releases_old_stream_target_before_removal() {
        let session = session();
        let mut demo =
            AnimationDemo::new(AnimationScenario::FourMovers, &session, session.number());
        step(&mut demo, FIXED_STEP_S).unwrap();
        demo.request_stop();
        demo.observe_rebuilt();
        let removal = step(&mut demo, 0.0).unwrap();
        assert!(removal.authored.is_empty());
        publish(&mut demo, &removal);
        assert!(demo.is_stopped());
    }

    #[test]
    fn cutter_sequence_follows_published_geometry_through_rebuild_and_removal() {
        let session = session();
        let mut demo =
            AnimationDemo::new(AnimationScenario::CapsuleWalk, &session, session.number());
        assert_eq!(demo.published_cutter_sequence, None);
        demo.rebuild_revision();
        demo.observe_rebuilt();
        assert_eq!(demo.published_cutter_sequence, Some(0));

        let pose = step(&mut demo, FIXED_STEP_S).unwrap();
        assert_eq!(demo.prepared_cutter_sequence(), Some(1));
        assert_eq!(demo.published_cutter_sequence, Some(0));
        publish(&mut demo, &pose);
        assert_eq!(demo.published_cutter_sequence, Some(1));

        let pose = step(&mut demo, FIXED_STEP_S).unwrap();
        assert_eq!(demo.rebuild_revision().number, pose.number);
        demo.observe_rebuilt();
        assert_eq!(demo.published_cutter_sequence, Some(2));

        demo.request_stop();
        let removal = demo.prepare().unwrap();
        assert_eq!(demo.prepared_cutter_sequence(), None);
        publish(&mut demo, &removal);
        assert_eq!(demo.published_cutter_sequence, None);
    }
}
