//! Continuous-animation scenarios shared by the benchmark harness and viewer.
//!
//! A scenario is a deterministic, GPU-independent description of *desired*
//! geometry and camera state at a simulation time. It deliberately contains no
//! clocks, no I/O, and no renderer: the caller owns elapsed time and decides
//! when a desired sample is applied. That keeps the benchmark and the
//! interactive demo on the same commands, which is what makes their numbers
//! comparable.
//!
//! Two properties are load-bearing:
//!
//! - **Simulation time is sampled at a fixed 60 Hz.** Animation does not
//!   advance only when a revision publishes; otherwise overload would look
//!   smooth by slowing the simulation itself. [`sequence_at`] is the single
//!   definition of a sample index.
//! - **Desired state is pure.** Every pose is a closed-form function of time,
//!   so a replay can start at any sample without history, and a real-time run
//!   can skip intermediate samples without changing where the object ends up.
//!
//! See `docs/continuous-animation-plan.md` for the milestone this supports.

use crate::edit::EditOp;
use crate::math::{Aabb, Vec3};
use crate::revision::{EditHandle, EditSession};
use crate::scene::Node;

/// Simulation rate. Every scenario samples desired state at this rate.
pub const SIMULATION_HZ: u32 = 60;
/// Seconds between consecutive simulation samples.
pub const FIXED_STEP_S: f64 = 1.0 / SIMULATION_HZ as f64;

/// Sample index for a wall-clock simulation time.
///
/// The small epsilon keeps exact sample boundaries stable despite repeated
/// additions of `FIXED_STEP_S`; `t * 60` for `t = 1/60` can land just below an
/// integer in floating point.
pub fn sequence_at(time_s: f64) -> u64 {
    if !time_s.is_finite() || time_s <= 0.0 {
        return 0;
    }
    (time_s * SIMULATION_HZ as f64 + 1e-9).floor() as u64
}

/// Simulation time of sample `sequence`.
pub fn sample_time(sequence: u64) -> f64 {
    sequence as f64 * FIXED_STEP_S
}

/// One scalar motion curve, evaluated from simulation time alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MotionPath {
    /// Stationary at a point.
    Fixed(Vec3),
    /// Ping-pong along a segment. `period_s` is one there-and-back cycle.
    Line { from: Vec3, to: Vec3, period_s: f64 },
    /// Horizontal circle around `center`; `period_s` is one full orbit.
    Orbit {
        center: Vec3,
        radius: f64,
        period_s: f64,
        phase: f64,
    },
    /// Vertical bob centred on `center`.
    Bob {
        center: Vec3,
        amplitude: f64,
        period_s: f64,
        phase: f64,
    },
}

impl MotionPath {
    /// Centre position at simulation time `t`.
    pub fn position_at(&self, t: f64) -> Vec3 {
        match *self {
            Self::Fixed(p) => p,
            Self::Line { from, to, period_s } => {
                let cycle = period_s.max(1e-6);
                // Triangle wave in [0, 1]: 0 -> 1 -> 0 over one period.
                let u = (t / cycle).rem_euclid(1.0);
                let s = 1.0 - (2.0 * u - 1.0).abs();
                from.lerp(to, s)
            }
            Self::Orbit {
                center,
                radius,
                period_s,
                phase,
            } => {
                let angle = std::f64::consts::TAU * (t / period_s.max(1e-6) + phase);
                center + Vec3::new(angle.cos() * radius, 0.0, angle.sin() * radius)
            }
            Self::Bob {
                center,
                amplitude,
                period_s,
                phase,
            } => {
                let angle = std::f64::consts::TAU * (t / period_s.max(1e-6) + phase);
                center + Vec3::Y * (amplitude * angle.sin())
            }
        }
    }

    /// Peak speed of the path in metres per second.
    pub fn speed(&self) -> f64 {
        match *self {
            Self::Fixed(_) => 0.0,
            Self::Line { from, to, period_s } => 2.0 * (to - from).length() / period_s.max(1e-6),
            Self::Orbit {
                radius, period_s, ..
            } => std::f64::consts::TAU * radius / period_s.max(1e-6),
            Self::Bob {
                amplitude,
                period_s,
                ..
            } => std::f64::consts::TAU * amplitude / period_s.max(1e-6),
        }
    }

    /// World box the path centre can occupy, before the mover's radius.
    pub fn swept_aabb(&self) -> Aabb {
        match *self {
            Self::Fixed(p) => Aabb::new(p, p),
            Self::Line { from, to, .. } => Aabb::new(from.min(to), from.max(to)),
            Self::Orbit { center, radius, .. } => {
                Aabb::new(center - Vec3::splat(radius), center + Vec3::splat(radius))
            }
            Self::Bob {
                center, amplitude, ..
            } => Aabb::new(center - Vec3::Y * amplitude, center + Vec3::Y * amplitude),
        }
    }
}

/// Radius over time. Radius changes exercise the same-AABB /
/// same-centre parameter path a shape edit takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RadiusPath {
    Fixed(f64),
    Pulse {
        base: f64,
        amplitude: f64,
        period_s: f64,
        phase: f64,
    },
}

impl RadiusPath {
    pub fn radius_at(&self, t: f64) -> f64 {
        match *self {
            Self::Fixed(r) => r,
            Self::Pulse {
                base,
                amplitude,
                period_s,
                phase,
            } => {
                let angle = std::f64::consts::TAU * (t / period_s.max(1e-6) + phase);
                (base + amplitude * angle.sin()).max(0.01)
            }
        }
    }

    pub fn bounds(&self) -> (f64, f64) {
        match *self {
            Self::Fixed(r) => (r, r),
            Self::Pulse {
                base, amplitude, ..
            } => ((base - amplitude).max(0.01), base + amplitude),
        }
    }
}

/// One ordered CSG edit whose centre and radius move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoverSpec {
    pub op: EditOp,
    pub motion: MotionPath,
    pub radius: RadiusPath,
}

impl MoverSpec {
    pub fn sphere(op: EditOp, motion: MotionPath, radius: f64) -> Self {
        Self {
            op,
            motion,
            radius: RadiusPath::Fixed(radius),
        }
    }

    /// Maximum radius over the whole animation.
    pub fn max_radius(&self) -> f64 {
        self.radius.bounds().1
    }

    /// Conservative box the surface can occupy over the whole animation.
    pub fn swept_aabb(&self) -> Aabb {
        self.motion
            .swept_aabb()
            .expand(self.max_radius() + self.op.blend())
    }

    pub fn pose_at(&self, handle: EditHandle, t: f64) -> MoverPose {
        MoverPose {
            handle,
            op: self.op,
            center: self.motion.position_at(t),
            radius: self.radius.radius_at(t),
        }
    }
}

/// Desired state of one mover at one sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoverPose {
    pub handle: EditHandle,
    pub op: EditOp,
    pub center: Vec3,
    pub radius: f64,
}

impl MoverPose {
    pub fn node(&self) -> Node {
        Node::translate(self.center, Node::sphere(self.radius))
    }

    /// Blend-expanded world influence of this pose.
    pub fn influence(&self) -> Aabb {
        Aabb::new(
            self.center - Vec3::splat(self.radius),
            self.center + Vec3::splat(self.radius),
        )
        .expand(self.op.blend())
    }
}

/// A camera pose the benchmark and viewer both replay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraSample {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_y: f64,
}

impl CameraSample {
    pub fn forward(&self) -> Vec3 {
        (self.target - self.eye).normalize_or_zero()
    }
}

/// Closed-form camera route.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CameraPath {
    /// No camera motion: the render-only control.
    Static { eye: Vec3, target: Vec3 },
    /// Descend/ascend through a segment, looking at a fixed target.
    Line {
        from: Vec3,
        to: Vec3,
        target: Vec3,
        period_s: f64,
    },
    /// Orbit at `radius` around `center`, looking at `look_at`.
    Orbit {
        center: Vec3,
        radius: f64,
        height: f64,
        look_at: Vec3,
        period_s: f64,
    },
}

impl CameraPath {
    pub fn eye_at(&self, t: f64) -> Vec3 {
        match *self {
            Self::Static { eye, .. } => eye,
            Self::Line {
                from, to, period_s, ..
            } => {
                let u = (t / period_s.max(1e-6)).rem_euclid(1.0);
                let s = 1.0 - (2.0 * u - 1.0).abs();
                from.lerp(to, s)
            }
            Self::Orbit {
                center,
                radius,
                height,
                period_s,
                ..
            } => {
                let angle = std::f64::consts::TAU * (t / period_s.max(1e-6));
                center + Vec3::new(angle.cos() * radius, height, angle.sin() * radius)
            }
        }
    }

    pub fn target_at(&self, _t: f64) -> Vec3 {
        match *self {
            Self::Static { target, .. } => target,
            Self::Line { target, .. } => target,
            Self::Orbit { look_at, .. } => look_at,
        }
    }

    pub fn sample_at(&self, t: f64, fov_y: f64) -> CameraSample {
        CameraSample {
            eye: self.eye_at(t),
            target: self.target_at(t),
            fov_y,
        }
    }
}

/// One scenario from the plan's progression table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimationScenario {
    /// Render-only control at a static camera and static world.
    StaticControl,
    /// Moving camera over a static world: recentering cost alone.
    CameraOnly,
    /// One trailing hard-union sphere crossing terrain.
    TrailingUnion,
    /// One trailing hard-subtraction sphere/tunnel.
    TrailingSubtract,
    /// One mover followed by a later static subtraction in the ordered list.
    MoversThenCut,
    /// Four independent movers.
    FourMovers,
    /// Sixteen independent movers.
    SixteenMovers,
    /// Movers plus continuous camera translation.
    MoversAndCamera,
    /// One fast mover crossing level windows and fine-patch edges.
    BoundaryCrossing,
    /// Sixteen fast movers, fast camera, and a deliberately small budget.
    Overload,
    /// Fast camera flight only, for recenter stress.
    FastFlight,
}

impl AnimationScenario {
    pub const ALL: [Self; 11] = [
        Self::StaticControl,
        Self::CameraOnly,
        Self::TrailingUnion,
        Self::TrailingSubtract,
        Self::MoversThenCut,
        Self::FourMovers,
        Self::SixteenMovers,
        Self::MoversAndCamera,
        Self::BoundaryCrossing,
        Self::Overload,
        Self::FastFlight,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::StaticControl => "static_control",
            Self::CameraOnly => "camera_only",
            Self::TrailingUnion => "trailing_union",
            Self::TrailingSubtract => "trailing_subtract",
            Self::MoversThenCut => "movers_then_cut",
            Self::FourMovers => "four_movers",
            Self::SixteenMovers => "sixteen_movers",
            Self::MoversAndCamera => "movers_and_camera",
            Self::BoundaryCrossing => "boundary_crossing",
            Self::Overload => "overload",
            Self::FastFlight => "fast_flight",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|scenario| scenario.name() == name)
    }

    pub fn purpose(self) -> &'static str {
        match self {
            Self::StaticControl => "render-only control at the same view and detail",
            Self::CameraOnly => "isolates recentering and entering-band work",
            Self::TrailingUnion => "trailing union fast-path baseline",
            Self::TrailingSubtract => "restore the old cut location, clear the new one",
            Self::MoversThenCut => "non-trailing mover with later CSG operations",
            Self::FourMovers => "multi-handle batch every simulation tick",
            Self::SixteenMovers => "larger multi-handle batch",
            Self::MoversAndCamera => "geometry changes and recenters together",
            Self::BoundaryCrossing => "duplicated faces, aliases, LOD boundaries",
            Self::Overload => "bounded queues, freshness policy, convergence",
            Self::FastFlight => "recenter stress without edits",
        }
    }

    /// Number of independently animated handles.
    pub fn mover_count(self) -> usize {
        match self {
            Self::StaticControl | Self::CameraOnly | Self::FastFlight => 0,
            Self::TrailingUnion | Self::TrailingSubtract | Self::MoversThenCut => 1,
            Self::FourMovers => 4,
            Self::SixteenMovers | Self::MoversAndCamera | Self::Overload => 16,
            Self::BoundaryCrossing => 1,
        }
    }

    /// True for scenarios whose movers are followed by a later CSG operation,
    /// which the current stream proof treats conservatively.
    pub fn has_later_ops(self) -> bool {
        matches!(self, Self::MoversThenCut)
    }

    pub fn camera_path(self) -> CameraPath {
        let hero = CameraPath::Static {
            eye: Vec3::new(0.0, 3.0, 18.0),
            target: Vec3::new(0.0, 2.0, 0.0),
        };
        match self {
            Self::StaticControl | Self::TrailingUnion | Self::TrailingSubtract => hero,
            Self::MoversThenCut | Self::FourMovers | Self::SixteenMovers => hero,
            Self::CameraOnly | Self::MoversAndCamera => CameraPath::Orbit {
                center: Vec3::new(0.0, 2.0, 0.0),
                radius: 18.0,
                height: 2.0,
                look_at: Vec3::new(0.0, 2.0, 0.0),
                period_s: 24.0,
            },
            // 24 m of travel per 12 s half-cycle: it repeatedly crosses level-0
            // and level-1 window edges at a normal walking-to-running speed.
            Self::BoundaryCrossing => CameraPath::Line {
                from: Vec3::new(-12.0, 3.0, 20.0),
                to: Vec3::new(12.0, 3.0, 20.0),
                target: Vec3::new(0.0, 2.0, 0.0),
                period_s: 8.0,
            },
            Self::Overload => CameraPath::Orbit {
                center: Vec3::new(0.0, 2.0, 0.0),
                radius: 12.0,
                height: 2.0,
                look_at: Vec3::new(0.0, 2.0, 0.0),
                period_s: 3.0,
            },
            Self::FastFlight => CameraPath::Orbit {
                center: Vec3::new(0.0, 30.0, 0.0),
                radius: 160.0,
                height: -28.0,
                look_at: Vec3::new(0.0, 0.0, -60.0),
                period_s: 6.0,
            },
        }
    }

    pub fn fov_y(self) -> f64 {
        if self == Self::FastFlight {
            55.0_f64.to_radians()
        } else {
            45.0_f64.to_radians()
        }
    }

    pub fn movers(self) -> Vec<MoverSpec> {
        let orbit = |center: Vec3, radius: f64, period_s: f64, phase: f64| MotionPath::Orbit {
            center,
            radius,
            period_s,
            phase,
        };
        let line = |from: Vec3, to: Vec3, period_s: f64| MotionPath::Line { from, to, period_s };
        let pulse = |base: f64, amplitude: f64, period_s: f64, phase: f64| RadiusPath::Pulse {
            base,
            amplitude,
            period_s,
            phase,
        };
        match self {
            Self::StaticControl | Self::CameraOnly | Self::FastFlight => Vec::new(),
            Self::TrailingUnion => vec![MoverSpec {
                op: EditOp::Union,
                motion: orbit(Vec3::new(0.0, 1.6, 0.0), 6.0, 12.0, 0.0),
                radius: pulse(0.55, 0.2, 7.0, 0.0),
            }],
            Self::TrailingSubtract => vec![MoverSpec {
                op: EditOp::Subtract,
                motion: orbit(Vec3::new(0.0, 0.4, 0.0), 5.0, 10.0, 0.0),
                radius: RadiusPath::Fixed(0.8),
            }],
            Self::MoversThenCut => vec![MoverSpec {
                op: EditOp::Union,
                motion: orbit(Vec3::new(0.0, 1.6, 0.0), 4.0, 9.0, 0.0),
                radius: RadiusPath::Fixed(0.5),
            }],
            Self::FourMovers => (0..4)
                .map(|index| MoverSpec {
                    op: EditOp::Union,
                    motion: orbit(
                        Vec3::new(0.0, 1.5 + 0.9 * index as f64, 0.0),
                        5.0 + 2.0 * index as f64,
                        9.0 + 2.0 * index as f64,
                        index as f64 / 4.0,
                    ),
                    radius: RadiusPath::Fixed(0.5),
                })
                .collect(),
            Self::SixteenMovers => (0..16)
                .map(|index| {
                    let ring = index / 8;
                    MoverSpec {
                        op: EditOp::Union,
                        motion: orbit(
                            Vec3::new(0.0, 1.5 + 2.0 * ring as f64, 0.0),
                            8.0 + 12.0 * ring as f64,
                            14.0 + (index % 8) as f64,
                            index as f64 / 16.0,
                        ),
                        radius: RadiusPath::Fixed(0.45),
                    }
                })
                .collect(),
            Self::MoversAndCamera => (0..16)
                .map(|index| {
                    let ring = index / 8;
                    MoverSpec {
                        op: EditOp::Union,
                        motion: orbit(
                            Vec3::new(0.0, 1.5 + 2.0 * ring as f64, 0.0),
                            9.0 + 10.0 * ring as f64,
                            12.0 + (index % 8) as f64,
                            index as f64 / 16.0,
                        ),
                        radius: RadiusPath::Fixed(0.5),
                    }
                })
                .collect(),
            Self::BoundaryCrossing => vec![MoverSpec {
                op: EditOp::Union,
                motion: line(Vec3::new(-22.0, 2.0, 0.0), Vec3::new(22.0, 2.0, 0.0), 12.0),
                radius: pulse(0.7, 0.3, 5.0, 0.25),
            }],
            Self::Overload => (0..16)
                .map(|index| MoverSpec {
                    // Overload is a scheduling stress, not a conservative-scope
                    // test: keep every mover a union so the batch tier can
                    // publish and the failure mode is backlog, not rejection.
                    op: EditOp::Union,
                    motion: orbit(
                        Vec3::new(0.0, 1.5 + 3.0 * (index % 3) as f64, 0.0),
                        6.0 + 2.0 * (index % 8) as f64,
                        2.5 + 0.15 * index as f64,
                        index as f64 / 16.0,
                    ),
                    radius: RadiusPath::Fixed(0.6),
                })
                .collect(),
        }
    }

    /// Static ordered edits appended after the movers.
    ///
    /// `MoversThenCut` uses one to place a later CSG operation after the mover,
    /// which is what makes the mover non-trailing.
    pub fn suffix_ops(self) -> Vec<(EditOp, Node)> {
        match self {
            Self::MoversThenCut => vec![(
                EditOp::Subtract,
                Node::translate(Vec3::new(7.0, 2.0, 0.0), Node::sphere(1.2)),
            )],
            _ => Vec::new(),
        }
    }
}

/// One desired simulation sample.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationSample {
    pub time_s: f64,
    pub sequence: u64,
    pub movers: Vec<MoverPose>,
}

impl AnimationSample {
    pub fn pose(&self, handle: EditHandle) -> Option<MoverPose> {
        self.movers
            .iter()
            .copied()
            .find(|pose| pose.handle == handle)
    }
}

/// A mover installed into a session with its stable handle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstalledMover {
    pub handle: EditHandle,
    pub spec: MoverSpec,
}

/// A scenario bound to concrete handles in one [`EditSession`].
#[derive(Clone, Debug)]
pub struct AnimationInstance {
    pub scenario: AnimationScenario,
    pub movers: Vec<InstalledMover>,
    pub suffix: Vec<(EditHandle, EditOp, Node)>,
}

impl AnimationInstance {
    /// Append the scenario's movers and static suffix to `session`, in order.
    ///
    /// The returned instance keeps every stable handle. Installing is
    /// deterministic: the same base list and scenario always produce the same
    /// handle order and the same pose at a given sample.
    pub fn install(scenario: AnimationScenario, session: &mut EditSession) -> Self {
        let specs = scenario.movers();
        let mut movers = Vec::with_capacity(specs.len());
        for spec in specs {
            let node = spec.pose_at(0, 0.0).node();
            let handle = session.add(spec.op, node);
            movers.push(InstalledMover { handle, spec });
        }
        let suffix = scenario
            .suffix_ops()
            .into_iter()
            .map(|(op, node)| {
                let handle = session.add(op, node.clone());
                (handle, op, node)
            })
            .collect();
        Self {
            scenario,
            movers,
            suffix,
        }
    }

    pub fn handles(&self) -> impl Iterator<Item = EditHandle> + '_ {
        self.movers.iter().map(|mover| mover.handle)
    }

    /// Bind a scenario to handles authored by a caller-owned sink.
    ///
    /// [`Self::install`] is the session path; this is the equivalent for the
    /// benchmark's [`crate::animation_state::RevisionDriver`], which assigns
    /// handles itself so the desired-state queue owns admission.
    pub fn bind(
        scenario: AnimationScenario,
        handles: impl IntoIterator<Item = EditHandle>,
        suffix: Vec<(EditHandle, EditOp, Node)>,
    ) -> Self {
        let movers: Vec<InstalledMover> = scenario
            .movers()
            .into_iter()
            .zip(handles)
            .map(|(spec, handle)| InstalledMover { handle, spec })
            .collect();
        Self {
            scenario,
            movers,
            suffix,
        }
    }

    /// Desired poses at simulation time `t`.
    pub fn sample_at(&self, t: f64) -> AnimationSample {
        AnimationSample {
            time_s: t,
            sequence: sequence_at(t),
            movers: self
                .movers
                .iter()
                .map(|mover| mover.spec.pose_at(mover.handle, t))
                .collect(),
        }
    }

    pub fn camera_at(&self, t: f64) -> CameraSample {
        self.scenario
            .camera_path()
            .sample_at(t, self.scenario.fov_y())
    }

    /// Conservative box containing every pose of one handle, for reporting.
    pub fn swept_aabb(&self, handle: EditHandle) -> Option<Aabb> {
        self.movers
            .iter()
            .find(|mover| mover.handle == handle)
            .map(|mover| mover.spec.swept_aabb())
    }

    /// Apply every pose in `sample` to `session`, preserving fold order.
    ///
    /// Handles are replaced, not removed and re-added: a transform keeps its
    /// ordered position. Returns the number of handles whose state changed.
    pub fn apply(&self, session: &mut EditSession, sample: &AnimationSample) -> usize {
        let mut applied = 0;
        for pose in &sample.movers {
            if session.replace(pose.handle, pose.op, pose.node()) {
                applied += 1;
            }
        }
        applied
    }
}

/// Number of times a camera path crosses the level-0 recenter threshold.
///
/// The stream recenters when focus moves by one level-0 brick. `threshold_m`
/// should be that brick size; this helper exists so a route can be checked
/// against its own workload instead of trusting the prose.
pub fn recenter_crossings(path: &CameraPath, duration_s: f64, threshold_m: f64, hz: f64) -> u64 {
    let steps = (duration_s * hz).round().max(0.0) as usize;
    let mut crossings = 0u64;
    let mut travelled = 0.0;
    let mut previous = path.eye_at(0.0);
    for step in 1..=steps {
        let t = step as f64 / hz;
        let eye = path.eye_at(t);
        travelled += (eye - previous).length();
        previous = eye;
        while travelled >= threshold_m {
            travelled -= threshold_m;
            crossings += 1;
        }
    }
    crossings
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    fn hero_base() -> crate::edit::EditList {
        let mut list = crate::edit::EditList::new(Node::cuboid(Vec3::new(200.0, 30.0, 200.0)));
        list.push(
            EditOp::Subtract,
            Node::translate(Vec3::new(0.0, -30.0, 0.0), Node::sphere(20.0)),
        );
        list
    }

    fn hero_session() -> EditSession {
        EditSession::from_edit_list(hero_base())
    }

    #[test]
    fn sampling_is_fixed_60_hz() {
        assert_eq!(sequence_at(0.0), 0);
        assert_eq!(sequence_at(FIXED_STEP_S), 1);
        assert_eq!(sequence_at(1.0), 60);
        assert_eq!(sequence_at(FIXED_STEP_S * 3.0), 3);
        // Accumulated floating point steps stay on their own sequence.
        let mut t = 0.0;
        for expected in 0..120u64 {
            assert_eq!(sequence_at(t), expected, "time {t}");
            t += FIXED_STEP_S;
        }
    }

    #[test]
    fn samples_are_pure_functions_of_time() {
        let scenario = AnimationScenario::FourMovers;
        let mut first = hero_session();
        let mut second = hero_session();
        let a = AnimationInstance::install(scenario, &mut first);
        let b = AnimationInstance::install(scenario, &mut second);
        for time in [0.0, 0.37, 1.0, 12.5, 60.0] {
            assert_eq!(a.sample_at(time), b.sample_at(time));
        }
        // Replaying a later sample from a fresh install gives the same pose:
        // the animation is not an integration that depends on history.
        let fresh = AnimationInstance::install(scenario, &mut hero_session());
        assert_eq!(fresh.sample_at(7.25), a.sample_at(7.25));
    }

    #[test]
    fn movers_change_position_and_radius_every_sample() {
        let mut session = hero_session();
        let instance = AnimationInstance::install(AnimationScenario::TrailingUnion, &mut session);
        let first = instance.sample_at(0.0);
        let later = instance.sample_at(1.0);
        assert_eq!(first.movers.len(), 1);
        assert_ne!(first.movers[0].center, later.movers[0].center);
        assert_ne!(first.movers[0].radius, later.movers[0].radius);
        // Radius pulse stays inside the declared bounds.
        let (lo, hi) = instance.movers[0].spec.radius.bounds();
        for step in 0..600 {
            let r = instance.sample_at(step as f64 * FIXED_STEP_S).movers[0].radius;
            assert!(
                r >= lo - 1e-12 && r <= hi + 1e-12,
                "radius {r} outside {lo}..{hi}"
            );
        }
    }

    #[test]
    fn four_and_sixteen_movers_are_distinct_handles() {
        let mut session = hero_session();
        let four = AnimationInstance::install(AnimationScenario::FourMovers, &mut session);
        let handles: Vec<EditHandle> = four.handles().collect();
        assert_eq!(handles.len(), 4);
        let unique: std::collections::BTreeSet<_> = handles.iter().copied().collect();
        assert_eq!(unique.len(), 4);
        let positions: Vec<Vec3> = four
            .sample_at(0.0)
            .movers
            .iter()
            .map(|pose| pose.center)
            .collect();
        let unique_positions: std::collections::BTreeSet<_> = positions
            .iter()
            .map(|p| (p.x.to_bits(), p.y.to_bits(), p.z.to_bits()))
            .collect();
        assert_eq!(unique_positions.len(), 4);

        let mut session = hero_session();
        let sixteen = AnimationInstance::install(AnimationScenario::SixteenMovers, &mut session);
        assert_eq!(sixteen.handles().count(), 16);
    }

    #[test]
    fn subtracting_movers_use_the_subtract_operator() {
        let mut session = hero_session();
        let instance =
            AnimationInstance::install(AnimationScenario::TrailingSubtract, &mut session);
        let sample = instance.sample_at(0.5);
        assert!(sample.movers[0].op.is_subtract());
        let (op, _) = session.edit(sample.movers[0].handle).expect("handle");
        assert_eq!(op, EditOp::Subtract);
    }

    #[test]
    fn non_trailing_scenario_appends_a_later_operation() {
        let mut session = hero_session();
        let instance = AnimationInstance::install(AnimationScenario::MoversThenCut, &mut session);
        assert_eq!(instance.movers.len(), 1);
        assert_eq!(instance.suffix.len(), 1);
        assert!(!session.is_last(instance.movers[0].handle));
        assert!(session.is_last(instance.suffix[0].0));
    }

    #[test]
    fn installation_keeps_base_edits_stable() {
        let base = hero_base();
        let mut session = EditSession::from_edit_list(base.clone());
        let before = session.base_list().len();
        let instance = AnimationInstance::install(AnimationScenario::FourMovers, &mut session);
        assert_eq!(session.base_list().len(), before);
        let composed = session.composed_list();
        assert_eq!(composed.len(), before + 4);
        for mover in &instance.movers {
            let (op, node) = session.edit(mover.handle).expect("handle exists");
            assert_eq!(op, mover.spec.op);
            assert_eq!(node, &mover.spec.pose_at(mover.handle, 0.0).node());
        }
    }

    #[test]
    fn applying_a_sample_preserves_fold_order() {
        let mut session = hero_session();
        let instance = AnimationInstance::install(AnimationScenario::FourMovers, &mut session);
        let order_before: Vec<EditHandle> = session.handles().collect();
        let sample = instance.sample_at(3.0);
        assert_eq!(instance.apply(&mut session, &sample), 4);
        let order_after: Vec<EditHandle> = session.handles().collect();
        assert_eq!(order_before, order_after);
        let (_, node) = session.edit(sample.movers[2].handle).expect("handle");
        assert_eq!(node, &sample.movers[2].node());
    }

    #[test]
    fn camera_routes_cross_the_recenter_threshold() {
        // Level-0 brick size for the default 16 m / 64 brick clipmap.
        let threshold = 0.25;
        for scenario in [
            AnimationScenario::CameraOnly,
            AnimationScenario::MoversAndCamera,
            AnimationScenario::BoundaryCrossing,
            AnimationScenario::FastFlight,
        ] {
            let path = scenario.camera_path();
            let crossings = recenter_crossings(&path, 4.0, threshold, 60.0);
            assert!(
                crossings > 4,
                "{} crosses only {crossings} recenter thresholds in 4 s",
                scenario.name()
            );
        }
    }

    #[test]
    fn static_control_has_no_motion_and_no_movers() {
        let mut session = hero_session();
        let instance = AnimationInstance::install(AnimationScenario::StaticControl, &mut session);
        assert_eq!(instance.handles().count(), 0);
        let a = instance.camera_at(0.0);
        let b = instance.camera_at(10.0);
        assert_eq!(a.eye, b.eye);
        assert_eq!(a.target, b.target);
    }

    #[test]
    fn scenario_names_round_trip() {
        for scenario in AnimationScenario::ALL {
            assert_eq!(
                AnimationScenario::from_name(scenario.name()),
                Some(scenario)
            );
            assert_eq!(scenario.movers().len(), scenario.mover_count());
        }
        assert_eq!(AnimationScenario::from_name("nope"), None);
    }

    #[test]
    fn overload_is_faster_than_the_ordinary_batch() {
        let overload: Vec<f64> = AnimationScenario::Overload
            .movers()
            .iter()
            .map(|spec| spec.motion.speed())
            .collect();
        let ordinary: Vec<f64> = AnimationScenario::SixteenMovers
            .movers()
            .iter()
            .map(|spec| spec.motion.speed())
            .collect();
        let peak = |speeds: &[f64]| speeds.iter().copied().fold(0.0, f64::max);
        assert!(peak(&overload) > 3.0 * peak(&ordinary));
    }
}
