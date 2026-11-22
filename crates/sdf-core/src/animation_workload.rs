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
use crate::math::{Aabb, Quat, Vec3};
use crate::revision::{EditHandle, EditSession};
use crate::scene::Node;

/// Simulation rate. Every scenario samples desired state at this rate.
pub const SIMULATION_HZ: u32 = 60;
/// Seconds between consecutive simulation samples.
pub const FIXED_STEP_S: f64 = 1.0 / SIMULATION_HZ as f64;

// ---------------------------------------------------------------------------
// The first milestone's moving terrain cutter.
//
// These constants are the fixture's contract: the benchmark and the viewer both
// derive the capsule from the same camera sample, so a run cannot silently test
// a different route. See `docs/interactive-world-performance-plan.md` §4.
// ---------------------------------------------------------------------------

/// Cross-section radius of the cutter capsule, in metres.
pub const CAPSULE_RADIUS: f64 = 0.6;
/// Near endpoint distance from the eye, in metres.
pub const CAPSULE_NEAR_M: f64 = 1.0;
/// Far endpoint distance from the eye, in metres.
pub const CAPSULE_FAR_M: f64 = 4.0;
/// Peak aim yaw of the fixed-eye cutter, in degrees.
pub const CAPSULE_AIM_AMPLITUDE_DEG: f64 = 25.0;
/// One full aim sweep (`+A → -A → +A`) in seconds.
pub const CAPSULE_AIM_PERIOD_S: f64 = 2.0;
/// The walking route ping-pongs over this half-width, in metres.
pub const CAPSULE_WALK_HALF_M: f64 = 4.0;
/// One there-and-back walking cycle, in seconds.
pub const CAPSULE_WALK_PERIOD_S: f64 = 2.0;
/// Downward pitch of the capsule routes, in degrees.
pub const CAPSULE_PITCH_DEG: f64 = 40.0;
/// Vertical field of view of every capsule route, in degrees.
pub const CAPSULE_FOV_Y_DEG: f64 = 45.0;
/// Fixed-eye camera position of the capsule routes.
pub const CAPSULE_EYE: Vec3 = Vec3::new(0.0, 1.7, 12.0);
/// Look-at distance used to turn a forward vector into a camera target.
pub const CAPSULE_LOOK_M: f64 = 10.0;

/// Zero-yaw forward vector of the capsule routes: 40° down, looking towards -Z.
pub fn capsule_forward() -> Vec3 {
    let pitch = CAPSULE_PITCH_DEG.to_radians();
    Vec3::new(0.0, -pitch.sin(), -pitch.cos())
}

/// Horizontal position of the walking route at simulation time `t`.
///
/// `u = (t / 2) mod 1`, `x = -4 + 8 (1 - |2u - 1|)`: 8 m each way at 8 m/s.
pub fn capsule_walk_x(t: f64) -> f64 {
    let u = (t / CAPSULE_WALK_PERIOD_S).rem_euclid(1.0);
    -CAPSULE_WALK_HALF_M + 2.0 * CAPSULE_WALK_HALF_M * (1.0 - (2.0 * u - 1.0).abs())
}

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
    /// Ping-pong along a segment while facing a fixed world direction.
    ///
    /// `target` is derived from the eye at every sample, so the route keeps its
    /// pitch and yaw as it walks. The capsule walk case uses this to make the
    /// cutter aim follow the camera forward exactly.
    Facing {
        from: Vec3,
        to: Vec3,
        forward: Vec3,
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
            Self::Facing {
                from, to, period_s, ..
            } => {
                let u = (t / period_s.max(1e-6)).rem_euclid(1.0);
                let s = 1.0 - (2.0 * u - 1.0).abs();
                from.lerp(to, s)
            }
        }
    }

    pub fn target_at(&self, t: f64) -> Vec3 {
        match *self {
            Self::Static { target, .. } => target,
            Self::Line { target, .. } => target,
            Self::Orbit { look_at, .. } => look_at,
            Self::Facing { forward, .. } => self.eye_at(t) + forward,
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

/// A capsule defined by its two world-space endpoints and a cross-section.
///
/// This is the shape the first cutter milestone sweeps: a hard subtraction whose
/// segment starts `near` metres and ends `far` metres along the camera aim. The
/// local `+Y` axis of [`Node::rounded_box`] is rotated onto `b - a`, so the same
/// CPU/GPU primitive the tunnels use evaluates an exact capsule distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsuleSample {
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f64,
}

impl CapsuleSample {
    pub fn segment_length(&self) -> f64 {
        (self.b - self.a).length()
    }

    /// Unit direction from `a` to `b`; zero for a degenerate segment.
    pub fn axis(&self) -> Vec3 {
        (self.b - self.a).normalize_or_zero()
    }

    pub fn centre(&self) -> Vec3 {
        (self.a + self.b) * 0.5
    }

    /// The exact capsule as an ordered edit node.
    ///
    /// With rounding equal to the cross-section radius the inner box collapses
    /// to the segment `a..b`; the half extent along local `+Y` is half the
    /// segment plus the radius, so each end is a hemisphere of `radius`.
    pub fn node(&self) -> Node {
        let half = self.segment_length() * 0.5 + self.radius;
        let local = Node::rounded_box(Vec3::new(self.radius, half, self.radius), self.radius);
        let rotation = Quat::from_rotation_arc(Vec3::Y, self.axis());
        Node::translate(self.centre(), Node::rotate(rotation, local))
    }

    /// Conservative world box of the capsule's surface.
    pub fn influence(&self) -> Aabb {
        Aabb::new(self.a.min(self.b), self.a.max(self.b)).expand(self.radius)
    }
}

/// How a cutter aims relative to its camera sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CutterAim {
    /// Sweep the zero-yaw forward vector by `amplitude_deg * sin(2πt/period)`.
    Sweep { amplitude_deg: f64, period_s: f64 },
    /// Aim along the camera's own forward vector.
    CameraForward,
}

/// One moving hard-subtraction capsule driven by the camera route.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CutterSpec {
    /// The first milestone's terrain cutter.
    Capsule {
        radius: f64,
        near: f64,
        far: f64,
        aim: CutterAim,
    },
}

impl CutterSpec {
    pub fn capsule(aim: CutterAim) -> Self {
        Self::Capsule {
            radius: CAPSULE_RADIUS,
            near: CAPSULE_NEAR_M,
            far: CAPSULE_FAR_M,
            aim,
        }
    }

    pub fn op(&self) -> EditOp {
        match self {
            Self::Capsule { .. } => EditOp::Subtract,
        }
    }

    /// Capsule at `t`, derived from the camera sample the renderer will use.
    pub fn sample_at(&self, camera: &CameraSample, t: f64) -> CapsuleSample {
        match *self {
            Self::Capsule {
                radius,
                near,
                far,
                aim,
            } => {
                let aim = match aim {
                    CutterAim::Sweep {
                        amplitude_deg,
                        period_s,
                    } => {
                        let angle = amplitude_deg.to_radians()
                            * (std::f64::consts::TAU * (t / period_s.max(1e-6))).sin();
                        Quat::from_rotation_y(angle) * capsule_forward()
                    }
                    CutterAim::CameraForward => camera.forward(),
                };
                let aim = if aim.length_squared() > 1e-24 {
                    aim.normalize()
                } else {
                    capsule_forward()
                };
                CapsuleSample {
                    a: camera.eye + aim * near,
                    b: camera.eye + aim * far,
                    radius,
                }
            }
        }
    }

    /// Conservative box the cutter can occupy over the whole route.
    pub fn swept_aabb(&self, camera_path: &CameraPath) -> Aabb {
        let mut bounds = Aabb::empty();
        // The closed-form routes are smooth; a 120 Hz sweep is conservative
        // enough for reporting and stays independent of the simulation clock.
        for step in 0..=120 {
            let t = step as f64 / 60.0;
            let camera = camera_path.sample_at(t, CAPSULE_FOV_Y_DEG.to_radians());
            bounds = bounds.union(&self.sample_at(&camera, t).influence());
        }
        bounds
    }
}

/// Desired state of one cutter at one sample, bound to a stable handle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsulePose {
    pub handle: EditHandle,
    pub capsule: CapsuleSample,
}

impl CapsulePose {
    pub fn node(&self) -> Node {
        self.capsule.node()
    }

    /// Blend-expanded world influence of this pose.
    pub fn influence(&self) -> Aabb {
        self.capsule.influence()
    }

    /// Distance from `point` to the capsule centre segment.
    pub fn distance(&self, point: Vec3) -> f64 {
        let axis = self.capsule.b - self.capsule.a;
        let length_squared = axis.length_squared();
        let t = if length_squared > 1e-24 {
            ((point - self.capsule.a).dot(axis) / length_squared).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (point - (self.capsule.a + axis * t)).length()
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
    /// Fixed camera over static terrain: the capsule route's render control.
    CapsuleFixedControl,
    /// One trailing hard-subtract capsule sweeping with the fixed camera.
    CapsuleFixed,
    /// Walking camera over static terrain: the capsule walk's stream control.
    CapsuleWalkControl,
    /// One trailing hard-subtract capsule cutting where the camera walks.
    CapsuleWalk,
}

impl AnimationScenario {
    pub const ALL: [Self; 15] = [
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
        Self::CapsuleFixedControl,
        Self::CapsuleFixed,
        Self::CapsuleWalkControl,
        Self::CapsuleWalk,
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
            Self::CapsuleFixedControl => "capsule_fixed_control",
            Self::CapsuleFixed => "capsule_fixed",
            Self::CapsuleWalkControl => "capsule_walk_control",
            Self::CapsuleWalk => "capsule_walk",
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
            Self::CapsuleFixedControl => {
                "fixed camera and static terrain: first-cutter render floor"
            }
            Self::CapsuleFixed => "one trailing hard-subtract capsule sweeping across the ground",
            Self::CapsuleWalkControl => {
                "walking camera and static terrain: first-cutter stream floor"
            }
            Self::CapsuleWalk => {
                "one trailing hard-subtract capsule cutting where the camera walks"
            }
        }
    }

    /// True for the first milestone's four capsule runs.
    pub fn is_capsule(self) -> bool {
        matches!(
            self,
            Self::CapsuleFixedControl
                | Self::CapsuleFixed
                | Self::CapsuleWalkControl
                | Self::CapsuleWalk
        )
    }

    /// Number of independently animated sphere movers.
    pub fn mover_count(self) -> usize {
        match self {
            Self::StaticControl
            | Self::CameraOnly
            | Self::FastFlight
            | Self::CapsuleFixedControl
            | Self::CapsuleFixed
            | Self::CapsuleWalkControl
            | Self::CapsuleWalk => 0,
            Self::TrailingUnion | Self::TrailingSubtract | Self::MoversThenCut => 1,
            Self::FourMovers => 4,
            Self::SixteenMovers | Self::MoversAndCamera | Self::Overload => 16,
            Self::BoundaryCrossing => 1,
        }
    }

    /// Number of moving cutters this scenario installs.
    pub fn cutter_count(self) -> usize {
        usize::from(self.cutter().is_some())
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
            Self::CapsuleFixedControl | Self::CapsuleFixed => CameraPath::Static {
                eye: CAPSULE_EYE,
                target: CAPSULE_EYE + capsule_forward() * CAPSULE_LOOK_M,
            },
            Self::CapsuleWalkControl | Self::CapsuleWalk => CameraPath::Facing {
                from: Vec3::new(-CAPSULE_WALK_HALF_M, 1.7, 12.0),
                to: Vec3::new(CAPSULE_WALK_HALF_M, 1.7, 12.0),
                forward: capsule_forward(),
                period_s: CAPSULE_WALK_PERIOD_S,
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

    /// The moving cutter this scenario installs, if any.
    pub fn cutter(self) -> Option<CutterSpec> {
        match self {
            Self::CapsuleFixed => Some(CutterSpec::capsule(CutterAim::Sweep {
                amplitude_deg: CAPSULE_AIM_AMPLITUDE_DEG,
                period_s: CAPSULE_AIM_PERIOD_S,
            })),
            Self::CapsuleWalk => Some(CutterSpec::capsule(CutterAim::CameraForward)),
            _ => None,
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
            Self::StaticControl
            | Self::CameraOnly
            | Self::FastFlight
            | Self::CapsuleFixedControl
            | Self::CapsuleFixed
            | Self::CapsuleWalkControl
            | Self::CapsuleWalk => Vec::new(),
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
    /// The moving hard-subtraction cutter, when the scenario has one.
    pub cutter: Option<CapsulePose>,
}

impl AnimationSample {
    pub fn pose(&self, handle: EditHandle) -> Option<MoverPose> {
        self.movers
            .iter()
            .copied()
            .find(|pose| pose.handle == handle)
    }

    pub fn cutter_pose(&self) -> Option<CapsulePose> {
        self.cutter
    }

    /// Every desired handle and its blend-expanded influence box.
    pub fn influences(&self) -> impl Iterator<Item = (EditHandle, Aabb)> + '_ {
        self.movers
            .iter()
            .map(|pose| (pose.handle, pose.influence()))
            .chain(
                self.cutter
                    .iter()
                    .map(|pose| (pose.handle, pose.influence())),
            )
    }

    /// Simulation sequence of a handle's displayed pose, if this sample has it.
    pub fn handle_sequence(&self, handle: EditHandle) -> Option<u64> {
        self.movers
            .iter()
            .any(|pose| pose.handle == handle)
            .then_some(self.sequence)
            .or_else(|| {
                (self.cutter.is_some_and(|pose| pose.handle == handle)).then_some(self.sequence)
            })
    }
}

/// A mover installed into a session with its stable handle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstalledMover {
    pub handle: EditHandle,
    pub spec: MoverSpec,
}

/// A cutter installed into a session with its stable handle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstalledCutter {
    pub handle: EditHandle,
    pub spec: CutterSpec,
}

/// A scenario bound to concrete handles in one [`EditSession`].
#[derive(Clone, Debug)]
pub struct AnimationInstance {
    pub scenario: AnimationScenario,
    pub movers: Vec<InstalledMover>,
    pub cutter: Option<InstalledCutter>,
    pub suffix: Vec<(EditHandle, EditOp, Node)>,
}

impl AnimationInstance {
    /// Append the scenario's movers, cutter, and static suffix to `session`, in
    /// order. The cutter is trailing whenever there is no suffix.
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
        let cutter = scenario.cutter().map(|spec| {
            let camera = scenario.camera_path().sample_at(0.0, scenario.fov_y());
            let node = spec.sample_at(&camera, 0.0).node();
            let handle = session.add(spec.op(), node);
            InstalledCutter { handle, spec }
        });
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
            cutter,
            suffix,
        }
    }

    /// All animated handles in fold order: movers first, then the cutter.
    pub fn handles(&self) -> impl Iterator<Item = EditHandle> + '_ {
        self.movers
            .iter()
            .map(|mover| mover.handle)
            .chain(self.cutter.iter().map(|cutter| cutter.handle))
    }

    /// Bind a scenario to handles authored by a caller-owned sink.
    ///
    /// [`Self::install`] is the session path; this is the equivalent for the
    /// benchmark's [`crate::animation_state::RevisionDriver`], which assigns
    /// handles itself so the desired-state queue owns admission.
    pub fn bind(
        scenario: AnimationScenario,
        handles: impl IntoIterator<Item = EditHandle>,
        cutter: Option<EditHandle>,
        suffix: Vec<(EditHandle, EditOp, Node)>,
    ) -> Self {
        let movers: Vec<InstalledMover> = scenario
            .movers()
            .into_iter()
            .zip(handles)
            .map(|(spec, handle)| InstalledMover { handle, spec })
            .collect();
        let cutter = scenario
            .cutter()
            .zip(cutter)
            .map(|(spec, handle)| InstalledCutter { handle, spec });
        Self {
            scenario,
            movers,
            cutter,
            suffix,
        }
    }

    /// Desired poses at simulation time `t`.
    pub fn sample_at(&self, t: f64) -> AnimationSample {
        let camera = self.camera_at(t);
        let cutter = self.cutter.map(|cutter| CapsulePose {
            handle: cutter.handle,
            capsule: cutter.spec.sample_at(&camera, t),
        });
        AnimationSample {
            time_s: t,
            sequence: sequence_at(t),
            movers: self
                .movers
                .iter()
                .map(|mover| mover.spec.pose_at(mover.handle, t))
                .collect(),
            cutter,
        }
    }

    pub fn camera_at(&self, t: f64) -> CameraSample {
        self.scenario
            .camera_path()
            .sample_at(t, self.scenario.fov_y())
    }

    /// Conservative box containing every pose of one handle, for reporting.
    pub fn swept_aabb(&self, handle: EditHandle) -> Option<Aabb> {
        if let Some(mover) = self.movers.iter().find(|mover| mover.handle == handle) {
            return Some(mover.spec.swept_aabb());
        }
        let cutter = self.cutter.filter(|cutter| cutter.handle == handle)?;
        Some(cutter.spec.swept_aabb(&self.scenario.camera_path()))
    }

    /// Apply every pose in `sample` to `session`, preserving fold order.
    ///
    /// Handles are replaced, not removed and re-added: a transform keeps its
    /// ordered position. Returns the number of handles whose state changed.
    pub fn apply(&self, session: &mut EditSession, sample: &AnimationSample) -> usize {
        let mut applied = 0;
        for pose in &sample.movers {
            if session.replace_transient(pose.handle, pose.op, pose.node()) {
                applied += 1;
            }
        }
        if let Some(pose) = &sample.cutter {
            if session.replace_transient(pose.handle, EditOp::Subtract, pose.node()) {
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

    fn capsule_world() -> crate::large_world::LargeWorld {
        crate::large_world::LargeWorld::generate(crate::large_world::LargeWorldParams::default())
    }

    #[test]
    fn capsule_node_is_an_exact_capsule() {
        let camera = AnimationScenario::CapsuleFixed
            .camera_path()
            .sample_at(0.5, AnimationScenario::CapsuleFixed.fov_y());
        let spec = AnimationScenario::CapsuleFixed.cutter().expect("cutter");
        let capsule = spec.sample_at(&camera, 0.5);
        let node = capsule.node();
        let axis = capsule.axis();
        assert!(axis.is_finite() && (axis.length() - 1.0).abs() < 1e-12);

        // The field is -r on the whole segment.
        for point in [
            capsule.a,
            capsule.centre(),
            capsule.b,
            capsule.a.lerp(capsule.b, 0.25),
        ] {
            let field = node.eval(point);
            assert!(
                (field + capsule.radius).abs() < 1e-9,
                "segment point {point:?} field {field} is not -{}",
                capsule.radius
            );
        }
        // Zero at radius r from the side and from each end cap.
        let side = if axis.y.abs() < 0.9 {
            axis.cross(Vec3::Y)
        } else {
            axis.cross(Vec3::X)
        }
        .normalize();
        for point in [
            capsule.centre() + side * capsule.radius,
            capsule.b + axis * capsule.radius,
            capsule.a - axis * capsule.radius,
        ] {
            let field = node.eval(point);
            assert!(
                field.abs() < 1e-9,
                "surface point {point:?} field {field} is not zero"
            );
        }
        // Outside the capsule the field is positive; inside it is negative.
        assert!(node.eval(capsule.centre() + side * (capsule.radius + 0.5)) > 0.0);
        assert!(node.eval(capsule.centre()) < 0.0);

        // The swept box contains every sampled pose.
        let swept = spec.swept_aabb(&AnimationScenario::CapsuleFixed.camera_path());
        for step in 0..=60 {
            let t = step as f64 / 60.0;
            let camera = AnimationScenario::CapsuleFixed
                .camera_path()
                .sample_at(t, AnimationScenario::CapsuleFixed.fov_y());
            let pose = spec.sample_at(&camera, t);
            for point in [pose.a, pose.b] {
                assert!(swept.contains(point), "swept box misses {point:?} at {t}");
            }
        }
    }

    #[test]
    fn capsule_routes_match_the_plan_table() {
        for (control, cutter) in [
            (
                AnimationScenario::CapsuleFixedControl,
                AnimationScenario::CapsuleFixed,
            ),
            (
                AnimationScenario::CapsuleWalkControl,
                AnimationScenario::CapsuleWalk,
            ),
        ] {
            assert_eq!(control.camera_path(), cutter.camera_path());
            assert_eq!(control.fov_y(), cutter.fov_y());
            for step in 0..=120 {
                let t = step as f64 / 60.0;
                let camera = cutter.camera_path().sample_at(t, cutter.fov_y());
                assert_eq!(camera, control.camera_path().sample_at(t, control.fov_y()));
            }
        }

        // The fixed camera is the committed hero eye, pitched 40° down.
        let fixed = AnimationScenario::CapsuleFixedControl
            .camera_path()
            .sample_at(0.0, AnimationScenario::CapsuleFixedControl.fov_y());
        assert_eq!(fixed.eye, CAPSULE_EYE);
        let forward = fixed.forward();
        assert!((forward.y + CAPSULE_PITCH_DEG.to_radians().sin()).abs() < 1e-12);
        assert!((forward.z + CAPSULE_PITCH_DEG.to_radians().cos()).abs() < 1e-12);
        assert!(forward.x.abs() < 1e-12);

        // The fixed sweep's endpoints at t = 0.5 s and 1.5 s are the plan's
        // probes to within the printed precision.
        let spec = AnimationScenario::CapsuleFixed.cutter().expect("cutter");
        for (t, expected_x) in [(0.5, -1.295), (1.5, 1.295)] {
            let camera = AnimationScenario::CapsuleFixed
                .camera_path()
                .sample_at(t, AnimationScenario::CapsuleFixed.fov_y());
            let pose = spec.sample_at(&camera, t);
            assert!(
                (pose.b.x - expected_x).abs() < 0.002,
                "t={t} b={:?}",
                pose.b
            );
            assert!((pose.b.y + 0.871).abs() < 0.002);
            assert!((pose.b.z - 9.223).abs() < 0.002);
        }

        // The walk route travels 8 m each way at 8 m/s.
        assert_eq!(capsule_walk_x(0.0), -CAPSULE_WALK_HALF_M);
        assert_eq!(capsule_walk_x(0.5), 0.0);
        assert_eq!(capsule_walk_x(1.0), CAPSULE_WALK_HALF_M);
        assert_eq!(capsule_walk_x(1.5), 0.0);
        assert_eq!(capsule_walk_x(2.0), -CAPSULE_WALK_HALF_M);
        assert!((capsule_walk_x(0.75) - 2.0).abs() < 1e-12);
        // 8 m in 1 s.
        assert!(((capsule_walk_x(1.0) - capsule_walk_x(0.0)).abs() - 8.0).abs() < 1e-12);
        for step in 0..=120 {
            let t = step as f64 / 120.0;
            let camera = AnimationScenario::CapsuleWalk
                .camera_path()
                .sample_at(t, AnimationScenario::CapsuleWalk.fov_y());
            assert!((camera.eye.x - capsule_walk_x(t)).abs() < 1e-12);
            assert!((camera.eye.y - 1.7).abs() < 1e-12);
            assert!((camera.eye.z - 12.0).abs() < 1e-12);
            // The walk cutter's aim is the camera forward vector.
            let pose = AnimationScenario::CapsuleWalk
                .cutter()
                .expect("cutter")
                .sample_at(&camera, t);
            assert!((pose.axis() - camera.forward()).length() < 1e-12);
        }
    }

    #[test]
    fn capsule_fixture_cuts_and_restores_the_expected_probes() {
        let world = capsule_world();
        let base = world.edits.clone();
        let mut session = EditSession::from_edit_list(base.clone());
        let instance = AnimationInstance::install(AnimationScenario::CapsuleFixed, &mut session);
        let cutter = instance.cutter.expect("cutter installed");
        assert!(
            session.is_last(cutter.handle),
            "the cutter must trail the base"
        );

        let sample_a = instance.sample_at(0.5);
        let sample_b = instance.sample_at(1.5);
        let pose_a = sample_a.cutter.expect("pose A");
        let pose_b = sample_b.cutter.expect("pose B");
        let probe_a = pose_a.capsule.b;
        let probe_b = pose_b.capsule.b;

        // The eye is in air, both probes are inside the original solid, and the
        // probes are outside the opposite capsule.
        assert!(base.eval(CAPSULE_EYE) > 0.0, "eye is not in air");
        for (label, probe) in [("A", probe_a), ("B", probe_b)] {
            assert!(base.eval(probe) < 0.0, "probe {label} is not inside rock");
        }
        assert!(pose_a.distance(probe_b) > CAPSULE_RADIUS);
        assert!(pose_b.distance(probe_a) > CAPSULE_RADIUS);

        // Pose A: the new cut is open at probe A and the far probe is intact.
        instance.apply(&mut session, &sample_a);
        let list_a = session.composed_list();
        let cut_a = list_a.eval(probe_a);
        let intact_b = list_a.eval(probe_b);
        assert!(
            (cut_a - CAPSULE_RADIUS).abs() < 0.02,
            "pose A cut distance {cut_a} is not +{CAPSULE_RADIUS}"
        );
        assert!(
            (intact_b + 0.871).abs() < 0.02,
            "pose A far probe {intact_b} is not -0.871"
        );

        // Pose B: the signs swap.
        instance.apply(&mut session, &sample_b);
        let list_b = session.composed_list();
        let intact_a = list_b.eval(probe_a);
        let cut_b = list_b.eval(probe_b);
        assert!(
            (intact_a + 0.871).abs() < 0.02,
            "pose B far probe {intact_a} is not -0.871"
        );
        assert!(
            (cut_b - CAPSULE_RADIUS).abs() < 0.02,
            "pose B cut distance {cut_b} is not +{CAPSULE_RADIUS}"
        );

        // Removal restores both probes to the original solid.
        assert!(session.remove(cutter.handle));
        let restored = session.composed_list();
        for (label, probe) in [("A", probe_a), ("B", probe_b)] {
            let field = restored.eval(probe);
            assert!(
                (field + 0.871).abs() < 0.02,
                "removed probe {label} field {field} is not -0.871"
            );
        }
    }

    #[test]
    fn capsule_samples_are_transient_and_keep_fold_order() {
        let world = capsule_world();
        let mut session = EditSession::from_edit_list(world.edits);
        let instance = AnimationInstance::install(AnimationScenario::CapsuleWalk, &mut session);
        let history = session.history_len();
        let cutter = instance.cutter.expect("cutter");
        let order: Vec<EditHandle> = session.handles().collect();
        let mut last: Option<Node> = None;
        for step in 0..240 {
            let sample = instance.sample_at(step as f64 / 60.0);
            instance.apply(&mut session, &sample);
            let (op, node) = session.edit(cutter.handle).expect("cutter handle");
            assert_eq!(op, EditOp::Subtract);
            assert_eq!(node, &sample.cutter.expect("cutter pose").node());
            if let Some(previous) = &last {
                assert_ne!(node, previous);
            }
            last = Some(node.clone());
        }
        assert_eq!(session.history_len(), history, "simulation added undo");
        assert_eq!(session.handles().collect::<Vec<_>>(), order);
        assert!(session.is_last(cutter.handle));
    }

    #[test]
    fn capsule_scenarios_are_named_and_selectable() {
        for scenario in [
            AnimationScenario::CapsuleFixedControl,
            AnimationScenario::CapsuleFixed,
            AnimationScenario::CapsuleWalkControl,
            AnimationScenario::CapsuleWalk,
        ] {
            assert!(scenario.is_capsule());
            assert_eq!(
                AnimationScenario::from_name(scenario.name()),
                Some(scenario)
            );
            assert_eq!(scenario.mover_count(), 0);
        }
        assert_eq!(AnimationScenario::CapsuleFixed.cutter_count(), 1);
        assert_eq!(AnimationScenario::CapsuleWalk.cutter_count(), 1);
        assert_eq!(AnimationScenario::CapsuleFixedControl.cutter_count(), 0);
        assert_eq!(AnimationScenario::CapsuleWalkControl.cutter_count(), 0);
    }
}
