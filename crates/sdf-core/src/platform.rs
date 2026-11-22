//! Clock and execution services supplied by the host of the portable core.

use std::time::Duration;

/// Opaque monotonic instant, in nanoseconds from the platform's epoch.
///
/// A [`Clock`] places it on the timeline. The core compares and
/// subtracts instants, but never reads a clock directly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Instant(u64);

impl Instant {
    /// An instant at the start of a clock’s epoch.
    pub const ZERO: Self = Self(0);

    /// Place an instant `nanos` after the platform's epoch.
    pub fn from_nanos(nanos: u64) -> Self {
        Self(nanos)
    }

    /// Nanoseconds on the platform's epoch.
    pub fn as_nanos(self) -> u64 {
        self.0
    }

    /// This instant moved forward by `duration`, saturating at the top.
    pub fn saturating_add(self, duration: Duration) -> Self {
        let nanos = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        Self(self.0.saturating_add(nanos))
    }

    /// Time between `earlier` and this instant, or zero if they are reversed.
    pub fn saturating_since(self, earlier: Self) -> Duration {
        Duration::from_nanos(self.0.saturating_sub(earlier.0))
    }
}

impl std::ops::Add<Duration> for Instant {
    type Output = Self;

    fn add(self, duration: Duration) -> Self {
        self.saturating_add(duration)
    }
}

/// A platform worker panicked; the core reports the edit as rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Panicked;

/// A task a [`Platform`] started off-thread.
pub trait Task: Send {
    /// True once the task has returned or panicked.
    fn is_finished(&self) -> bool;

    /// Wait for the task. `Err` means its body panicked.
    fn join(self: Box<Self>) -> Result<(), Panicked>;
}

/// A host-provided monotonic clock.
pub trait Clock: Send + Sync {
    fn now(&self) -> Instant;

    fn elapsed_since(&self, start: Instant) -> Duration {
        self.now().saturating_since(start)
    }
}

/// An executor that can start work off the caller's thread.
pub trait Executor: Send + Sync {
    /// How many workers may run at once.
    fn available_parallelism(&self) -> usize;

    /// Run `task(0..count)` concurrently. Every index is called exactly once.
    ///
    /// `Err` means at least one worker panicked; work already done is kept.
    fn run_workers(&self, count: usize, task: &(dyn Fn(usize) + Sync)) -> Result<(), Panicked>;

    /// Start `task` in the background.
    ///
    /// Return an error if the task could not be started.
    fn spawn(&self, name: &str, task: Box<dyn FnOnce() + Send>) -> Result<Box<dyn Task>, String>;
}

/// Services a host supplies to a renderer or stream.
///
/// A host without an executor advances planning on the calling thread.
/// A host without a clock uses count-based budgets.
pub trait Platform: Send + Sync {
    fn clock(&self) -> Option<&dyn Clock> {
        None
    }

    fn executor(&self) -> Option<&dyn Executor> {
        None
    }
}

/// Count-based, single-threaded planning for callers without host services.
pub struct SerialPlatform;

impl Platform for SerialPlatform {}

pub static SERIAL: SerialPlatform = SerialPlatform;
