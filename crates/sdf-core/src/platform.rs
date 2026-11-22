//! Platform services the portable core may not call directly.
//!
//! `WEB_PORTABILITY.md` §1.2 forbids native threads and the standard monotonic
//! clock inside `sdf-core`, so the core reaches them through the traits here
//! instead. The native implementation lives in `sdf-platform-native`, which the
//! GPU layer installs; a web crate can install `web-time` and a worker pool
//! later. Until a platform is installed the core runs serially and its clock
//! reports zero, which keeps the wasm build sound and leaves count-based
//! budgets in charge.

use std::sync::OnceLock;
use std::time::Duration;

/// Opaque monotonic instant, in nanoseconds from the platform's epoch.
///
/// Only a [`Platform`] can place it on the timeline. The core compares and
/// subtracts instants, but never reads a clock directly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Instant(u64);

impl Instant {
    /// The value a platform-less build reports.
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

    /// Time elapsed since this instant, according to the installed clock.
    pub fn elapsed(self) -> Duration {
        now().saturating_since(self)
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

/// Clock and executor the core is allowed to use.
pub trait Platform: Send + Sync {
    /// Read the monotonic clock.
    fn now(&self) -> Instant;

    /// How many workers may run at once.
    fn available_parallelism(&self) -> usize;

    /// Run `task(0..count)` concurrently. Every index is called exactly once.
    ///
    /// `Err` means at least one worker panicked; work already done is kept.
    fn run_workers(&self, count: usize, task: &(dyn Fn(usize) + Sync)) -> Result<(), Panicked>;

    /// Start `task` in the background.
    ///
    /// `Ok(None)` means the platform ran it inline and it has already finished.
    /// `Err` reports why it could not start.
    fn spawn(
        &self,
        name: &str,
        task: Box<dyn FnOnce() + Send>,
    ) -> Result<Option<Box<dyn Task>>, String>;
}

/// The platform used before one is installed: serial and clockless.
pub struct SerialPlatform;

impl Platform for SerialPlatform {
    fn now(&self) -> Instant {
        Instant::ZERO
    }

    fn available_parallelism(&self) -> usize {
        1
    }

    fn run_workers(&self, count: usize, task: &(dyn Fn(usize) + Sync)) -> Result<(), Panicked> {
        for index in 0..count {
            task(index);
        }
        Ok(())
    }

    fn spawn(
        &self,
        _name: &str,
        task: Box<dyn FnOnce() + Send>,
    ) -> Result<Option<Box<dyn Task>>, String> {
        task();
        Ok(None)
    }
}

static INSTALLED: OnceLock<&'static dyn Platform> = OnceLock::new();
static SERIAL: SerialPlatform = SerialPlatform;

/// Install the process platform. Returns false when one is already installed.
pub fn install(platform: &'static dyn Platform) -> bool {
    INSTALLED.set(platform).is_ok()
}

/// The installed platform, or the serial fallback.
pub fn platform() -> &'static dyn Platform {
    INSTALLED
        .get()
        .copied()
        .unwrap_or(&SERIAL as &'static dyn Platform)
}

/// Read the installed clock.
pub fn now() -> Instant {
    platform().now()
}
