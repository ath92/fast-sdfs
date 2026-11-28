//! Web host services for the portable SDF core.
//!
//! The browser build supplies a monotonic clock backed by `performance.now()`
//! (through `web-time`, which falls back to `std::time` off the web) and no
//! executor: a wasm build advances planning on the calling thread. The core's
//! `Platform` trait treats both as optional, so this is the same serial planning
//! path a native caller gets without a worker pool, only with a real clock so
//! time budgets (the streaming plan slice) work.

use std::sync::OnceLock;

use sdf_core::platform::{Clock, Instant, Platform};
use web_time::Instant as WebInstant;

/// A monotonic clock whose epoch is the first call on this thread.
pub struct WebClock {
    epoch: WebInstant,
}

impl Default for WebClock {
    fn default() -> Self {
        Self {
            epoch: WebInstant::now(),
        }
    }
}

impl Clock for WebClock {
    fn now(&self) -> Instant {
        // `web-time` is `performance.now()` on the web: sub-millisecond and
        // monotonic. Saturate rather than wrap; a tab open for 584 years is not
        // a case this engine needs to keep sub-nanosecond precision for.
        let nanos = self.epoch.elapsed().as_nanos();
        Instant::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }
}

static CLOCK: OnceLock<WebClock> = OnceLock::new();

/// The browser host: a clock, and no off-thread executor.
///
/// `ClipmapStream` reads the clock for its plan deadlines; the missing executor
/// selects its count-budgeted single-threaded planning path.
pub struct WebPlatform;

impl Platform for WebPlatform {
    fn clock(&self) -> Option<&dyn Clock> {
        Some(CLOCK.get_or_init(WebClock::default))
    }
}

/// The process-wide browser host services.
pub static WEB: WebPlatform = WebPlatform;

#[cfg(test)]
mod tests {
    use super::WEB;
    use sdf_core::platform::Platform;
    use std::time::Duration;

    #[test]
    fn clock_is_monotonic_and_advances() {
        let clock = WEB.clock().expect("web platform supplies a clock");
        let first = clock.now();
        std::thread::sleep(Duration::from_millis(2));
        let second = clock.now();
        assert!(second >= first);
        assert!(second.saturating_since(first) >= Duration::from_millis(1));
    }

    #[test]
    fn there_is_no_executor() {
        assert!(WEB.executor().is_none());
    }
}
