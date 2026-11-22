//! Native implementations of the core's platform traits.
//!
//! `sdf-core` reaches the monotonic clock and threads through
//! [`sdf_core::platform`]; this crate supplies the concrete native versions.
//! `sdf-gpu` installs it when it creates a GPU context, so the viewer and the
//! GPU tests get real timing and parallel edit planning. A web build installs
//! its own implementation instead.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::thread::JoinHandle;
use std::time::Instant;

use sdf_core::platform::{self, Panicked, Platform, Task};

/// The process-wide native platform.
pub struct NativePlatform;

static NATIVE: NativePlatform = NativePlatform;
static EPOCH: OnceLock<Instant> = OnceLock::new();

impl Platform for NativePlatform {
    fn now(&self) -> platform::Instant {
        let epoch = *EPOCH.get_or_init(Instant::now);
        let nanos = Instant::now().saturating_duration_since(epoch).as_nanos();
        platform::Instant::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }

    fn available_parallelism(&self) -> usize {
        std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
    }

    fn run_workers(&self, count: usize, task: &(dyn Fn(usize) + Sync)) -> Result<(), Panicked> {
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(count);
            for index in 0..count {
                handles.push(scope.spawn(move || task(index)));
            }
            for handle in handles {
                handle.join().map_err(|_| Panicked)?;
            }
            Ok(())
        })
    }

    fn spawn(
        &self,
        name: &str,
        task: Box<dyn FnOnce() + Send>,
    ) -> Result<Option<Box<dyn Task>>, String> {
        // The worker body reports failure through its own result slot, so a
        // panic here must not take the process down with it.
        let handle = std::thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                let _ = catch_unwind(AssertUnwindSafe(task));
            })
            .map_err(|error| error.to_string())?;
        Ok(Some(Box::new(NativeTask { handle })))
    }
}

struct NativeTask {
    handle: JoinHandle<()>,
}

impl Task for NativeTask {
    fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }

    fn join(self: Box<Self>) -> Result<(), Panicked> {
        self.handle.join().map_err(|_| Panicked)
    }
}

/// Install the native platform. Later calls are ignored, so the first
/// installer wins.
pub fn install() -> bool {
    platform::install(&NATIVE)
}
