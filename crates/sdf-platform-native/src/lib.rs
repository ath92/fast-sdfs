//! Monotonic clock and background executor for native hosts.

use std::sync::OnceLock;
use std::thread::JoinHandle;
use std::time::Instant;

use sdf_core::platform::{self, Clock, Executor, Panicked, Platform, Task};

/// Native services for renderers and streams.
pub struct NativePlatform;

pub static NATIVE: NativePlatform = NativePlatform;
static EPOCH: OnceLock<Instant> = OnceLock::new();

impl Platform for NativePlatform {
    fn clock(&self) -> Option<&dyn Clock> {
        Some(self)
    }

    fn executor(&self) -> Option<&dyn Executor> {
        Some(self)
    }
}

impl Clock for NativePlatform {
    fn now(&self) -> platform::Instant {
        let epoch = *EPOCH.get_or_init(Instant::now);
        let nanos = Instant::now().saturating_duration_since(epoch).as_nanos();
        platform::Instant::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }
}

impl Executor for NativePlatform {
    fn available_parallelism(&self) -> usize {
        std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
    }

    fn run_workers(&self, count: usize, task: &(dyn Fn(usize) + Sync)) -> Result<(), Panicked> {
        // A single worker needs no scoped thread: callers already handed this
        // work to a background task, and the extra spawn/join shows up on the
        // edit path's latency.
        if count <= 1 {
            task(0);
            return Ok(());
        }
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(count);
            for index in 0..count {
                handles.push(scope.spawn(move || task(index)));
            }
            let mut result = Ok(());
            for handle in handles {
                if handle.join().is_err() {
                    result = Err(Panicked);
                }
            }
            result
        })
    }

    fn spawn(&self, name: &str, task: Box<dyn FnOnce() + Send>) -> Result<Box<dyn Task>, String> {
        let handle = std::thread::Builder::new()
            .name(name.to_string())
            .spawn(task)
            .map_err(|error| error.to_string())?;
        Ok(Box::new(NativeTask { handle }))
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
