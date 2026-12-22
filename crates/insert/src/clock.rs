//! Injectable wait used by capture retry and caret settle.

use std::time::Duration;

pub trait Clock {
    fn sleep(&self, duration: Duration);
    fn is_cancelled(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StdClock;

impl Clock for StdClock {
    fn sleep(&self, duration: Duration) {
        if !duration.is_zero() {
            std::thread::sleep(duration);
        }
    }
}

/// No-op clock for tests. Settle loops still run their polls.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullClock;

impl Clock for NullClock {
    fn sleep(&self, _duration: Duration) {}
}

pub fn default_settle_delays() -> Vec<Duration> {
    vec![
        Duration::from_millis(10),
        Duration::from_millis(20),
        Duration::from_millis(50),
        Duration::from_millis(120),
    ]
}

pub const CAPTURE_RETRY: Duration = Duration::from_millis(50);
