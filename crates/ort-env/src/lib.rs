//! ONNX Runtime allows one environment per process, for the life of the process, so every
//! crate that opens a session must take it from here. Building a second one fails.
//!
//! Telemetry is off: nothing about the user's video may leave the device.

use std::sync::Mutex;

use ort::environment::Environment;

pub fn environment() -> ort::Result<Environment> {
    static SHARED: Mutex<Option<Environment>> = Mutex::new(None);
    let mut shared = SHARED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(environment) = &*shared {
        return Ok(environment.clone());
    }
    let environment = ort::init().with_telemetry(false).build()?;
    *shared = Some(environment.clone());
    Ok(environment)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_second_caller_gets_the_same_environment() {
        super::environment().unwrap();
        super::environment().unwrap();
    }
}
