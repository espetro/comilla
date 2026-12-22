//! Loads the face models before the camera is asked for. They take far longer to load than the
//! camera takes to open, and a [`Processor`] belongs to one stream, so the next one is loaded
//! ahead of time.

use std::sync::{Mutex, PoisonError};
use std::thread::JoinHandle;

use comilla_capture::Processor;

pub struct Warm(Mutex<Option<JoinHandle<anyhow::Result<Processor>>>>);

pub static PROCESSOR: Warm = Warm(Mutex::new(None));

impl Warm {
    /// Starts loading unless a processor is already loading or waiting.
    pub fn load(&self) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = std::thread::Builder::new()
                .name("comilla-models".into())
                .spawn(Processor::new)
                .ok();
        }
    }

    /// The processor loaded ahead, waiting for it if need be.
    pub fn take(&self) -> anyhow::Result<Processor> {
        match self.pending() {
            Some(loading) => loading
                .join()
                .map_err(|_| anyhow::anyhow!("loading the face models failed"))?,
            None => Processor::new(),
        }
    }

    /// Waits out a load in progress.
    #[cfg(test)]
    pub fn finish(&self) {
        if let Some(loading) = self.pending() {
            let _ = loading.join();
        }
    }

    fn pending(&self) -> Option<JoinHandle<anyhow::Result<Processor>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}
