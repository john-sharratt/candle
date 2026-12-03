//! The virtual controller's messages into the simulated rekordbox: each
//! decoded by the same map rekordbox's own mapping of the port is made from,
//! and acted on — so what the conductor sends means to it what it means to
//! rekordbox.

use std::sync::{Arc, Mutex};

use super::rekordbox::Rekordbox;
use crate::midi::{Map, Message, Sink};

/// The simulated rekordbox, as the virtual controller's port.
pub struct SimSink {
    pub rekordbox: Arc<Mutex<Rekordbox>>,
    pub map: Map,
}

impl Sink for SimSink {
    fn send(&mut self, messages: &[Message]) -> Result<(), String> {
        let mut rb = self.rekordbox.lock().unwrap_or_else(|e| e.into_inner());
        for m in messages {
            if let Some((c, r)) = self.map.decode(m) {
                rb.apply(c, r);
            }
        }
        Ok(())
    }
}
