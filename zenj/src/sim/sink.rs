//! The virtual controller's messages into the simulated rekordbox: each
//! decoded by the same map rekordbox's own mapping of the port is made from,
//! and acted on — so what the conductor sends means to it what it means to
//! rekordbox. Each is kept with its time, for a test to say what ZenJ did.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::rekordbox::Rekordbox;
use crate::control::Control;
use crate::midi::{Map, Message, Reading, Sink};

/// Every control ZenJ moved or pressed, each at its virtual millisecond.
pub type Moved = Arc<Mutex<Vec<(u64, Control)>>>;

/// The simulated rekordbox, as the virtual controller's port.
pub struct SimSink {
    pub rekordbox: Arc<Mutex<Rekordbox>>,
    pub map: Map,
    /// The virtual clock: milliseconds since the night began.
    pub clock: Arc<AtomicU64>,
    pub moved: Moved,
}

impl Sink for SimSink {
    fn send(&mut self, messages: &[Message]) -> Result<(), String> {
        let now = self.clock.load(Ordering::Relaxed);
        let mut moved = self.moved.lock().unwrap_or_else(|e| e.into_inner());
        let mut rb = self.rekordbox.lock().unwrap_or_else(|e| e.into_inner());
        for m in messages {
            if let Some((c, r)) = self.map.decode(m) {
                rb.apply(c, r);
                if r != Reading::Released {
                    moved.push((now, c));
                }
            }
        }
        Ok(())
    }
}
