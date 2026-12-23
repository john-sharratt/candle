//! What a persistence thread has been asked to bring from cold into warm
//! (`PersistenceTrigger::warm`, `docs/kv_quantize_in_the_gap.md` §5).
//!
//! Shared by the thread and every trigger it hands out. An ask only queues the
//! units; the thread takes the whole queue at its next pass, each unit once, in
//! the order first asked, and warms what fits its share of the warm budget.
//! What does not fit is dropped rather than carried: an ask is best-effort,
//! and the asker sends its current list again when it wants it.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use crate::persistence::streams::StreamId;
use crate::projection::{SectionId, TurnKey};

/// One sealed unit to warm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarmUnit {
    Turn(TurnKey),
    /// A prompt section, with the stream it is registered against: a section
    /// id is its substrate's own, so a thread of another substrate finds
    /// another stream there, or none, and passes it over.
    Section(SectionId, StreamId),
}

/// The queue of units to warm.
#[derive(Clone, Default)]
pub struct WarmAsks {
    queue: Arc<Mutex<Vec<WarmUnit>>>,
}

impl WarmAsks {
    /// Queue `units` for the next pass.
    pub fn ask(&self, units: Vec<WarmUnit>) {
        if units.is_empty() {
            return;
        }
        self.queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(units);
    }

    /// Take every queued unit, each once, in the order first asked.
    pub fn take(&self) -> Vec<WarmUnit> {
        let queued = std::mem::take(&mut *self.queue.lock().unwrap_or_else(|e| e.into_inner()));
        let mut seen = HashSet::with_capacity(queued.len());
        queued.into_iter().filter(|k| seen.insert(*k)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{TimelineId, TurnIndex};

    fn turn(t: u64, i: u32) -> WarmUnit {
        WarmUnit::Turn(TurnKey::new(
            TimelineId::from_raw(t).expect("a nonzero timeline"),
            TurnIndex(i),
        ))
    }

    #[test]
    fn a_take_hands_every_ask_once_in_the_order_first_asked() {
        let section = WarmUnit::Section(SectionId::new(4), StreamId(9));
        let asks = WarmAsks::default();
        asks.ask(vec![turn(1, 0), section]);
        asks.ask(vec![section, turn(2, 0), turn(1, 0)]);
        assert_eq!(asks.take(), vec![turn(1, 0), section, turn(2, 0)]);
        assert!(asks.take().is_empty(), "a take empties the queue");
    }

    #[test]
    fn a_clone_shares_the_queue() {
        let asks = WarmAsks::default();
        asks.clone().ask(vec![turn(3, 4)]);
        assert_eq!(asks.take(), vec![turn(3, 4)]);
    }
}
