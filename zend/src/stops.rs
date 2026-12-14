//! A conversation's running turn stopped on request: the signal its round loop
//! waits on beside its stream.
//!
//! A turn outlives its client on purpose — a reload follows it, and it seals
//! as it would have — so a closed socket never ends one, and the stop button
//! closing its own stream ended nothing: the turn ran on, and the page, finding
//! it still running, followed it again. A turn whose tool loop does not
//! converge then had no end but its round cap. A stop is the user saying the
//! turn is over, and it ends the turn where it stands, on the member running
//! it.
//!
//! A stop moves the epoch; a running turn wakes, asks whether its own
//! conversation is the one stopped, and if so ends: between rounds before the
//! next starts, mid-round by dropping the round's handle, which withdraws it
//! from the engine unsealed. A stop is for the turn running when it is asked:
//! a turn clears its conversation's stop as it begins and as it ends, so a
//! stop asked of a conversation with nothing running is spent on nothing.

use std::collections::HashSet;
use std::sync::Mutex;

use tokio::sync::watch;

/// The reason a stopped turn ended, recorded as its last sealed turn's error:
/// what the history shows beside it, and what tells the boot scan the request
/// ended rather than was cut off.
pub const STOPPED: &str = "stopped by the user";

/// The conversations whose running turn is to stop, and the epoch every stop
/// moves.
pub struct Stops {
    stopped: Mutex<HashSet<String>>,
    epoch: watch::Sender<u64>,
}

impl Default for Stops {
    fn default() -> Self {
        Self {
            stopped: Mutex::new(HashSet::new()),
            epoch: watch::channel(0).0,
        }
    }
}

impl Stops {
    /// Stop `conv_id`'s running turn.
    pub fn stop(&self, conv_id: &str) {
        self.set().insert(conv_id.to_owned());
        self.epoch.send_modify(|e| *e += 1);
    }

    /// Whether `conv_id`'s running turn is to stop.
    pub fn is_stopped(&self, conv_id: &str) -> bool {
        self.set().contains(conv_id)
    }

    /// `conv_id`'s turn begins or ends: no stop stands for it.
    pub fn clear(&self, conv_id: &str) {
        self.set().remove(conv_id);
    }

    /// A receiver that wakes at the next stop.
    pub fn watch(&self) -> watch::Receiver<u64> {
        self.epoch.subscribe()
    }

    fn set(&self) -> std::sync::MutexGuard<'_, HashSet<String>> {
        self.stopped.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// **A stop names its conversation, and only that one.**
    #[test]
    fn a_stop_is_its_conversations_alone() {
        let stops = Stops::default();
        stops.stop("c-1");
        assert!(stops.is_stopped("c-1"));
        assert!(!stops.is_stopped("c-2"));
        stops.clear("c-1");
        assert!(!stops.is_stopped("c-1"), "spent once its turn ends");
    }

    /// A watcher wakes at a stop, and only then.
    #[tokio::test]
    async fn a_watcher_wakes_at_a_stop() {
        let stops = Stops::default();
        let mut rx = stops.watch();
        let quiet = tokio::time::timeout(Duration::from_millis(50), rx.changed()).await;
        assert!(quiet.is_err(), "nothing stopped, nothing to wake for");
        stops.stop("c-1");
        tokio::time::timeout(Duration::from_secs(5), rx.changed())
            .await
            .expect("woken by the stop")
            .expect("the sender lives");
        assert!(stops.is_stopped("c-1"));
    }

    /// A stop asked before a turn begins is cleared by its beginning: it was
    /// for a turn that had already ended.
    #[test]
    fn a_turn_begins_with_no_stop_standing() {
        let stops = Stops::default();
        stops.stop("c-1");
        stops.clear("c-1");
        assert!(!stops.is_stopped("c-1"));
    }
}
