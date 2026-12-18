//! The reactions waiting for the house's lights (`docs/house_lights.md`
//! §6.6): the watcher puts each in as it is seen, and an ask on the bus's
//! [`crate::bus::REACT_TOPIC`] takes them all — at once when some wait, or as
//! soon as one comes while the ask is held open. A reaction the lights did
//! not take while it could still land is let go, so lights that stop asking
//! are never sent a stale hit when they ask again.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Duration;

use effector_bridge::show::react::Reaction;
use tokio::sync::Notify;

/// How long after its instant a reaction is still worth sending.
pub const FRESH_MS: f64 = 2_000.0;

/// The most kept waiting: a fader thrown about with nobody asking.
const MOST: usize = 64;

/// The reactions waiting.
#[derive(Debug, Default)]
pub struct Reactions {
    waiting: Mutex<VecDeque<Reaction>>,
    came: Notify,
}

impl Reactions {
    /// Put `r` in for the next ask.
    pub fn push(&self, r: Reaction) {
        let mut w = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        if w.len() == MOST {
            w.pop_front();
        }
        w.push_back(r);
        drop(w);
        self.came.notify_one();
    }

    /// Every reaction still fresh at `now_ms`, oldest first; the queue left
    /// empty.
    pub fn take(&self, now_ms: f64) -> Vec<Reaction> {
        let mut w = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        w.drain(..)
            .filter(|r| r.at_ms + FRESH_MS >= now_ms)
            .collect()
    }

    /// Wait up to `wait` for a reaction, then take them all at `now_ms()`.
    pub async fn wait(&self, wait: Duration, now_ms: impl Fn() -> f64) -> Vec<Reaction> {
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            let came = self.came.notified();
            let got = self.take(now_ms());
            if !got.is_empty() {
                return got;
            }
            if tokio::time::timeout_at(deadline, came).await.is_err() {
                return Vec::new();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use effector_bridge::show::react::Act;

    use super::*;

    fn r(at_ms: f64) -> Reaction {
        Reaction {
            at_ms,
            act: Act::HotCue { deck: 1 },
        }
    }

    /// **A take is every fresh reaction, oldest first**; a stale one is let
    /// go, and the queue keeps at most its last 64.
    #[test]
    fn a_take_is_every_fresh_reaction() {
        let q = Reactions::default();
        q.push(r(1_000.0));
        q.push(r(5_000.0));
        q.push(r(6_000.0));
        let got: Vec<f64> = q.take(6_500.0).iter().map(|x| x.at_ms).collect();
        assert_eq!(got, [5_000.0, 6_000.0]);
        assert!(q.take(6_500.0).is_empty());
        for i in 0..70 {
            q.push(r(f64::from(i)));
        }
        let kept = q.take(0.0);
        assert_eq!(kept.len(), 64);
        assert_eq!(kept[0].at_ms, 6.0);
    }

    /// **A held ask is answered as soon as a reaction comes**, and with
    /// nothing at the end of its wait.
    #[tokio::test]
    async fn a_held_ask_is_answered_when_one_comes() {
        let q = Arc::new(Reactions::default());
        let asker = {
            let q = q.clone();
            tokio::spawn(async move { q.wait(Duration::from_secs(5), || 0.0).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        q.push(r(0.0));
        let got = tokio::time::timeout(Duration::from_secs(1), asker)
            .await
            .expect("answered at once")
            .unwrap();
        assert_eq!(got.len(), 1);
        let empty = q.wait(Duration::from_millis(30), || 0.0).await;
        assert!(empty.is_empty());
    }
}
