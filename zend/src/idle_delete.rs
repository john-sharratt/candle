//! Conversations that ask to be deleted once idle.
//!
//! A program that opens conversations of its own — ZenJ, one for each night
//! and rehearsal — may never come back to delete them: it is restarted, or
//! stopped for good. So a turn may name the minutes its conversation is kept
//! after its last turn (`delete_after_idle_min` of the chat request). They are
//! recorded on the conversation, and every member looks for the due each
//! [`SWEEP_EVERY`], whatever became of whoever asked.
//!
//! Idle is counted from the last turn's own time, which replicates with it, so
//! every member finds the same conversation due — a member still catching up,
//! which may lack that turn, looks for none. One no turn was ever sealed
//! on is counted from when it was asked for. A due conversation is deleted as
//! a person's delete does it: hidden at once, its records reclaimed at the
//! next compaction.

use std::ops::RangeInclusive;
use std::sync::{Arc, Weak};
use std::time::Duration;

use candle_conversation::projection::TimelineId;
use candle_conversation::ConversationEngine;
use candle_conversation::Result as EngineResult;
use tokio::runtime::Handle;

use crate::mcp::workers::now_ms;
use crate::session::ZendSession;

/// The metadata key it is recorded under.
pub const KEY: &str = "delete_after_idle";

/// How often the due are looked for.
pub const SWEEP_EVERY: Duration = Duration::from_secs(5 * 60);

/// The minutes that may be named: longer than a reply takes, as a member sees
/// another's turn only once it is sealed, and at most a year.
pub const MINUTES: RangeInclusive<u32> = 10..=525_600;

/// What a conversation asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdleDelete {
    pub minutes: u32,
    /// When it was asked for, in milliseconds since the epoch.
    pub asked_ms: u64,
}

impl IdleDelete {
    /// The value it is recorded as: `60@1798184400000`.
    fn value(self) -> String {
        format!("{}@{}", self.minutes, self.asked_ms)
    }

    /// What a value [`Self::value`] wrote holds.
    fn read(value: &str) -> Option<IdleDelete> {
        let (minutes, asked_ms) = value.split_once('@')?;
        Some(IdleDelete {
            minutes: minutes.parse().ok()?,
            asked_ms: asked_ms.parse().ok()?,
        })
    }

    /// Whether it is due at `now`, its conversation's last turn written at
    /// `last_turn_ms`.
    fn due(self, last_turn_ms: Option<u64>, now: u64) -> bool {
        let since = self.asked_ms.max(last_turn_ms.unwrap_or(0));
        now.saturating_sub(since) >= u64::from(self.minutes) * 60_000
    }
}

/// Why `minutes` cannot be asked for; `Ok` when they can.
pub fn allowed(minutes: u32) -> Result<(), String> {
    match MINUTES.contains(&minutes) {
        true => Ok(()),
        false => Err(format!(
            "`delete_after_idle_min` is {} to {} minutes, not {minutes}",
            MINUTES.start(),
            MINUTES.end()
        )),
    }
}

/// Record that `timeline` is to be deleted once idle for `minutes`; nothing is
/// written where that is recorded already.
pub fn mark(engine: &ConversationEngine, timeline: TimelineId, minutes: u32) -> EngineResult<()> {
    let held = engine
        .conversation_metadata_value(timeline, KEY)
        .and_then(|v| IdleDelete::read(&v));
    if held.is_some_and(|h| h.minutes == minutes) {
        return Ok(());
    }
    let asked = IdleDelete {
        minutes,
        asked_ms: now_ms(),
    };
    engine.set_conversation_metadata(timeline, KEY, &asked.value())
}

/// The conversations due at `now`, by `conv_id`.
pub fn due(engine: &ConversationEngine, now: u64) -> Vec<String> {
    engine
        .conversations_with_metadata_key(KEY)
        .into_iter()
        .filter(|(timeline, value)| {
            let turns = engine.timeline_turn_wall_ms(*timeline);
            let last = turns.into_iter().map(|(_, ms)| ms).max();
            IdleDelete::read(value).is_some_and(|asked| asked.due(last, now))
        })
        .filter_map(|(timeline, _)| engine.conversation_conv_id(timeline))
        .collect()
}

/// Run the sweep every [`SWEEP_EVERY`] for as long as the session lives.
async fn sweeping(session: Weak<ZendSession>) {
    let mut every = tokio::time::interval(SWEEP_EVERY);
    loop {
        every.tick().await;
        let Some(session) = session.upgrade() else {
            return;
        };
        // Deleting writes through the persistence owner, whose flow control
        // can wait for room: off the runtime's threads.
        let swept = tokio::task::spawn_blocking(move || session.delete_idle(now_ms())).await;
        match swept {
            Ok(0) => {}
            Ok(deleted) => tracing::info!(deleted, "deleted the conversations kept until idle"),
            Err(e) => tracing::warn!("deleting the idle conversations failed: {e}"),
        }
    }
}

/// Start [`sweeping`] on `runtime` for `session`.
pub fn start_sweeping(session: &Arc<ZendSession>, runtime: &Handle) {
    runtime.spawn(sweeping(Arc::downgrade(session)));
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: u64 = 60_000;

    /// **What is recorded reads back as it was**, exactly this value; anything
    /// else reads as nothing asked.
    #[test]
    fn what_is_asked_reads_back() {
        let asked = IdleDelete {
            minutes: 60,
            asked_ms: 1_798_184_400_000,
        };
        assert_eq!(asked.value(), "60@1798184400000");
        assert_eq!(IdleDelete::read("60@1798184400000"), Some(asked));
        for other in ["", "60", "@5", "x@5", "60@"] {
            assert_eq!(IdleDelete::read(other), None, "{other}");
        }
    }

    /// **A conversation is due its minutes after its last turn, and not
    /// before**; with no turn, after it was asked for; a turn written ahead of
    /// this clock is no idle time.
    #[test]
    fn idle_is_counted_from_the_last_turn() {
        let asked = IdleDelete {
            minutes: 60,
            asked_ms: 100 * MIN,
        };
        assert!(!asked.due(Some(130 * MIN), 190 * MIN - 1));
        assert!(asked.due(Some(130 * MIN), 190 * MIN));
        assert!(!asked.due(None, 160 * MIN - 1));
        assert!(asked.due(None, 160 * MIN), "no turn was ever sealed");
        assert!(!asked.due(Some(300 * MIN), 200 * MIN));
    }

    /// **Minutes too few for a reply, or past a year, are refused.**
    #[test]
    fn the_minutes_are_held_to_their_range() {
        assert_eq!(allowed(10), Ok(()));
        assert_eq!(allowed(525_600), Ok(()));
        assert_eq!(
            allowed(9),
            Err("`delete_after_idle_min` is 10 to 525600 minutes, not 9".into())
        );
        assert!(allowed(0).is_err() && allowed(525_601).is_err());
    }
}
