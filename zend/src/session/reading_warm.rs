//! The first-reading warmer (`docs/gallery_residency.md` §8).
//!
//! A new conversation's first token waits on its first reading: the question
//! read through the three phases over every knowledge-base section, which
//! uploads to the gallery every turn the keep trade gave back and reads every
//! turn's records from the substrate. On a card left quiet that is the whole
//! wait — 44.4 s of a 45.5 s first token on BlackWorld after an idle evening
//! (2026-12-20), against 1.5 s of 2.4 s for the conversation straight after it.
//!
//! So the warmer reads one question the way a first reading does, once when
//! the model has loaded and then every [`WARM_EVERY`] while the card has run no
//! forward for [`IDLE_FOR`]. It is the selection probe
//! (`ProbeCtx::selection_probe`) at production's settings: the question is
//! captured on an ephemeral slot, which projects and decodes a few tokens and
//! seals nothing, and the phases run over the pool as a first reading's do,
//! their launches on the scheduler's wave thread. Nothing is written — no
//! turn, no files set, no journal — and nothing is kept but the warmth: the
//! gallery's turns on the card, the records in memory, the experts the decode
//! routed to.
//!
//! A conversation that arrives during a reading waits at most for the launch
//! in flight, which would have been its own first reading's launch on a cold
//! card.

use std::sync::Weak;
use std::time::{Duration, Instant};

use candle_conversation::forward_clock::since_last_forward;
use candle_conversation::provenance::sig_v2::lock_score::THETA;
use candle_conversation::provenance::sig_v2::lock_weights::LOCK_BETA;
use candle_conversation::provenance::three_phase::dials::Dials;
use candle_conversation::{SelectionOptions, SelectionQuestion};
use tokio::task::spawn_blocking;
use tokio::time::{interval_at, Instant as TickInstant, MissedTickBehavior};

use super::InferenceState;

/// How often the warmer asks whether the card is idle.
const WARM_EVERY: Duration = Duration::from_secs(15 * 60);

/// How long the card must have run no forward to be idle.
const IDLE_FOR: Duration = Duration::from_secs(2 * 60);

/// The question read: a new conversation's, over the whole codebase, so its
/// phases read as much of the knowledge base as a first reading does.
const WARM_QUESTION: &str =
    "Give me a tour of the codebase — main crates, key files, and how everything connects.";

/// Tokens of the answer decoded after the question, so the reading's turn
/// routes through the experts as a reply's first tokens would.
const WARM_DECODE: usize = 4;

/// Whether a card whose last forward was `since` ago stands idle: none since
/// the process started counts.
pub(super) fn idle(since: Option<Duration>) -> bool {
    since.is_none_or(|s| s >= IDLE_FOR)
}

/// Why a reading ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cause {
    /// The model has loaded.
    Start,
    /// The card stood idle.
    Idle,
}

impl Cause {
    fn name(self) -> &'static str {
        match self {
            Cause::Start => "start",
            Cause::Idle => "idle",
        }
    }
}

/// The warmer's loop: one reading at once, then one each [`WARM_EVERY`] the
/// card stands idle. Holds the state weakly and ends with it.
pub(super) async fn run(state: Weak<InferenceState>) {
    if !warm(&state, Cause::Start, None).await {
        return;
    }
    let mut every = interval_at(TickInstant::now() + WARM_EVERY, WARM_EVERY);
    every.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        every.tick().await;
        let since = since_last_forward();
        if !idle(since) {
            continue;
        }
        if !warm(&state, Cause::Idle, since).await {
            return;
        }
    }
}

/// Read the question once. `false` when the state is gone.
async fn warm(state: &Weak<InferenceState>, cause: Cause, idle_for: Option<Duration>) -> bool {
    // The probe holds its own handles: the state is let go before the
    // reading, which may take as long as a cold first reading does.
    let ctx = match state.upgrade() {
        Some(state) => state.base_conv.probe_ctx(),
        None => return false,
    };
    let started = Instant::now();
    let read = spawn_blocking(move || {
        ctx.selection_probe(
            &[SelectionQuestion {
                id: "warm".into(),
                text: WARM_QUESTION.into(),
                answers: Vec::new(),
            }],
            SelectionOptions {
                decode: WARM_DECODE,
                max_depth: None,
                dials: Dials::production(),
                theta: THETA,
                beta: LOCK_BETA,
                questions_per_section: None,
            },
        )
    })
    .await;
    let idle_s = idle_for.map(|d| d.as_secs());
    match read {
        Ok(Ok(report)) => {
            let t = report.timings;
            tracing::info!(
                cause = cause.name(),
                idle_s,
                ms = started.elapsed().as_millis() as u64,
                capture_ms = t.capture_ms as u64,
                pool_ms = t.pool_ms as u64,
                lock_ms = t.lock_ms as u64,
                lock_turns = t.lock_turns,
                lock_uploaded = t.lock_uploaded_turns,
                lock_uploaded_mib = t.lock_uploaded_bytes >> 20,
                lock_ensure_ms = t.lock_ensure_ms as u64,
                exact_ms = t.exact_ms as u64,
                reverse_ms = t.reverse_ms as u64,
                forward_ms = t.forward_ms as u64,
                "first reading warmed"
            );
        }
        Ok(Err(e)) => {
            tracing::warn!(
                cause = cause.name(),
                idle_s,
                "the first-reading warmer failed: {e:#}"
            );
        }
        Err(e) => {
            tracing::warn!(
                cause = cause.name(),
                "the first-reading warmer panicked: {e}"
            );
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A card is idle once two minutes pass without a forward**, and one
    /// that has run none since it started is idle; a forward inside the two
    /// minutes keeps it busy.
    #[test]
    fn a_card_is_idle_two_minutes_after_its_last_forward() {
        assert!(idle(None));
        assert!(idle(Some(Duration::from_secs(120))));
        assert!(idle(Some(Duration::from_secs(8 * 3600))));
        assert!(!idle(Some(Duration::from_secs(119))));
        assert!(!idle(Some(Duration::ZERO)));
    }

    /// **The cause reads as its log names it.**
    #[test]
    fn the_cause_is_named_for_the_log() {
        assert_eq!(Cause::Start.name(), "start");
        assert_eq!(Cause::Idle.name(), "idle");
    }
}
