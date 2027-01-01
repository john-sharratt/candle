//! Ending the shared journal sections nothing here reads any more.
//!
//! A journal section is shared (`docs/shared_journal_sections.md`): a
//! conversation that lets go of one never ends its stream, since another may
//! hold it. So what an entry forgotten, folded or aged out leaves behind is
//! ended here, once no conversation of this member has held it for [`KEPT_FOR`]
//! — long enough that a character asleep for the night wakes to its journal
//! rather than sealing it again.
//!
//! **A member ends only what it wrote.** The streams replicate, and it cannot
//! see what another member's conversations hold; each member's generation of a
//! stream is its own to end.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use candle_conversation::persistence::streams::StreamId;
use candle_conversation::projection::Conversation;
use candle_conversation::substrate::StandingGeneration;

use crate::engine::runtime::Runtime;

/// How often the sweep looks.
const SWEEP_EVERY: Duration = Duration::from_secs(3_600);

/// How long a stream stands with nothing here holding it.
const KEPT_FOR: Duration = Duration::from_secs(24 * 3_600);

/// Since when each stream this member wrote has been held by nothing.
#[derive(Default)]
struct Unheld(HashMap<StreamId, Instant>);

impl Unheld {
    /// Note what `written` holds and `held` reads at `now`, and return the
    /// streams nothing has held for [`KEPT_FOR`]. A stream held again starts
    /// over.
    fn due(
        &mut self,
        written: &[StreamId],
        held: &HashSet<StreamId>,
        now: Instant,
    ) -> Vec<StreamId> {
        let idle: Vec<StreamId> = written
            .iter()
            .copied()
            .filter(|s| !held.contains(s))
            .collect();
        self.0.retain(|s, _| idle.contains(s));
        idle.into_iter()
            .filter(|s| now.duration_since(*self.0.entry(*s).or_insert(now)) >= KEPT_FOR)
            .collect()
    }
}

/// The generations in `standing` that `node` wrote.
fn own(node: u64, standing: Vec<StandingGeneration>) -> Vec<StandingGeneration> {
    standing
        .into_iter()
        .filter(|g| g.named().is_some_and(|g| g.writer == node))
        .collect()
}

/// End what is due, and return how many streams that was.
fn sweep(substrate: &Conversation, unheld: &mut Unheld, now: Instant) -> usize {
    let node = substrate.node();
    // Each is ended in the generations this one view finds, so a section
    // sealed again while the sweep works keeps what it sealed.
    let gone: Vec<(StreamId, Vec<StandingGeneration>)> = {
        let read = substrate.read();
        let mut written: HashMap<StreamId, Vec<StandingGeneration>> = read
            .shared_section_streams()
            .into_iter()
            .map(|s| (s, own(node, read.section_generations(s))))
            .filter(|(_, generations)| !generations.is_empty())
            .collect();
        let streams: Vec<StreamId> = written.keys().copied().collect();
        unheld
            .due(&streams, &read.held_section_streams(), now)
            .into_iter()
            .filter_map(|s| Some((s, written.remove(&s)?)))
            .collect()
    };
    for (stream, generations) in &gone {
        if let Err(e) = substrate.retire_section_generations(
            *stream,
            generations,
            "shared journal section no longer held",
        ) {
            tracing::warn!(stream = stream.0, "a shared section was not ended: {e}");
        }
    }
    gone.len()
}

/// Sweep until the daemon stops.
pub async fn run(rt: Weak<Runtime>) {
    let mut every = tokio::time::interval(SWEEP_EVERY);
    let mut unheld = Unheld::default();
    loop {
        every.tick().await;
        let Some(rt) = rt.upgrade() else {
            return;
        };
        if rt.stopping() {
            return;
        }
        // Still loading: nothing holds anything yet.
        let Some(minds) = rt.minds.read().unwrap().as_ref().map(Arc::clone) else {
            continue;
        };
        let substrate = minds.substrate();
        let swept = tokio::task::spawn_blocking(move || {
            let ended = sweep(&substrate, &mut unheld, Instant::now());
            (unheld, ended)
        })
        .await;
        unheld = match swept {
            Ok((kept, ended)) => {
                if ended > 0 {
                    tracing::info!(ended, "ended shared journal sections nothing holds");
                }
                kept
            }
            Err(e) => {
                tracing::warn!("the shared journal sweep panicked: {e}");
                Unheld::default()
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use candle_conversation::persistence::record::SectionGeneration;

    use super::*;

    /// **A stream goes a day after the last conversation let go of it**, and
    /// one taken up again in between starts its day over.
    #[test]
    fn a_stream_is_due_a_day_after_nothing_holds_it() {
        let (a, b) = (StreamId(1), StreamId(2));
        let written = [a, b];
        let t0 = Instant::now();
        let hour = Duration::from_secs(3_600);
        let mut unheld = Unheld::default();
        assert_eq!(unheld.due(&written, &HashSet::from([b]), t0), vec![]);
        assert_eq!(unheld.due(&written, &HashSet::new(), t0 + hour), vec![]);
        assert_eq!(
            unheld.due(&written, &HashSet::from([a]), t0 + 23 * hour),
            vec![]
        );
        assert_eq!(
            unheld.due(&written, &HashSet::new(), t0 + 25 * hour),
            vec![b]
        );
        assert_eq!(
            unheld.due(&written, &HashSet::new(), t0 + 49 * hour),
            vec![a, b]
        );
    }

    /// **Another member's writing is never ended here**, nor one with no writer.
    #[test]
    fn only_this_members_generations_are_ended() {
        let wrote = |writer| StandingGeneration::Stamped(SectionGeneration { writer, oseq: 5 });
        assert_eq!(
            own(7, vec![wrote(7), wrote(8), StandingGeneration::Unstamped]),
            vec![wrote(7)]
        );
    }
}
