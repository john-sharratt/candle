//! Writing the household's memories into each keeper's `memory` layer
//! (`docs/memories.md` §5), after the mind's own layers.
//!
//! The files are read from npcd's journals store as origin holds them — the
//! checkout brought in step with origin first, never its working tree, which
//! the service does not move. Origin is moved by other writers — zend, the
//! claude.ai import, a person's commit — so each start first retires what is
//! no longer held: a file gone from origin, or every file of a personality
//! that no longer keeps them. Then each keeper is written what moved, a window
//! at a time, by the same ingest the mind's documents take, each document's
//! ledger entry recorded as its turn seals.
//!
//! **A checkout that cannot be read retires nothing.** What the keepers hold
//! stays as it was, and the next start tries again; only a member with no
//! checkout configured holds none.

use std::time::Duration;

use super::*;
use crate::engine::experience::store::Journals;
use crate::engine::memories::{self, Held, HouseMemories};

/// The longest a start waits for the journals checkout to open.
const OPEN_WITHIN: Duration = Duration::from_secs(300);

/// Retire the memories no longer held, then write each keeper's owed ones.
/// A document that fails to be written is counted and logged, and it is owed
/// again at the next start.
pub(super) fn ingest_house_memories(
    engine: &SharedEngine,
    ledger: &Ledger,
    journals: &Journals,
    house: Option<&HouseMemories>,
    config: &SequenceConfig,
    projection: Option<&schema::Projection>,
    p: &LoadProgress,
) -> anyhow::Result<()> {
    let (files, keepers): (Held, &[String]) = match house {
        Some(h) => match journals.beside(OPEN_WITHIN, memories::held) {
            Ok(files) => (files, h.keepers.as_slice()),
            Err(why) => {
                tracing::warn!(
                    "memories: the journals checkout cannot be read — {why}; the keepers keep \
                     what they hold until the next start"
                );
                return Ok(());
            }
        },
        None => (Held::new(), &[]),
    };
    let gone = memories::missing(ledger, &files, keepers);
    if !gone.is_empty() {
        let retired: usize = gone
            .iter()
            .filter_map(|k| mind_record::rel(Path::new(""), k))
            .map(|r| mind_record::retire(engine, &r))
            .sum();
        for k in &gone {
            ledger.forget(k);
        }
        ledger.flush();
        tracing::info!(
            "memories: {} no longer held — {retired} conversation(s) retired",
            gone.len()
        );
    }
    for keeper in keepers {
        let source = memories::source(keeper);
        let (turns, mut report) = memories::pending(&files, keeper, ledger);
        ingest::announce(p, &source, 0, turns.len());
        if !turns.is_empty() {
            let failed = block_on(ingest_layer(
                engine,
                Record {
                    mind: Path::new(""),
                    ledger,
                },
                config,
                projection,
                &source,
                &turns,
                p,
            ))?;
            report.written -= failed;
            report.failed += failed;
        }
        ledger.flush();
        tracing::info!(
            "memories {}: {} written, {} unchanged, {} failed",
            source.label(),
            report.written,
            report.unchanged,
            report.failed
        );
    }
    Ok(())
}
