//! Writing the household's memories into each keeper's `memory` layer
//! (`docs/memories.md` §5), after the mind's own layers.
//!
//! The journals checkout is moved by other writers — zend, the claude.ai
//! import, a person editing a file — so each start first retires what is no
//! longer held: a memory gone from the checkout, or every memory of a
//! personality that no longer keeps them. Then each keeper is written what
//! moved, a window at a time, by the same ingest the mind's documents take,
//! each document's ledger entry recorded as its turn seals.

use super::*;
use crate::engine::memories::{self, HouseMemories};

/// Retire the memories no longer held, then write each keeper's owed ones.
/// Answers nothing; a failure to write a document is counted and logged, and
/// it is owed again at the next start.
pub(super) fn ingest_house_memories(
    engine: &SharedEngine,
    ledger: &Ledger,
    held: Option<&HouseMemories>,
    config: &SequenceConfig,
    projection: Option<&schema::Projection>,
    p: &LoadProgress,
) -> anyhow::Result<()> {
    let files = held.map(|h| MindFiles::folder(&h.dir));
    let keepers: &[String] = held.map_or(&[], |h| h.keepers.as_slice());
    let gone = memories::missing(ledger, files.as_ref(), keepers);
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
    let Some(files) = files else {
        return Ok(());
    };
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
