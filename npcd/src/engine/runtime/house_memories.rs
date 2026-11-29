//! Writing the household's memories into the mind's `household` layer
//! (`docs/memories.md` §5), after the mind's own layers.
//!
//! The files are read from npcd's journals store as origin holds them — the
//! checkout brought in step with origin first, never its working tree, which
//! the service does not move. Origin is moved by other writers — zend, the
//! claude.ai import, a person's commit — so each start first retires what is
//! no longer held, then writes what moved, a window at a time, by the same
//! ingest the mind's documents take, each document's ledger entry recorded as
//! its turn seals.
//!
//! **A checkout that cannot be read retires nothing.** What the layer holds
//! stays as it was, and the next start tries again. A mind that declares no
//! `household` layer holds none, and what an earlier start wrote is retired.

use std::time::Duration;

use super::*;
use crate::engine::experience::store::Journals;
use crate::engine::memories::{self, Held};

/// The longest a start waits for the journals checkout to open.
const OPEN_WITHIN: Duration = Duration::from_secs(300);

/// Retire what is no longer held, then write what is owed. Answers the
/// layer's name and its group, for the bearings to scope: `None` when the
/// mind declares no such layer. A document that fails to be written is
/// counted and logged, and it is owed again at the next start.
pub(super) fn ingest_house_memories(
    engine: &SharedEngine,
    ledger: &Ledger,
    journals: &Journals,
    config: &SequenceConfig,
    projection: Option<&schema::Projection>,
    p: &LoadProgress,
) -> anyhow::Result<Option<(String, GroupId)>> {
    let source = memories::source();
    let target = projection.and_then(|p| shared_target(p, &source));
    let files: Held = match target {
        Some(_) => match journals.beside(OPEN_WITHIN, memories::held) {
            Ok(files) => files,
            Err(why) => {
                tracing::warn!(
                    "memories: the journals checkout cannot be read — {why}; the household \
                     layer keeps what it holds until the next start"
                );
                return Ok(target.map(|(_, group)| (memories::LAYER.to_string(), group)));
            }
        },
        None => {
            tracing::info!(
                "memories: the mind declares no `{}` layer — the household's memories are held \
                 by none",
                memories::LAYER
            );
            Held::new()
        }
    };
    let gone = memories::missing(ledger, &files);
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
    let Some((layer, group)) = target else {
        return Ok(None);
    };
    engine.mark_layer_append_only(layer);
    let (turns, mut report) = memories::pending(&files, ledger);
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
    Ok(Some((memories::LAYER.to_string(), group)))
}
