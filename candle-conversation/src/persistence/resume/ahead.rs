//! Turns recovered ahead of the replay that restores them, many at once and off the log's owner.
//!
//! A restart restores every turn the log holds, in order, on one thread. What a turn needs from disk is its
//! `Tokens` record alone: some hundreds of bytes, a read each, and there are hundreds of thousands. Asked for
//! one after another through the log's owner, each waits for the one before it, and the restart is as long as
//! the sum of them (five minutes for 770,000 turns, BlackWorld, 30 December 2026). A sealed record needs no
//! owner to be read ([`SealedReader`]), so a window of turns ahead of the replay is read by many threads,
//! each a run of neighbours on disk, and each turn's metadata and cold references are made there too.
//!
//! What cannot be recovered here — a record not yet durable, one that does not read cleanly, a turn whose
//! chunks are not whole — is left out, and the replay recovers that turn itself through the owner, with all
//! that it does about a turn at fault. So a turn is judged in one place, and here only sooner.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::scope;

use super::super::content_hash::turn_stream_id;
use super::super::sealed_reader::SealedReader;
use super::recover::{recover_turn_cold_refs, turn_meta_of};
use super::*;
use crate::projection::TimelineId;

/// Turns recovered at once: what the replay holds in memory ahead of itself.
pub const WINDOW: usize = 16 * 1024;

/// Turns one thread takes at a time: neighbours in the log, read together where they touch.
const SHARE: usize = 64;

/// Threads that read. Each waits for the disk most of the time.
const READERS: usize = 32;

/// A turn's metadata and its cold references, as the replay restores it.
pub type Recovered = (RecoveredTurnMeta, Option<Vec<StoredSequence>>);

/// Each of `decls` recovered, in their order; `None` for one the replay has to recover itself.
pub fn recover_ahead(
    reader: &SealedReader,
    substrate: &Substrate,
    decls: &[TurnDecl],
    n_layers: usize,
) -> Vec<Option<Recovered>> {
    let mut placed: Vec<(usize, RecordLoc)> = decls
        .iter()
        .enumerate()
        .filter_map(|(at, decl)| {
            let stream = turn_stream_id(decl.timeline_id, decl.turn_index);
            let loc = substrate.stream_of(stream)?.tokens?;
            reader.is_durable(&loc).then_some((at, loc))
        })
        .collect();
    placed.sort_unstable_by_key(|(_, loc)| (loc.segment, loc.offset));

    let shares: Vec<&[(usize, RecordLoc)]> = placed.chunks(SHARE).collect();
    let next = AtomicUsize::new(0);
    let mut out: Vec<Option<Recovered>> = Vec::new();
    out.resize_with(decls.len(), || None);
    scope(|threads| {
        let readers: Vec<_> = (0..READERS.min(shares.len()))
            .map(|_| {
                threads.spawn(|| {
                    let mut done = Vec::new();
                    while let Some(share) = shares.get(next.fetch_add(1, Ordering::Relaxed)) {
                        recover_share(reader, substrate, decls, n_layers, share, &mut done);
                    }
                    done
                })
            })
            .collect();
        for thread in readers {
            // A reader that panicked recovered nothing: the replay meets its turns itself.
            for (at, turn) in thread.join().unwrap_or_default() {
                out[at] = Some(turn);
            }
        }
    });
    out
}

/// The turns of `share`, which is in the order of the log, into `done`. A share that does not read cleanly
/// as one is read a record at a time, so that a bad record costs its own turn alone.
fn recover_share(
    reader: &SealedReader,
    substrate: &Substrate,
    decls: &[TurnDecl],
    n_layers: usize,
    share: &[(usize, RecordLoc)],
    done: &mut Vec<(usize, Recovered)>,
) {
    let locs: Vec<RecordLoc> = share.iter().map(|(_, loc)| *loc).collect();
    let whole = match reader.read_records(&locs) {
        Some(Ok(records)) if records.len() == share.len() => Some(records),
        _ => None,
    };
    let tokens: Vec<Option<Vec<u8>>> = match whole {
        Some(records) => records.into_iter().map(|r| Some(r.payload)).collect(),
        None => locs
            .iter()
            .map(|loc| reader.read_record_payload(loc)?.ok())
            .collect(),
    };
    for (&(at, _), bytes) in share.iter().zip(tokens) {
        let turn = bytes.and_then(|bytes| recover_one(substrate, &decls[at], n_layers, &bytes));
        if let Some(turn) = turn {
            done.push((at, turn));
        }
    }
}

/// The turn `decl` from its token bytes and the in-memory chunk index. A distilled timeline's K/V is
/// disposable, so its turns hold no cold references.
fn recover_one(
    substrate: &Substrate,
    decl: &TurnDecl,
    n_layers: usize,
    tokens: &[u8],
) -> Option<Recovered> {
    let meta = turn_meta_of(substrate, decl, Some(tokens)).ok()?;
    let distilled =
        TimelineId::from_raw(decl.timeline_id).is_some_and(|t| substrate.distill_mode(t).is_some());
    let cold = match distilled {
        true => None,
        false => recover_turn_cold_refs(substrate, decl, n_layers).ok()?,
    };
    Some((meta, cold))
}
