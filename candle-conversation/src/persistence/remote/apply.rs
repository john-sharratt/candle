//! Applying a batch of records other members wrote
//! (`docs/replicated_substrate.md` §6.5).

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

#[cfg(feature = "memory-census")]
use heap_census::{enter, Scope};

use super::super::identity::{RecordIdentity, GEN_DETACHED};
use super::super::record::{
    DistillPayload, Record, RecordHeader, RecordType, SectionTombstonePayload,
};
use super::super::replica::DeferredRecord;
use super::super::rewritten::Rewritten;
use super::super::streams::{StreamDecl, StreamId};
use super::super::walker::WalkEntry;
use super::super::{blob, record_snapshot_loc, vfs, Result, SubstratePersistence};
use super::adopt::plan_adoptions;
use super::incoming::Incoming;
use super::outcome::{Prepared, Refusal, RemoteBatch, RemoteOutcome};
use crate::substrate::{StreamKey, Substrate, SubstrateLock};

/// A remote batch that held the log's owner this long names its phases.
const SLOW_BATCH: Duration = Duration::from_millis(250);

/// Whether the record declares a turn. A turn's declaration is written even
/// when a tombstone here covers it, dead at read like the rest of its
/// timeline: it is the one record of the turn that names the timeline, so the
/// stream's own records arriving after it are covered too. Skipped, it would
/// leave them to arrive as records of no timeline, kept for a declaration that
/// never comes.
fn declares_turn(h: &RecordHeader, payload: &[u8]) -> bool {
    h.record_type == RecordType::StreamDecl
        && matches!(StreamDecl::decode(payload), Ok(StreamDecl::Turn(_)))
}

/// What deciding a batch came to: each record's outcome, the turns its
/// records may have completed, and every record written, as the substrate
/// applies it.
struct Decided {
    outcomes: Vec<RemoteOutcome>,
    turns: BTreeSet<StreamKey>,
    applied: Vec<WalkEntry>,
}

/// Whether a record of type `rt` is one of a turn's own: the pieces whose
/// arrival can complete it.
fn completes_turns(rt: RecordType) -> bool {
    matches!(
        rt,
        RecordType::StreamDecl | RecordType::Tokens | RecordType::Chunk
    )
}

/// The timeline a `Distilled` record marks; `None` for any other record, or
/// one whose payload does not decode.
fn distilled_timeline(h: &RecordHeader, payload: &[u8]) -> Option<u64> {
    if h.record_type != RecordType::Distilled {
        return None;
    }
    DistillPayload::decode(payload).ok().map(|p| p.timeline_id)
}

impl SubstratePersistence {
    /// Apply `records`, each the bytes of one record another member wrote, to
    /// this store and to `substrate`, which no other thread edits meanwhile —
    /// [`Self::apply_remote_shared`] applies a batch to a shared root.
    ///
    /// Each record is decided in turn: a type this build does not decode is
    /// deferred; one applied already is a duplicate; one a tombstone here
    /// covers is dominated, and one whose value is held under a greater stamp
    /// is superseded — both marked applied and not written, but for a turn's
    /// declaration, which is written dead (see [`declares_turn`]); anything
    /// else is
    /// verified and appended under the identity it carries, then applied as
    /// the walk applies it at the next open. Then every turn the batch
    /// completed is adopted, unless the batch moved a turn this member holds,
    /// which needs a reload instead. `n_layers` is the model's K/V layer count,
    /// which says when a turn's chunks are all here.
    ///
    /// A refused record leaves the batch going; an error writing one stops
    /// it.
    ///
    /// [`Self::check_remote`] runs first; a caller that wants it off the
    /// log's owner runs it itself and hands what it prepared to
    /// [`Self::apply_remote_checked`] or [`Self::apply_remote_shared`].
    pub fn apply_remote(
        &mut self,
        substrate: &mut Substrate,
        records: &[&[u8]],
        n_layers: usize,
    ) -> Result<RemoteBatch> {
        let prepared = Self::check_remote(records);
        self.apply_remote_checked(substrate, prepared, n_layers)
    }

    /// Each of `records` parsed, and whether it is what its writer wrote — its
    /// digest, and its CRC for any type but a chunk ([`Incoming::verify`]).
    /// Reads every payload byte and touches no state, so it runs on the
    /// caller's thread: on the log's owner it would hold every write behind a
    /// full pass over every byte the batch carried, and a second parse of each
    /// record, with a copy of its payload, behind that.
    pub fn check_remote(records: &[&[u8]]) -> Vec<Prepared> {
        records
            .iter()
            .map(|bytes| match Incoming::parse(bytes) {
                Ok(incoming) => {
                    let checked = incoming.verify();
                    Ok((incoming, checked))
                }
                Err(e) => Err(Refusal::Malformed(e.to_string())),
            })
            .collect()
    }

    /// [`Self::apply_remote`] with each record already [prepared]
    /// ([`Self::check_remote`]), one per record and in order. A record that
    /// failed its check is refused where the check stands in the decision —
    /// after the duplicate, dominated and superseded cases, which hold
    /// whatever its bytes — so the outcomes are what checking in place gave.
    ///
    /// For a substrate no other thread edits; [`Self::apply_remote_shared`]
    /// is the same batch against a shared root.
    ///
    /// [prepared]: Prepared
    pub fn apply_remote_checked(
        &mut self,
        substrate: &mut Substrate,
        prepared: Vec<Prepared>,
        n_layers: usize,
    ) -> Result<RemoteBatch> {
        #[cfg(feature = "memory-census")]
        let _scope = enter(Scope::RemoteApply);
        let decided = self.decide_remote(substrate, prepared)?;
        let reload = substrate.take_reload_due();
        let adopted = if reload {
            Vec::new()
        } else {
            #[cfg(feature = "memory-census")]
            let _scope = enter(Scope::Adoption);
            plan_adoptions(self, substrate, &decided.turns, n_layers)?
                .iter()
                .filter_map(|a| a.place(substrate))
                .collect()
        };
        Ok(RemoteBatch {
            outcomes: decided.outcomes,
            adopted,
            reload,
        })
    }

    /// [`Self::apply_remote_checked`] against a shared root. Each record is
    /// decided — and the ones written appended — against a private copy of the
    /// latest version, which the decisions after it in the batch read; then one
    /// edit applies every written record and places every turn the batch
    /// completed, so a projection sees the batch whole or not at all. Each
    /// record's apply holds in any order and again, so the edit is right on
    /// whatever version it lands on.
    pub fn apply_remote_shared(
        &mut self,
        lock: &SubstrateLock,
        prepared: Vec<Prepared>,
        n_layers: usize,
    ) -> Result<RemoteBatch> {
        #[cfg(feature = "memory-census")]
        let _scope = enter(Scope::RemoteApply);
        let t0 = Instant::now();
        let n_records = prepared.len();
        let mut work = Substrate::clone(&lock.read());
        let t_clone = t0.elapsed();
        let decided = self.decide_remote(&mut work, prepared)?;
        let t_decide = t0.elapsed() - t_clone;
        let planned_reload = work.take_reload_due();
        let plans = if planned_reload {
            Vec::new()
        } else {
            #[cfg(feature = "memory-census")]
            let _scope = enter(Scope::Adoption);
            plan_adoptions(self, &work, &decided.turns, n_layers)?
        };
        let t_plan = t0.elapsed() - t_clone - t_decide;
        drop(work);
        let t_edit_from = t0.elapsed();
        let (adopted, reload) = lock.update(|s| {
            for entry in &decided.applied {
                s.apply_walker_entry(entry);
            }
            let reload = s.take_reload_due() || planned_reload;
            let adopted: Vec<_> = if reload {
                Vec::new()
            } else {
                plans.iter().filter_map(|a| a.place(s)).collect()
            };
            (adopted, reload)
        });
        // **Which phase held the owner.** The batch runs on the log's owner,
        // and everything else on the substrate waits for it: a slow one names
        // its phases, so the work that can leave the owner is the work found
        // slow, not guessed at.
        let total = t0.elapsed();
        if total >= SLOW_BATCH {
            tracing::warn!(
                target: "candle_conversation::persistence::remote",
                records = n_records,
                written = decided.applied.len(),
                total_ms = total.as_millis() as u64,
                clone_ms = t_clone.as_millis() as u64,
                decide_ms = t_decide.as_millis() as u64,
                plan_ms = t_plan.as_millis() as u64,
                drop_ms = (t_edit_from - t_clone - t_decide - t_plan).as_millis() as u64,
                edit_ms = (total - t_edit_from).as_millis() as u64,
                "a remote batch held the log's owner: its phases"
            );
        }
        Ok(RemoteBatch {
            outcomes: decided.outcomes,
            adopted,
            reload,
        })
    }

    /// Decide every record of the batch against `substrate`, applying each one
    /// written to it as the walk would.
    fn decide_remote(
        &mut self,
        substrate: &mut Substrate,
        prepared: Vec<Prepared>,
    ) -> Result<Decided> {
        let mut decided = Decided {
            outcomes: Vec::with_capacity(prepared.len()),
            turns: BTreeSet::new(),
            applied: Vec::new(),
        };
        for record in prepared {
            let outcome = self.apply_one(substrate, record, &mut decided)?;
            decided.outcomes.push(outcome);
        }
        Ok(decided)
    }

    fn apply_one(
        &mut self,
        substrate: &mut Substrate,
        prepared: Prepared,
        decided: &mut Decided,
    ) -> Result<RemoteOutcome> {
        let (incoming, checked) = match prepared {
            Ok(parsed) => parsed,
            Err(refusal) => return Ok(RemoteOutcome::Refused(refusal)),
        };
        let h = incoming.header;
        let id = h.identity();
        if id.is_none() {
            return Ok(RemoteOutcome::Refused(Refusal::Unidentified));
        }
        if id.gen == GEN_DETACHED {
            return Ok(RemoteOutcome::Refused(Refusal::Detached));
        }
        if h.record_type == RecordType::Unknown {
            self.defer(DeferredRecord {
                origin: id.origin,
                oseq: id.oseq,
                record_type: incoming.type_name,
            });
            return Ok(RemoteOutcome::Deferred);
        }
        if h.record_type.is_local_only() {
            return Ok(RemoteOutcome::Refused(Refusal::LocalOnly(h.record_type)));
        }
        if self.is_applied(id.origin, id.oseq) {
            return Ok(RemoteOutcome::Duplicate);
        }
        // This node's own record, not held: a gap a purge left, which another
        // member's copy fills (§7.8) — or an `oseq` it never minted.
        if id.origin == self.node() && id.oseq >= self.minter.origination().next_oseq() {
            return Ok(RemoteOutcome::Refused(Refusal::OwnOrigin));
        }
        self.minter.observe(&id);
        if substrate.dominates(&h, &incoming.payload) && !declares_turn(&h, &incoming.payload) {
            self.mark_applied(&id);
            return Ok(RemoteOutcome::Dominated);
        }
        if substrate.outranks(&h, &incoming.payload) {
            self.mark_applied(&id);
            return Ok(RemoteOutcome::Superseded);
        }
        if let Err(refusal) = checked {
            return Ok(RemoteOutcome::Refused(refusal));
        }
        // One of this node's own is taken into its written set before the
        // append, so the append's tap does not send it out again: the member
        // it came from holds it. A failed append leaves the gap open on disk —
        // the replica record that would close it is written by a commit.
        if id.origin == self.node() {
            self.mark_applied(&id);
        }
        let at = self.append_carried(
            h.record_type,
            h.format,
            h.stream_id,
            h.chunk_index,
            h.token_count,
            h.crc,
            &incoming.payload,
            id,
        )?;
        let entry = WalkEntry {
            segment: at.segment,
            offset: at.offset,
            record: Record {
                header: h,
                payload: incoming.payload,
            },
            size: at.size,
        };
        self.index_remote(&entry);
        // Counted the moment it is written, so a batch an error stops later
        // still counts what it wrote.
        self.applied_mix
            .note(h.record_type, entry.record.payload.len());
        substrate.apply_walker_entry(&entry);
        // A blob and its tombstone arrive in either order; whichever comes
        // second finds the other, and the tombstone kills what it outranks.
        if let Some(key) = blob::blob_of(&entry) {
            blob::forget_if_retired(&mut self.blob_index, &mut self.accounting, substrate, key);
        }
        if completes_turns(h.record_type) {
            decided
                .turns
                .insert(StreamKey::of(StreamId(h.stream_id), &id));
        }
        // A distilled timeline's turns are complete as declared, so the marker
        // completes every one of them still waiting for K/V that is never
        // coming.
        if let Some(timeline) = distilled_timeline(&h, &entry.record.payload) {
            decided
                .turns
                .extend(substrate.turn_streams_of(timeline).map(|(_, key, _)| key));
        }
        decided.applied.push(Rewritten::keep(&entry));
        Ok(RemoteOutcome::Written(at))
    }

    /// What the walk at open keeps beside the substrate for a record, and an
    /// append of this member's own does not: a timeline tombstone retires the
    /// conversation's snapshot tail and file events, a file event joins its
    /// timeline's index, a blob joins the blobs, and a section tombstone naming
    /// a generation this member is writing ends it here too.
    fn index_remote(&mut self, entry: &WalkEntry) {
        record_snapshot_loc(&mut self.snapshot_locs, entry);
        vfs::record_vfs_loc(&mut self.vfs_index, &mut self.accounting, entry);
        blob::record_blob_loc(&mut self.blob_index, entry);
        let h = &entry.record.header;
        if h.record_type == RecordType::SectionTombstone {
            if let Some(g) = SectionTombstonePayload::decode(&entry.record.payload)
                .ok()
                .and_then(|p| p.generation)
            {
                if g.writer == self.node() {
                    self.minter.end_section(h.stream_id, g.oseq);
                }
            }
        }
    }

    /// Record `id` as applied — into the replica, or for one of this node's
    /// own a purge dropped, into its written set.
    fn mark_applied(&mut self, id: &RecordIdentity) {
        self.mark_gone(id.origin, id.oseq, id.oseq);
    }
}
