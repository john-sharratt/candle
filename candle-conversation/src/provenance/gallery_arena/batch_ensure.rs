//! Many turns made resident and pinned for one scan at once — what a scan's
//! index build admits.
//!
//! One turn at a time, a miss decoded its stored window a signature a token,
//! transposed it, claimed its slots and copied its pages, all under the
//! residency lock: 177,647 turns took 4.4 s that way, with nothing resident
//! after a restart (BlackWorld, 2026-11-19), and a conversation's first
//! reprojection waited on it. Here the turns already resident are pinned under
//! one lock; the misses are claimed and transposed off it, in parallel, from
//! their stored words into one buffer per batch; and each batch is copied in
//! its slots' contiguous runs and installed under one lock more.
//!
//! What an upload holds is decided exactly as one turn's upload decides it
//! ([`Held::widened`]). A turn another thread changed between the plan and the
//! install is admitted the single-turn way instead, against what it holds now.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use candle::{step_pool, Result};
use candle_nn::kv_cache::{claim_arena_slots, slot_stride, ArenaSlot, SlotTenant};
use rayon::prelude::*;

use crate::persistence::streams::StreamId;
use crate::scheduler::profile;

use super::super::sig_v2::SIG_BYTES;
use super::dedup::{Keep, KeepMask};
use super::groups::GroupSet;
use super::holder::Holder;
use super::host_copy::HostTurn;
use super::page_io;
use super::pages::{pages_for, transpose_into};
use super::turn_sigs::TurnSigs;
use super::{Ensured, GalleryArena, Held, PageRun, ResidentTurn};

/// Host words of pages one batch transposes before it is copied: 128 MiB, so
/// a corpus of millions of tokens is admitted without holding it on the host
/// whole.
const BATCH_WORDS: usize = 16 << 20;

/// One turn a scan reads: its window, its content, and what the read weighs.
#[derive(Clone, Copy)]
pub(super) struct Wanted<'a> {
    pub sid: StreamId,
    pub sigs: TurnSigs<'a>,
    pub fingerprint: u64,
    pub holder: Holder,
    pub groups: GroupSet,
    pub keep: Keep,
}

/// A miss, planned: which wanted turn, and what its upload holds.
struct Planned {
    at: usize,
    held: Held,
}

/// A planned miss with its mask and its pages' place in the batch's buffer.
struct Staged {
    at: usize,
    held: Held,
    mask: Arc<KeepMask>,
    pages: usize,
}

impl GalleryArena {
    /// Make every one of `wanted` resident and **pin** it for the duration of a
    /// scan, answering one [`Ensured`] each, in order. Every pin is balanced by
    /// an [`unpin_all`](Self::unpin_all). **Makes no room**: the index builder
    /// runs the keep eviction once, before. On an error every pin this call
    /// took is released before it is returned.
    pub(super) fn scan_ensure_all(&self, wanted: &[Wanted<'_>]) -> Result<Vec<Ensured>> {
        let mut out: Vec<Option<Ensured>> = (0..wanted.len()).map(|_| None).collect();
        let book = self.dedup.book();
        let book_id = book.as_deref().map(|b| b.id());
        let mut misses: Vec<Planned> = Vec::new();
        {
            let mut res = self.residency.lock().unwrap_or_else(|e| e.into_inner());
            for (at, w) in wanted.iter().enumerate() {
                let lru = self.lru_clock.fetch_add(1, Ordering::Relaxed);
                if let Some(rt) = res.get_mut(&w.sid) {
                    if rt.serves(w.fingerprint, w.groups, w.keep) {
                        out[at] = Some(rt.hit(lru, w.holder, true));
                        continue;
                    }
                }
                misses.push(Planned {
                    at,
                    held: Held::widened(
                        self.standing(&res, w.sid),
                        w.fingerprint,
                        w.holder,
                        w.groups,
                        w.keep,
                        book.is_some(),
                    ),
                });
            }
        }
        let admitted = self.admit_misses(wanted, &misses, book_id, &mut out);
        let pinned: Vec<StreamId> = wanted
            .iter()
            .zip(&out)
            .filter(|(_, e)| e.is_some())
            .map(|(w, _)| w.sid)
            .collect();
        if let Err(e) = admitted {
            self.unpin_all(&pinned);
            return Err(e);
        }
        Ok(out
            .into_iter()
            .map(|e| e.expect("every wanted turn was admitted"))
            .collect())
    }

    /// Upload `misses` batch by batch, filling their places in `out`.
    fn admit_misses(
        &self,
        wanted: &[Wanted<'_>],
        misses: &[Planned],
        book_id: Option<u64>,
        out: &mut [Option<Ensured>],
    ) -> Result<()> {
        let book = self.dedup.book();
        // Every miss's mask, in parallel: a keep by code reads the turn's
        // words through the codebook, and most were computed already
        // (`prepare_keeps`).
        let masking = profile::span("gallery:masks");
        let masks: Vec<Arc<KeepMask>> = step_pool::run(|| {
            misses
                .par_iter()
                .map(|m| {
                    let w = &wanted[m.at];
                    self.dedup
                        .mask(w.sid, w.fingerprint, w.sigs, m.held.keep, book.as_deref())
                })
                .collect()
        });
        masking.end();
        let mut batch: Vec<Staged> = Vec::new();
        let mut words = 0usize;
        for (m, mask) in misses.iter().zip(masks) {
            let pages = pages_for(mask.kept());
            let turn_words = pages * self.stride_words(m.held.groups);
            if !batch.is_empty() && words + turn_words > BATCH_WORDS {
                self.admit_batch(wanted, std::mem::take(&mut batch), book_id, out)?;
                words = 0;
            }
            words += turn_words;
            batch.push(Staged {
                at: m.at,
                held: m.held,
                mask,
                pages,
            });
        }
        if !batch.is_empty() {
            self.admit_batch(wanted, batch, book_id, out)?;
        }
        Ok(())
    }

    /// The pages of `sid`'s `held` into `out`, zeroed by the caller: from its host
    /// copy where one serves ([`host_copy`](super::host_copy)), else its kept tokens
    /// transposed from its records' bytes — a stored window's read straight from the
    /// log, without a record a token. Answers the copy to keep of pages made now, on
    /// a machine that keeps them; a window that could not be read whole leaves none,
    /// so the next upload reads it again.
    pub(super) fn fill_pages(
        &self,
        sid: StreamId,
        fingerprint: u64,
        held: Held,
        mask: &Arc<KeepMask>,
        sigs: TurnSigs<'_>,
        out: &mut [u64],
    ) -> Option<HostTurn> {
        if let Some(copy) = self.host.serving(sid, fingerprint, held.groups, mask) {
            let _g = profile::span("gallery:from_host");
            out.copy_from_slice(copy.pages());
            return None;
        }
        let read = profile::span("gallery:read_records");
        let records = sigs.record_bytes();
        read.end();
        let _g = profile::span("gallery:transpose");
        transpose_into(
            &records,
            mask,
            held.groups,
            self.stride_words(held.groups),
            out,
        );
        let whole = records.len() == mask.len() * SIG_BYTES;
        (self.host.kept() && whole)
            .then(|| HostTurn::new(fingerprint, held, Arc::clone(mask), out.to_vec()))
    }

    /// Words a slot holding pages of `groups` spans.
    fn stride_words(&self, groups: GroupSet) -> usize {
        slot_stride(self.page_bytes_for(groups) as usize) / std::mem::size_of::<u64>()
    }

    /// Claim, transpose, copy and install one batch of misses. A batch is
    /// classed by the layer groups its turns' pages hold, each class one claim
    /// and one buffer, the slot stride being the page's.
    fn admit_batch(
        &self,
        wanted: &[Wanted<'_>],
        batch: Vec<Staged>,
        book_id: Option<u64>,
        out: &mut [Option<Ensured>],
    ) -> Result<()> {
        let mut classes: Vec<(GroupSet, Vec<Staged>)> = Vec::new();
        for s in batch {
            match classes.iter_mut().find(|(g, _)| *g == s.held.groups) {
                Some((_, turns)) => turns.push(s),
                None => classes.push((s.held.groups, vec![s])),
            }
        }
        for (groups, turns) in classes {
            self.admit_class(wanted, groups, turns, book_id, out)?;
        }
        Ok(())
    }

    /// One layer-group class of a batch: one claim, one buffer transposed in
    /// parallel, one copy per contiguous run of slots, and the installs under
    /// one lock.
    fn admit_class(
        &self,
        wanted: &[Wanted<'_>],
        groups: GroupSet,
        turns: Vec<Staged>,
        book_id: Option<u64>,
        out: &mut [Option<Ensured>],
    ) -> Result<()> {
        let total: usize = turns.iter().map(|t| t.pages).sum();
        let stride_words = self.stride_words(groups);
        let slots = if total == 0 {
            Vec::new()
        } else {
            let _g = profile::span("gallery:claim");
            claim_arena_slots(
                &self.device,
                SlotTenant::Gallery,
                self.page_bytes_for(groups) as usize,
                total,
            )?
        };
        // The host's work on the batch, timed without the residency lock it
        // waits for before its copies (`evict::fold_upload`).
        let t_host = Instant::now();
        let mut host = vec![0u64; total * stride_words];
        let copies: Vec<Option<HostTurn>> = {
            let _g = profile::span("gallery:prepare");
            let mut parts: Vec<(&Staged, &mut [u64])> = Vec::with_capacity(turns.len());
            let mut rest: &mut [u64] = &mut host;
            for t in &turns {
                let (part, tail) = rest.split_at_mut(t.pages * stride_words);
                parts.push((t, part));
                rest = tail;
            }
            step_pool::run(|| {
                parts
                    .into_par_iter()
                    .map(|(t, part)| {
                        let w = &wanted[t.at];
                        self.fill_pages(w.sid, w.fingerprint, t.held, &t.mask, w.sigs, part)
                    })
                    .collect()
            })
        };
        let prepared = t_host.elapsed();
        let mut res = self.residency.lock().unwrap_or_else(|e| e.into_inner());
        if !slots.is_empty() {
            let t_copy = Instant::now();
            let copy = profile::span("gallery:copy");
            page_io::write_pages(&self.device, &slots, &host)?;
            copy.end();
            self.note_upload(
                total as u64 * self.page_bytes_for(groups),
                prepared + t_copy.elapsed(),
            );
        }
        let current_book = self.dedup.book().as_deref().map(|b| b.id());
        let mut slots = slots.into_iter();
        for (t, copy) in turns.into_iter().zip(copies) {
            let run: Vec<ArenaSlot> = slots.by_ref().take(t.pages).collect();
            let w = &wanted[t.at];
            let lru = self.lru_clock.fetch_add(1, Ordering::Relaxed);
            if let Some(rt) = res.get_mut(&w.sid) {
                if rt.serves(w.fingerprint, w.groups, w.keep) {
                    // Made resident by another thread since the plan: its pages
                    // serve, and the ones copied here go back unread.
                    out[t.at] = Some(rt.hit(lru, w.holder, true));
                    continue;
                }
            }
            let now = Held::widened(
                self.standing(&res, w.sid),
                w.fingerprint,
                w.holder,
                w.groups,
                w.keep,
                current_book.is_some(),
            );
            if now != t.held || current_book != book_id {
                drop(run);
                let (addrs, run_id, groups, mask) = self.replace_locked(
                    &mut res,
                    w.sid,
                    w.sigs,
                    w.fingerprint,
                    true,
                    lru,
                    w.holder,
                    w.groups,
                    w.keep,
                )?;
                out[t.at] = Some(Ensured {
                    addrs,
                    run_id,
                    groups,
                    mask,
                    uploaded: true,
                });
                continue;
            }
            self.drop_replaced(&mut res, w.sid);
            if let Some(copy) = copy {
                self.host.keep(w.sid, copy);
            }
            let run = PageRun { slots: run };
            let addrs = run.addrs();
            let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed);
            res.insert(
                w.sid,
                ResidentTurn {
                    fingerprint: w.fingerprint,
                    run,
                    run_id,
                    mask: Arc::clone(&t.mask),
                    keep: t.held.keep,
                    lru,
                    used: Instant::now(),
                    interval: None,
                    pinned: 1,
                    holder: t.held.holder,
                    groups: t.held.groups,
                },
            );
            out[t.at] = Some(Ensured {
                addrs,
                run_id,
                groups: t.held.groups,
                mask: t.mask,
                uploaded: true,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::pages::{page_words, transpose_to_pages};
    use super::super::tests::gallery_pool;
    use super::*;
    use crate::card_alone::cuda_alone;
    use crate::persistence::content_hash::turn_stream_id;
    use crate::provenance::sig_v2::{encode_history, models::qwen4exp, SigRecord, SIG_BYTES};
    use crate::provenance::SigWindow;

    fn sig(fill: u32) -> SigRecord {
        SigRecord(std::array::from_fn(|b| (fill as usize * 31 + b) as u8))
    }

    fn bytes(sigs: &[SigRecord]) -> Vec<u8> {
        sigs.iter().flat_map(|s| s.0).collect()
    }

    fn sid(n: u32) -> StreamId {
        turn_stream_id(7, n)
    }

    /// **One call admits a mixed set, every page holding exactly its turn's
    /// transpose.** Turn 0 is resident already and found, not uploaded; turn 1
    /// is decoded signatures of every group; turn 2 a stored window holding
    /// group 2 only — another slot stride, so another claim. Every turn comes
    /// back pinned, in order, with the run it holds, and its pages read back
    /// as raw words equal to the single-turn transpose.
    #[test]
    fn a_batch_admits_hits_and_misses_of_either_form() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let all = GroupSet::all(3);
        let two = GroupSet::default().with(2);
        let t0: Vec<SigRecord> = (0..10).map(|t| sig(1_000 + t)).collect();
        let t1: Vec<SigRecord> = (0..70).map(|t| sig(2_000 + t)).collect();
        let t2: Vec<SigRecord> = (0..33).map(|t| sig(3_000 + t)).collect();
        let window = SigWindow::new(Arc::from(encode_history(&qwen4exp::params(), &t2))).unwrap();
        assert_eq!(bytes(&t2).len(), 33 * SIG_BYTES);
        arena
            .ensure_resident(sid(0), &t0, 10, Holder::Shared, all, Keep::All)
            .unwrap();
        let want = |sid, sigs, fingerprint, groups| Wanted {
            sid,
            sigs,
            fingerprint,
            holder: Holder::Shared,
            groups,
            keep: Keep::All,
        };
        let wanted = [
            want(sid(0), TurnSigs::from(&t0), 10, all),
            want(sid(1), TurnSigs::from(&t1), 11, all),
            want(sid(2), TurnSigs::from(&window), 12, two),
        ];
        let got = arena.scan_ensure_all(&wanted).unwrap();
        assert_eq!(
            got.iter()
                .map(|e| (e.uploaded, e.addrs.len()))
                .collect::<Vec<_>>(),
            vec![(false, 1), (true, 3), (true, 2)]
        );
        assert_eq!(got[2].groups, two);

        let res = arena.residency.lock().unwrap();
        for ((sigs, groups), (n, e)) in [(&t0, all), (&t1, all), (&t2, two)]
            .into_iter()
            .zip(got.iter().enumerate())
        {
            let rt = res.get(&sid(n as u32)).unwrap();
            assert_eq!(rt.pinned, 1, "turn {n} pinned once");
            assert_eq!((rt.run.addrs(), rt.run_id), (e.addrs.clone(), e.run_id));
            let pw = page_words(groups);
            let stride = rt.run.slots[0].stride() / 8;
            let expect =
                transpose_to_pages(&bytes(sigs), &KeepMask::all(sigs.len()), groups, stride);
            for (p, slot) in rt.run.slots.iter().enumerate() {
                assert_eq!(
                    page_io::read_page(&device, slot, pw).unwrap(),
                    expect[p * stride..p * stride + pw],
                    "turn {n} page {p}"
                );
            }
        }
        drop(res);
        assert_eq!(
            arena.drop_turns(&[sid(0), sid(1), sid(2)]).0,
            0,
            "pinned turns stay"
        );
        arena.unpin_all(&[sid(0), sid(1), sid(2)]);
        assert_eq!(arena.drop_turns(&[sid(0), sid(1), sid(2)]).0, 3);
    }
}
