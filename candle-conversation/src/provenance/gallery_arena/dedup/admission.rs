//! The masks of turns being uploaded, from the records their upload has
//! already read (`docs/gallery_dedup.md` §2): one read of a turn's window
//! serves its codes and its pages both.
//!
//! A turn the arena uploads has its records read once, here and for its
//! pages. Its codes are the substrate's when it keeps codes naming its window
//! under the arena's codebook (§2.2), and otherwise named on the card from
//! those records' sign words (§2.1); the masks its upload holds and its reader
//! scans are taken from them and kept, as [`Dedup::prepare`]'s are. Before
//! this, the masks were prepared from a read of every turn ahead of the uploads
//! and the uploads read every turn again: on BlackWorld on 2026-12-20 the two
//! reads of 22,885 turns were 3.1 s and about 3.2 s of a 13.7 s first token.

use std::sync::Arc;
use std::time::Instant;

use candle::{CudaDevice, Result};
use rayon::prelude::*;

use super::super::turn_sigs::{sign_words_of, SIGN_WORDS_PER_TOKEN};
use super::super::TurnSigs;
use super::card_naming::{name_words, CardBook, BATCH_TOKENS};
use super::{CachedMask, Codebook, Dedup, Keep, KeepMask};
use crate::persistence::streams::StreamId;

/// One turn being uploaded: who it is, its window, the records its upload
/// read, the keep its pages hold and the keep its reader scans.
pub(in super::super) struct Admitting<'a> {
    pub sid: StreamId,
    pub fingerprint: u64,
    pub sigs: TurnSigs<'a>,
    pub records: &'a [u8],
    pub held: Keep,
    pub reader: Keep,
}

impl Dedup {
    /// The mask each of `turns` is uploaded under, its `held` keep's — every
    /// token while there is no codebook — with the masks of its `held` and
    /// `reader` keeps kept for the reads after the upload.
    pub(in super::super) fn masks_of_records(
        &self,
        dev: &CudaDevice,
        turns: &[Admitting<'_>],
    ) -> Result<Vec<Arc<KeepMask>>> {
        let Some(book) = self.book() else {
            return Ok(turns
                .iter()
                .map(|t| Arc::new(KeepMask::all(t.sigs.len())))
                .collect());
        };
        let t0 = Instant::now();
        let id = book.id();
        let lacks = |t: &Admitting<'_>, k: Keep| {
            k != Keep::All && self.cached(t.sid, t.fingerprint, k, id).is_none()
        };
        let owed: Vec<bool> = turns
            .iter()
            .map(|t| lacks(t, t.held) || lacks(t, t.reader))
            .collect();
        // The codes of every turn owing a mask: the substrate's, or named.
        let mut codes: Vec<Option<Vec<u32>>> = turns
            .par_iter()
            .zip(&owed)
            .map(|(t, &owes)| {
                owes.then(|| t.sigs.codes_under(id))
                    .flatten()
                    .map(|c| c.into_iter().map(u32::from).collect())
            })
            .collect();
        let stored = codes.iter().filter(|c| c.is_some()).count();
        let unnamed: Vec<usize> = (0..turns.len())
            .filter(|&i| owed[i] && codes[i].is_none())
            .collect();
        let named_tokens = name_records(dev, &book, turns, &unnamed, &mut codes)?;
        let masks = turns
            .par_iter()
            .zip(&codes)
            .map(|(t, codes)| {
                let Some(codes) = codes else {
                    // Owing nothing: the held keep's mask is kept already.
                    return self.held_mask(t, &book);
                };
                for keep in [t.held, t.reader] {
                    if let Keep::FirstPerCode(per_code) = keep {
                        self.keep_mask(
                            t.sid,
                            keep,
                            CachedMask {
                                fingerprint: t.fingerprint,
                                book: id,
                                mask: Arc::new(KeepMask::first_per_code(codes, per_code as usize)),
                            },
                        );
                    }
                }
                self.held_mask(t, &book)
            })
            .collect();
        if stored + unnamed.len() > 0 {
            tracing::debug!(
                target: "candle_conversation::provenance::gallery_arena",
                turns = turns.len(),
                stored,
                named = unnamed.len(),
                named_tokens,
                took_ms = t0.elapsed().as_millis() as u64,
                "took the masks of uploaded turns from their records"
            );
        }
        Ok(masks)
    }

    /// `t`'s mask under its held keep: every token for a keep of every token.
    fn held_mask(&self, t: &Admitting<'_>, book: &Codebook) -> Arc<KeepMask> {
        match t.held {
            Keep::All => Arc::new(KeepMask::all(t.sigs.len())),
            keep => self.mask(t.sid, t.fingerprint, t.sigs, keep, Some(book)),
        }
    }

    /// Keep `mask` as `sid`'s under `keep`.
    fn keep_mask(&self, sid: StreamId, keep: Keep, mask: CachedMask) {
        self.masks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((sid, keep), mask);
    }
}

/// Name the turns of `turns` at `unnamed` on the card from their records'
/// sign words, namings of at most [`BATCH_TOKENS`] tokens, a longer turn named
/// in pieces; each turn's codes into its place in `codes`. Answers the tokens
/// named.
fn name_records(
    dev: &CudaDevice,
    book: &Codebook,
    turns: &[Admitting<'_>],
    unnamed: &[usize],
    codes: &mut [Option<Vec<u32>>],
) -> Result<usize> {
    if unnamed.is_empty() {
        return Ok(0);
    }
    let card = CardBook::of(book)?;
    let mut named = 0;
    let mut at = 0;
    while at < unnamed.len() {
        let mut end = at;
        let mut tokens = 0;
        while end < unnamed.len()
            && (end == at || tokens + turns[unnamed[end]].sigs.len() <= BATCH_TOKENS)
        {
            tokens += turns[unnamed[end]].sigs.len();
            end += 1;
        }
        let batch = &unnamed[at..end];
        at = end;
        let parts: Vec<Vec<u64>> = batch
            .par_iter()
            .map(|&i| sign_words_of(turns[i].records))
            .collect();
        let words: Vec<u64> = parts.concat();
        let mut got = Vec::with_capacity(words.len() / SIGN_WORDS_PER_TOKEN);
        for piece in words.chunks(BATCH_TOKENS * SIGN_WORDS_PER_TOKEN) {
            got.extend(name_words(dev, &card, piece)?);
        }
        named += got.len();
        let mut rest = got.as_slice();
        for (&i, part) in batch.iter().zip(&parts) {
            let (turn, tail) = rest.split_at(part.len() / SIGN_WORDS_PER_TOKEN);
            codes[i] = Some(turn.to_vec());
            rest = tail;
        }
    }
    Ok(named)
}
