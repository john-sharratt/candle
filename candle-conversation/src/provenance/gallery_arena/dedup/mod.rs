//! The gallery's dedup overlay: which of a turn's tokens the card holds
//! (`docs/gallery_dedup.md`).
//!
//! The substrate keeps every token's signature. The overlay decides, per turn,
//! which of them the arena uploads: a learned [`Codebook`] names each token by
//! its nearest code, and a reader asking for [`Keep::FirstPerCode`] has the
//! card hold only the first few of each code within the turn — near duplicates
//! of a token already held vote as it does. The turn's pages pack its kept
//! tokens in order ([`KeepMask::rank`]), and a scan index reads only them.

pub(super) mod card_naming;
mod codebook;
mod keep_mask;

pub use codebook::Codebook;
pub use keep_mask::KeepMask;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use candle::{step_pool, CudaDevice, Result};
use rayon::prelude::*;

use crate::persistence::streams::StreamId;

use super::turn_sigs::SIGN_WORDS_PER_TOKEN;
use super::TurnSigs;

/// Which of a turn's tokens a reader has the gallery hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Keep {
    /// Every token.
    #[default]
    All,
    /// The first `n` of each code within the turn.
    FirstPerCode(u8),
}

impl Keep {
    /// Whether a turn held under `self` holds every token `other` would: all
    /// of them covers anything, and more per code covers fewer.
    pub fn covers(self, other: Keep) -> bool {
        match (self, other) {
            (Keep::All, _) => true,
            (Keep::FirstPerCode(_), Keep::All) => false,
            (Keep::FirstPerCode(a), Keep::FirstPerCode(b)) => a >= b,
        }
    }

    /// The narrowest keep covering both — what a turn two readers read is
    /// held under.
    pub fn union(self, other: Keep) -> Keep {
        if self.covers(other) {
            self
        } else {
            other
        }
    }
}

/// Coarse codes of the codebook.
const COARSE: usize = 64;
/// Fine codes within each coarse code.
const FINE: usize = 64;
/// Rounds of k-means a level.
const ITERATIONS: usize = 4;
/// Tokens the codebook trains on, at most.
const TRAIN_POINTS: usize = 200_000;
/// The codebook's training seed.
const SEED: u64 = 0x5eed_c0de;

/// A turn's mask under one keep as computed: valid while the turn's
/// fingerprint and the codebook it was computed under are.
struct CachedMask {
    fingerprint: u64,
    book: u64,
    mask: Arc<KeepMask>,
}

/// The arena's overlay state: its codebook, trained once, and every turn's
/// mask under each keep a reader asks for, computed once per content.
pub(super) struct Dedup {
    book: Mutex<Option<Arc<Codebook>>>,
    masks: Mutex<HashMap<(StreamId, Keep), CachedMask>>,
}

impl Dedup {
    /// Overlay state, naming tokens by their signs
    /// ([`SIGN_WORDS_PER_TOKEN`] words).
    pub(super) fn new() -> Self {
        Self {
            book: Mutex::new(None),
            masks: Mutex::new(HashMap::new()),
        }
    }

    /// Words a token is named by.
    const WIDTH: usize = SIGN_WORDS_PER_TOKEN;

    /// The codebook, trained from `turns` if there is none yet: every
    /// `k`-th turn whole, `k` spreading the sample over all of them, up to
    /// [`TRAIN_POINTS`] tokens. The first corpus a dedup reader scans trains
    /// it; it then names every turn for the life of the arena.
    pub(super) fn book_from(&self, turns: &[TurnSigs<'_>]) -> Arc<Codebook> {
        let mut book = self.book.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = book.as_ref() {
            return Arc::clone(b);
        }
        let t0 = Instant::now();
        let total: usize = turns.iter().map(TurnSigs::len).sum();
        let every = (total / TRAIN_POINTS).max(1);
        let mut points: Vec<u64> = Vec::new();
        for turn in turns.iter().step_by(every) {
            if points.len() / Self::WIDTH >= TRAIN_POINTS {
                break;
            }
            points.extend(turn.sign_words());
        }
        points.truncate(TRAIN_POINTS * Self::WIDTH);
        let trained = Arc::new(Codebook::train(
            &points,
            Self::WIDTH,
            COARSE,
            FINE,
            ITERATIONS,
            SEED,
        ));
        tracing::info!(
            target: "candle_conversation::provenance::gallery_arena",
            turns = turns.len(),
            points = points.len() / Self::WIDTH,
            took_ms = t0.elapsed().as_millis() as u64,
            "trained the gallery dedup codebook"
        );
        *book = Some(Arc::clone(&trained));
        trained
    }

    /// The mask `keep` gives a turn under `book`: computed now and kept for the
    /// turn's next upload, or the one already computed for this content.
    pub(super) fn mask(
        &self,
        sid: StreamId,
        fingerprint: u64,
        sigs: TurnSigs<'_>,
        keep: Keep,
        book: Option<&Codebook>,
    ) -> Arc<KeepMask> {
        let (Keep::FirstPerCode(per_code), Some(book)) = (keep, book) else {
            return Arc::new(KeepMask::all(sigs.len()));
        };
        if let Some(m) = self.cached(sid, fingerprint, keep, book.id()) {
            return m;
        }
        let mask = Arc::new(KeepMask::first_per_code(
            &book.codes(&sigs.sign_words()),
            per_code as usize,
        ));
        self.masks.lock().unwrap_or_else(|e| e.into_inner()).insert(
            (sid, keep),
            CachedMask {
                fingerprint,
                book: book.id(),
                mask: Arc::clone(&mask),
            },
        );
        mask
    }

    /// The mask computed for this content under `keep` and the codebook `book`
    /// names, if one was.
    pub(super) fn cached(
        &self,
        sid: StreamId,
        fingerprint: u64,
        keep: Keep,
        book: u64,
    ) -> Option<Arc<KeepMask>> {
        let masks = self.masks.lock().unwrap_or_else(|e| e.into_inner());
        masks
            .get(&(sid, keep))
            .filter(|m| m.fingerprint == fingerprint && m.book == book)
            .map(|m| Arc::clone(&m.mask))
    }

    /// The codebook, if one is trained or installed.
    pub(super) fn book(&self) -> Option<Arc<Codebook>> {
        self.book.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Install `book` — the substrate's — as the codebook every turn is named
    /// by, when none is held yet: whether it was. A held codebook is never
    /// replaced, since the pages of resident turns are laid out under its
    /// masks (`docs/gallery_dedup.md` §1.1).
    pub(super) fn install(&self, book: Arc<Codebook>) -> bool {
        let mut held = self.book.lock().unwrap_or_else(|e| e.into_inner());
        if held.is_some() {
            return false;
        }
        *held = Some(book);
        true
    }

    /// Compute every mask `turns` lack under their keeps — so the uploads
    /// after it, one turn at a time under the residency lock, find theirs
    /// computed. A turn whose codes the substrate keeps under `book` takes its
    /// mask from them (`docs/gallery_dedup.md` §2.2); the rest are named
    /// together on `dev` ([`card_naming`]); and every mask is taken from its
    /// codes in parallel.
    pub(super) fn prepare(
        &self,
        dev: &CudaDevice,
        turns: &[(StreamId, TurnSigs<'_>, u64, Keep)],
        book: &Codebook,
    ) -> Result<()> {
        let missing: Vec<&(StreamId, TurnSigs<'_>, u64, Keep)> = turns
            .iter()
            .filter(|(sid, _, fp, keep)| {
                *keep != Keep::All && self.cached(*sid, *fp, *keep, book.id()).is_none()
            })
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        let mut codes: Vec<Option<Vec<u32>>> = step_pool::run(|| {
            missing
                .par_iter()
                .map(|(_, sigs, _, _)| {
                    sigs.codes_under(book.id())
                        .map(|c| c.into_iter().map(u32::from).collect())
                })
                .collect()
        });
        let stored_ms = t0.elapsed().as_millis() as u64;
        let stored = codes.iter().filter(|c| c.is_some()).count();
        let unnamed: Vec<usize> = (0..missing.len()).filter(|&i| codes[i].is_none()).collect();
        let sigs: Vec<TurnSigs<'_>> = unnamed.iter().map(|&i| missing[i].1).collect();
        let named = card_naming::name_on_card(dev, book, &sigs)?;
        for (&i, c) in unnamed.iter().zip(named.codes) {
            codes[i] = Some(c);
        }
        let t_masks = Instant::now();
        let masks: Vec<CachedMask> = step_pool::run(|| {
            missing
                .par_iter()
                .zip(&codes)
                .map(|((_, _, fp, keep), codes)| {
                    let codes = codes
                        .as_ref()
                        .expect("every turn's codes are kept or named");
                    let Keep::FirstPerCode(per_code) = keep else {
                        unreachable!("a keep of every token needs no mask")
                    };
                    CachedMask {
                        fingerprint: *fp,
                        book: book.id(),
                        mask: Arc::new(KeepMask::first_per_code(codes, *per_code as usize)),
                    }
                })
                .collect()
        });
        let masks_ms = t_masks.elapsed().as_millis() as u64;
        {
            let mut held = self.masks.lock().unwrap_or_else(|e| e.into_inner());
            for ((sid, _, _, keep), mask) in missing.iter().zip(masks) {
                held.insert((*sid, *keep), mask);
            }
        }
        tracing::debug!(
            target: "candle_conversation::provenance::gallery_arena",
            turns = missing.len(),
            stored,
            stored_ms,
            named = sigs.len(),
            named_tokens = sigs.iter().map(TurnSigs::len).sum::<usize>(),
            read_ms = named.read.as_millis() as u64,
            name_ms = named.name.as_millis() as u64,
            masks_ms,
            took_ms = t0.elapsed().as_millis() as u64,
            "computed gallery dedup masks"
        );
        Ok(())
    }

    /// Forget the masks of turns no scan can read any more.
    pub(super) fn forget(&self, sids: &[StreamId]) {
        let gone: HashSet<StreamId> = sids.iter().copied().collect();
        self.masks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(sid, _), _| !gone.contains(sid));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::sig_v2::{SigRecord, SIG_BYTES};

    fn sig(fill: u8) -> SigRecord {
        SigRecord([fill; SIG_BYTES])
    }

    /// **All covers everything; more per code covers fewer**, and the union
    /// is the wider.
    #[test]
    fn keeps_cover_and_unite() {
        let (one, two) = (Keep::FirstPerCode(1), Keep::FirstPerCode(2));
        assert!(Keep::All.covers(two) && two.covers(one) && !one.covers(two));
        assert!(!two.covers(Keep::All));
        assert_eq!(one.union(two), two);
        assert_eq!(two.union(Keep::All), Keep::All);
        assert_eq!(Keep::default(), Keep::All);
    }

    /// **A turn's mask keeps the first token of each code, and is computed
    /// once per content**: a second ask under the same fingerprint is the
    /// cached mask, a new fingerprint recomputes, and `All` keeps every token.
    #[test]
    fn masks_keep_the_first_of_each_code_once_per_content() {
        let dedup = Dedup::new();
        let sigs = vec![sig(0), sig(0), sig(0xFF), sig(0), sig(0xFF)];
        let turn = TurnSigs::from(&sigs);
        let book = dedup.book_from(&[turn]);
        assert!(Arc::ptr_eq(&book, &dedup.book_from(&[])), "trained once");
        let keep = Keep::FirstPerCode(1);
        let m = dedup.mask(StreamId(1), 7, turn, keep, Some(&book));
        assert_eq!(
            (0..5).map(|t| m.keeps(t)).collect::<Vec<_>>(),
            vec![true, false, true, false, false]
        );
        let again = |fp| dedup.mask(StreamId(1), fp, turn, keep, Some(&book));
        assert!(Arc::ptr_eq(&m, &again(7)));
        assert!(!Arc::ptr_eq(&m, &again(8)));
        let every = dedup.mask(StreamId(1), 8, turn, Keep::All, Some(&book));
        assert_eq!(every.kept(), 5);
        let unnamed = dedup.mask(StreamId(1), 8, turn, keep, None);
        assert_eq!(unnamed.kept(), 5, "no codebook");
        dedup.forget(&[StreamId(1)]);
        assert!(dedup.cached(StreamId(1), 8, keep, book.id()).is_none());
    }

    /// **A prepared mask is the one asked for one turn at a time**: named on
    /// the card, the turn's mask keeps the same two tokens, and is cached.
    #[test]
    fn a_prepared_mask_is_the_one_asked_for_alone() {
        let Some(candle::Device::Cuda(dev)) = crate::card_alone::cuda_alone(0) else {
            return;
        };
        let dedup = Dedup::new();
        let sigs = vec![sig(0), sig(0), sig(0xFF), sig(0), sig(0xFF)];
        let turn = TurnSigs::from(&sigs);
        let book = dedup.book_from(&[turn]);
        let keep = Keep::FirstPerCode(1);
        dedup
            .prepare(&dev, &[(StreamId(1), turn, 8, keep)], &book)
            .unwrap();
        let prepared = dedup.cached(StreamId(1), 8, keep, book.id()).unwrap();
        assert_eq!(prepared.kept(), 2);
        assert_eq!(
            *prepared,
            *Dedup::new().mask(StreamId(1), 8, turn, keep, Some(&book))
        );
    }
}
