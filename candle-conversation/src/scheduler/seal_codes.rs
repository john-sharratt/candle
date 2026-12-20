//! A sealed window's dedup codes, named at its seal (`docs/gallery_dedup.md`
//! §2.2): the seal holds the window's signatures already, so the arena names
//! them on the card here, on the scheduler thread where it lives, and the codes
//! follow the window into the log as the record naming it.
//!
//! No codes are named while the arena holds no codebook, nor for a window it
//! cannot name; the window is then read without codes, and its readers name it.

use super::Scheduler;
use crate::provenance::dedup_codes::SealedCodes;
use crate::provenance::gallery_arena::{TurnSigs, NAMING_TOKENS, SIGN_WORDS_PER_TOKEN};
use crate::provenance::sig_v2::SigRecord;

impl Scheduler {
    /// The codes of a window sealed with `sigs`, named now by the arena's
    /// codebook — `None` with no arena, no codebook, or a naming that failed.
    pub(super) fn seal_codes(&self, sigs: &[SigRecord]) -> Option<SealedCodes> {
        let arena = self.gallery_arena.as_deref()?;
        let words = TurnSigs::from(sigs).sign_words();
        let mut book = None;
        let mut codes: Vec<u16> = Vec::with_capacity(sigs.len());
        for naming in words.chunks(NAMING_TOKENS * SIGN_WORDS_PER_TOKEN) {
            match arena.name_sign_words(naming) {
                Ok(Some((id, named))) => {
                    book = Some(id);
                    codes.extend(named.into_iter().map(|c| c as u16));
                }
                Ok(None) => return None,
                Err(e) => {
                    tracing::warn!(
                        target: "candle_conversation::provenance::gallery_arena",
                        tokens = sigs.len(),
                        "a sealed window's dedup codes were not named ({e:#}); its readers \
                         name it"
                    );
                    return None;
                }
            }
        }
        Some(SealedCodes { book: book?, codes })
    }
}
