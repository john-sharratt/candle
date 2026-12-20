//! The codebook the arena names turns by, and the substrate's place in it
//! (`docs/gallery_dedup.md` §1.1): the arena installs the substrate's codebook
//! while it holds none, and a codebook it trained because there was none is
//! the one the substrate is given.

use std::sync::Arc;

use candle::{Device, Result};

use super::dedup::card_naming::{name_words, CardBook};
use super::{Codebook, GalleryArena};

/// Tokens one [`GalleryArena::name_sign_words`] takes, at most.
pub use super::dedup::card_naming::BATCH_TOKENS as NAMING_TOKENS;

impl GalleryArena {
    /// The codes of `words` — tokens' sign words, 24 a token, at most
    /// [`NAMING_TOKENS`] — named on the card by the arena's codebook, with the
    /// codebook's id; `None` while the arena names by none. What the dedup
    /// coder writes into the substrate (`docs/gallery_dedup.md` §2.2).
    pub fn name_sign_words(&self, words: &[u64]) -> Result<Option<(u64, Vec<u32>)>> {
        let Some(book) = self.dedup.book() else {
            return Ok(None);
        };
        let Device::Cuda(dev) = &self.device else {
            candle::bail!("the gallery arena requires a CUDA device");
        };
        let card = CardBook::upload(dev, &book)?;
        Ok(Some((book.id(), name_words(dev, &card, words)?)))
    }

    /// The codebook turns are named by, if one is trained or installed.
    pub fn codebook(&self) -> Option<Arc<Codebook>> {
        self.dedup.book()
    }

    /// Install the substrate's `book` while the arena holds none: whether it
    /// did. A codebook the arena already names by stays — its resident turns'
    /// pages are laid out under its masks — and reads stay exact under it,
    /// since every mask names the codebook it was computed under.
    pub fn install_codebook(&self, book: Codebook) -> bool {
        let id = book.id();
        let installed = self.dedup.install(Arc::new(book));
        if installed {
            tracing::info!(
                target: "candle_conversation::provenance::gallery_arena",
                book = format!("{id:016x}"),
                "installed the substrate's gallery dedup codebook"
            );
        }
        installed
    }
}
