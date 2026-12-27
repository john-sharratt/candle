//! How a pair is mixed, decided by Zen (`docs/zenj.md` §5.3): every way of
//! laying the two together that the decks can play is worked out to the beat
//! ([`ways`]), the few best and unlike each other are described with both
//! songs' maps and words ([`sheet`]), and Zen picks one by the guide
//! `kb/nye/mixing.md` ([`turn`]). The beats are counted here and the taste is
//! Zen's. The mix the methods choose is armed first and stands when no answer
//! comes in time.

pub mod sheet;
pub mod turn;
pub mod ways;
pub mod words;

use std::fs;
use std::path::{Path, PathBuf};

use self::words::Words;

/// The guide's name in the knowledge base.
pub const GUIDE: &str = "mixing.md";

/// What a question is made with: the guide, read each time it is asked so that
/// an edit holds from the next mix on, and the songs' words.
#[derive(Debug, Default)]
pub struct Sheets {
    guide: PathBuf,
    pub words: Words,
}

impl Sheets {
    /// The guide of the knowledge base in `kb`, and the words kept in `data`.
    pub fn load(kb: &Path, data: &Path) -> Result<Sheets, String> {
        Ok(Sheets {
            guide: kb.join(GUIDE),
            words: Words::load(kb, data)?,
        })
    }

    pub fn guide(&self) -> Result<String, String> {
        fs::read_to_string(&self.guide).map_err(|e| format!("{}: {e}", self.guide.display()))
    }
}
