//! A screen worked only while nobody else is at the decks (`docs/zenj.md`
//! §6.3): what is looked at is looked at still, but not a click, a key or a
//! turn of the wheel reaches rekordbox once a person has it, though the work
//! was begun before they touched it.

use std::sync::Arc;

use super::super::dialogs::Shown;
use super::super::input::Key;
use super::super::ocr::Read;
use super::super::pixels::Rect;
use super::ui::{Ui, View};

/// Whether a person has the decks now.
pub type Theirs = Arc<dyn Fn() -> bool + Send + Sync>;

/// Why work begun is not gone on with.
pub const TAKEN: &str = "a person has the decks";

/// Refused once a person has the decks.
pub fn free(theirs: &Theirs) -> Result<(), String> {
    match theirs() {
        true => Err(TAKEN.into()),
        false => Ok(()),
    }
}

pub struct Yielding<U: Ui> {
    pub ui: U,
    pub theirs: Theirs,
}

impl<U: Ui> Ui for Yielding<U> {
    fn look(&mut self) -> Result<View, String> {
        self.ui.look()
    }

    fn glance(&mut self) -> Result<View, String> {
        self.ui.glance()
    }

    fn click(&mut self, x: i32, y: i32) -> Result<(), String> {
        free(&self.theirs)?;
        self.ui.click(x, y)
    }

    fn key(&mut self, x: i32, y: i32, key: Key) -> Result<(), String> {
        free(&self.theirs)?;
        self.ui.key(x, y, key)
    }

    fn enter(&mut self, x: i32, y: i32, text: &str) -> Result<(), String> {
        free(&self.theirs)?;
        self.ui.enter(x, y, text)
    }

    fn close(&mut self, d: &Shown) -> Result<(), String> {
        free(&self.theirs)?;
        self.ui.close(d)
    }

    fn escape(&mut self, d: &Shown) -> Result<(), String> {
        free(&self.theirs)?;
        self.ui.escape(d)
    }

    fn wheel(&mut self, x: i32, y: i32, notches: i32) -> Result<(), String> {
        free(&self.theirs)?;
        self.ui.wheel(x, y, notches)
    }

    fn wait(&mut self, ms: u64) {
        self.ui.wait(ms);
    }

    fn read_closely(&mut self, view: &View, r: Rect) -> Result<Read, String> {
        self.ui.read_closely(view, r)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

    use super::super::fake::Fake;
    use super::super::{Drive, Fault};
    use super::*;
    use crate::next::Source;

    /// **Work under way stops at a person's touch**, wherever it had come to:
    /// nothing more is clicked, and it says why.
    #[test]
    fn work_stops_where_a_person_takes_the_decks() {
        for after in 0..6 {
            let left = Arc::new(AtomicI32::new(after));
            let mut d = Drive::new(Yielding {
                ui: Fake::new(),
                theirs: Arc::new(move || left.fetch_sub(1, Relaxed) <= 0),
            });
            let came = d.open_playlist(Source::Tidal, "NYE Next");
            assert_eq!(came, Err(Fault::Ui(TAKEN.into())));
            assert!(d.ui.ui.clicks <= after as u32, "{} clicks", d.ui.ui.clicks);
        }
    }
}
