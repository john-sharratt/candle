//! rekordbox's dialogs kept out of the browse keys' way (§6.4): none lets a
//! key through, and the keys bring some up themselves — peeking into iTunes
//! on the way to Spotify shows a notice (BlackWorld, 2026-12-23) — so they
//! are looked for before every key, in Windows' window list, which costs
//! nothing beside a key. The screen is worked only when one is up, so the
//! keys alone still serve while the desktop is locked. One that would not
//! close is not tried again, only said.

use crate::rekordbox::screen::dialogs::{dialogs, shown};
use crate::rekordbox::screen::drive::ui::Screen;
use crate::rekordbox::screen::drive::Drive;

pub struct Clearing {
    /// Whether a dialog is up.
    up: Box<dyn FnMut() -> bool + Send>,
    /// The dialogs up closed, their titles; or why one stays.
    close: Box<dyn FnMut() -> Result<Vec<String>, String> + Send>,
    /// Why one stays.
    stays: Option<String>,
}

impl Clearing {
    /// The dialogs of the rekordbox running as `exe`.
    pub fn of(exe: &str) -> Clearing {
        let (listed, worked) = (exe.to_string(), exe.to_string());
        Clearing::new(
            Box::new(move || shown(&listed).is_ok_and(|w| !dialogs(&w).is_empty())),
            Box::new(move || {
                Drive::new(Screen::new(worked.as_str()))
                    .dismiss()
                    .map_err(|f| f.to_string())
            }),
        )
    }

    fn new(
        up: Box<dyn FnMut() -> bool + Send>,
        close: Box<dyn FnMut() -> Result<Vec<String>, String> + Send>,
    ) -> Clearing {
        Clearing {
            up,
            close,
            stays: None,
        }
    }

    /// Any dialog up closed, unless one stayed before.
    pub fn clear(&mut self) {
        if self.stays.is_some() || !(self.up)() {
            return;
        }
        match (self.close)() {
            Ok(closed) => tracing::info!(?closed, "rekordbox's dialogs closed"),
            Err(why) => {
                tracing::warn!("a dialog of rekordbox's stays: {why}");
                self.stays = Some(why);
            }
        }
    }

    /// `fault` with the dialog that stayed, when one did: it is likely why.
    pub fn explain(&self, fault: String) -> String {
        match &self.stays {
            Some(why) => format!("{fault} ({why})"),
            None => fault,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use std::sync::Arc;

    use super::*;

    /// A clearing over `up` dialogs, each close taking one when `goes`; how
    /// many closes were tried.
    fn over(up: u32, goes: bool) -> (Clearing, Arc<AtomicU32>) {
        let left = Arc::new(AtomicU32::new(up));
        let tried = Arc::new(AtomicU32::new(0));
        let (l, t) = (left.clone(), tried.clone());
        let c = Clearing::new(
            Box::new(move || left.load(Relaxed) > 0),
            Box::new(move || {
                t.fetch_add(1, Relaxed);
                match goes {
                    true => {
                        l.fetch_sub(1, Relaxed);
                        Ok(vec!["iTunes xml notice".into()])
                    }
                    false => Err("it stays".into()),
                }
            }),
        );
        (c, tried)
    }

    /// **A dialog up is closed; with none up the screen is not worked.**
    #[test]
    fn a_dialog_up_is_closed() {
        let (mut c, tried) = over(1, true);
        c.clear();
        c.clear();
        assert_eq!(tried.load(Relaxed), 1);
        assert_eq!(c.explain("no Spotify".into()), "no Spotify");
    }

    /// **One that stays is tried once, and named with what failed.**
    #[test]
    fn one_that_stays_is_tried_once_and_named() {
        let (mut c, tried) = over(1, false);
        c.clear();
        c.clear();
        assert_eq!(tried.load(Relaxed), 1);
        assert_eq!(c.explain("no Spotify".into()), "no Spotify (it stays)");
    }
}
