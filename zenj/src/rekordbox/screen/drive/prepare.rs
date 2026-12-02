//! The browser made ready to load the next track (§6.2, §6.4): dialogs
//! closed, *NYE Next* open on the source the decks play from, read again from
//! the service, and the track's row selected — the row the conductor's "load"
//! puts on the deck. The service shows a change made through its API a
//! moment later, so the list is refreshed until the row is there.
//!
//! Whatever state the browser was left in is mended on the way: another
//! source chosen, another playlist open, a folder closed — each step puts
//! its own part right. A dialog rekordbox raises partway — the analysis
//! settings a first streamed track asks for, a notice of a source — is closed
//! and the whole way taken again, [`ATTEMPTS`] times at most.

use super::ui::Ui;
use super::{Drive, Fault};
use crate::next::{Source, NAME};

/// How many times the list is refreshed waiting for the track to show.
pub const REFRESHES: u32 = 6;
/// How long between refreshes, in milliseconds.
pub const BETWEEN_MS: u64 = 2000;
/// How many times the way is taken when a dialog interrupts it.
pub const ATTEMPTS: u32 = 3;

/// *NYE Next* open on `source` with the row `title` by `artist` selected.
pub fn prepare<U: Ui>(
    d: &mut Drive<U>,
    source: Source,
    title: &str,
    artist: Option<&str>,
) -> Result<(), Fault> {
    let mut attempt = 1;
    loop {
        if let Err(Fault::Dialog { .. }) = d.ready() {
            d.dismiss()?;
        }
        match once(d, source, title, artist) {
            Err(Fault::Dialog { .. }) if attempt < ATTEMPTS => attempt += 1,
            done => return done,
        }
    }
}

/// The way taken once.
fn once<U: Ui>(
    d: &mut Drive<U>,
    source: Source,
    title: &str,
    artist: Option<&str>,
) -> Result<(), Fault> {
    d.open_playlist(source, NAME)?;
    for i in 0..=REFRESHES {
        match d.select(title, artist) {
            Ok(_) => return Ok(()),
            Err(Fault::NotFound(_)) if i < REFRESHES => {
                d.ui.wait(BETWEEN_MS);
                d.refresh(source, NAME)?;
            }
            Err(Fault::NotFound(_)) => break,
            Err(f) => return Err(f),
        }
    }
    Err(Fault::NotFound(format!("\"{title}\" on {NAME}")))
}

#[cfg(test)]
mod tests {
    use super::super::fake::{Dialog, Fake};
    use super::*;

    /// **The browser is made ready from wherever it was**: a dialog closed,
    /// NYE Next opened, the track selected.
    #[test]
    fn the_browser_is_made_ready_from_anywhere() {
        let mut d = Drive::new(Fake::new());
        d.ui.dialogs
            .push(Dialog::new("Update", &["Later"], true, &["Later"]));
        assert_eq!(
            prepare(&mut d, Source::Tidal, "Voices In My Head", Some("Anyma")),
            Ok(())
        );
        assert_eq!(d.ui.open.as_deref(), Some(NAME));
        assert_eq!(d.ui.selected.as_deref(), Some("Voices In My Head"));
    }

    /// **A dialog that comes up mid-way is closed and the way taken again**,
    /// as rekordbox's analysis settings came up over a first streamed track
    /// on BlackWorld; one that keeps coming back is a fault after
    /// [`ATTEMPTS`]. A browser left elsewhere — another source, another
    /// playlist open — is put right on the way.
    #[test]
    fn a_dialog_mid_way_is_closed_and_the_way_taken_again() {
        let mut d = Drive::new(Fake::new());
        d.ui.on = Some(Source::Tidal);
        d.ui.open = Some("Warm Up".into());
        d.ui.dialog_at_click = Some((
            2,
            Dialog::new("Analysis Setting", &["BPM / Grid"], true, &["OK"]),
        ));
        assert_eq!(
            prepare(&mut d, Source::Spotify, "Voices In My Head", Some("Anyma")),
            Ok(())
        );
        assert_eq!(d.ui.on, Some(Source::Spotify));
        assert_eq!(d.ui.open.as_deref(), Some(NAME));
        assert_eq!(d.ui.selected.as_deref(), Some("Voices In My Head"));
        assert!(d.ui.dialogs.is_empty());
    }

    /// **A track the service has not shown yet is waited for by refreshing**
    /// — and one that never shows is a fault, not a load of something else.
    #[test]
    fn a_track_not_shown_yet_is_refreshed_for() {
        let mut d = Drive::new(Fake::new());
        d.ui.pending
            .push((NAME.into(), ("The Pact".into(), "Anyma".into())));
        assert_eq!(
            prepare(&mut d, Source::Tidal, "The Pact", Some("Anyma")),
            Ok(())
        );
        assert_eq!(d.ui.selected.as_deref(), Some("The Pact"));
        let mut d = Drive::new(Fake::new());
        assert_eq!(
            prepare(&mut d, Source::Tidal, "Never Stocked", None),
            Err(Fault::NotFound("\"Never Stocked\" on NYE Next".into()))
        );
        assert_eq!(d.ui.selected, None);
    }
}
