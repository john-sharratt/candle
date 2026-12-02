//! The browser made ready to load the next track (§6.2, §6.4): dialogs
//! closed, *NYE Next* open on the source the decks play from, read again from
//! the service, and the track's row selected — so the list holds the
//! keyboard and the conductor's load finds it at the top. The service shows a
//! change made through its API a moment later, so the list is refreshed until
//! the row is there.

use super::ui::Ui;
use super::{Drive, Fault};
use crate::next::{Source, NAME};

/// How many times the list is refreshed waiting for the track to show.
pub const REFRESHES: u32 = 6;
/// How long between refreshes, in milliseconds.
pub const BETWEEN_MS: u64 = 2000;

/// *NYE Next* open on `source` with the row `title` by `artist` selected.
pub fn prepare<U: Ui>(
    d: &mut Drive<U>,
    source: Source,
    title: &str,
    artist: Option<&str>,
) -> Result<(), Fault> {
    if let Err(Fault::Dialog { .. }) = d.ready() {
        d.dismiss()?;
    }
    d.open_playlist(source, NAME)?;
    for i in 0..=REFRESHES {
        match d.select(title, artist) {
            Ok(_) => return Ok(()),
            Err(Fault::NotFound(_)) if i < REFRESHES => {
                d.refresh(source)?;
                d.open_playlist(source, NAME)?;
                d.ui.wait(BETWEEN_MS);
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
