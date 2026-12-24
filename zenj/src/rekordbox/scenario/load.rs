//! The browser made ready to load the next track (§6.2): no dialog in
//! front, the source the decks play from, the playlist the track is on open
//! and holding it — read again from the service until it does, as a change
//! made to *NYE Next* through its API shows a moment later — and the track's
//! row selected: the row the conductor's "load" puts on the deck. Whatever
//! state the browser was left in is mended on the way, each goal reached only
//! when it does not already hold.

use super::goal::{Goal, Song};
use crate::next::Source;

/// The goals that make the browser ready to load `song` from `source`'s
/// `playlist`.
pub fn ready_to_load(source: Source, playlist: &str, song: &Song) -> Vec<Goal> {
    vec![
        Goal::NoDialog,
        Goal::Source(source),
        Goal::Holds {
            source,
            playlist: playlist.into(),
            song: song.clone(),
        },
        Goal::Selected(song.clone()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next::NAME;
    use crate::rekordbox::scenario::eyes::Blind;
    use crate::rekordbox::scenario::runner::run;
    use crate::rekordbox::scenario::screen_hands::ScreenHands;
    use crate::rekordbox::screen::drive::fake::{Dialog, Fake};
    use crate::rekordbox::screen::drive::Drive;

    fn song(title: &str, artist: &str) -> Song {
        Song {
            title: title.into(),
            artists: vec![artist.into()],
        }
    }

    fn screen() -> ScreenHands<Fake> {
        ScreenHands {
            drive: Drive::new(Fake::new()),
        }
    }

    fn ready(h: &mut ScreenHands<Fake>, source: Source, s: &Song) -> Result<(), String> {
        run(&ready_to_load(source, NAME, s), &Blind, &mut [h], &|_| {})
    }

    /// **The browser is made ready from wherever it was**: a dialog closed,
    /// the source chosen, NYE Next opened, the track selected.
    #[test]
    fn the_browser_is_made_ready_from_anywhere() {
        let mut h = screen();
        h.drive
            .ui
            .dialogs
            .push(Dialog::new("Update", &["Later"], true, &["Later"]));
        let voices = song("Voices In My Head", "Anyma");
        assert_eq!(ready(&mut h, Source::Tidal, &voices), Ok(()));
        assert_eq!(h.drive.ui.open.as_deref(), Some(NAME));
        assert_eq!(h.drive.ui.selected.as_deref(), Some("Voices In My Head"));
    }

    /// **A browser left elsewhere is put right, and a dialog that comes up
    /// mid-way is closed** — rekordbox's analysis settings over a first
    /// streamed track, as on BlackWorld.
    #[test]
    fn a_browser_left_elsewhere_and_a_dialog_mid_way() {
        let mut h = screen();
        h.drive.ui.on = Some(Source::Tidal);
        h.drive.ui.open = Some("Warm Up".into());
        h.drive.ui.dialog_at_click = Some((
            2,
            Dialog::new("Analysis Setting", &["BPM / Grid"], true, &["OK"]),
        ));
        let voices = song("Voices In My Head", "Anyma");
        assert_eq!(ready(&mut h, Source::Spotify, &voices), Ok(()));
        assert_eq!(h.drive.ui.on, Some(Source::Spotify));
        assert_eq!(h.drive.ui.open.as_deref(), Some(NAME));
        assert_eq!(h.drive.ui.selected.as_deref(), Some("Voices In My Head"));
        assert!(h.drive.ui.dialogs.is_empty());
    }

    /// **A track the service has not shown yet is read again until it shows**
    /// — and one that never shows fails naming it, nothing selected.
    #[test]
    fn a_track_not_shown_yet_is_read_again() {
        let mut h = screen();
        h.drive
            .ui
            .pending
            .push((NAME.into(), ("The Pact".into(), "Anyma".into())));
        let pact = song("The Pact", "Anyma");
        assert_eq!(ready(&mut h, Source::Tidal, &pact), Ok(()));
        assert_eq!(h.drive.ui.selected.as_deref(), Some("The Pact"));
        let mut h = screen();
        let never = song("Never Stocked", "Nobody");
        let r = ready(&mut h, Source::Tidal, &never);
        assert!(
            r.as_ref()
                .is_err_and(|e| e.starts_with("NYE Next open, holding Never Stocked: the screen:")),
            "{r:?}"
        );
        assert_eq!(h.drive.ui.selected, None);
    }
}
