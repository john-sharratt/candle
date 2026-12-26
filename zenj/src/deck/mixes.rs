//! Which row of a list is a song. A list can hold two mixes of one song —
//! NYE Ascent has *Levels - Original Version* and *Levels - Radio Edit* —
//! and `matching::same_song` takes each for the other, as services title one
//! recording differently. So the row titled as the song is asked for is the
//! song's, and another mix is only when none is titled so.

use super::browser::{Browser, Row};
use crate::library::matching::same_song;

/// The first row of `rows` that is the song `title` by `artists`: the one of
/// that very title, else of any mix of it.
pub fn row_of(rows: &[Row], title: &str, artists: &[String]) -> Option<usize> {
    let titled = title.to_lowercase();
    let mixes = || {
        rows.iter()
            .enumerate()
            .filter(|(_, r)| same_song(&r.title, &r.artist, title, artists))
    };
    mixes()
        .find(|(_, r)| r.title.to_lowercase() == titled)
        .or_else(|| mixes().next())
        .map(|(n, _)| n)
}

/// Whether what is titled `shown` by `by` is the song `title` by `artists`,
/// as far as `rows` tell: not when they have it as another mix than the
/// song's own row.
pub fn is_song(rows: &[Row], shown: &str, by: &str, title: &str, artists: &[String]) -> bool {
    if !same_song(shown, by, title, artists) {
        return false;
    }
    let titled = |r: &Row| r.title.to_lowercase() == shown.to_lowercase();
    match row_of(rows, title, artists) {
        Some(own) if !titled(&rows[own]) => !rows
            .iter()
            .any(|r| titled(r) && same_song(&r.title, &r.artist, title, artists)),
        _ => true,
    }
}

impl Browser {
    /// Whether the selected row is the song `title` by `artists`.
    pub fn selects(&self, title: &str, artists: &[String]) -> bool {
        self.selected_row()
            .is_some_and(|r| is_song(&self.rows, &r.title, &r.artist, title, artists))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(title: &str, artist: &str) -> Row {
        Row {
            title: title.into(),
            artist: artist.into(),
            path: String::new(),
        }
    }

    fn rows() -> Vec<Row> {
        vec![
            row("Levels - Original Version", "Avicii"),
            row("Levels - Radio Edit", "Avicii"),
            row("Children - Edit Mix", "Tinlicker, Robert Miles"),
            row("Children", "Robert Miles"),
        ]
    }

    /// **The row of the very title is the song's**, wherever another mix is
    /// listed; with none titled so, the first mix is.
    #[test]
    fn the_row_of_the_very_title_comes_first() {
        let avicii = ["Avicii".to_string()];
        let miles = ["Robert Miles".to_string()];
        let rows = rows();
        assert_eq!(row_of(&rows, "Levels - Radio Edit", &avicii), Some(1));
        assert_eq!(row_of(&rows, "Levels", &avicii), Some(0));
        assert_eq!(row_of(&rows, "Children", &miles), Some(3));
        assert_eq!(row_of(&rows, "Children - Edit Mix", &miles), Some(2));
        assert_eq!(row_of(&rows, "Silence", &avicii), None);
    }

    /// **A title is its title in any capitals**: a list with the song twice,
    /// each release writing it its own way, has it on both rows.
    #[test]
    fn capitals_make_no_other_mix() {
        let tiesto = ["Tiësto".to_string()];
        let mut b = Browser {
            playlist: "Search Tracks".into(),
            rows: vec![
                row("Adagio For Strings", "Tiësto"),
                row("Adagio for Strings", "Tiësto"),
                row("Adagio For Strings (Radio Edit)", "Tiësto"),
            ],
            selected: Some(0),
        };
        for (n, is) in [(0, true), (1, true), (2, false)] {
            b.selected = Some(n);
            for title in ["Adagio for Strings", "Adagio For Strings"] {
                assert_eq!(b.selects(title, &tiesto), is, "{n} {title}");
            }
        }
    }

    /// **A mix listed beside the song is not the song**; one the list does
    /// not have may be it under another title.
    #[test]
    fn another_mix_is_not_the_song() {
        let avicii = ["Avicii".to_string()];
        let rows = rows();
        let is = |shown: &str, title: &str| is_song(&rows, shown, "Avicii", title, &avicii);
        assert!(is("Levels - Radio Edit", "Levels - Radio Edit"));
        assert!(!is("Levels - Original Version", "Levels - Radio Edit"));
        assert!(is("Levels - Skrillex Remix", "Levels - Radio Edit"));
        assert!(!is("Children", "Levels - Radio Edit"));
        let mut b = Browser {
            playlist: "NYE Ascent".into(),
            rows: rows.clone(),
            selected: Some(0),
        };
        assert!(!b.selects("Levels - Radio Edit", &avicii));
        b.selected = Some(1);
        assert!(b.selects("Levels - Radio Edit", &avicii));
        b.selected = None;
        assert!(!b.selects("Levels - Radio Edit", &avicii));
    }
}
