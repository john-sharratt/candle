//! A song named by where it is: `Spotify/NYE 2027/Rihanna` — the source,
//! the playlist, and what picks the row: its title, or a part of its title
//! or artist that one row alone holds, or `#n`, the row `n` from 0. A
//! playlist's own name may hold a `/` (Spotify's "Dance / EDM"): the source
//! ends at the first, the song begins after the last.

use std::fmt;

use crate::deck::browser::Row;
use crate::deck::tree::same_name;
use crate::next::Source;

/// Rows named when a song is not told apart.
const NAMED: usize = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    pub source: Source,
    pub playlist: String,
    /// What picks the row.
    pub song: String,
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}/{}", self.source.name(), self.playlist, self.song)
    }
}

/// A song asked for on a deck: by where it is, or as the row selected in the
/// list rekordbox shows — a file of its own collection, which no source's
/// playlist holds, is asked for so.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Wanted {
    At(Target),
    Selected,
}

impl fmt::Display for Wanted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Wanted::At(t) => t.fmt(f),
            Wanted::Selected => f.write_str("the row selected"),
        }
    }
}

/// `s` read as a target.
pub fn parse(s: &str) -> Result<Target, String> {
    let shape = || format!("{s:?}: a target is <source>/<playlist>/<song>");
    let (source, rest) = s.split_once('/').ok_or_else(shape)?;
    let (playlist, song) = rest.rsplit_once('/').ok_or_else(shape)?;
    let source = [Source::Spotify, Source::Tidal]
        .into_iter()
        .find(|x| same_name(x.name(), source))
        .ok_or_else(|| format!("{source:?}: Spotify or TIDAL"))?;
    let (playlist, song) = (playlist.trim(), song.trim());
    if playlist.is_empty() || song.is_empty() {
        return Err(shape());
    }
    Ok(Target {
        source,
        playlist: playlist.into(),
        song: song.into(),
    })
}

fn named(r: &Row) -> String {
    format!("{} — {}", r.artist, r.title)
}

/// The row of `rows` that `song` picks: `#n`; else the row titled so — the
/// first, when more are; else the one row whose title or artist holds it.
pub fn pick<'a>(rows: &'a [Row], song: &str) -> Result<&'a Row, String> {
    if let Some(n) = song.strip_prefix('#').and_then(|n| n.parse::<usize>().ok()) {
        return rows
            .get(n)
            .ok_or_else(|| format!("{} rows, no row {n}", rows.len()));
    }
    if let Some(r) = rows.iter().find(|r| same_name(&r.title, song)) {
        return Ok(r);
    }
    let want = song.to_lowercase();
    let holds: Vec<&Row> = rows
        .iter()
        .filter(|r| {
            r.title.to_lowercase().contains(&want) || r.artist.to_lowercase().contains(&want)
        })
        .collect();
    match holds[..] {
        [r] => Ok(r),
        [] => Err(format!("no row of {} holds \"{song}\"", rows.len())),
        _ => Err(format!(
            "\"{song}\" is in {} rows: {}",
            holds.len(),
            holds
                .iter()
                .take(NAMED)
                .map(|r| named(r))
                .collect::<Vec<_>>()
                .join("; ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rekordbox::scenario::fake_keys::row;

    /// **A target is read at its first and last `/`**, a playlist's own
    /// kept; its source by name, case aside.
    #[test]
    fn a_target_is_read() {
        assert_eq!(
            parse("Spotify/NYE 2027/Rihanna"),
            Ok(Target {
                source: Source::Spotify,
                playlist: "NYE 2027".into(),
                song: "Rihanna".into(),
            })
        );
        let t = parse("tidal/Dance / EDM/#3").unwrap();
        assert_eq!(
            (t.source, t.playlist.as_str(), t.song.as_str()),
            (Source::Tidal, "Dance / EDM", "#3")
        );
        assert_eq!(t.to_string(), "TIDAL/Dance / EDM/#3");
        assert_eq!(
            parse("Spotify/NYE 2027"),
            Err("\"Spotify/NYE 2027\": a target is <source>/<playlist>/<song>".into())
        );
        assert_eq!(
            parse("Apple/X/Y"),
            Err("\"Apple\": Spotify or TIDAL".into())
        );
    }

    /// **A row is picked by number, title, or what one row alone holds**;
    /// a song more rows hold is named with them.
    #[test]
    fn a_row_is_picked() {
        let rows = [
            row("Love Without Tragedy", "Rihanna"),
            row("Odyssey", "Alfa Romero"),
            row("Voices In My Head", "Anyma"),
            row("The Pact", "Anyma"),
        ];
        let title = |s: &str| pick(&rows, s).map(|r| r.title.as_str());
        assert_eq!(title("rihanna"), Ok("Love Without Tragedy"));
        assert_eq!(title("odyssey"), Ok("Odyssey"));
        assert_eq!(title("#3"), Ok("The Pact"));
        assert_eq!(title("pact"), Ok("The Pact"));
        assert_eq!(title("#4"), Err("4 rows, no row 4".into()));
        assert_eq!(
            title("Coldplay"),
            Err("no row of 4 holds \"Coldplay\"".into())
        );
        assert_eq!(
            title("Anyma"),
            Err("\"Anyma\" is in 2 rows: Anyma — Voices In My Head; Anyma — The Pact".into())
        );
    }
}
