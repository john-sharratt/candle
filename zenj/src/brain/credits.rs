//! Whether Zen's line for the room credits the right people (§5.2,
//! `craft.md`): it may name the artists and the version of the song as it
//! plays and no others, and thank for a request only somebody who made one.
//! Zen now and then names a singer from memory, or the mix the ranking knows
//! a song by when another is loaded, and a room that knows the song knows
//! better.

use std::collections::HashSet;

use crate::ascent::ranking::artists_of;
use crate::ascent::Ranking;

/// The shortest word that tells one version from another.
const TELLING: usize = 4;
/// Words titles are dressed in, which name no one and no version.
const DRESS: [&str; 16] = [
    "bootleg",
    "club",
    "edit",
    "extended",
    "feat",
    "featuring",
    "full",
    "mixed",
    "original",
    "radio",
    "remaster",
    "remastered",
    "remix",
    "remixed",
    "version",
    "with",
];
/// Words a line says a song was asked for with.
const ASKED: [&str; 5] = ["asked", "promised", "request", "requested", "requests"];

/// The words of `s`, lowercased.
fn words(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
}

/// The words of `ranked`, the ranking's name for a song, that `plays`, the
/// name of what is loaded for it, has not: the people and the mix of another
/// version.
pub fn strays(ranked: &str, plays: &str) -> Vec<String> {
    let has: HashSet<String> = words(plays).collect();
    words(ranked)
        .filter(|w| w.chars().count() >= TELLING && !DRESS.contains(&w.as_str()))
        .filter(|w| !has.contains(w))
        .collect()
}

/// Whether `line`, said for the song that plays as `plays` and is ranked as
/// `ranked`, names another artist of the ranking's, or another version of it.
/// Of other songs' artists only names of two words or more are looked for: one
/// word — *Skin*, *Eve* — may be a word of the line.
pub fn wrong(line: &str, plays: &str, ranked: &str, r: &Ranking) -> bool {
    let said: HashSet<String> = words(line).collect();
    if strays(ranked, plays).iter().any(|w| said.contains(w)) {
        return true;
    }
    let (line, plays) = (line.to_lowercase(), plays.to_lowercase());
    r.tracks()
        .iter()
        .flat_map(|t| artists_of(&t.song))
        .filter(|a| a.contains(' '))
        .any(|a| line.contains(&a) && !plays.contains(&a))
}

/// Whether `line` says that somebody asked for the song.
pub fn says_asked(line: &str) -> bool {
    words(line).any(|w| ASKED.contains(&w.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::ranking::fixture::nye;

    /// **A line names only the song's own artists**: another singer is a
    /// wrong credit, the song's own is none, nor is a line that names nobody.
    #[test]
    fn another_singer_is_a_wrong_credit() {
        let r = nye();
        let song = "Dash Berlin, Jonathan Mendelsohn — Better Half Of Me (Club Mix)";
        let ranked = "Dash Berlin, Jonathan Mendelsohn – Better Half Of Me";
        let is = |line| wrong(line, song, ranked, &r);
        assert!(is(
            "Dash Berlin — Better Half Of Me, Zoë Johnston's country"
        ));
        assert!(!is("Dash Berlin — Better Half Of Me"));
        assert!(!is("Jonathan Mendelsohn sings you home"));
        assert!(!is("Hands up, the room is yours"));
    }

    /// **A line names the version that plays**: the mix and the people the
    /// ranking knows a song by are a wrong credit when another is loaded.
    #[test]
    fn another_version_is_a_wrong_credit() {
        let r = nye();
        let is = |line, plays, ranked| wrong(line, plays, ranked, &r);
        let (plays, ranked) = (
            "Florence + The Machine — Spectrum (Say My Name) [Calvin Harris Remix]",
            "David Guetta, Avicii, Florence + The Machine – Sunshine Spectrum (Avicii Bootleg)",
        );
        assert_eq!(
            strays(ranked, plays),
            ["david", "guetta", "avicii", "sunshine", "avicii"]
        );
        assert!(is("Spectrum — Avicii, here it comes", plays, ranked));
        assert!(!is(
            "Spectrum — Florence + The Machine, here it comes",
            plays,
            ranked
        ));
        assert!(is(
            "Universal Nation — Push, Tiësto remixed, hands up.",
            "Push — Universal Nation (Extended Mix)",
            "Push – Universal Nation (Tiësto Techrave Mix)"
        ));
        assert!(is(
            "DRUMS — James Hype, LUSSO remix, keep moving.",
            "James Hype, Kim Petras — Drums",
            "James Hype – DRUMS (LUSSO Remix)"
        ));
    }

    /// **The same version under another dress is no other**: what services add
    /// to a title tells nothing.
    #[test]
    fn the_same_version_has_no_strays() {
        let none: [String; 0] = [];
        assert_eq!(
            strays(
                "Cosmic Gate – Fire Wire (Andrew Bayer Remix)",
                "Cosmic Gate — Fire Wire (Andrew Bayer Extended Remix)"
            ),
            none
        );
    }

    /// **A line that thanks somebody for asking is known**, and one that does
    /// not is let be.
    #[test]
    fn a_line_that_says_a_song_was_asked_for() {
        assert!(says_asked("Rewind — Craig David, Yen asked for this one."));
        assert!(says_asked("As promised: We Found Love"));
        assert!(!says_asked("Rewind — Craig David, selecta"));
    }
}
