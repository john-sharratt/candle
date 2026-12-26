//! Whether Zen's line for the room credits the right people (§5.2,
//! `craft.md`): it may name the artists of the song it is said for and no
//! others. Zen now and then names a singer from memory, and a room that knows
//! the song knows better.

use crate::ascent::ranking::artists_of;
use crate::ascent::Ranking;

/// Whether `line`, said for a song whose artists and title are in `song`,
/// names another artist of the ranking's. Only names of two words or more are
/// looked for: one word — *Skin*, *Eve* — may be a word of the line.
pub fn wrong(line: &str, song: &str, r: &Ranking) -> bool {
    let (line, song) = (line.to_lowercase(), song.to_lowercase());
    r.tracks()
        .iter()
        .flat_map(|t| artists_of(&t.song))
        .filter(|a| a.contains(' '))
        .any(|a| line.contains(&a) && !song.contains(&a))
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
        let is = |line| wrong(line, song, &r);
        assert!(is(
            "Dash Berlin — Better Half Of Me, Zoë Johnston's country"
        ));
        assert!(!is("Dash Berlin — Better Half Of Me"));
        assert!(!is("Jonathan Mendelsohn sings you home"));
        assert!(!is("Hands up, the room is yours"));
    }
}
