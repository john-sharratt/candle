//! Where a song proper begins, past an opening made for mixing. A 12" or an
//! extended mix may hold a minute of drums before anybody sings: the room is
//! not hearing the song yet, so that minute is neither counted as the song
//! having been heard ([`super::transition::played`]) nor played out alone
//! ([`super::entry`]).

use crate::music::{Phrase, PhraseKind, Profile};

/// How strong eight bars are, of the track's loudest, when its energy is in.
const STRONG: f32 = 0.75;
/// The beats that are measured for it.
const EIGHT_BARS: u32 = 32;
/// The least of a voice that is the song's and not a shout over its opening,
/// in beats.
const LINE: u32 = 8;
/// How much of an opening is any song's own, in milliseconds.
const OWN_MS: f64 = 15_000.0;
/// The most of an opening that is not counted, in milliseconds: past it the
/// opening is the song.
const MOST_MS: f64 = 90_000.0;

/// Where the energy of `track` comes in: its first eight bars at [`STRONG`]
/// or more, from a phrase it starts; none when its sound is not known.
pub fn loud_from(track: &Profile) -> Option<u32> {
    let strong = |p: &&Phrase| {
        let s = track.sound.strength(p.start, p.start + EIGHT_BARS);
        s.is_some_and(|s| s >= STRONG)
    };
    track.phrases.iter().find(strong).map(|p| p.start)
}

/// The beat `track`, let in on its beat `entered`, is the song from: its
/// first line sung or its first chorus, whichever comes sooner; for one
/// nobody sings, where its energy comes in or its first chorus; with its
/// sound not known, the first phrase past its intro.
pub fn begins(track: &Profile, entered: u32) -> u32 {
    let line = |&&(from, to): &&(u32, u32)| to >= from.max(entered) + LINE;
    let sung = track.sound.voice.iter().find(line).map(|v| v.0);
    let on = |chorus: bool| {
        let of = |p: &&Phrase| match chorus {
            true => p.kind == PhraseKind::Chorus,
            false => p.kind != PhraseKind::Intro,
        };
        let mut left = track.phrases.iter().filter(|p| p.end > entered);
        left.find(of).map(|p| p.start)
    };
    let body = sung.or_else(|| loud_from(track)).or_else(|| on(false));
    let first = body.into_iter().chain(on(true)).min();
    first.unwrap_or(entered).max(entered)
}

/// The beat `track`, let in on `entered`, is counted as heard from: a little
/// before it begins, as any song opens, and never longer after it was let in
/// than [`MOST_MS`].
pub fn counted_from(track: &Profile, entered: u32) -> f64 {
    let beats = |ms: f64| ms / track.grid.ms_per_beat();
    let opening = f64::from(begins(track, entered) - entered) - beats(OWN_MS);
    f64::from(entered) + opening.clamp(0.0, beats(MOST_MS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::track;
    use PhraseKind::{Chorus, Intro, Up};

    /// Two beats a second: an intro to beat 160, a verse, a chorus from 240.
    fn long() -> Profile {
        let phrases = [(Intro, 0, 160), (Up, 160, 240), (Chorus, 240, 600)];
        track("12 inch", 120.0, "8A", 0.8, 600, &phrases)
    }

    fn sung(lines: &[(u32, u32)]) -> Profile {
        let t = long();
        let ms: Vec<(u32, u32)> = lines.iter().map(|&(a, b)| (a * 500, b * 500)).collect();
        let sound = t.sound.clone().sung(&ms, &t.grid);
        Profile { sound, ..t }
    }

    /// **A song begins with its first line or its first chorus**, a shout over
    /// its opening being neither; one nobody is known to sing, past its intro;
    /// one let in past all that, where it was let in.
    #[test]
    fn a_song_begins_with_its_first_line_or_chorus() {
        assert_eq!(begins(&sung(&[(176, 300)]), 0), 176);
        assert_eq!(begins(&sung(&[(20, 24), (176, 300)]), 0), 176);
        assert_eq!(begins(&sung(&[(320, 400)]), 0), 240);
        assert_eq!(begins(&long(), 0), 160);
        assert_eq!(begins(&sung(&[(176, 300)]), 200), 200);
    }

    /// **A quarter of a minute of an opening is the song's own**, the rest is
    /// not counted, and never more than a minute and a half of it.
    #[test]
    fn an_opening_is_not_counted() {
        assert_eq!(counted_from(&sung(&[(176, 300)]), 0), 146.0);
        assert_eq!(counted_from(&sung(&[(16, 300)]), 0), 0.0);
        assert_eq!(counted_from(&sung(&[(176, 300)]), 64), 146.0);
        let t = track(
            "t",
            120.0,
            "8A",
            0.8,
            900,
            &[(Intro, 0, 400), (Chorus, 400, 900)],
        );
        assert_eq!(counted_from(&t, 0), 180.0);
    }
}
