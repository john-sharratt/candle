//! The part of a song it is played for (§5.3): the minutes up to the end of
//! its high point, the strongest chorus in its middle. A club mix runs seven
//! minutes and more, its first two and its last two made for mixing, and its
//! first chorus is seldom the one the floor waits for. So the next is let in
//! deep enough ([`super::entry`]) that its high point is heard before it has
//! played too long, and is not left before then
//! ([`super::transition::leaves_from`]).

use crate::music::{PhraseKind, Profile};

/// How long a song is heard for up to its high point's end, in milliseconds.
const SPAN_MS: f64 = 225_000.0;
/// Where in a song its high point may end, as shares of it.
const MIDDLE: (f32, f32) = (0.5, 0.85);
/// How long a chorus is to count in whole, in beats.
const WHOLE: u32 = 64;

/// What a song is played for, in beats from its first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Heart {
    /// Where to have the song alone from: its first beat, for one short
    /// enough to be heard from there.
    pub from: u32,
    /// Where its high point begins.
    pub high: u32,
    /// Where its high point ends.
    pub to: u32,
}

/// The choruses of `track` with nothing between them taken as one: each from
/// and to.
fn choruses(track: &Profile) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    let of = |k| k == PhraseKind::Chorus;
    for p in track.phrases.iter().filter(|p| of(p.kind)) {
        match out.last_mut() {
            Some(last) if last.1 == p.start => last.1 = p.end,
            _ => out.push((p.start, p.end)),
        }
    }
    out
}

/// The heart of `track`; none when no chorus ends in its middle.
pub fn heart(track: &Profile) -> Option<Heart> {
    let total = track.beats() as f32;
    let middle = (total * MIDDLE.0)..=(total * MIDDLE.1);
    let high = |&(from, to): &(u32, u32)| {
        let loud = track.sound.strength(from, to).unwrap_or(1.0);
        loud * (to - from).min(WHOLE) as f32 / WHOLE as f32
    };
    let (start, to) = choruses(track)
        .into_iter()
        .filter(|c| middle.contains(&(c.1 as f32)))
        .max_by(|a, b| high(a).total_cmp(&high(b)))?;
    let span = (SPAN_MS / track.grid.ms_per_beat()) as u32;
    let from = to.checked_sub(span).map_or(0, |raw| {
        let bars = |b: &u32| b.is_multiple_of(4) && *b >= raw && *b < start.max(raw + 1);
        let phrase = track.phrases.iter().map(|p| p.start).find(bars);
        phrase.unwrap_or(raw / 4 * 4)
    });
    Some(Heart {
        from,
        high: start,
        to,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::track;
    use PhraseKind::{Chorus, Down, Intro, Outro, Up};

    /// Seven minutes at two beats a second: a first chorus at two minutes, the
    /// one the floor waits for from 4:16 to 5:20.
    fn club() -> Profile {
        let phrases = [
            (Intro, 0, 128),
            (Up, 128, 224),
            (Chorus, 224, 288),
            (Down, 288, 448),
            (Up, 448, 512),
            (Chorus, 512, 576),
            (Chorus, 576, 640),
            (Outro, 640, 840),
        ];
        track("club", 120.0, "8A", 0.8, 840, &phrases)
    }

    /// **A club mix is played for its middle**: up to the end of the chorus
    /// there, from the first phrase within the minutes before that.
    #[test]
    fn a_club_mix_is_played_for_its_middle() {
        assert_eq!(
            heart(&club()),
            Some(Heart {
                from: 224,
                high: 512,
                to: 640
            })
        );
    }

    /// **A song of three and a half minutes is played from its start**, and
    /// one with no chorus in its middle has no heart.
    #[test]
    fn a_short_song_is_played_from_its_start() {
        let phrases = [(Up, 0, 96), (Chorus, 96, 160), (Down, 160, 224)];
        let last = [(Chorus, 224, 320), (Outro, 320, 420)];
        let all: Vec<_> = phrases.into_iter().chain(last).collect();
        let short = track("short", 120.0, "8A", 0.8, 420, &all);
        assert_eq!(heart(&short).map(|h| (h.from, h.to)), Some((0, 320)));
        let early = track("early", 120.0, "8A", 0.8, 900, &phrases);
        assert_eq!(heart(&early), None);
    }
}
