//! Where the next track enters a blend (§5.3), the choice that matters most:
//! a point before it arrives — before its voice or melody, the first bar
//! holding its mids — whose first bar or two are clean, drums and little
//! else, not silence; looped there while the tempos meet, and left so that
//! the track arrives as the blend ends.
//!
//! The night decides between clean points. Warming up, the earliest: the
//! track's whole lead-in under the outro. At the peak, the latest: the
//! shortest run to where the track arrives, the energy straight in. A silent
//! lead-in is never looped. A track with no clean point enters at the last
//! phrase before it arrives with its vocal and instrument stems muted for the
//! loop, which leaves its drums clean wherever it is.

use crate::music::{Phrase, PhraseKind, Profile};

/// The night's target energy from which it is at its peak.
pub const PEAK: f32 = 0.7;
/// The entry loop's lengths, longest first, in beats: two bars or one.
pub const LOOPS: [u32; 2] = [8, 4];
/// Where entry points may fall, in beats: every four bars, and every phrase.
const GRID: u32 = 16;

/// Where and how the next track enters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Entry {
    /// The beat of the next track it enters from.
    pub at: u32,
    /// The loop's length, in beats.
    pub beats: u32,
    /// How many passes of the loop are played beyond the first.
    pub passes: u32,
    /// Whether the loop plays with the vocal and instrument stems muted.
    pub stems: bool,
}

/// Where the next track arrives after `from`: its first bar holding voice or
/// instruments, else its body — the first phrase past its intro — else
/// `from + len`.
fn arrival(to: &Profile, from: u32, len: u32) -> u32 {
    to.sound
        .arrives(from)
        .or_else(|| {
            to.phrases
                .iter()
                .find(|p| p.kind != PhraseKind::Intro && p.start > from)
                .map(|p| p.start)
        })
        .unwrap_or(from + len)
}

/// Whether `beats` from `at` make a clean loop: by the sound when it is
/// known, else by lying in the intro with nobody singing.
fn clean(to: &Profile, at: u32, beats: u32) -> bool {
    match to.sound.is_empty() {
        false => to.sound.clean(at, beats),
        true => {
            let intro = |p: &Phrase| p.kind == PhraseKind::Intro;
            to.phrases
                .iter()
                .any(|p| intro(p) && p.start <= at && at + beats <= p.end)
                && !(at..at + beats).any(|b| to.sound.sings(b))
        }
    }
}

/// The entry for `to` into a blend `len` beats long, with the night's target
/// energy at `night`.
pub fn entry(to: &Profile, len: u32, night: f32) -> Entry {
    let limit = arrival(to, 0, len);
    let mut points: Vec<u32> = (0..limit).step_by(GRID as usize).collect();
    points.extend(to.phrases.iter().map(|p| p.start).filter(|&s| s < limit));
    points.sort_unstable();
    points.dedup();
    let fits = |at: u32| {
        LOOPS
            .iter()
            .copied()
            .find(|&l| at + l <= limit && clean(to, at, l))
    };
    let mut clean_points = points.iter().filter_map(|&at| Some((at, fits(at)?)));
    let chosen = match night >= PEAK {
        true => clean_points.next_back(),
        false => clean_points.next(),
    };
    let (at, beats, stems) = match chosen {
        Some((at, beats)) => (at, beats, false),
        None => {
            let at = points
                .iter()
                .copied()
                .rfind(|&p| p + LOOPS[1] <= limit && to.phrases.iter().any(|ph| ph.start == p))
                .unwrap_or(0);
            (at, LOOPS[1], true)
        }
    };
    let run = arrival(to, at, len).saturating_sub(at);
    let passes = match run < len {
        true => (len - run).div_ceil(beats),
        false => 1,
    };
    // The loop is left while the playing track still counts the beats: a
    // plan runs on them, and a move past the blend's end is never made.
    let most = (len.saturating_sub(beats / 2 + 1)) / beats;
    let passes = passes.min(most).max(1);
    Entry {
        at,
        beats,
        passes,
        stems,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::ascent::ranking::fixture::nye;
    use crate::ascent::studied;
    use crate::music::sound::BeatSound;
    use crate::music::track::fixture::club;
    use crate::music::Grid;
    use crate::music::Sound;

    const SILENT: BeatSound = BeatSound {
        low: 0,
        mid: 0,
        high: 0,
        held: 0,
    };
    const DRUMS: BeatSound = BeatSound {
        low: 60,
        mid: 30,
        high: 50,
        held: 10,
    };
    const FULL: BeatSound = BeatSound {
        low: 60,
        mid: 70,
        high: 50,
        held: 70,
    };

    /// A club track (intro to 32, up to 64, chorus after) sounding as
    /// `runs`, each a sound for so many beats, full from 64 on.
    fn sounding(runs: &[(BeatSound, usize)]) -> Profile {
        let mut beats: Vec<BeatSound> = runs
            .iter()
            .flat_map(|&(s, n)| std::iter::repeat_n(s, n))
            .collect();
        beats.resize(256, FULL);
        Profile {
            sound: Sound::from_beats(beats),
            ..club("b", 128.0, "8A", 0.6)
        }
    }

    /// **A clean loop before the track arrives, as the night wants it**:
    /// past a silent lead-in, two bars of drums; warming up the earliest
    /// such point, at the peak the latest; never where a beat holds its mids,
    /// though one full beat is not yet the track's arrival.
    #[test]
    fn a_clean_loop_before_the_track_arrives() {
        let mut runs = vec![(SILENT, 8), (DRUMS, 40)];
        runs.extend([(FULL, 1), (DRUMS, 15)]);
        let t = sounding(&runs);
        let warm = entry(&t, 32, 0.5);
        assert_eq!(
            warm,
            Entry {
                at: 16,
                beats: 8,
                passes: 1,
                stems: false
            },
            "the silent lead-in is not looped"
        );
        assert_eq!(entry(&t, 32, PEAK).at, 32, "at the peak, the latest");
        assert_eq!(
            entry(&t, 64, 0.5).passes,
            2,
            "48 beats to the arrival under 64 of blend: two passes more"
        );
    }

    /// **The voice waits for the blend to end**: a song sung from beat 20
    /// over its drums is looped before that until the 64 beats of the blend
    /// are over, though its waveform is not full until 64; one sung from its
    /// first beat has its voice muted until the blend's last two beats.
    #[test]
    fn the_voice_waits_for_the_blend_to_end() {
        let sung = |from_ms, to_ms| {
            let t = sounding(&[(DRUMS, 64)]);
            let sound = t.sound.clone().sung(&[(from_ms, to_ms)], &t.grid);
            Profile { sound, ..t }
        };
        let e = entry(&sung(9_375, 20_000), 64, 0.5);
        assert_eq!((e.at, e.beats, e.passes, e.stems), (0, 8, 6, false));
        assert!(e.passes * e.beats + 20 >= 64);
        let e = entry(&sung(0, 20_000), 64, 0.5);
        assert_eq!((e.at, e.beats, e.passes, e.stems), (0, 4, 15, true));
    }

    /// **No ranked song is sung before the blend into it is over**, warming
    /// up or at the peak, whether its words are timed or only rekordbox heard
    /// its voice: every beat of every blend, looped, muted and run on, but
    /// the last two, where a song sung from its first beat is let go while
    /// the plan still has the playing track's beats to run on.
    #[test]
    fn no_ranked_song_is_sung_before_its_blend_is_over() {
        let r = nye();
        let all = studied::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("kb/nye")).unwrap();
        let mut sung = 0;
        for s in &all {
            let (artists, title) = s.song.split_once(" – ").unwrap();
            let m = s.analysis.as_ref().unwrap();
            let mut t = sounding(&[(DRUMS, 64)]);
            t.title = title.into();
            t.artists = artists.split(", ").map(str::to_string).collect();
            t.spotify_id = s.id.clone();
            t.duration_ms = s.length_ms.unwrap();
            t.grid = Grid {
                bpm: m.bpm,
                first_beat_ms: m.first_beat_ms,
            };
            let Some(voice) = r.sung(&t) else { continue };
            t.sound = t.sound.sung(voice, &t.grid);
            sung += 1;
            for (len, night) in [(16, 0.5), (32, 0.9), (64, 0.5), (128, 0.5), (128, 0.9)] {
                let e = entry(&t, len, night);
                let exit = e.passes * e.beats + e.beats / 2;
                assert!(exit < len, "{}: held past {len} beats: {e:?}", s.song);
                let heard = (0..len - 2).find(|&x| match x < exit {
                    true => !e.stems && t.sound.sings(e.at + x % e.beats),
                    false => t.sound.sings(e.at + x - e.passes * e.beats),
                });
                assert_eq!(heard, None, "{} into {len} beats: {e:?}", s.song);
            }
        }
        assert!(sung > 380, "{sung}");
    }

    /// **One bar when two are not clean**: a full beat two beats past a
    /// point loops the bar before it.
    #[test]
    fn one_bar_when_two_are_not_clean() {
        let t = sounding(&[(DRUMS, 22), (FULL, 1), (DRUMS, 41)]);
        let e = entry(&t, 32, PEAK);
        assert_eq!((e.at, e.beats, e.stems), (48, 8, false));
        let e = entry(&t, 32, 0.5);
        assert_eq!((e.at, e.beats, e.stems), (0, 8, false));
        let t = sounding(&[(FULL, 3), (DRUMS, 17), (FULL, 1), (DRUMS, 43)]);
        let e = entry(&t, 32, 0.5);
        assert_eq!((e.at, e.beats, e.stems), (16, 4, false), "{e:?}");
    }

    /// **No clean point mutes the stems**: full all the way to the arrival
    /// but for single beats, the last phrase before it is looped a bar with
    /// its vocal and instruments muted.
    #[test]
    fn no_clean_point_mutes_the_stems() {
        let mut runs = Vec::new();
        for _ in 0..16 {
            runs.extend([(FULL, 3), (DRUMS, 1)]);
        }
        let t = sounding(&runs);
        assert_eq!(
            entry(&t, 32, 0.5),
            Entry {
                at: 32,
                beats: 4,
                passes: 1,
                stems: true
            }
        );
    }
}
