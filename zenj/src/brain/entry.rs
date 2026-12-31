//! Where the next track enters a blend (§5.3), the choice that matters most:
//! a point before it arrives — before its voice or melody, the first bar
//! holding its mids — whose first bar or two are clean, drums and little
//! else, not silence; looped there while the tempos meet, and left so that
//! the track arrives as the blend ends.
//!
//! The night decides between clean points. Warming up, the earliest: the
//! track's whole lead-in under the outro — unless that is the long opening of
//! an extended mix, entered late enough that eight bars of it play alone at
//! the most before the song begins ([`super::opening`]). At the peak, the latest, up to
//! where the track is loud or its voice comes in: a club mix may hold a pad a
//! minute before its energy, and that minute is passed over. A silent
//! lead-in is never looped. A track with no clean point enters at the last
//! phrase before it arrives with its mids turned out for the loop, which
//! leaves its drums clean wherever it is.
//!
//! A song longer than it is played for is entered deeper yet, whatever the
//! hour: so that the blend is over about where its heart begins
//! ([`super::heart`]), on the first clean loop from there or, with none near,
//! on the phrase least sung over, its mids out.
//!
//! And no song is held on its opening bars while the other plays out, where it
//! can be helped: one that would not be a sixth of the way in ([`WAY`]) by the
//! time it plays alone is entered further on, at the first place from which
//! nobody sings until then.
//!
//! In a change with no blend, where the song runs on by itself at once, it is let
//! in past any silence it opens on, eight bars at the most before it begins
//! ([`run_in`]).
//!
//! A bar repeated is soon heard as one, so the longest clean loop is taken,
//! and one that would come round more than [`REPEATS`] times over gives way to
//! four bars with the mids out, halved to a bar only for what is left to fill
//! at the end: the way a DJ tightens a loop into a change.

use super::heart::heart;
use super::opening::{begins, loud_from};
use crate::music::{Phrase, PhraseKind, Profile};

/// How long a song's opening plays alone at the most, the blend over, where
/// there is a clean point to enter so late, in beats: eight bars.
const ALONE: u32 = 32;
/// The night's target energy from which it is at its peak.
pub const PEAK: f32 = 0.7;
/// The entry loop's lengths, longest first, in beats: four bars, two or one.
pub const LOOPS: [u32; 3] = [LONG, 8, SHORT];
const LONG: u32 = 16;
const SHORT: u32 = 4;
/// A bar, in beats.
const BAR: u32 = 4;
/// How many times over a clean loop shorter than four bars may come round.
pub const REPEATS: u32 = 4;
/// Where entry points may fall, in beats: every four bars, and every phrase.
const GRID: u32 = 16;
/// How far past where a song would best be entered for its heart another
/// point is taken for being clean, in beats: sixteen bars.
const NEAR: u32 = 64;
/// How far in a song is by the time it plays alone, at the least, as a share
/// of it.
const WAY: f32 = 1.0 / 6.0;
/// The least of a song still to play once it plays alone, where it is
/// entered further on, in beats: forty-eight bars, in which the next is
/// chosen, loaded and laid in.
const LEFT: u32 = 192;

/// Where and how the next track enters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Entry {
    /// The beat of the next track it enters from.
    pub at: u32,
    /// The loop's length, in beats.
    pub beats: u32,
    /// How many passes of the loop are played beyond the first; beyond none,
    /// when it is then halved.
    pub passes: u32,
    /// Halved to a bar after its `passes`, how many passes of that bar are
    /// played beyond the first; none for a loop left at its length.
    pub halved: Option<u32>,
    /// Whether the loop plays with the mids turned out: its voice and its
    /// melody down, its drums left.
    pub mids_out: bool,
}

impl Entry {
    /// How many beats the loop holds the track back.
    pub fn held(&self) -> u32 {
        self.passes * self.beats + self.halved.map_or(0, |n| n * SHORT)
    }

    /// The beat of the blend the loop is left on: half way through its last
    /// pass.
    pub fn exit(&self) -> u32 {
        self.held() + self.halved.map_or(self.beats, |_| SHORT) / 2
    }

    /// The beat of the track heard on beat `x` of the blend.
    pub fn plays(&self, x: u32) -> u32 {
        let long = self.passes * self.beats;
        match x {
            x if x >= self.exit() => self.at + x - self.held(),
            x if self.halved.is_some() && x >= long => self.at + (x - long) % SHORT,
            x => self.at + x % self.beats,
        }
    }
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

/// Where the energy of `to` comes in, or its voice when that is sooner —
/// nobody skips a singer; none when its sound is not known.
fn energy_in(to: &Profile) -> Option<u32> {
    let at = loud_from(to)?;
    Some((0..at).find(|&b| to.sound.sings(b)).unwrap_or(at))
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

/// Where `to` may enter before beat `limit`: every four bars and every phrase
/// that starts on a bar, as a song that opens on a pickup has its intro mapped
/// from a beat within one.
fn points(to: &Profile, limit: u32) -> Vec<u32> {
    let mut points: Vec<u32> = (0..limit).step_by(GRID as usize).collect();
    let bar = |s: &u32| *s < limit && s.is_multiple_of(BAR);
    points.extend(to.phrases.iter().map(|p| p.start).filter(bar));
    points.sort_unstable();
    points.dedup();
    points
}

/// The longest clean loop of `to` at `at` that a blend of `len` holds, over
/// by `limit`.
fn loops(to: &Profile, at: u32, limit: u32, len: u32) -> Option<(u32, u32)> {
    let fits = |&l: &u32| in_blend(l, len) && at + l <= limit && clean(to, at, l);
    LOOPS.iter().copied().find(fits).map(|l| (at, l))
}

/// Every clean loop `to` may enter on, before the first of it is sung: from each
/// point up to its first chorus, or its melody when it has none.
pub fn loops_of(to: &Profile) -> Vec<(u32, u32)> {
    let sung = (0..to.beats()).find(|&b| to.sound.sings(b));
    let chorus = to.phrase_from(PhraseKind::Chorus, 0).map(|p| p.start);
    let limit = chorus
        .unwrap_or_else(|| arrival(to, 0, 0))
        .min(sung.unwrap_or(u32::MAX));
    let each = |at: u32| {
        let fits = move |&l: &u32| at + l <= limit && clean(to, at, l);
        LOOPS.into_iter().filter(fits).map(move |l| (at, l))
    };
    points(to, limit).into_iter().flat_map(each).collect()
}

/// The first clean point of a `to` whose opening is longer than a blend of
/// `len` covers, for it to begin [`ALONE`] after the blend at the latest;
/// none for a shorter opening, nor when nothing in it is clean from there.
fn past_opening(to: &Profile, len: u32) -> Option<(u32, u32)> {
    let begins = begins(to, 0);
    let from = begins.checked_sub(len + ALONE).filter(|&f| f > 0)?;
    let mut late = points(to, begins).into_iter().filter(|&at| at >= from);
    late.find_map(|at| loops(to, at, begins, len))
}

/// The beat a sixth of the way into `to` ([`WAY`]).
fn way_in(to: &Profile) -> u32 {
    (to.beats() as f32 * WAY) as u32
}

/// The first bar of `to` with anything to hear in it; its first when its sound
/// is not known.
fn heard_from(to: &Profile) -> u32 {
    let some = |b: &u32| (*b..*b + BAR).any(|x| !to.sound.silent(x));
    let mut bars = (0..to.sound.beats.len() as u32).step_by(BAR as usize);
    bars.find(some).unwrap_or(0)
}

/// Where `to` is let in to run on by itself, in a change with no blend to lay
/// its opening under: past the silence it may open on, and with [`ALONE`] of
/// its opening left at the most before the song begins.
pub fn run_in(to: &Profile) -> u32 {
    let heard = heard_from(to);
    let begins = begins(to, 0);
    let from = heard.max(begins.saturating_sub(ALONE));
    let near = points(to, begins + 1).into_iter().find(|&at| at >= from);
    near.unwrap_or(heard)
}

/// The entry for a blend of `len` to be over with `to` [`WAY`] in or a little
/// further, nobody singing in it until then, and over before `to` is half
/// played or has less than [`LEFT`] to go; none when somebody does from
/// every point near, nor when who sings where is not known.
fn further(to: &Profile, len: u32) -> Option<Entry> {
    if to.sound.is_empty() {
        return None;
    }
    // Four bars on their mids-out loop once over are not run.
    let from = (way_in(to) + LONG).saturating_sub(len);
    let last = from + 2 * NEAR;
    // Not so far that little of it is left to play.
    let most = (to.beats() / 2).min(to.beats().saturating_sub(LEFT));
    let unsung = |at: &u32| *at + len <= most && !(*at..*at + len).any(|b| to.sound.sings(b));
    let points: Vec<u32> = points(to, last + 1)
        .into_iter()
        .filter(|at| *at >= from && unsung(at))
        .collect();
    let clean = points.iter().find_map(|&at| loops(to, at, last + len, len));
    if let Some((at, beats)) = clean {
        return Some(Entry {
            at,
            beats,
            passes: 0,
            halved: None,
            mids_out: false,
        });
    }
    points.first().map(|&at| muted(at, len, len))
}

/// The entry for a `to` too long to be played from its start, for a blend of
/// `len` to be over about where its heart begins; none for one that is not.
fn deep(to: &Profile, len: u32) -> Option<Entry> {
    let h = heart(to)?;
    let from = h.from.checked_sub(len).filter(|&f| f >= GRID)?;
    let last = (from + NEAR).min(h.high.saturating_sub(len));
    let near = |b: &u32| (from..=last).contains(b);
    let points: Vec<u32> = points(to, last + 1).into_iter().filter(near).collect();
    if let Some((at, beats)) = points.iter().find_map(|&at| loops(to, at, h.high, len)) {
        return Some(Entry {
            at,
            beats,
            passes: 1,
            halved: None,
            mids_out: false,
        });
    }
    let phrase = |b: &&u32| to.phrases.iter().any(|p| p.start == **b);
    let sung = |b: &&u32| (**b..**b + len).filter(|&x| to.sound.sings(x)).count();
    let at = points.iter().filter(phrase).min_by_key(sung);
    let at = at.or_else(|| points.iter().min_by_key(sung))?;
    // The song has beats to spare: it runs on, and is not held to its start.
    Some(muted(*at, len, len))
}

/// The entry for `to` into a blend `len` beats long, with the night's target
/// energy at `night`.
pub fn entry(to: &Profile, len: u32, night: f32) -> Entry {
    let sooner = opening(to, len, night);
    let best = deep(to, len).filter(|d| d.at > sooner.at).unwrap_or(sooner);
    match best.plays(len) >= way_in(to) {
        true => best,
        false => further(to, len).unwrap_or(best),
    }
}

/// The entry for `to` in what comes before it arrives.
fn opening(to: &Profile, len: u32, night: f32) -> Entry {
    let first = arrival(to, 0, len);
    let limit = match night >= PEAK {
        true => energy_in(to).map_or(first, |x| x.max(first)),
        false => first,
    };
    let points = points(to, limit);
    let mut clean_points = points.iter().filter_map(|&at| loops(to, at, limit, len));
    let chosen = match night >= PEAK {
        true => clean_points.next_back(),
        false => past_opening(to, len).or_else(|| clean_points.next()),
    };
    if let Some((at, beats)) = chosen {
        let passes = passes(arrival(to, at, len) - at, len, beats);
        if beats == LONG || passes <= REPEATS {
            return Entry {
                at,
                beats,
                passes,
                halved: None,
                mids_out: false,
            };
        }
        return muted(at, arrival(to, at, len) - at, len);
    }
    let at = points
        .iter()
        .copied()
        .rfind(|&p| p + SHORT <= limit && to.phrases.iter().any(|ph| ph.start == p))
        .map_or(heard_from(to), |p| p.max(heard_from(to)));
    muted(at, arrival(to, at, len).saturating_sub(at), len)
}

/// Whether a loop of `beats`, played twice, is left before a blend of `len`
/// ends.
fn in_blend(beats: u32, len: u32) -> bool {
    beats + beats / 2 < len
}

/// How many passes beyond the first a loop of `beats` plays for a track with
/// `run` beats to its arrival to arrive as a blend of `len` ends.
fn passes(run: u32, len: u32, beats: u32) -> u32 {
    let passes = match run < len {
        true => (len - run).div_ceil(beats),
        false => 1,
    };
    // The loop is left while the playing track still counts the beats: a
    // plan runs on them, and a move past the blend's end is never made.
    let most = (len.saturating_sub(beats / 2 + 1)) / beats;
    passes.min(most).max(1)
}

/// The entry at `at` on its drums alone, `run` beats before the track
/// arrives: held as long as a bar's loop would hold it, on four bars as far
/// as they go and on their first bar for the rest.
fn muted(at: u32, run: u32, len: u32) -> Entry {
    let bars = passes(run, len, SHORT);
    let entry = |beats, passes, halved| Entry {
        at,
        beats,
        passes,
        halved,
        mids_out: true,
    };
    if run >= len && in_blend(LONG, len) {
        return entry(LONG, 1, None);
    }
    let per = LONG / SHORT;
    let whole = entry(LONG, bars / per, None);
    match (bars / per, bars % per) {
        (0, n) => entry(SHORT, n, None),
        (_, 0) if whole.exit() < len => whole,
        (1, 0) => entry(SHORT, per, None),
        (long, 0) => entry(LONG, long - 1, Some(per)),
        (long, n) => entry(LONG, long, Some(n)),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::ascent::ranking::fixture::nye;
    use crate::ascent::studied;
    use crate::music::sound::BeatSound;
    use crate::music::track::fixture::{club, track};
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

    /// **An entry is on a bar**: a song that opens on a pickup, its intro
    /// mapped from beat 1, is entered on its first downbeat.
    #[test]
    fn an_entry_is_on_a_bar() {
        let t = track(
            "t",
            136.0,
            "11A",
            0.9,
            968,
            &[(PhraseKind::Intro, 1, 8), (PhraseKind::Chorus, 8, 968)],
        );
        assert_eq!(opening(&t, 64, PEAK).at, 0);
    }

    /// **A song let in to run by itself opens on music, not on silence**: past
    /// eight silent beats, at the next place it may enter; one that sings from
    /// beat 150, a minute in, from eight bars before that; and one whose sound
    /// is not known from its start.
    #[test]
    fn a_song_run_in_opens_on_music() {
        assert_eq!(run_in(&sounding(&[(SILENT, 8), (DRUMS, 56)])), 16);
        assert_eq!(run_in(&sounding(&[(DRUMS, 64)])), 0);
        let long = track(
            "l",
            120.0,
            "8A",
            0.6,
            400,
            &[(PhraseKind::Intro, 0, 144), (PhraseKind::Up, 144, 400)],
        );
        let sound = Sound::from_beats(vec![DRUMS; 400]).sung(&[(75_000, 90_000)], &long.grid);
        assert_eq!(run_in(&Profile { sound, ..long }), 128);
        assert_eq!(run_in(&club("b", 128.0, "8A", 0.6)), 0);
    }

    /// **A clean loop before the track arrives, as the night wants it**:
    /// past a silent lead-in, four bars of drums; warming up the earliest
    /// such point, at the peak the latest; never where a beat holds its mids,
    /// though one full beat is not yet the track's arrival.
    #[test]
    fn a_clean_loop_before_the_track_arrives() {
        let mut runs = vec![(SILENT, 8), (DRUMS, 40)];
        runs.extend([(FULL, 1), (DRUMS, 15)]);
        let t = sounding(&runs);
        let warm = opening(&t, 32, 0.5);
        assert_eq!(
            warm,
            Entry {
                at: 16,
                beats: 16,
                passes: 1,
                halved: None,
                mids_out: false
            },
            "the silent lead-in is not looped"
        );
        assert_eq!(opening(&t, 32, PEAK).at, 32, "at the peak, the latest");
        assert_eq!(
            opening(&t, 128, 0.5).passes,
            5,
            "48 beats to the arrival under 128 of blend: five passes more"
        );
        assert_eq!(
            opening(&t, 16, 0.5).beats,
            8,
            "four bars twice over do not fit in four"
        );
    }

    /// **No short loop comes round for long**: clean for a bar only and sung
    /// from beat 8, a track is looped on that bar twice more under four bars
    /// of blend; under sixteen it would come round fourteen times more, so
    /// its drums go round four bars long, then one bar twice more, and the
    /// voice still arrives as the blend ends.
    #[test]
    fn no_short_loop_comes_round_for_long() {
        let t = sounding(&[(DRUMS, 5), (FULL, 1), (DRUMS, 58)]);
        let sound = t.sound.clone().sung(&[(3_750, 20_000)], &t.grid);
        let t = Profile { sound, ..t };
        assert_eq!(
            opening(&t, 16, 0.5),
            Entry {
                at: 0,
                beats: 4,
                passes: 2,
                halved: None,
                mids_out: false
            }
        );
        let e = opening(&t, 64, 0.5);
        assert_eq!(
            e,
            Entry {
                at: 0,
                beats: 16,
                passes: 3,
                halved: Some(2),
                mids_out: true
            }
        );
        assert_eq!((e.held(), e.exit()), (56, 58));
        assert_eq!(
            [0, 15, 16, 47, 48, 51, 52, 57, 58, 64].map(|x| e.plays(x)),
            [0, 15, 0, 15, 0, 3, 0, 1, 2, 8]
        );
    }

    /// **The voice waits for the blend to end**: a song sung from beat 20
    /// over its drums is looped before that until the 64 beats of the blend
    /// are over, though its waveform is not full until 64; one sung from its
    /// first beat has its mids out until the blend's last two beats.
    #[test]
    fn the_voice_waits_for_the_blend_to_end() {
        let sung = |from_ms, to_ms| {
            let t = sounding(&[(DRUMS, 64)]);
            let sound = t.sound.clone().sung(&[(from_ms, to_ms)], &t.grid);
            Profile { sound, ..t }
        };
        let e = opening(&sung(9_375, 20_000), 64, 0.5);
        assert_eq!((e.at, e.beats, e.passes, e.mids_out), (0, 16, 3, false));
        assert!(e.held() + 20 >= 64);
        let e = opening(&sung(0, 20_000), 64, 0.5);
        assert_eq!((e.at, e.beats, e.passes, e.mids_out), (0, 16, 3, true));
        assert_eq!((e.halved, e.exit()), (Some(3), 62));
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
                let exit = e.exit();
                assert!(exit < len, "{}: held past {len} beats: {e:?}", s.song);
                let heard =
                    (0..len - 2).find(|&x| !(e.mids_out && x < exit) && t.sound.sings(e.plays(x)));
                assert_eq!(heard, None, "{} into {len} beats: {e:?}", s.song);
                let round = e
                    .halved
                    .unwrap_or(if e.beats < LONG { e.passes } else { 0 });
                assert!(round <= REPEATS, "{} into {len} beats: {e:?}", s.song);
            }
        }
        assert!(sung > 380, "{sung}");
    }

    /// **A song is not held on its opening while there is a way in past it**:
    /// four minutes of beats that arrive at once are entered so that the blend
    /// is over a sixth of the way in; sung all through, from the start.
    #[test]
    fn a_song_is_entered_a_little_way_in() {
        let mut t = sounding(&[(DRUMS, 8)]);
        t.sound = Sound::from_beats(std::iter::repeat_n(FULL, 512).collect());
        t.duration_ms = 240_000;
        assert_eq!(opening(&t, 64, PEAK).at, 0);
        let e = entry(&t, 64, PEAK);
        assert_eq!((e.at, e.plays(64) >= 512 / 6), (48, true), "{e:?}");
        let sung = t.sound.clone().sung(&[(0, 240_000)], &t.grid);
        t.sound = sung;
        assert_eq!(entry(&t, 64, PEAK).at, 0);
    }

    /// **One bar when more are not clean**: a full beat a bar past a point
    /// loops the bar before it.
    #[test]
    fn one_bar_when_more_are_not_clean() {
        let t = sounding(&[(DRUMS, 10), (FULL, 1), (DRUMS, 53)]);
        let e = opening(&t, 32, PEAK);
        assert_eq!((e.at, e.beats, e.mids_out), (48, 16, false));
        let e = opening(&t, 32, 0.5);
        assert_eq!((e.at, e.beats, e.mids_out), (0, 8, false));
        let t = sounding(&[(FULL, 3), (DRUMS, 17), (FULL, 1), (DRUMS, 43)]);
        let e = opening(&t, 32, 0.5);
        assert_eq!((e.at, e.beats, e.mids_out), (16, 4, false), "{e:?}");
    }

    /// **At the peak the energy comes straight in**: a long bare opening with
    /// a pad early in it is passed over for the last clean bars before the
    /// song is loud; warming up it is all played, and a voice is never
    /// skipped.
    #[test]
    fn a_bare_opening_is_passed_over_at_the_peak() {
        const BARE: BeatSound = BeatSound {
            low: 40,
            mid: 15,
            high: 25,
            held: 8,
        };
        const PAD: BeatSound = BeatSound {
            low: 20,
            mid: 45,
            high: 10,
            held: 45,
        };
        let mut t = track(
            "t",
            128.0,
            "8A",
            0.9,
            512,
            &[(PhraseKind::Intro, 0, 192), (PhraseKind::Chorus, 192, 512)],
        );
        let mut beats = vec![BARE; 32];
        beats.resize(64, PAD);
        beats.resize(192, BARE);
        beats.resize(512, FULL);
        t.sound = Sound::from_beats(beats);
        // Warming up, eight bars of it alone after the blend: from 192 - 64.
        assert_eq!(entry(&t, 32, 0.5).at, 128);
        assert_eq!(entry(&t, 128, 0.5).at, 64, "the pad is not clean");
        assert_eq!(entry(&t, 32, PEAK).at, 176);
        let ms = |b: u32| (f64::from(b) * t.grid.ms_per_beat() + t.grid.first_beat_ms) as u32;
        t.sound = t.sound.clone().sung(&[(ms(100), ms(120))], &t.grid);
        assert!(entry(&t, 32, PEAK).at < 100);
    }

    /// **No clean point turns the mids out**: full all the way to the arrival
    /// but for single beats, the last phrase before it is looped four bars
    /// with its mids out.
    #[test]
    fn no_clean_point_turns_the_mids_out() {
        let mut runs = Vec::new();
        for _ in 0..16 {
            runs.extend([(FULL, 3), (DRUMS, 1)]);
        }
        let t = sounding(&runs);
        assert_eq!(
            entry(&t, 32, 0.5),
            Entry {
                at: 32,
                beats: 16,
                passes: 1,
                halved: None,
                mids_out: true
            }
        );
    }
}
