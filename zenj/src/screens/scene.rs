//! When each screen's scene changes and to what (§8): on the music's own
//! section boundaries, and within a long section on its bars, the oftener the
//! harder it hits. A chorus that hits is cut to on its beat; a breakdown is
//! faded into over bars. A gentle song's scenes stay up through several of
//! its sections and fade slowly, its choruses too. A track keeps its scenes: its second chorus comes
//! back to what its first showed, so the scenes are the song's as its
//! sections are. No other track of the hours around shows them.
//!
//! Pure but for the draw it is given: the music's moment in, a change out. The
//! caller reads the moment early by the screen's own lag and by how long a
//! scene takes to load, so the change lands when the room hears it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::catalogue::Scene;
use super::choose::choose;
use crate::music::{PhraseKind, TrackId};
use crate::visual::moment::Moment;

/// How many of the scenes shown last are not another track's yet.
const REMEMBERED: usize = 400;
/// The least beats a scene is up, but where a chorus begins.
const LEAST: f64 = 8.0;
/// The least beats up where a chorus begins: a loop let go on it, a deck
/// thrown in.
const LEAST_TO_CHORUS: f64 = 2.0;
/// The same two of a track with no drive: 40 seconds at 95 BPM, and half that
/// into a chorus.
const LEAST_GENTLE: f64 = 64.0;
const LEAST_GENTLE_TO_CHORUS: f64 = 32.0;
/// The drive under which nothing is cut to and every fade is a slow one.
const GENTLE: f32 = 0.5;

/// The least beats a scene is up before `m` may change it, a chorus beginning
/// or not.
fn least(m: &Moment, to_chorus: bool) -> f64 {
    let (gentle, driving) = match to_chorus {
        true => (LEAST_GENTLE_TO_CHORUS, LEAST_TO_CHORUS),
        false => (LEAST_GENTLE, LEAST),
    };
    gentle + (driving - gentle) * f64::from(m.drive)
}

/// How many beats a scene is held in a section shown this hard
/// ([`Moment::shown`]): two scenes to a phrase of 32 at a high point, one to
/// two phrases everywhere else.
pub fn held(strength: f32) -> f64 {
    match strength {
        s if s >= 0.7 => 16.0,
        s if s >= 0.3 => 32.0,
        _ => 64.0,
    }
}

/// Where in a track a scene belongs: the section, and which of its scenes.
#[derive(Debug, Clone, PartialEq)]
struct Slot {
    track: Option<TrackId>,
    section: usize,
    nth: u32,
}

/// The slot `m` is in. A section's last scene is up until its end when fewer
/// than [`LEAST`] beats would be left for another.
fn slot(m: &Moment) -> Slot {
    let held = held(m.shown());
    let last = ((m.into + m.left - LEAST) / held).floor().max(0.0);
    Slot {
        track: m.track.clone(),
        section: m.section,
        nth: (m.into / held).floor().min(last) as u32,
    }
}

/// How one scene gives way to the next.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum How {
    /// At once.
    Cut,
    /// Over this many beats.
    Fade(f64),
}

/// How a scene comes in where `m` begins, `within` its section or with it.
fn how(m: &Moment, within: bool) -> How {
    if m.drive < GENTLE {
        return How::Fade(if m.strength >= 0.45 { 8.0 } else { 16.0 });
    }
    match (m.kind, m.strength) {
        (PhraseKind::Chorus, s) if s >= 0.6 && !within => How::Cut,
        (_, s) if s >= 0.7 => How::Fade(1.0),
        (PhraseKind::Up, _) => How::Fade(2.0),
        (_, s) if s >= 0.45 => How::Fade(4.0),
        _ => How::Fade(8.0),
    }
}

/// One screen's scenes.
#[derive(Debug, Clone)]
pub struct Scenes {
    /// Which screen, so no two draw the same.
    screen: usize,
    at: Option<usize>,
    slot: Option<Slot>,
    /// When it last changed, in seconds.
    changed: f64,
    /// The sections of one kind running on, and how many scenes they have
    /// had: what a scene of the track is remembered by.
    run: Option<(PhraseKind, u32)>,
    /// The track's scenes, by the run, whether they are its high point's, and
    /// the place in it they are for.
    own: BTreeMap<(u8, bool, u32), usize>,
    shown: VecDeque<usize>,
    /// Those that would not load.
    bad: BTreeSet<usize>,
}

impl Scenes {
    pub fn new(screen: usize) -> Scenes {
        Scenes {
            screen,
            at: None,
            slot: None,
            changed: f64::NEG_INFINITY,
            run: None,
            own: BTreeMap::new(),
            shown: VecDeque::new(),
            bad: BTreeSet::new(),
        }
    }

    /// The scene up now.
    pub fn current(&self) -> Option<usize> {
        self.at
    }

    /// The change `m` calls for at `now` seconds, `beat_s` a beat, if it calls
    /// for one: how; the scene is then [`Scenes::current`].
    pub fn at(&mut self, scenes: &[Scene], m: &Moment, now: f64, beat_s: f64) -> Option<How> {
        let slot = slot(m);
        if self.slot.as_ref() == Some(&slot) {
            return None;
        }
        let was = self.slot.replace(slot.clone());
        let new_track = was.as_ref().is_none_or(|w| w.track != slot.track);
        let within = !new_track && was.is_some_and(|w| w.section == slot.section);
        let to_chorus = m.kind == PhraseKind::Chorus && self.run.is_none_or(|r| r.0 != m.kind);
        let least = least(m, to_chorus);
        if new_track {
            self.own.clear();
        }
        self.run = Some(match self.run {
            Some((kind, n)) if kind == m.kind && !new_track => (kind, n + 1),
            _ => (m.kind, 0),
        });
        // A little under, for a beat is only as exact as its tempo.
        if now - self.changed < (least - 0.5) * beat_s {
            return None;
        }
        self.pick(scenes, m)?;
        self.changed = now;
        Some(how(m, within))
    }

    /// The scene that would not load passed over for another for `m`.
    pub fn failed(&mut self, scenes: &[Scene], m: &Moment) -> Option<usize> {
        let bad = self.at?;
        self.bad.insert(bad);
        self.own.retain(|_, i| *i != bad);
        self.pick(scenes, m)
    }

    /// What a change at `m` would show, without changing: what is read ahead.
    pub fn next(&self, scenes: &[Scene], m: &Moment, now: f64, beat_s: f64) -> Option<usize> {
        let mut then = self.clone();
        then.at(scenes, m, now, beat_s)?;
        then.at
    }

    /// The scene for `m`: the track's own for this place in a run of this
    /// kind, else one drawn that has not been up of late.
    fn pick(&mut self, scenes: &[Scene], m: &Moment) -> Option<usize> {
        let (kind, n) = self.run.unwrap_or((m.kind, 0));
        let place = (kind as u8, m.fierce(), n);
        let i = match self.own.get(&place).filter(|i| Some(**i) != self.at) {
            Some(i) => *i,
            None => {
                let track = m.track.as_ref().map_or("", TrackId::as_str);
                let seed = format!("{}/{track}/{kind:?}/{n}", self.screen);
                let mut not = self.bad.clone();
                not.extend(self.shown.iter());
                // A library smaller than what is remembered shows the oldest
                // again.
                for old in &self.shown {
                    if not.len() < scenes.len() {
                        break;
                    }
                    if !self.bad.contains(old) && Some(*old) != self.at {
                        not.remove(old);
                    }
                }
                choose(scenes, m, &seed, &not)?
            }
        };
        self.own.insert(place, i);
        self.shown.retain(|s| *s != i);
        self.shown.push_back(i);
        if self.shown.len() > REMEMBERED {
            self.shown.pop_front();
        }
        self.at = Some(i);
        Some(i)
    }
}

/// The next beat at which `m`, read at `beat`, may call for a change: its
/// section's end or its next scene's place, whichever is sooner; none when
/// neither is known.
pub fn next_change(m: &Moment, beat: f64) -> Option<f64> {
    let held = held(m.shown());
    let nth = ((m.into / held).floor() + 1.0) * held - m.into;
    let left = if m.left - nth >= LEAST { nth } else { m.left };
    (left.is_finite() && left > 0.0).then_some(beat + left)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;
    use crate::screens::look::Look;
    use crate::visual::moment::{moment, Feel};
    use crate::visual::playing::Playing;

    /// Half a second a beat.
    const BEAT_S: f64 = 0.5;

    fn library(n: usize) -> Vec<Scene> {
        (0..n)
            .map(|i| Scene {
                path: format!("{i}.milk").into(),
                family: "Dancer".into(),
                look: Look::default(),
                figure: false,
                lively: i as f32 / n as f32,
            })
            .collect()
    }

    /// Intro 0, up 32, chorus 64, its high point, down 128, chorus 160, outro
    /// 224 to 256.
    fn track(id: &str) -> Playing {
        of_energy(id, 1.0)
    }

    fn of_energy(id: &str, energy: f32) -> Playing {
        let p = club(id, 120.0, "8A", energy);
        Playing {
            track: p.id.clone(),
            sound: p.sound.clone(),
            feel: Feel::of(&p),
        }
    }

    /// The changes over `track` from beat 0, a look every quarter beat from
    /// `from` seconds: the beat, how, and the scene.
    fn played(s: &mut Scenes, lib: &[Scene], t: &Playing, from: f64) -> Vec<(f64, How, usize)> {
        (0..256 * 4)
            .map(|k| f64::from(k) / 4.0)
            .filter_map(|b| {
                let how = s.at(lib, &moment(Some(t), b), from + b * BEAT_S, BEAT_S)?;
                Some((b, how, s.current().unwrap()))
            })
            .collect()
    }

    /// **The scenes change where the song does**: on each of its sections, a
    /// chorus cut to on its first beat, the song's high point changed every
    /// four bars and everything else held for eight or more, a breakdown faded
    /// into.
    #[test]
    fn the_scenes_change_where_the_song_does() {
        let lib = library(1000);
        let all = played(&mut Scenes::new(0), &lib, &track("a"), 0.0);
        let when: Vec<(f64, How)> = all.iter().map(|c| (c.0, c.1)).collect();
        assert_eq!(
            when,
            [
                (0.0, How::Fade(8.0)),
                (32.0, How::Fade(1.0)),
                (64.0, How::Cut),
                (80.0, How::Fade(1.0)),
                (96.0, How::Fade(1.0)),
                (112.0, How::Fade(1.0)),
                (128.0, How::Fade(8.0)),
                (160.0, How::Cut),
                (192.0, How::Fade(1.0)),
                (224.0, How::Fade(8.0)),
            ]
        );
    }

    /// **A gentle song's scenes stay up**: 32 beats at the least into a
    /// chorus and 64 into anything else, each faded into slowly and none cut
    /// to, and none of them fierce.
    #[test]
    fn a_gentle_songs_scenes_stay_up() {
        let lib = library(1000);
        let all = played(&mut Scenes::new(0), &lib, &of_energy("a", 0.4), 0.0);
        let when: Vec<(f64, How)> = all.iter().map(|c| (c.0, c.1)).collect();
        assert_eq!(
            when,
            [
                (0.0, How::Fade(16.0)),
                (64.0, How::Fade(8.0)),
                (128.0, How::Fade(16.0)),
                (160.0, How::Fade(8.0)),
                (224.0, How::Fade(16.0)),
            ]
        );
        assert!(all.iter().all(|c| lib[c.2].lively < 0.5));
    }

    /// **The second chorus comes back to the first's scenes**, but not to a
    /// high point's, which are its own; nothing else is shown twice, and
    /// another track shows none of them.
    #[test]
    fn a_track_keeps_its_scenes() {
        let lib = library(1000);
        let mut s = Scenes::new(0);
        let a = played(&mut s, &lib, &of_energy("a", 0.65), 0.0);
        let of = |v: &[(f64, How, usize)], from: f64, to: f64| -> Vec<usize> {
            let there = v.iter().filter(|c| (from..to).contains(&c.0));
            there.map(|c| c.2).collect()
        };
        assert_eq!(of(&a, 64.0, 128.0), of(&a, 160.0, 224.0));
        let unlike: BTreeSet<usize> = a.iter().map(|c| c.2).collect();
        assert_eq!(unlike.len(), 6, "eight changes, two of them back");
        let b = played(&mut s, &lib, &track("b"), 200.0);
        assert!(b.iter().all(|c| !unlike.contains(&c.2)));
        let high: BTreeSet<usize> = of(&b, 64.0, 128.0).into_iter().collect();
        assert!(of(&b, 160.0, 224.0).iter().all(|i| !high.contains(i)));
        let other = played(&mut Scenes::new(1), &lib, &of_energy("a", 0.65), 0.0);
        assert_ne!(of(&a, 0.0, 256.0), of(&other, 0.0, 256.0), "another screen");
    }

    /// **What is read ahead is what then comes**, at the beat it was said for.
    #[test]
    fn the_next_scene_is_known_before_it_comes() {
        let (lib, t) = (library(1000), track("a"));
        let mut s = Scenes::new(0);
        let mut b = 0.0;
        let mut changes = 0;
        while s
            .at(&lib, &moment(Some(&t), b), b * BEAT_S, BEAT_S)
            .is_some()
        {
            changes += 1;
            let Some(then) = next_change(&moment(Some(&t), b), b) else {
                break;
            };
            let m = moment(Some(&t), then);
            let ahead = s.next(&lib, &m, then * BEAT_S, BEAT_S);
            let mut real = s.clone();
            real.at(&lib, &m, then * BEAT_S, BEAT_S);
            assert_eq!(ahead, (then < 256.0).then_some(real.current()).flatten());
            b = then;
        }
        assert_eq!(changes, 10);
    }

    /// **A deck jumping about does not flicker the screen**: a scene is up for
    /// two bars at least, but where a chorus comes in.
    #[test]
    fn a_scene_is_up_a_while() {
        let (lib, t) = (library(1000), track("a"));
        let mut s = Scenes::new(0);
        let mut at = |beat: f64, now: f64| s.at(&lib, &moment(Some(&t), beat), now, BEAT_S);
        assert!(at(30.0, 0.0).is_some());
        assert_eq!(at(33.0, 1.5), None, "three beats on");
        assert_eq!(at(64.0, 2.0), Some(How::Cut), "a chorus, four beats on");
        assert_eq!(at(130.0, 3.0), None);
        assert_eq!(at(140.0, 60.0), None, "its place passed, the scene stays");
    }

    /// **One that would not load is passed over and never drawn again**, and
    /// a library smaller than what is remembered still changes.
    #[test]
    fn a_scene_that_fails_is_passed_over() {
        let (lib, t) = (library(3), track("a"));
        let mut s = Scenes::new(0);
        let m = moment(Some(&t), 0.0);
        s.at(&lib, &m, 0.0, BEAT_S);
        let bad = s.current().unwrap();
        assert_ne!(s.failed(&lib, &m), Some(bad));
        let mut last = s.current();
        for (b, _, i) in played(&mut s, &lib, &t, 100.0) {
            assert_ne!(i, bad, "at {b}");
            assert_ne!(Some(i), last, "at {b}");
            last = Some(i);
        }
        assert_eq!(Scenes::new(0).at(&[], &m, 0.0, BEAT_S), None);
    }
}
