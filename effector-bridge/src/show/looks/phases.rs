//! A song broken down (`docs/house_lights.md` §6.9): its phrase map's
//! sections, cut fine for what is heard in them, gathered into the phases a
//! room is lit by — few, long, and each one thing.
//!
//! - **What rekordbox calls `Up` is most of a song that is not its chorus.**
//!   Only the last sixteen bars or so of it before something loud are a
//!   build; the rest is what it sounds like: a voice over the beat, the beat
//!   alone, or no beat at all.
//! - A phase shorter than eight bars is part of the one beside it, unless it
//!   is a build, the way in or out, or the bare moment before something loud.
//! - The biggest drop is found among those the song comes up to
//!   ([`super::super::chain`]).

use crate::show::arrange::SectionMap;
use crate::show::chain::biggest;
use crate::show::library::Section;

/// The shortest a phase is, in beats.
const SHORTEST: f64 = 32.0;
/// The shortest a way in or out is, and a bare moment that leads into
/// something loud.
const MOMENT: f64 = 8.0;
/// The longest a phase on the way to something loud is, in beats.
const LIFT: f64 = 64.0;
/// How much more of one phrase a build takes in rather than cut it, of its
/// longest.
const OVER: f64 = 1.5;
/// The share of the track's fullest bass that is a beat still going.
const BEAT: f32 = 0.35;
/// The share of the song's hardest section a quiet one has to be going at to
/// move.
const GOING: f32 = 0.7;
/// The shortest a drop is that the song comes up to, in beats.
const LANDS: f64 = 16.0;

/// What a phase of a song is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// The way in.
    Open,
    /// Quiet, with a beat.
    Calm,
    /// Going along, sung.
    Verse,
    /// Going along, the beat alone.
    Groove,
    /// No beat under it.
    Bare,
    /// The rise into something loud.
    Build,
    /// Loud and sung.
    Chorus,
    /// Loud, the beat alone.
    Drop,
    /// The way out.
    Close,
}

impl Phase {
    pub fn is_loud(self) -> bool {
        matches!(self, Phase::Chorus | Phase::Drop)
    }

    pub fn name(self) -> &'static str {
        match self {
            Phase::Open => "opening",
            Phase::Calm => "calm",
            Phase::Verse => "verse",
            Phase::Groove => "groove",
            Phase::Bare => "no beat",
            Phase::Build => "build",
            Phase::Chorus => "chorus",
            Phase::Drop => "drop",
            Phase::Close => "ending",
        }
    }
}

/// One phase of a song.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Part {
    pub phase: Phase,
    pub beat: f64,
    pub beats: f64,
    /// How hard it hits, `0..=1`.
    pub energy: f32,
    /// How much goes on over its beat, `0..=1`, when that is known.
    pub busy: Option<f32>,
    /// How many of its last beats are near silent.
    pub hush: f64,
    /// How many of its beats are bass with nothing bright over it.
    pub dark: f64,
    /// Whether it is the song's biggest drop.
    pub peak: bool,
}

impl Part {
    pub fn end(&self) -> f64 {
        self.beat + self.beats
    }

    /// `self` and `next`, which follows it, as one of `phase`.
    fn with(&self, next: &Part, phase: Phase) -> Part {
        let whole = (self.beats + next.beats) as f32;
        let mean = |a: f32, b: f32| (a * self.beats as f32 + b * next.beats as f32) / whole;
        Part {
            phase,
            beat: self.beat,
            beats: self.beats + next.beats,
            energy: mean(self.energy, next.energy),
            busy: match (self.busy, next.busy) {
                (Some(a), Some(b)) => Some(mean(a, b)),
                (a, b) => a.or(b),
            },
            hush: next.hush,
            dark: self.dark + next.dark,
            peak: false,
        }
    }
}

/// What `s` of `kind` is, going as hard as `going` says: a rise by what it
/// sounds like.
fn phase(kind: Section, s: &SectionMap, going: bool) -> Phase {
    let sung = s.sung.is_some_and(|sung| sung >= 0.5);
    let along = match (going, sung) {
        (false, _) => Phase::Calm,
        (true, true) => Phase::Verse,
        (true, false) => Phase::Groove,
    };
    match kind {
        Section::Intro | Section::Ambient => Phase::Open,
        Section::Outro => Phase::Close,
        Section::Acapella | Section::Still => Phase::Bare,
        Section::Build if s.bass.is_some_and(|bass| bass < BEAT) => Phase::Bare,
        Section::Build => along,
        Section::Chorus => Phase::Chorus,
        Section::Drop | Section::Dark | Section::Peak | Section::Impact => Phase::Drop,
        Section::Verse
        | Section::Vocal
        | Section::Bridge
        | Section::Pre
        | Section::Breakdown
        | Section::Fill => along,
    }
}

/// Neighbours of one phase as one part.
fn joined(parts: Vec<Part>) -> Vec<Part> {
    let mut out: Vec<Part> = Vec::new();
    for p in parts {
        match out.last_mut() {
            Some(last) if last.phase == p.phase => *last = last.with(&p, p.phase),
            _ => out.push(p),
        }
    }
    out
}

/// Whether what follows part `i`, past any build and the lift into it, is
/// loud.
pub fn leads_up(parts: &[Part], i: usize) -> bool {
    let lift = |p: &Part| {
        p.phase == Phase::Build
            || (!p.phase.is_loud() && p.phase != Phase::Close && p.beats <= LIFT)
    };
    let on = &parts[i + 1..];
    let past = on.iter().position(|p| p.phase.is_loud());
    past.is_some_and(|n| n <= 2 && on[..n].iter().all(lift))
}

/// `parts` with the last of the rises before each loud one a build: whole
/// phrases of them, up to `longest`, or the end of a longer one. `rises` says
/// which parts are.
fn built(parts: Vec<Part>, rises: &[bool], longest: f64) -> Vec<Part> {
    let mut parts = parts;
    let mut cut: Vec<(usize, f64)> = Vec::new();
    for loud in 1..parts.len() {
        if !parts[loud].phase.is_loud() {
            continue;
        }
        let mut length = 0.0;
        for i in (0..loud).rev() {
            let long = parts[i].beats;
            if !rises[i] || longest <= 0.0 || (length > 0.0 && length + long > longest) {
                break;
            }
            if long > OVER * longest {
                cut.push((i, long - longest));
                break;
            }
            parts[i].phase = Phase::Build;
            length += long;
        }
    }
    for (i, before) in cut.into_iter().rev() {
        let whole = parts[i];
        parts[i] = Part {
            beats: before,
            hush: 0.0,
            ..whole
        };
        parts.insert(
            i + 1,
            Part {
                phase: Phase::Build,
                beat: whole.beat + before,
                beats: longest,
                ..whole
            },
        );
    }
    joined(parts)
}

/// `parts` with every build that nothing loud follows a groove.
fn risen(parts: Vec<Part>) -> Vec<Part> {
    let falls = |i: usize| !parts.get(i + 1).is_some_and(|n| n.phase.is_loud());
    let of = |(i, p): (usize, &Part)| match p.phase == Phase::Build && falls(i) {
        true => Part {
            phase: Phase::Groove,
            ..*p
        },
        false => *p,
    };
    joined(parts.iter().enumerate().map(of).collect())
}

/// Whether part `i` stands however short it is.
fn stands(parts: &[Part], i: usize) -> bool {
    let p = &parts[i];
    p.beats >= SHORTEST
        || p.phase == Phase::Build
        || (matches!(p.phase, Phase::Open | Phase::Close) && p.beats >= MOMENT)
        || (p.phase == Phase::Bare && p.beats >= MOMENT && leads_up(parts, i))
}

/// The short parts gone into their neighbours, the shortest first: into one
/// as loud, the one before over the one after, and never into a build while
/// there is another.
fn gathered(mut parts: Vec<Part>) -> Vec<Part> {
    loop {
        let short = (0..parts.len())
            .filter(|&i| !stands(&parts, i))
            .min_by(|&a, &b| parts[a].beats.total_cmp(&parts[b].beats));
        let Some(i) = short else { return parts };
        let p = parts[i];
        let rank = |n: &Part| match n.phase {
            Phase::Build => 0,
            phase if phase.is_loud() == p.phase.is_loud() => 2,
            _ => 1,
        };
        let before = i.checked_sub(1).map(|b| (rank(&parts[b]), b));
        let after = parts.get(i + 1).map(|n| (rank(n), i));
        let (first, into) = match (before, after) {
            (Some((b, at)), Some((a, _))) if b >= a => (at, parts[at].phase),
            (_, Some((_, at))) => (at, parts[at + 1].phase),
            (Some((_, at)), None) => (at, parts[at].phase),
            (None, None) => return parts,
        };
        let one = parts[first].with(&parts[first + 1], into);
        parts.splice(first..first + 2, [one]);
        parts = joined(parts);
    }
}

/// `sections`, in order, each with its kind, as the phases of a song whose
/// builds are `longest` beats at most; its biggest drop marked where it has
/// any ([`crate::show::chain::rise`]).
pub fn phases(sections: &[(Section, SectionMap)], longest: f64) -> Vec<Part> {
    let energy = |(kind, s): &(Section, SectionMap)| s.energy.unwrap_or(kind.energy());
    let hardest = sections.iter().map(energy).fold(0.0, f32::max);
    let parts = sections
        .iter()
        .enumerate()
        .map(|(i, of)| {
            let (kind, s) = of;
            let next = sections.get(i + 1).map(|(_, n)| n.beat - s.beat);
            let beats = s.beats.or(next).unwrap_or(64.0).max(1.0);
            Part {
                phase: phase(*kind, s, energy(of) >= GOING * hardest),
                beat: s.beat,
                beats,
                energy: energy(of).clamp(0.0, 1.0),
                busy: s.busy,
                hush: s.hush.unwrap_or(0.0).min(beats),
                dark: if *kind == Section::Dark { beats } else { 0.0 },
                peak: false,
            }
        })
        .collect();
    let rises: Vec<bool> = sections.iter().map(|(k, _)| *k == Section::Build).collect();
    let mut parts = gathered(risen(gathered(built(parts, &rises, longest))));
    let lands = |i: usize| {
        let p = &parts[i];
        i > 0 && p.phase == Phase::Drop && p.beats >= LANDS && !parts[i - 1].phase.is_loud()
    };
    let drops: Vec<usize> = (0..parts.len())
        .filter(|&i| longest > 0.0 && lands(i))
        .collect();
    let hard: Vec<f32> = drops.iter().map(|&i| parts[i].energy).collect();
    if let Some(n) = biggest(&hard) {
        parts[drops[n]].peak = true;
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sections one after another, each its kind and its length in bars.
    fn song(of: &[(Section, f64)]) -> Vec<(Section, SectionMap)> {
        let mut beat = 0.0;
        of.iter()
            .map(|&(kind, bars)| {
                let s = SectionMap {
                    beat,
                    beats: Some(bars * 4.0),
                    ..SectionMap::default()
                };
                beat += bars * 4.0;
                (kind, s)
            })
            .collect()
    }

    fn of(sections: &[(Section, f64)]) -> Vec<(Phase, f64, bool)> {
        phases(&song(sections), 64.0)
            .iter()
            .map(|p| (p.phase, p.beats / 4.0, p.peak))
            .collect()
    }

    /// **A song is a few long phases**, its second drop the big one.
    #[test]
    fn a_song_is_a_few_long_phases() {
        use Section::*;
        let track = [
            (Intro, 16.0),
            (Build, 8.0),
            (Drop, 16.0),
            (Still, 8.0),
            (Acapella, 8.0),
            (Build, 8.0),
            (Drop, 16.0),
            (Dark, 16.0),
            (Outro, 16.0),
        ];
        assert_eq!(
            of(&track),
            [
                (Phase::Open, 16.0, false),
                (Phase::Build, 8.0, false),
                (Phase::Drop, 16.0, false),
                (Phase::Bare, 16.0, false),
                (Phase::Build, 8.0, false),
                (Phase::Drop, 32.0, true),
                (Phase::Close, 16.0, false),
            ]
        );
    }

    /// **What is short is part of what is beside it**: four bars of voice in
    /// a drop do not end it, but two bare bars before a drop stand.
    #[test]
    fn a_short_section_is_no_phase() {
        use Section::*;
        let track = [
            (Verse, 16.0),
            (Still, 2.0),
            (Drop, 8.0),
            (Vocal, 4.0),
            (Drop, 8.0),
        ];
        assert_eq!(
            of(&track),
            [
                (Phase::Calm, 16.0, false),
                (Phase::Bare, 2.0, false),
                (Phase::Drop, 20.0, true)
            ]
        );
    }

    /// **A rise into nothing is no build**, and a long one builds for its
    /// last sixteen bars.
    #[test]
    fn a_rise_into_nothing_is_no_build() {
        use Section::*;
        let track = [
            (Intro, 16.0),
            (Build, 16.0),
            (Verse, 16.0),
            (Build, 40.0),
            (Drop, 16.0),
        ];
        assert_eq!(
            of(&track),
            [
                (Phase::Open, 16.0, false),
                (Phase::Groove, 16.0, false),
                (Phase::Calm, 16.0, false),
                (Phase::Groove, 24.0, false),
                (Phase::Build, 16.0, false),
                (Phase::Drop, 16.0, true),
            ]
        );
    }

    /// **A rise is what it sounds like until it is the build**: a voice, the
    /// beat, no beat, then the last two phrases of it.
    #[test]
    fn a_rise_is_what_it_sounds_like() {
        let mut up = song(&[(Section::Build, 8.0); 6]);
        for (i, (bass, sung)) in [(1.0, 0.8), (1.0, 0.0), (0.1, 0.0), (0.1, 0.9)]
            .iter()
            .enumerate()
        {
            (up[i].1.bass, up[i].1.sung) = (Some(*bass), Some(*sung));
        }
        let mut drop = song(&[(Section::Drop, 16.0)]).remove(0);
        drop.1.beat = 192.0;
        up.push(drop);
        let of: Vec<(Phase, f64)> = phases(&up, 64.0)
            .iter()
            .map(|p| (p.phase, p.beats / 4.0))
            .collect();
        assert_eq!(
            of,
            [
                (Phase::Verse, 8.0),
                (Phase::Groove, 8.0),
                (Phase::Bare, 16.0),
                (Phase::Build, 16.0),
                (Phase::Drop, 16.0)
            ]
        );
    }

    /// **A loop held is no drop landing**, and nor is one in a slow song.
    #[test]
    fn only_a_drop_come_up_to_is_struck() {
        assert_eq!(
            of(&[(Section::Drop, 1024.0)]),
            [(Phase::Drop, 1024.0, false)]
        );
        let slow = song(&[(Section::Verse, 16.0), (Section::Drop, 16.0)]);
        assert!(phases(&slow, 0.0).iter().all(|p| !p.peak));
    }
}
