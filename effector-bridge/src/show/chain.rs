//! How a track's looks are chained (`docs/house_lights.md` §6.9): which of
//! its drops is the big one, and what each look hands on with.
//!
//! - **One drop is the biggest.** The first is held back so that it can be:
//!   it comes in on a cut, in colour. The biggest is struck white, bursts
//!   across the house for a bar and plays the looks kept for it, for sixteen
//!   bars, before the track's other drop looks take over.
//! - **A look says it is ending.** Its last bar is a fill, and the bar's last
//!   beat is dark, so the next look lands on black.
//! - **Every look goes the other way from the one before it.**
//! - R&B has none of this: a slow song is not struck.

use super::library::{Genre, Section};

/// How many beats of something else a drop may be broken by and still be the
/// same one: a voice over eight bars of it is not a breakdown.
const BROKEN: f64 = 32.0;
/// How near the hardest drop another is and is as hard.
const AS_HARD: f32 = 0.05;
/// How many beats the biggest drop plays the looks kept for it.
pub const PEAK: f64 = 64.0;
/// A bar: how long an impact or a fill is.
pub const BAR: f64 = 4.0;

/// A section, as far as the chain is concerned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Link {
    pub kind: Section,
    pub beat: f64,
    pub beats: f64,
    pub energy: f32,
}

/// Where in a drop a section is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    /// How many beats of the drop came before it; 0 for the drop's first.
    pub into: f64,
    /// Whether the drop is the track's biggest.
    pub peak: bool,
}

/// Whether music of `genre` is struck at all.
pub fn struck(genre: Option<Genre>) -> bool {
    genre != Some(Genre::Rnb)
}

fn is_drop(kind: Section) -> bool {
    matches!(kind, Section::Drop | Section::Dark)
}

/// Where each of `links`, in order, is in a drop; `None` for one that is in
/// none. Of a track with more than one drop the first is the biggest only
/// when it is hardest by a margin, and of the rest as hard as each other the
/// earliest is: a track mixed out early has still had it.
pub fn drops(links: &[Link]) -> Vec<Option<Place>> {
    // Each drop: its first beat, where it has got to, and how hard it hits.
    let mut runs: Vec<(f64, f64, f32)> = Vec::new();
    let mut of: Vec<Option<usize>> = Vec::new();
    for l in links {
        if !is_drop(l.kind) {
            of.push(None);
            continue;
        }
        let end = l.beat + l.beats;
        match runs.last_mut() {
            Some((_, to, hard)) if l.beat - *to < BROKEN => {
                *to = end;
                *hard = hard.max(l.energy);
            }
            _ => runs.push((l.beat, end, l.energy)),
        }
        of.push(Some(runs.len() - 1));
    }
    let hardest = runs.iter().map(|r| r.2).fold(0.0, f32::max);
    let as_hard = |r: &(f64, f64, f32)| r.2 >= hardest - AS_HARD;
    let peak = runs
        .iter()
        .skip(1)
        .position(as_hard)
        .map_or(0, |later| later + 1);
    links
        .iter()
        .zip(of)
        .map(|(l, run)| {
            run.map(|n| Place {
                into: l.beat - runs[n].0,
                peak: n == peak,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(kind: Section, beat: f64, energy: f32) -> Link {
        Link {
            kind,
            beat,
            beats: 64.0,
            energy,
        }
    }

    fn places(links: &[Link]) -> Vec<Option<(f64, bool)>> {
        drops(links)
            .into_iter()
            .map(|p| p.map(|p| (p.into, p.peak)))
            .collect()
    }

    /// **The second drop is the big one**, the first held back for it, and a
    /// third as hard no bigger.
    #[test]
    fn the_second_drop_is_the_big_one() {
        let track = [
            link(Section::Intro, 0.0, 0.3),
            link(Section::Drop, 64.0, 0.9),
            link(Section::Breakdown, 128.0, 0.2),
            link(Section::Drop, 192.0, 0.88),
            link(Section::Breakdown, 256.0, 0.2),
            link(Section::Drop, 320.0, 0.9),
        ];
        assert_eq!(
            places(&track),
            [
                None,
                Some((0.0, false)),
                None,
                Some((0.0, true)),
                None,
                Some((0.0, false))
            ]
        );
    }

    /// **A first drop harder than every other is the big one, and so is an
    /// only one.**
    #[test]
    fn the_hardest_drop_is_the_big_one() {
        let first = [
            link(Section::Drop, 0.0, 1.0),
            link(Section::Breakdown, 64.0, 0.2),
            link(Section::Drop, 128.0, 0.7),
        ];
        assert_eq!(places(&first)[0], Some((0.0, true)));
        assert_eq!(places(&first)[2], Some((0.0, false)));
        assert_eq!(places(&first[..1]), [Some((0.0, true))]);
    }

    /// **A voice over eight bars of a drop does not end it.**
    #[test]
    fn a_voice_does_not_end_a_drop() {
        let short = |kind, beat| Link {
            beats: 16.0,
            ..link(kind, beat, 0.9)
        };
        let track = [
            short(Section::Drop, 0.0),
            short(Section::Vocal, 16.0),
            short(Section::Dark, 32.0),
        ];
        assert_eq!(
            places(&track),
            [Some((0.0, true)), None, Some((32.0, true))]
        );
    }
}
