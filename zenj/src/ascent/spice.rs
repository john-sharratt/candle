//! A change of colour (`docs/zenj.md` §5.2): a night that plays one kind of
//! music for long tires of it, so once the last few songs were all of one
//! [`Colour`] a song of another is wanted — a V-pop remix or an R&B floor
//! filler among the trance — and after it the night goes on where it was.
//!
//! Worked out from what has played and nothing else: how many songs in a row
//! were of one colour, and what the last change was, so the next is not the
//! same again. Such a song lies far from the night's place in the ranking,
//! so [`stands`] tells where the night is from what it plays off its walk.

use super::ranking::{Ranked, Ranking};
use super::songs::Flavour;

/// How many songs in a row of one colour make a change welcome.
pub const RUN: usize = 3;
/// The least a change drives a floor: under it a song empties one.
const DRIVES: f32 = 0.6;
/// What another change to the same colour as the last loses.
const SAME_AGAIN: f32 = 0.3;
/// How many ranks off the night's place a song of another colour is off its
/// walk.
const FAR: u32 = 20;

/// What kind of music a song is, as a dance floor hears it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colour {
    VPop,
    /// A slow song, which the calm hours take in turn ([`super::ballads`]).
    Ballad,
    Rnb,
    Pop,
    /// House, dance and trance.
    Club,
}

impl Colour {
    pub fn of(t: &Ranked) -> Colour {
        match (t.flavour, t.stage.as_str()) {
            (Some(Flavour::VPop), _) => Colour::VPop,
            (Some(Flavour::Ballad), _) => Colour::Ballad,
            (None, "r&b / soul" | "hip hop") => Colour::Rnb,
            (None, "pop / disco") => Colour::Pop,
            (None, _) => Colour::Club,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Colour::VPop => "V-pop",
            Colour::Ballad => "ballads",
            Colour::Rnb => "R&B and hip hop",
            Colour::Pop => "pop",
            Colour::Club => "club music",
        }
    }
}

/// How the night's colours have run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Spice {
    /// The colour of the last song.
    pub of: Colour,
    /// How many of the last songs in a row were of it.
    pub run: usize,
    /// The colour before the run; none when the night has had one only.
    pub before: Option<Colour>,
}

impl Spice {
    /// After `played`, ranks in the order they played; none before the first.
    pub fn after(r: &Ranking, played: &[u32]) -> Option<Spice> {
        let mut colours = played
            .iter()
            .rev()
            .filter_map(|x| r.get(*x))
            .map(Colour::of)
            .peekable();
        let of = *colours.peek()?;
        let mut run = 0;
        while colours.next_if_eq(&of).is_some() {
            run += 1;
        }
        Some(Spice {
            of,
            run,
            before: colours.next(),
        })
    }

    /// How welcome `t` is as a change, `0..=1`: more with every song the run
    /// has gone on. Club music is what the night walks through, never a
    /// change from it, and nor is a song that does not drive a floor, a
    /// ballad least of all.
    pub fn welcome(&self, t: &Ranked) -> f32 {
        let colour = Colour::of(t);
        let drives = t.energy.is_some_and(|e| e >= DRIVES);
        let never = matches!(colour, Colour::Club | Colour::Ballad);
        if self.run < RUN || colour == self.of || never || !drives {
            return 0.0;
        }
        let due = match self.run - RUN {
            0 => 0.6,
            1 => 0.8,
            _ => 1.0,
        };
        let again = self.before == Some(colour);
        due - if again { SAME_AGAIN } else { 0.0 }
    }
}

/// Where the night stands in the ranking after `played`: the last song's
/// rank, but for one of another colour far off the walk, which it goes on
/// past. Two such in a row are no change but the night gone elsewhere. A
/// ballad, ranked at the bottom, never says where the night is while anything
/// else does.
pub fn stands(r: &Ranking, played: &[u32]) -> Option<u32> {
    let mut at: Option<u32> = None;
    let mut strayed = false;
    for &x in played {
        if at.is_some() && r.get(x).is_some_and(Ranked::ballad) {
            continue;
        }
        let off = at.is_some_and(|a| {
            let colour = |rank| r.get(rank).map(Colour::of);
            x.abs_diff(a) > FAR && colour(x) != colour(a) && colour(x) != Some(Colour::Club)
        });
        if off && !strayed {
            strayed = true;
            continue;
        }
        (at, strayed) = (Some(x), false);
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::ranking::fixture::nye;

    fn rank(r: &Ranking, song: &str) -> u32 {
        (1..=r.len())
            .find(|x| r.get(*x).is_some_and(|t| t.song.contains(song)))
            .unwrap()
    }

    /// **A change is welcome after three songs of one colour, more with each
    /// that follows**, and less when it is the last change's again; club
    /// music is no change, nor is more of the same.
    #[test]
    fn a_change_is_welcome_after_a_run() {
        let r = nye();
        let (see_tinh, rihanna) = (rank(&r, "See Tình"), rank(&r, "My Love (feat. T.I.)"));
        let top = r.len();
        let welcome =
            |played: &[u32], x: u32| Spice::after(&r, played).unwrap().welcome(r.get(x).unwrap());
        let trance: Vec<u32> = (top - 5..top).collect();
        assert_eq!(welcome(&trance[..2], see_tinh), 0.0);
        assert_eq!(welcome(&trance[..3], see_tinh), 0.6);
        assert_eq!(welcome(&trance[..4], see_tinh), 0.8);
        assert_eq!(welcome(&trance, see_tinh), 1.0);
        assert_eq!(welcome(&trance, top), 0.0, "more trance");
        let ballad = rank(&r, "Nothing Compares 2 U");
        assert_eq!(welcome(&trance, ballad), 0.0);
        let mut after = vec![see_tinh];
        after.extend(&trance);
        assert_eq!(welcome(&after, see_tinh), 0.7, "V-pop again");
        assert_eq!(welcome(&after, rihanna), 1.0);
        assert_eq!(Spice::after(&r, &[]), None);
    }

    /// **The night goes on from where it was after a change**; two songs away
    /// from it and it has moved.
    #[test]
    fn the_night_goes_on_where_it_was() {
        let r = nye();
        assert_eq!(stands(&r, &[]), None);
        assert_eq!(stands(&r, &[400, 402]), Some(402));
        assert_eq!(stands(&r, &[400, 402, 52]), Some(402));
        assert_eq!(stands(&r, &[400, 402, 52, 404]), Some(404));
        assert_eq!(stands(&r, &[400, 402, 52, 60]), Some(60));
        assert_eq!(stands(&r, &[100, 113]), Some(113), "near is the walk");
        let ballad = rank(&r, "Nothing Compares 2 U");
        assert_eq!(stands(&r, &[21, ballad]), Some(21), "a ballad is not");
        assert_eq!(stands(&r, &[ballad]), Some(ballad));
    }
}
