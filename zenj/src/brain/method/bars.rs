//! How good a pair is for a method beside the rest of the night's: what each
//! special method scored on every two songs that could be mixed, so the bar a
//! pair is held to moves with the songs there are, and is no number of ours.

use super::{offer, SPECIAL};
use crate::brain::transition::Pair;
use crate::music::Profile;
use crate::plan::Style;

/// How many songs along the night, each way, one may be mixed into another
/// from.
const REACH: usize = 20;

/// Each special method's fits, lowest first; 0 for a pair it cannot mix.
#[derive(Debug, Clone, Default)]
pub struct Bars(Vec<(Style, Vec<f32>)>);

impl Bars {
    pub fn of(fits: impl IntoIterator<Item = (Style, Vec<f32>)>) -> Bars {
        let sorted = |(s, mut f): (Style, Vec<f32>)| {
            f.sort_by(f32::total_cmp);
            (s, f)
        };
        Bars(fits.into_iter().map(sorted).collect())
    }

    /// Those of `songs`, in the order the night takes them, each with whether
    /// it is R&B or hip hop.
    pub fn over(songs: &[(Profile, bool)]) -> Bars {
        let mut fits = SPECIAL.map(|s| (s, Vec::new()));
        for (i, (from, a)) in songs.iter().enumerate() {
            let near = i.saturating_sub(REACH)..(i + REACH + 1).min(songs.len());
            for (to, b) in near.filter(|j| *j != i).map(|j| &songs[j]) {
                let pair = Pair {
                    from,
                    from_deck: 1,
                    to,
                    to_deck: 2,
                    now: 0.0,
                    since: 0.0,
                    night: 1.0,
                    level: 1.0,
                    early: true,
                    urban: *a && *b,
                };
                for (style, of) in &mut fits {
                    of.push(offer(*style, &pair).map_or(0.0, |o| o.fit));
                }
            }
        }
        Bars::of(fits)
    }

    fn of_style(&self, style: Style) -> &[f32] {
        let of = self.0.iter().find(|(s, _)| *s == style);
        of.map_or(&[], |(_, fits)| fits)
    }

    /// How many of the night's pairs `style` can mix.
    pub fn possible(&self, style: Style) -> usize {
        let fits = self.of_style(style);
        fits.len() - fits.partition_point(|x| *x <= 0.0)
    }

    /// `share` of all the night's pairs, as a share of those `style` can mix;
    /// more than 1 when it can mix fewer than that, none when it can mix none.
    pub fn among(&self, style: Style, share: f32) -> Option<f32> {
        let possible = self.possible(style);
        (possible > 0).then(|| share * self.of_style(style).len() as f32 / possible as f32)
    }

    /// The share of the pairs `style` can mix that suit it better than one it
    /// fits by `fit`: 0 for the best there is.
    pub fn better(&self, style: Style, fit: f32) -> f32 {
        let fits = self.of_style(style);
        let better = fits.len() - fits.partition_point(|x| *x <= fit);
        better as f32 / self.possible(style).max(1) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::super::fixture::dropper;
    use super::*;

    /// **A pair stands where its fit does among those a method can mix**; for
    /// a method that can mix none, nothing is open.
    #[test]
    fn a_pair_stands_among_the_nights() {
        let b = Bars::of([(Style::DoubleDrop, vec![0.5, 0.0, 0.9, 0.0])]);
        assert_eq!(b.possible(Style::DoubleDrop), 2);
        assert_eq!(b.better(Style::DoubleDrop, 0.1), 1.0);
        assert_eq!(b.better(Style::DoubleDrop, 0.5), 0.5);
        assert_eq!(b.better(Style::DoubleDrop, 0.9), 0.0);
        assert_eq!(b.among(Style::DoubleDrop, 0.25), Some(0.5));
        assert_eq!(b.among(Style::FakeOut, 0.25), None);
    }

    /// **Every two songs near each other are scored, each way.**
    #[test]
    fn every_two_songs_are_scored() {
        let songs = [
            (dropper("a", 128.0, "8A"), false),
            (dropper("b", 128.0, "8A"), false),
            (dropper("c", 90.0, "8A"), false),
        ];
        let b = Bars::over(&songs);
        assert_eq!(b.possible(Style::DoubleDrop), 2);
        assert_eq!(b.among(Style::DoubleDrop, 0.1), Some(0.3));
    }
}
