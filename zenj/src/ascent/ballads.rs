//! When a ballad comes (`docs/zenj.md` §5.2): in the calm hours, the day
//! before the doors and the last hour of the night, one at a time among the
//! R&B, once enough else has played since the last. Outside them, and sooner
//! than that, none is offered unless somebody asks for it.

use super::ranking::{Ranked, Ranking};

/// How many other songs come between two ballads at the least: about one
/// each half hour.
pub const APART: usize = 7;
/// How many after which one is let in though its tempo does not ride.
pub const OVERDUE: usize = 10;

/// How many songs have played since the last ballad, in a calm hour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ballads {
    pub since: usize,
}

impl Ballads {
    /// After `played`, ranks in the order they played.
    pub fn after(r: &Ranking, played: &[u32]) -> Ballads {
        let ballad = |x: &u32| r.get(*x).is_some_and(Ranked::ballad);
        Ballads {
            since: played.iter().rev().take_while(|x| !ballad(x)).count(),
        }
    }

    /// How welcome one is now, `0..=1`: more with every song it is late.
    pub fn welcome(&self) -> f32 {
        match self.since.checked_sub(APART) {
            None => 0.0,
            Some(0) => 0.6,
            Some(1) => 0.8,
            Some(_) => 1.0,
        }
    }

    pub fn overdue(&self) -> bool {
        self.since >= OVERDUE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::ranking::fixture::nye;

    /// **A ballad is welcome once seven other songs have played**, more with
    /// each after, counted from the last ballad.
    #[test]
    fn a_ballad_is_welcome_after_seven_others() {
        let r = nye();
        let ballad = r.tracks().iter().find(|t| t.ballad()).unwrap().rank;
        let others: Vec<u32> = (61..75).collect();
        let after = |n: usize| {
            let mut played = vec![60, ballad];
            played.extend(&others[..n]);
            Ballads::after(&r, &played)
        };
        assert_eq!(after(0).since, 0);
        assert_eq!(
            [6, 7, 8, 9].map(|n| after(n).welcome()),
            [0.0, 0.6, 0.8, 1.0]
        );
        assert_eq!([9, 10].map(|n| after(n).overdue()), [false, true]);
        assert_eq!(Ballads::after(&r, &others[..3]).since, 3, "none yet");
    }
}
