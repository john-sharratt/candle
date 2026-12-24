//! Spotify giving nothing (§7.2). A song it does not give may be that song's
//! own trouble, so the first is given up for another. The next one refused
//! too is Spotify's: another song would be refused the same way, and every
//! load asks Spotify again while it refuses. So the next is kept, and asked
//! for again only after a wait, each longer than the last, until one loads.

use std::time::{Duration, Instant};

/// How long before the next is asked for again, for the second song in a row
/// Spotify did not give, the third, and so on; the last for every one after.
pub const WAITS: [Duration; 4] = [
    Duration::from_secs(20),
    Duration::from_secs(60),
    Duration::from_secs(180),
    Duration::from_secs(600),
];

/// What a song Spotify did not give calls for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Miss {
    /// Another song.
    Another,
    /// The same one, after this long.
    Again(Duration),
}

/// The songs in a row Spotify has not given.
#[derive(Debug, Default)]
pub struct Outage {
    misses: usize,
    until: Option<Instant>,
    /// Whether the load that failed last has been counted.
    counted: bool,
}

impl Outage {
    /// A load is under way: what comes of it is news.
    pub fn loading(&mut self) {
        self.counted = false;
    }

    /// A song loaded: Spotify gives again. Whether it had not.
    pub fn over(&mut self) -> bool {
        let was = self.until.is_some();
        *self = Outage::default();
        was
    }

    /// The last load failed for Spotify not giving the song, as seen at
    /// `at`: what it calls for, once for each load.
    pub fn miss(&mut self, at: Instant) -> Option<Miss> {
        if self.counted {
            return None;
        }
        self.counted = true;
        self.misses += 1;
        let Some(n) = self.misses.checked_sub(2) else {
            return Some(Miss::Another);
        };
        let wait = WAITS[n.min(WAITS.len() - 1)];
        self.until = Some(at + wait);
        Some(Miss::Again(wait))
    }

    /// Whether Spotify is taken to give nothing: no other song is any
    /// better than the one chosen.
    pub fn on(&self) -> bool {
        self.until.is_some()
    }

    /// Whether a load is still waited with at `at`.
    pub fn waits(&self, at: Instant) -> bool {
        self.until.is_some_and(|u| at < u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **One song not given is given up; from the second on the same is
    /// asked for again after ever longer waits**, each load counted once,
    /// until one loads.
    #[test]
    fn a_second_song_not_given_is_waited_for() {
        let t = Instant::now();
        let s = Duration::from_secs;
        let mut o = Outage::default();
        assert_eq!(o.miss(t), Some(Miss::Another));
        assert_eq!(o.miss(t), None, "the same load");
        assert!(!o.on() && !o.waits(t));
        for wait in [20, 60, 180, 600, 600] {
            o.loading();
            assert_eq!(o.miss(t), Some(Miss::Again(s(wait))));
            assert!(o.on());
            assert!(o.waits(t + s(wait - 1)) && !o.waits(t + s(wait)));
        }
        assert!(o.over());
        assert!(!o.on());
        assert!(!o.over());
        assert_eq!(o.miss(t), Some(Miss::Another));
    }
}
