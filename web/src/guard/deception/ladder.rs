//! How long a deceived client waits (`docs/gateway_deception.md` §3): around
//! `2ⁿ` seconds for its `n`-th deceived request, at most fifteen minutes —
//! jittered, and now and then answered quickly, so the slowdown is never a
//! curve a scanner can learn. How a wait is spent is the trickle's.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use rand::Rng;

use crate::guard::bans::Key;

/// The longest a deceived response takes.
pub const LONGEST: Duration = Duration::from_secs(15 * 60);
/// One deceived request in this many is answered quickly.
pub const QUICK_ONE_IN: u32 = 8;
/// A quick answer's longest wait.
pub const QUICK_WITHIN: Duration = Duration::from_secs(2);
/// The jitter on the ladder's wait: a factor from `JITTER.0` to `JITTER.1`.
pub const JITTER: (f64, f64) = (0.6, 1.4);
/// How long a client's count is kept without a deceived request.
const FORGET_AFTER: Duration = Duration::from_secs(24 * 3_600);
/// The most clients counted at once; past it the longest-quiet are dropped.
const COUNTED: usize = 100_000;

/// The delay of a client's `n`-th deceived request, from 0.
pub fn delay(n: u32) -> Duration {
    let secs = 1u64.checked_shl(n).unwrap_or(u64::MAX);
    Duration::from_secs(secs).min(LONGEST)
}

/// The wait a request whose ladder says `base` is given: one in
/// [`QUICK_ONE_IN`] within [`QUICK_WITHIN`], the rest `base` times a factor in
/// [`JITTER`], at most [`LONGEST`].
pub fn shaped(base: Duration, rng: &mut impl Rng) -> Duration {
    if rng.random_ratio(1, QUICK_ONE_IN) {
        return Duration::from_millis(rng.random_range(200..=QUICK_WITHIN.as_millis() as u64));
    }
    base.mul_f64(rng.random_range(JITTER.0..=JITTER.1))
        .min(LONGEST)
}

/// Each deceived client's count of deceived requests.
#[derive(Default)]
pub struct Ladder {
    counts: Mutex<HashMap<Key, (u32, Instant)>>,
}

impl Ladder {
    fn lock(&self) -> MutexGuard<'_, HashMap<Key, (u32, Instant)>> {
        self.counts.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The delay of `key`'s next deceived request at `now`, counted.
    pub fn next(&self, key: Key, now: Instant) -> Duration {
        let mut counts = self.lock();
        let n = match counts.get(&key) {
            Some((n, last)) if now.duration_since(*last) < FORGET_AFTER => *n,
            _ => 0,
        };
        counts.insert(key, (n.saturating_add(1), now));
        if counts.len() > COUNTED {
            counts.retain(|_, (_, last)| now.duration_since(*last) < FORGET_AFTER);
            if counts.len() > COUNTED {
                let mut quiet: Vec<(Key, Instant)> =
                    counts.iter().map(|(k, (_, last))| (*k, *last)).collect();
                quiet.sort_by_key(|(_, last)| *last);
                for (k, _) in quiet.into_iter().take(counts.len() - COUNTED) {
                    counts.remove(&k);
                }
            }
        }
        delay(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One second, doubling, never past fifteen minutes.
    #[test]
    fn each_request_waits_twice_the_last_up_to_fifteen_minutes() {
        let secs: Vec<u64> = (0..12).map(|n| delay(n).as_secs()).collect();
        assert_eq!(secs, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 900, 900]);
        assert_eq!(delay(200), LONGEST);
    }

    /// **Never a smooth curve**: over many draws, about one in eight is quick,
    /// the rest lie within the jitter of the ladder, none past fifteen
    /// minutes — and the draws differ.
    #[test]
    fn a_wait_is_jittered_and_now_and_then_quick() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(7);
        let base = Duration::from_secs(64);
        let draws: Vec<Duration> = (0..4_000).map(|_| shaped(base, &mut rng)).collect();
        let quick = draws.iter().filter(|d| **d <= QUICK_WITHIN).count();
        assert!((350..650).contains(&quick), "{quick} quick of 4000");
        for d in draws.iter().filter(|d| **d > QUICK_WITHIN) {
            assert!(
                *d >= base.mul_f64(JITTER.0) && *d <= base.mul_f64(JITTER.1),
                "{d:?}"
            );
        }
        let mut distinct = draws.clone();
        distinct.sort();
        distinct.dedup();
        assert!(distinct.len() > 3_000, "the waits are not a curve");
        for _ in 0..1_000 {
            assert!(shaped(Duration::from_secs(900), &mut rng) <= LONGEST);
        }
    }

    /// A client's count climbs with each request, and starts again after a
    /// day without one; clients are counted apart.
    #[test]
    fn a_clients_count_climbs_and_is_forgotten_after_a_quiet_day() {
        let ladder = Ladder::default();
        let a = Key::V4(1);
        let t = Instant::now();
        let waits: Vec<u64> = (0..4).map(|_| ladder.next(a, t).as_secs()).collect();
        assert_eq!(waits, [1, 2, 4, 8]);
        assert_eq!(ladder.next(Key::V4(2), t).as_secs(), 1);
        let later = t + FORGET_AFTER + Duration::from_secs(1);
        assert_eq!(ladder.next(a, later).as_secs(), 1);
    }
}
