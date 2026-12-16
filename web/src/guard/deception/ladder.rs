//! How long a deceived client waits (`docs/gateway_deception.md` §3): its
//! `n`-th deceived request takes `2ⁿ` seconds, at most fifteen minutes, its
//! headers going out within a minute and its body trickling the rest, so
//! Cloudflare's 100 s wait for an origin's headers never ends it.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::guard::bans::Key;

/// The longest a deceived response takes.
pub const LONGEST: Duration = Duration::from_secs(15 * 60);
/// The longest before a deceived response's headers go out: well inside
/// Cloudflare's 100 s.
pub const HEAD_WITHIN: Duration = Duration::from_secs(60);
/// The longest between two pieces of a trickled body.
pub const PIECE_EVERY: Duration = Duration::from_secs(20);
/// How long a client's count is kept without a deceived request.
const FORGET_AFTER: Duration = Duration::from_secs(24 * 3_600);
/// The most clients counted at once; past it the longest-quiet are dropped.
const COUNTED: usize = 100_000;

/// The delay of a client's `n`-th deceived request, from 0.
pub fn delay(n: u32) -> Duration {
    let secs = 1u64.checked_shl(n).unwrap_or(u64::MAX);
    Duration::from_secs(secs).min(LONGEST)
}

/// How a response of `total` is paced: its headers after `head`, then its
/// body in `pieces` pieces `gap` apart — the last landing at `total`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pace {
    pub head: Duration,
    pub pieces: u32,
    pub gap: Duration,
}

/// The pace of a response that takes `total` in all.
pub fn pace(total: Duration) -> Pace {
    let head = total.min(HEAD_WITHIN);
    let rest = total - head;
    if rest.is_zero() {
        return Pace {
            head,
            pieces: 1,
            gap: Duration::ZERO,
        };
    }
    let pieces = rest.as_millis().div_ceil(PIECE_EVERY.as_millis()) as u32;
    Pace {
        head,
        pieces,
        gap: rest / pieces,
    }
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

    /// **Headers inside a minute, then a piece at most every 20 s**, ending at
    /// the delay: never a gap Cloudflare would give up on.
    #[test]
    fn a_long_response_sends_its_headers_early_and_trickles_the_rest() {
        assert_eq!(
            pace(Duration::from_secs(4)),
            Pace {
                head: Duration::from_secs(4),
                pieces: 1,
                gap: Duration::ZERO
            }
        );
        assert_eq!(
            pace(Duration::from_secs(900)),
            Pace {
                head: Duration::from_secs(60),
                pieces: 42,
                gap: Duration::from_secs(20)
            }
        );
        let p = pace(Duration::from_secs(128));
        assert_eq!((p.head, p.pieces), (Duration::from_secs(60), 4));
        assert!(p.gap <= PIECE_EVERY);
        assert_eq!(p.head + p.gap * p.pieces, Duration::from_secs(128));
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
