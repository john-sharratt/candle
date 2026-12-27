//! Each client's standing: points for what it did wrong, halving every ten
//! minutes, and a ban once they reach [`THRESHOLD`].
//!
//! The weights are set so that a visitor never gets there by accident and a
//! scanner always does:
//!
//! | Offense | Points | Reaches a ban at |
//! |---|---|---|
//! | a honeypot path | 20 | once |
//! | a decoy credential presented to a real endpoint | 20 | once |
//! | a rule-set match | 7 | the third |
//! | an unfit request | 4 | the fifth |
//! | the origin refused (went around Cloudflare) | 2 | ten in a few minutes |
//! | `429` | 0.5 | ~40 refusals at its rate |
//! | `403` (not signed in) | 0.5 | ~40 |
//! | `404` (not signed in) | 0.1 | ~15 a minute, sustained |
//!
//! A signed-in caller earns nothing for a `403` or a `404` — a person on the
//! role table reaching for a page that moved is not a scan — and `401` earns
//! nothing from anyone: a signed-out tab polls an API that answers it.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

use super::bans::{Key, Side};

/// Points that earn a ban.
pub const THRESHOLD: f64 = 20.0;
/// Seconds for a client's points to halve.
const HALF_LIFE_SECS: f64 = 600.0;
/// Clients remembered before the ones with next to nothing are let go.
const PRUNE_AT: usize = 20_000;

/// What a client did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Offense {
    Honeypot,
    /// A token minted into a fake, presented as a credential to a route the
    /// gateway would forward (`deception::tripwire`).
    DecoyCredential,
    Rule,
    Unfit,
    AroundCloudflare,
    TooMany,
    Forbidden,
    Missing,
}

impl Offense {
    /// Whether only a scanner commits it: never a person who clicked too
    /// fast or followed a dead link.
    pub fn is_scanners(self) -> bool {
        !matches!(
            self,
            Offense::TooMany | Offense::Forbidden | Offense::Missing
        )
    }

    pub fn points(self) -> f64 {
        match self {
            Offense::Honeypot | Offense::DecoyCredential => 20.0,
            Offense::Rule => 7.0,
            Offense::Unfit => 4.0,
            Offense::AroundCloudflare => 2.0,
            Offense::TooMany | Offense::Forbidden => 0.5,
            Offense::Missing => 0.1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Offense::Honeypot => "honeypot",
            Offense::DecoyCredential => "decoy credential",
            Offense::Rule => "rule",
            Offense::Unfit => "unfit request",
            Offense::AroundCloudflare => "around cloudflare",
            Offense::TooMany => "rate",
            Offense::Forbidden => "forbidden",
            Offense::Missing => "missing",
        }
    }
}

/// Every client's points, its own and its cross-site requests' apart.
#[derive(Default)]
pub struct Offenses {
    points: Mutex<HashMap<(Key, Side), (f64, Instant)>>,
}

impl Offenses {
    /// Add `offense` for `who` at `now`; `true` when that takes it to a ban,
    /// which also clears its points — the ban is the answer to them.
    pub fn add(&self, who: (Key, Side), offense: Offense, now: Instant) -> bool {
        let mut points = self.points.lock().unwrap_or_else(|e| e.into_inner());
        if points.len() >= PRUNE_AT {
            points.retain(|_, (p, at)| decayed(*p, *at, now) >= 0.5);
        }
        let (p, at) = points.entry(who).or_insert((0.0, now));
        let total = decayed(*p, *at, now) + offense.points();
        if total >= THRESHOLD {
            points.remove(&who);
            return true;
        }
        *p = total;
        *at = now;
        false
    }
}

/// `p` points held since `at`, as they stand at `now`.
fn decayed(p: f64, at: Instant, now: Instant) -> f64 {
    let secs = now.saturating_duration_since(at).as_secs_f64();
    p * 0.5f64.powf(secs / HALF_LIFE_SECS)
}

#[cfg(test)]
mod tests {
    use super::super::deception::DECEIVED_FOR;
    use super::*;
    use std::time::Duration;

    const WHO: (Key, Side) = (Key::V4(0xcb00_7109), Side::Direct);

    #[test]
    fn one_honeypot_bans() {
        let o = Offenses::default();
        assert!(o.add(WHO, Offense::Honeypot, Instant::now()));
    }

    /// A decoy credential bans at once, and is a scanner's; a rate, a `403`
    /// and a `404` are anyone's.
    #[test]
    fn a_decoy_credential_bans_and_is_a_scanners() {
        let o = Offenses::default();
        assert!(o.add(WHO, Offense::DecoyCredential, Instant::now()));
        assert_eq!(Offense::DecoyCredential.name(), "decoy credential");
        for (offense, scanners) in [
            (Offense::Honeypot, true),
            (Offense::DecoyCredential, true),
            (Offense::Rule, true),
            (Offense::Unfit, true),
            (Offense::AroundCloudflare, true),
            (Offense::TooMany, false),
            (Offense::Forbidden, false),
            (Offense::Missing, false),
        ] {
            assert_eq!(offense.is_scanners(), scanners, "{offense:?}");
            assert_eq!(
                DECEIVED_FOR.contains(&offense.name()),
                scanners,
                "{offense:?}: deceived exactly when only a scanner commits it"
            );
        }
    }

    #[test]
    fn the_third_rule_match_bans() {
        let o = Offenses::default();
        let t = Instant::now();
        assert!(!o.add(WHO, Offense::Rule, t));
        assert!(!o.add(WHO, Offense::Rule, t));
        assert!(o.add(WHO, Offense::Rule, t));
    }

    /// Points halve every ten minutes: two rule matches an hour apart are
    /// two strangers' worth.
    #[test]
    fn points_fade() {
        let o = Offenses::default();
        let t = Instant::now();
        assert!(!o.add(WHO, Offense::Rule, t));
        assert!(!o.add(WHO, Offense::Rule, t + Duration::from_secs(3600)));
        assert!(!o.add(WHO, Offense::Rule, t + Duration::from_secs(7200)));
    }

    /// A page with a broken image, reloaded every few seconds for an hour,
    /// never reaches a ban; a scanner's three hundred misses in a minute does.
    #[test]
    fn a_visitors_misses_never_ban_and_a_scanners_do() {
        let o = Offenses::default();
        let t = Instant::now();
        for s in 0..720 {
            assert!(!o.add(WHO, Offense::Missing, t + Duration::from_secs(s * 5)));
        }
        let scanner = (Key::V4(1), Side::Direct);
        let banned = (0..300).any(|i| {
            o.add(
                scanner,
                Offense::Missing,
                t + Duration::from_millis(i * 200),
            )
        });
        assert!(banned);
    }

    /// A ban clears the points it answered.
    #[test]
    fn a_ban_starts_the_client_afresh() {
        let o = Offenses::default();
        let t = Instant::now();
        assert!(o.add(WHO, Offense::Honeypot, t));
        assert!(!o.add(WHO, Offense::Rule, t));
    }
}
