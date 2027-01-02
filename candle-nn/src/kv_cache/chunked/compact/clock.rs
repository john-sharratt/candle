//! The time a pass may spend planning, and the time it may spend claiming.
//!
//! A quarter of a pass's budget is for planning and three quarters are for the
//! claims, and **the claims' share runs from the moment planning ended**. One pool's
//! census cannot be cut short, so planning can overrun whatever its share says.
//! Counted from the pass's start, such an overrun ate the claims' time as well: a
//! plan of 80–250 ms was thrown away after its one guaranteed batch of 512 moves, and
//! the settle planned the same pools again, up to eight times in a row (BlackWorld,
//! 2027-01-02).

use std::time::{Duration, Instant};

/// When planning stops taking on pools, and when claiming stops taking on batches.
pub(super) struct PassClock {
    plan_until: Instant,
    claim_share: Duration,
}

impl PassClock {
    /// The clock of a pass of `budget` whose planning starts at `now`.
    pub(super) fn start(now: Instant, budget: Duration) -> Self {
        let plan_share = budget / 4;
        Self {
            plan_until: now + plan_share,
            claim_share: budget - plan_share,
        }
    }

    /// Whether planning has had its share.
    pub(super) fn planning_is_over(&self, now: Instant) -> bool {
        now >= self.plan_until
    }

    /// The moment the claims of a plan finished at `planned` stop.
    pub(super) fn claims_until(&self, planned: Instant) -> Instant {
        planned + self.claim_share
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// Batches of 2 ms each that a pass claims from `planned`, by the pass's own
    /// rule: the first always, each further one while its share lasts.
    fn batches(clock: &PassClock, planned: Instant) -> usize {
        let until = clock.claims_until(planned);
        let mut now = planned + ms(2);
        let mut claimed = 1;
        while now < until {
            now += ms(2);
            claimed += 1;
        }
        claimed
    }

    /// **A plan that overran costs the claims nothing**: of an 80 ms budget the claims
    /// have 60 ms, thirty batches of 2 ms, whether the plan took 20 ms or 250.
    #[test]
    fn a_pass_whose_planning_overran_claims_for_its_full_share() {
        let t0 = Instant::now();
        let clock = PassClock::start(t0, ms(80));
        assert_eq!(batches(&clock, t0 + ms(20)), 30);
        assert_eq!(batches(&clock, t0 + ms(80)), 30);
        assert_eq!(batches(&clock, t0 + ms(250)), 30);
    }

    /// Planning takes on another pool for a quarter of the budget.
    #[test]
    fn planning_has_a_quarter_of_the_budget() {
        let t0 = Instant::now();
        let clock = PassClock::start(t0, ms(80));
        assert!(!clock.planning_is_over(t0 + ms(19)));
        assert!(clock.planning_is_over(t0 + ms(20)));
    }
}
