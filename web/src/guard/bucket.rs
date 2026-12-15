//! A token bucket: `capacity` requests at once, refilled at `per_sec`.

use std::time::Instant;

/// How wide and how fast one class of bucket is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rate {
    /// Requests a client may make at once.
    pub capacity: f64,
    /// Requests a second it earns back.
    pub per_sec: f64,
}

/// One client's bucket of one class.
#[derive(Debug, Clone, Copy)]
pub struct Bucket {
    tokens: f64,
    at: Instant,
}

impl Bucket {
    /// A full bucket, as of `now`.
    pub fn full(rate: Rate, now: Instant) -> Bucket {
        Bucket {
            tokens: rate.capacity,
            at: now,
        }
    }

    /// Take one request at `now`: `Ok` when the bucket had one, or `Err` with
    /// the seconds until it will.
    pub fn take(&mut self, rate: Rate, now: Instant) -> Result<(), f64> {
        self.refill(rate, now);
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            return Ok(());
        }
        Err((1.0 - self.tokens) / rate.per_sec)
    }

    /// Whether the bucket stands full at `now` — nothing to remember about it.
    pub fn is_full(&self, rate: Rate, now: Instant) -> bool {
        let mut b = *self;
        b.refill(rate, now);
        b.tokens >= rate.capacity
    }

    fn refill(&mut self, rate: Rate, now: Instant) {
        let secs = now.saturating_duration_since(self.at).as_secs_f64();
        self.tokens = (self.tokens + secs * rate.per_sec).min(rate.capacity);
        self.at = now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const RATE: Rate = Rate {
        capacity: 3.0,
        per_sec: 1.0,
    };

    /// A burst of the capacity passes, the next is refused with the wait until
    /// a token is back, and a second later one more passes.
    #[test]
    fn a_burst_of_the_capacity_passes_then_it_refills_at_the_rate() {
        let t0 = Instant::now();
        let mut b = Bucket::full(RATE, t0);
        assert!(b.take(RATE, t0).is_ok());
        assert!(b.take(RATE, t0).is_ok());
        assert!(b.take(RATE, t0).is_ok());
        assert_eq!(b.take(RATE, t0), Err(1.0));
        let half = t0 + Duration::from_millis(500);
        assert_eq!(b.take(RATE, half), Err(0.5));
        assert!(b.take(RATE, t0 + Duration::from_secs(1)).is_ok());
    }

    /// It never fills past its capacity, however long it stands.
    #[test]
    fn it_never_fills_past_its_capacity() {
        let t0 = Instant::now();
        let mut b = Bucket::full(RATE, t0);
        assert!(b.take(RATE, t0).is_ok());
        assert!(!b.is_full(RATE, t0));
        let later = t0 + Duration::from_secs(3600);
        assert!(b.is_full(RATE, later));
        for _ in 0..3 {
            assert!(b.take(RATE, later).is_ok());
        }
        assert!(b.take(RATE, later).is_err());
    }
}
