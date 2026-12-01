//! How far a Link session's ghost time runs from this machine's clock, as
//! Link itself measures it (`link/Measurement.hpp`): ping a peer with our
//! time, and each pong gives the peer's ghost time against the midpoint of
//! our two times — and, with the ghost time our ping passed back, the
//! midpoint of its two against ours. The offset is the median of up to
//! [`SAMPLES`] of them.

use super::wire::Pong;

/// How many offsets one measurement takes.
pub const SAMPLES: usize = 100;

/// One measurement in progress.
#[derive(Debug, Default, Clone)]
pub struct Measure {
    offsets: Vec<f64>,
}

impl Measure {
    /// Take in `pong`, heard at our time `now_micros`; the ghost time to pass
    /// back with the next ping.
    pub fn heard(&mut self, pong: &Pong, now_micros: i64) -> i64 {
        if let Some(sent) = pong.host {
            self.offsets
                .push(pong.ghost as f64 - (now_micros + sent) as f64 * 0.5);
            if let Some(prev) = pong.prev_ghost {
                self.offsets
                    .push((pong.ghost + prev) as f64 * 0.5 - sent as f64);
            }
        }
        pong.ghost
    }

    pub fn done(&self) -> bool {
        self.offsets.len() >= SAMPLES
    }

    /// The ghost time's offset from ours, in microseconds: the median.
    pub fn offset(&self) -> Option<i64> {
        if self.offsets.is_empty() {
            return None;
        }
        let mut v = self.offsets.clone();
        v.sort_by(f64::total_cmp);
        let n = v.len();
        let mid = match n % 2 {
            1 => v[n / 2],
            _ => (v[n / 2 - 1] + v[n / 2]) * 0.5,
        };
        Some(mid.round() as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A peer whose ghost time runs 5 s ahead, answering in the middle of
    /// a 2 ms round trip, is measured 5 s ahead**; one late pong does not
    /// move the median.
    #[test]
    fn the_offset_is_the_median() {
        let mut m = Measure::default();
        let mut prev = None;
        // Each ping sent as the last pong arrives, as Link sends them.
        for i in 0..60 {
            let sent = i * 2_000;
            let now = sent + 2_000;
            let ghost = sent + 1_000 + 5_000_000;
            let pong = Pong {
                ghost,
                prev_ghost: prev,
                host: Some(sent),
            };
            prev = Some(m.heard(&pong, now));
        }
        // A pong held up on the way back: its midpoint is off by 50 ms.
        m.heard(
            &Pong {
                ghost: 300_000 + 5_000_000,
                prev_ghost: None,
                host: Some(200_000),
            },
            300_000,
        );
        assert_eq!(m.offset(), Some(5_000_000));
        assert!(m.done(), "two offsets a pong once one has passed");
        assert_eq!(Measure::default().offset(), None);
    }
}
