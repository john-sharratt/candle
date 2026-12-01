//! The step times a realtime guest's duty is read from: the median of the
//! last [`WINDOW`] steps, over the frame.

use std::collections::VecDeque;
use std::time::Duration;

/// Steps the median is taken over: about five seconds of 80 ms frames.
pub const WINDOW: usize = 64;

/// The last [`WINDOW`] step times.
#[derive(Debug, Default)]
pub struct StepTimes {
    times: VecDeque<Duration>,
}

impl StepTimes {
    pub fn record(&mut self, t: Duration) {
        if self.times.len() == WINDOW {
            self.times.pop_front();
        }
        self.times.push_back(t);
    }

    /// The median step time, or zero with none recorded.
    pub fn median(&self) -> Duration {
        let mut v: Vec<Duration> = self.times.iter().copied().collect();
        v.sort();
        v.get(v.len() / 2).copied().unwrap_or_default()
    }

    /// The median over `frame`: the share of each frame the steps take.
    pub fn duty(&self, frame: Duration) -> f64 {
        self.median().as_secs_f64() / frame.as_secs_f64()
    }

    pub fn clear(&mut self) {
        self.times.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The median of the window, the oldest step falling out of it, and the
    /// duty that median over an 80 ms frame.
    #[test]
    fn the_duty_is_the_windows_median_over_the_frame() {
        let mut s = StepTimes::default();
        assert_eq!(s.median(), Duration::ZERO);
        for ms in [8, 2, 4] {
            s.record(Duration::from_millis(ms));
        }
        assert_eq!(s.median(), Duration::from_millis(4));
        assert_eq!(s.duty(Duration::from_millis(80)), 0.05);
        for _ in 0..WINDOW {
            s.record(Duration::from_millis(40));
        }
        assert_eq!(s.median(), Duration::from_millis(40));
        assert_eq!(s.duty(Duration::from_millis(80)), 0.5);
    }
}
