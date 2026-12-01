//! The share of the card a realtime guest takes while it runs beside the engine
//! (`docs/voice_ground_compaction.md` §5.2).
//!
//! The voice parasite steps on its own stream every frame while a call is awake,
//! and it does not stop the engine: the two alternate by time on one card. Its
//! **duty** is its step time (p50) over its frame. It publishes the figure, the
//! scheduler hands it to the wave planner each pass, and the planner learns the
//! engine's own time out of every forward and prices what it projects with the
//! guest's share back in. Zero while no call is awake.

use std::sync::atomic::{AtomicU64, Ordering};

/// The duty, as `f64` bits. Zero bits are `0.0`.
static DUTY: AtomicU64 = AtomicU64::new(0);

/// Publish the realtime guest's duty now: its step time over its frame, or zero
/// when it is asleep. A figure that is not a fraction of the frame reads as
/// zero.
pub fn publish_duty(duty: f64) {
    let duty = if duty.is_finite() && (0.0..1.0).contains(&duty) {
        duty
    } else {
        0.0
    };
    DUTY.store(duty.to_bits(), Ordering::Relaxed);
}

/// The realtime guest's duty as last published.
pub fn duty() -> f64 {
    f64::from_bits(DUTY.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Published and read back; a figure outside the frame is none. One test,
    /// since the figure is the process's.
    #[test]
    fn the_duty_reads_back_and_refuses_what_is_not_a_share() {
        publish_duty(0.06);
        assert_eq!(duty(), 0.06);
        publish_duty(f64::NAN);
        assert_eq!(duty(), 0.0);
        publish_duty(1.5);
        assert_eq!(duty(), 0.0);
        publish_duty(0.0);
        assert_eq!(duty(), 0.0);
    }
}
