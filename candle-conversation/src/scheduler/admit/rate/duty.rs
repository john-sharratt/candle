//! A realtime guest's share of the card, kept out of what the model learns
//! (`docs/voice_ground_compaction.md` §5.2).
//!
//! An awake voice call steps a few milliseconds of every 80 ms frame on a
//! higher-priority stream, and shares the DRAM bandwidth a memory-bound decode
//! runs on, so the engine's forwards measure slower for its length. Learned as
//! they stand, the copy rate, layer time and decode fit would drift toward the
//! shared card and relearn at the dampened rate once the call ended. The guest
//! publishes its duty — its step time over its frame — and the model learns each
//! forward's time divided by `1 + duty`, and prices every forward and step it
//! projects at its own time multiplied by `1 + duty`. With no guest awake the
//! duty is zero and both are the identity.

use super::*;

impl WaveRate {
    /// The realtime guest's duty now, `[0, 1)`; anything else reads as none.
    pub fn set_duty(&mut self, duty: f64) {
        self.duty = if duty.is_finite() && (0.0..1.0).contains(&duty) {
            duty
        } else {
            0.0
        };
    }

    /// The duty the model is pricing at.
    #[cfg(test)]
    pub fn duty(&self) -> f64 {
        self.duty
    }

    /// The engine's own time in a forward measured beside the guest.
    pub(super) fn own_secs(&self, measured: f64) -> f64 {
        measured / (1.0 + self.duty)
    }

    /// The wall time of a forward whose own time is `own`, beside the guest.
    pub(super) fn shared_secs(&self, own: f64) -> f64 {
        own * (1.0 + self.duty)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests_support::tests::{
        approx, planner_learned, BW_RUN15, LAYERS, LINK_4090_MOBILE, RESIDENT_RUN15,
    };

    /// **A forward slowed by the duty teaches what an unshared one does.** Two
    /// planners fed the same decode steps, one measured beside a guest at 5% and
    /// told so, learn the same layer time and fit; the shared one projects a
    /// step `1 + duty` longer, and its own step again once the guest sleeps.
    #[test]
    fn the_duty_is_divided_out_of_learning_and_into_projection() {
        let mut alone = planner_learned(LINK_4090_MOBILE, BW_RUN15);
        let mut beside = planner_learned(LINK_4090_MOBILE, BW_RUN15);
        beside.set_duty(0.05);
        for step in 0..40 {
            let decodes = 1 + step % 8;
            let secs = (1.4e-3 + 0.05e-3 * decodes as f64) * LAYERS;
            alone.observe_decode_at(decodes, decodes, RESIDENT_RUN15, secs, 0.0);
            beside.observe_decode_at(decodes, decodes, RESIDENT_RUN15, secs * 1.05, 0.0);
        }
        assert!(
            approx(beside.layer_secs(), alone.layer_secs(), 1e-12),
            "learned {} alone and {} beside the guest",
            alone.layer_secs(),
            beside.layer_secs()
        );
        // The decode fit forgets in wall time, so two planners a moment apart
        // hold slightly different fits: the projection is compared on one.
        let routed = beside.routed_for(4);
        let rows = beside.min_learn_rows();
        let shared_step = beside.decode_step_secs(routed, RESIDENT_RUN15);
        let shared_forward = beside.forward_secs(rows, RESIDENT_RUN15);
        beside.set_duty(0.0);
        let own_step = beside.decode_step_secs(routed, RESIDENT_RUN15);
        let own_forward = beside.forward_secs(rows, RESIDENT_RUN15);
        assert!(
            approx(shared_step, own_step * 1.05, 1e-12),
            "{shared_step} against {own_step}"
        );
        assert!(approx(shared_forward, own_forward * 1.05, 1e-12));
    }

    /// With no guest awake the projections are exactly the model's own.
    #[test]
    fn zero_duty_is_the_identity() {
        let rate = planner_learned(LINK_4090_MOBILE, BW_RUN15);
        assert_eq!(rate.duty(), 0.0);
        assert_eq!(rate.own_secs(0.25), 0.25);
        assert_eq!(rate.shared_secs(0.25), 0.25);
    }

    /// A duty that is not a fraction of the frame reads as none.
    #[test]
    fn a_duty_outside_the_frame_reads_as_none() {
        let mut rate = planner_learned(LINK_4090_MOBILE, BW_RUN15);
        for bad in [f64::NAN, -0.1, 1.0, 3.0, f64::INFINITY] {
            rate.set_duty(bad);
            assert_eq!(rate.duty(), 0.0, "{bad}");
        }
        rate.set_duty(0.04);
        assert_eq!(rate.duty(), 0.04);
    }
}
