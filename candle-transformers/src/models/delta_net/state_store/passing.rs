//! Stores of sequences that pass through a state without keeping what they leave.
//!
//! Rows computed for their K/V alone — a knowledge base's anchors
//! (`docs/knots_and_twigs.md` §3.3) — all enter on one state, and what each
//! leaves is read by nobody. So they share it: every passing store names the same
//! live halves, which a long span only reads, and the same scratch, which each
//! writes over the others' and none reads. However many ride a wave, they hold
//! one state and one scratch between them.
//!
//! **Long spans only.** A short span's rows land in its layer's timeline, which
//! the same span reads back, so two sharing one would read each other's.

use super::*;

impl RecurrentStateStore {
    /// A store for a sequence passing through this one's state. This store takes
    /// its prefill scratch first, which the passing ones then share, and must
    /// outlive none of them: each holds what it shares. Refused mid-wave and with
    /// rows pending, as a fork is.
    pub fn passing(&mut self) -> Result<Self> {
        if self.open || self.has_pending() {
            candle::bail!(
                "recurrent store: a state is passed through between waves, with no rows pending"
            );
        }
        self.ensure_scratch()?;
        let slots = self
            .slots
            .iter()
            .map(|slot| LayerSlot {
                layer_index: slot.layer_index,
                live: slot.live.shared(),
                scratch: slot.scratch.as_ref().map(Half::shared),
                pending: None,
                advanced: false,
            })
            .collect();
        Ok(Self {
            dims: self.dims,
            hash: self.hash,
            slots,
            open: false,
            ran_this_wave: false,
            long_this_wave: false,
            seeded: true,
            step: None,
            passing: true,
            device: self.device.clone(),
        })
    }

    /// Whether this store passes through another's state.
    pub fn is_passing(&self) -> bool {
        self.passing
    }
}

impl Half {
    /// Another holder of the same slot.
    fn shared(&self) -> Self {
        Self {
            state: DeltaNetState {
                s: self.state.s.clone(),
                conv_tail: self.state.conv_tail.clone(),
            },
            timeline: self.timeline.clone(),
            #[cfg(feature = "cuda")]
            held: self.held.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests_layers::tests::{dims, kinds};
    use super::*;

    fn at(t: &Tensor) -> candle::TensorId {
        t.id()
    }

    /// **Two passing stores read one state and write one scratch**, and a wave
    /// either commits leaves that state where it stands.
    #[test]
    fn passing_stores_share_one_state_and_keep_nothing() {
        let geometry = dims();
        let mut base = RecurrentStateStore::new(&kinds(), &geometry, &Device::Cpu).unwrap();
        let layer = base.recurrent_layer_indices().next().unwrap();
        let mut a = base.passing().unwrap();
        let mut b = base.passing().unwrap();
        assert!(a.is_passing() && !base.is_passing());
        let live = at(&base.layer_state(layer).unwrap().s);
        for store in [&mut a, &mut b] {
            store.begin_wave().unwrap();
            let (state, write) = store.layer_span_mut(layer, TIMELINE_ROWS + 1).unwrap();
            assert_eq!(at(&state.s), live);
            assert!(write.state().is_some());
        }
        commit_stores(&mut [(&mut a, true), (&mut b, true)]).unwrap();
        for store in [&a, &b] {
            assert!(!store.wave_open() && store.holds_scratch());
            assert_eq!(at(&store.layer_state(layer).unwrap().s), live);
        }
    }

    /// **A short span is refused**: its timeline is not its own.
    #[test]
    fn a_short_span_is_refused_a_passing_store() {
        let mut base = RecurrentStateStore::new(&kinds(), &dims(), &Device::Cpu).unwrap();
        let layer = base.recurrent_layer_indices().next().unwrap();
        let mut a = base.passing().unwrap();
        a.begin_wave().unwrap();
        assert!(a.layer_span_mut(layer, TIMELINE_ROWS).is_err());
    }
}
