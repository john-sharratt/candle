//! zend's projection for the reading adapter (`docs/kv_reading_adapter.md`
//! §5.1): the sealed side of a sealed-fresh run is production's knowledge
//! base placed under a question, and its fresh side is the reading adapter's
//! ([`ReadingPair`]).

use candle_conversation::reading_adapter::ReadingPair;

use super::sealed_fresh::SealedHalf;

impl SealedHalf {
    /// The reading adapter's pair over this sealed side: the same prompt
    /// prefilled fresh, its placed sections matched against this slot.
    pub fn reading_pair(&self) -> anyhow::Result<ReadingPair<'_>> {
        ReadingPair::new(
            &self.state.engine,
            &self.dump,
            &self.layout,
            &self.user_half,
        )
    }
}
