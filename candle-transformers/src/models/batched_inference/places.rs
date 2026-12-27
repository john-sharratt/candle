//! A prefill whose rows stand inside the slot (`docs/knots_and_twigs.md` §3.4).
//!
//! Its input is packed as any prefill's is, and a wave runs it as one span. Its
//! attention rows stand in the places given here, each reading the slot up to its
//! own and writing its keys and values there. The slot does not grow.

use super::*;

impl BatchedInferenceSession {
    /// `seq`'s next prefill writes its rows, in order, at `places`: ascending, apart,
    /// inside what the slot holds, each over chunks that take writes, and cut as a
    /// launch takes them ([`SharedRow::cut`]). They stand until
    /// [`Self::prefill_landed`].
    pub fn place_prefill(&mut self, seq: usize, places: Vec<SharedRow>) -> Result<()> {
        if places.is_empty() {
            candle::bail!("place_prefill: no place for sequence {seq}");
        }
        let held = self.sequence_offset(seq).unwrap_or(0);
        if places.iter().any(|p| p.end() > held) {
            candle::bail!("place_prefill: {places:?} past the {held} tokens of sequence {seq}");
        }
        let state = self
            .sequences
            .get_mut(seq)
            .and_then(Option::as_mut)
            .ok_or_else(|| candle::Error::Msg(format!("place_prefill: no sequence {seq}")))?;
        state.places = Some(SharedRow::cut(&places).into());
        Ok(())
    }

    /// Where `seq`'s next prefill stands, when it stands inside the slot.
    pub fn places(&self, seq: usize) -> Option<Arc<[SharedRow]>> {
        self.sequences.get(seq)?.as_ref()?.places.clone()
    }

    /// `seq`'s placed prefill has run, or will not.
    pub fn prefill_landed(&mut self, seq: usize) {
        if let Some(Some(state)) = self.sequences.get_mut(seq) {
            state.places = None;
        }
    }
}
