//! Holes in a slot's position space: positions no K/V sits at
//! (`docs/placed_section_layout.md` §3.1, §4.1).
//!
//! A reserved range the projection leaves partly empty, and the gap between two
//! ranges, are positions a later chunk is read beyond. A hole is a lead on the
//! chunk after it, so every chunk's RoPE base, the position frontier and the
//! token count stay three different numbers: the token count is the tokens the
//! slot holds, the frontier is where its next token is read, and the frontier
//! exceeds the count by the slot's holes.

use super::*;

impl ChunkedKvBacking {
    /// Leave `n` positions empty at `batch_idx`'s tail: the content the slot
    /// gains next is read `n` positions further on.
    ///
    /// A tail holding tokens is closed first with a fresh writer chunk, which
    /// takes the hole as its lead, so no token is ever written after the hole
    /// into the chunk before it. An empty writer tail takes the hole as it is.
    pub fn push_position_gap(&self, batch_idx: usize, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let n = u32::try_from(n)
            .map_err(|_| candle::Error::Msg(format!("push_position_gap: {n} positions")))?;
        let tail_holds_tokens = {
            let state = self
                .state
                .read()
                .map_err(|_| candle::Error::Msg("chunked state lock poisoned".into()))?;
            let Some(slot) = state.sequences.get(batch_idx).and_then(|s| s.as_ref()) else {
                candle::bail!("push_position_gap: slot {batch_idx} not allocated");
            };
            slot.last_chunk().is_some_and(|c| c.usage > 0)
        };
        if tail_holds_tokens {
            self.push_empty_writer_chunk(batch_idx)?;
        }
        let mut state = self
            .state
            .write()
            .map_err(|_| candle::Error::Msg("chunked state lock poisoned".into()))?;
        let Some(slot) = state.sequences.get_mut(batch_idx).and_then(|s| s.as_mut()) else {
            candle::bail!("push_position_gap: slot {batch_idx} not allocated");
        };
        slot.push_lead(n);
        Ok(())
    }

    /// Set the holes of `batch_idx`, which holds exactly `blocks` chunks, from
    /// its layout: each `(block, lead)` is the hole before that block, and
    /// `pending` the hole after the last. Every block not named keeps its lead.
    /// A rebuild that moved, put in or took out holes says where they now
    /// stand; a slot of any other length, or a block past it, is refused.
    pub fn set_position_leads(
        &self,
        batch_idx: usize,
        blocks: usize,
        leads: &[(usize, u32)],
        pending: u32,
    ) -> Result<()> {
        let mut state = self
            .state
            .write()
            .map_err(|_| candle::Error::Msg("chunked state lock poisoned".into()))?;
        let Some(slot) = state.sequences.get_mut(batch_idx).and_then(|s| s.as_mut()) else {
            candle::bail!("set_position_leads: slot {batch_idx} not allocated");
        };
        let held = slot.block_count();
        if !slot.set_leads(blocks, leads, pending) {
            candle::bail!(
                "set_position_leads: slot {batch_idx} holds {held} chunks, the layout {blocks} \
                 (leads at {:?})",
                leads.iter().map(|&(b, _)| b).collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    /// Drop `batch_idx`'s trailing chunks that hold no token, keeping every
    /// hole they carried pending at the new tail. Returns the chunks dropped;
    /// `Ok(0)` for an unallocated slot.
    pub fn trim_empty_tail(&self, batch_idx: usize) -> Result<usize> {
        let mut state = self
            .state
            .write()
            .map_err(|_| candle::Error::Msg("chunked state lock poisoned".into()))?;
        Ok(state
            .sequences
            .get_mut(batch_idx)
            .and_then(|s| s.as_mut())
            .map_or(0, |s| s.trim_empty_tail()))
    }

    /// `batch_idx`'s holes as [`Self::set_position_leads`] takes them: its
    /// block count, each `(block, lead)` with a lead, and the lead pending
    /// after its last block. A layer rebuilt from its chunks — truncated and
    /// injected again — has none until they are set back.
    pub fn position_leads(&self, batch_idx: usize) -> Result<(usize, Vec<(usize, u32)>, u32)> {
        let state = self
            .state
            .read()
            .map_err(|_| candle::Error::Msg("chunked state lock poisoned".into()))?;
        let Some(slot) = state.sequences.get(batch_idx).and_then(|s| s.as_ref()) else {
            candle::bail!("position_leads: slot {batch_idx} not allocated");
        };
        let chunks = slot.chunks_slice();
        let leads = chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.lead > 0)
            .map(|(b, c)| (b, c.lead))
            .collect();
        Ok((chunks.len(), leads, slot.pending_lead()))
    }

    /// The positions `batch_idx` leaves empty — every hole before its tail.
    /// `Ok(0)` for an unallocated slot.
    pub fn lead_total(&self, batch_idx: usize) -> Result<usize> {
        let state = self
            .state
            .read()
            .map_err(|_| candle::Error::Msg("chunked state lock poisoned".into()))?;
        Ok(state
            .sequences
            .get(batch_idx)
            .and_then(|s| s.as_ref())
            .map_or(0, |s| s.lead_total()))
    }

    /// `batch_idx`'s positions against its tokens, as runs `[position,
    /// skipped]` (`SequenceState::position_runs`): what turns a position the
    /// index places a page at into the token a kernel walking the slot's
    /// tokens reads it at. `Ok([[0, 0]])` for an unallocated slot.
    pub fn position_runs(&self, batch_idx: usize) -> Result<Vec<[u32; 2]>> {
        let state = self
            .state
            .read()
            .map_err(|_| candle::Error::Msg("chunked state lock poisoned".into()))?;
        Ok(state
            .sequences
            .get(batch_idx)
            .and_then(|s| s.as_ref())
            .map_or_else(|| vec![[0, 0]], |s| s.position_runs()))
    }

    /// The position the slot's `token`th token is read at, under its
    /// [`Self::position_runs`]: the token plus what the last run opening at or
    /// below it skips — a run `[position, skipped]` opens at token
    /// `position − skipped`.
    pub fn token_position(token: usize, runs: &[[u32; 2]]) -> usize {
        let skipped = runs
            .iter()
            .take_while(|r| (r[0] - r[1]) as usize <= token)
            .last()
            .map_or(0, |r| r[1] as usize);
        token + skipped
    }

    /// The position `batch_idx`'s next token is read at: its evicted front,
    /// every chunk's lead and tokens, and the hole pending at its tail. `Ok(0)`
    /// for an unallocated slot.
    pub fn position_frontier(&self, batch_idx: usize) -> Result<usize> {
        let state = self
            .state
            .read()
            .map_err(|_| candle::Error::Msg("chunked state lock poisoned".into()))?;
        Ok(state
            .sequences
            .get(batch_idx)
            .and_then(|s| s.as_ref())
            .map_or(0, |s| s.position_frontier()))
    }
}
