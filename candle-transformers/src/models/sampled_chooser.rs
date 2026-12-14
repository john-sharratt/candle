//! The production acceptance rule as a [`TokenChooser`]: each scored row is
//! sampled at a sampling row, and a verify row's draft is committed when the
//! sample lands on it or the typical-acceptance rule takes it.
//!
//! It runs on the kernel and the per-row dials the scheduler's sampler runs
//! (`candle::row_sampler`), so a draft is judged by the rule production judges
//! it by. It carries no penalties and no grammar, so a row's token depends on
//! nothing but the row — its logits, its dials and the offset of its draw. The
//! caller places each sequence's first draw before a step
//! ([`SampledChooser::place`]), a row draws at that offset plus its block
//! position, and the chooser is stateless: a step's rows are chosen in one
//! launch, and a row past where its sequence stops is drawn and never read.

use crate::models::speculative_choice::{SpecRow, TokenChooser};
use candle::row_sampler::{RowSampler, SeqDials, TypicalAcceptance};
use candle::{Result, Tensor};

/// The temperature and truncation every row is sampled at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// Zero is the argmax.
    pub temperature: f32,
    /// 0 = off.
    pub top_k: i32,
    /// 1.0 = off.
    pub top_p: f32,
}

/// Chooses each scored row by sampling it, accepting drafts on the typical
/// rule. See the module documentation.
pub struct SampledChooser {
    sampler: RowSampler,
    sampling: Sampling,
    typical: TypicalAcceptance,
    /// Where each sequence of the step's cohort draws first, in its `seqs`
    /// order.
    starts: Vec<u64>,
}

impl SampledChooser {
    /// Samples the first `live_vocab` tokens of each row at `sampling`, every
    /// draw keyed by `seed`, drafts accepted on `typical`.
    pub fn new(
        live_vocab: usize,
        sampling: Sampling,
        typical: TypicalAcceptance,
        seed: u64,
    ) -> Self {
        typical.assert_valid();
        Self {
            sampler: RowSampler::new(live_vocab, seed),
            sampling,
            typical,
            starts: Vec::new(),
        }
    }

    /// Where each sequence of the next step's cohort draws first, in the order
    /// of the step's `seqs`: the row at block position `j` of sequence `i`
    /// draws at `starts[i] + j`. A caller that counts its sequences' tokens
    /// passes each one's next token index, so no two tokens of a sequence
    /// share a draw.
    pub fn place(&mut self, starts: Vec<u64>) {
        self.starts = starts;
    }

    /// One token for each row of `logits`, sampled plain — no draft to test —
    /// row `m` drawn at `offsets[m]`. For a token no verify block scores, such
    /// as the one a prefill seeds decode with.
    pub fn sample_plain(&mut self, logits: &Tensor, offsets: &[u64]) -> Result<Vec<u32>> {
        let dials: Vec<SeqDials> = (0..offsets.len()).map(|m| self.dials(m)).collect();
        self.sampler.sample(logits, &dials, offsets)
    }

    fn dials(&self, row: usize) -> SeqDials {
        let Sampling {
            temperature,
            top_k,
            top_p,
        } = self.sampling;
        SeqDials::plain(temperature, top_k, top_p, row)
    }
}

impl TokenChooser for SampledChooser {
    fn choose(&mut self, logits: &Tensor, rows: &[SpecRow<'_>]) -> Result<Vec<u32>> {
        let mut dials = Vec::with_capacity(rows.len());
        let mut offsets = Vec::with_capacity(rows.len());
        for (m, row) in rows.iter().enumerate() {
            let Some(&start) = self.starts.get(row.seq) else {
                candle::bail!(
                    "SampledChooser: sequence {} of the cohort has no placed draw ({} placed)",
                    row.seq,
                    self.starts.len()
                );
            };
            dials.push(self.dials(m).with_draft(row.draft, self.typical));
            offsets.push(start + row.position as u64);
        }
        self.sampler.sample(logits, &dials, &offsets)
    }

    /// A row's draw is keyed by its placed offset and position, and nothing a
    /// commit does moves it.
    fn stateless(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::Device;

    const WARM: Sampling = Sampling {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
    };

    fn row(seq: usize, position: usize, draft: Option<u32>) -> SpecRow<'static> {
        SpecRow {
            seq,
            position,
            prefix: &[],
            draft,
        }
    }

    /// Row 0 splits its mass evenly between tokens 1 and 2, so its draft of 2
    /// clears the typical bar whatever it draws; row 1 is certain of token 0,
    /// so its draft of 1 — outside the distribution — is not taken; row 2 is
    /// the block's last row, which tests nothing.
    #[test]
    fn drafts_are_judged_by_the_typical_rule() -> Result<()> {
        let logits = Tensor::new(
            &[[0.0f32, 100.0, 100.0], [100.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
            &Device::Cpu,
        )?;
        let mut c = SampledChooser::new(3, WARM, TypicalAcceptance::MEDUSA, 42);
        c.place(vec![5]);
        let rows = [row(0, 0, Some(2)), row(0, 1, Some(1)), row(0, 2, None)];
        assert_eq!(c.choose(&logits, &rows)?, vec![2, 0, 0]);
        Ok(())
    }

    /// A row of a sequence the step did not place is refused rather than
    /// drawn at an offset another token already used.
    #[test]
    fn an_unplaced_sequence_is_refused() -> Result<()> {
        let logits = Tensor::new(&[[0.0f32, 1.0]], &Device::Cpu)?;
        let mut c = SampledChooser::new(2, WARM, TypicalAcceptance::MEDUSA, 42);
        c.place(vec![0]);
        assert!(c.choose(&logits, &[row(1, 0, None)]).is_err());
        Ok(())
    }

    /// The same placement draws the same tokens, so a run reproduces.
    #[test]
    fn a_placement_reproduces_its_draws() -> Result<()> {
        let logits = Tensor::new(&[[0.0f32; 16], [0.5f32; 16]], &Device::Cpu)?;
        let mut c = SampledChooser::new(16, WARM, TypicalAcceptance::MEDUSA, 9);
        c.place(vec![3, 70]);
        let rows = [row(0, 0, None), row(1, 0, None)];
        let first = c.choose(&logits, &rows)?;
        assert_eq!(c.choose(&logits, &rows)?, first);
        Ok(())
    }

    #[test]
    fn the_chooser_is_stateless() {
        let c = SampledChooser::new(2, WARM, TypicalAcceptance::MEDUSA, 42);
        assert!(c.stateless());
    }
}
