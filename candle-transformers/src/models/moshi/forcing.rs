//! The text-forcing filter (`docs/npcd_discord_voice.md` §7.3): what the front
//! end's text token may be at a step, and which it is.
//!
//! The front end's text stream is what it is about to say, so choosing it
//! chooses its words. Each step's token comes from one of three states:
//!
//! | State | The token may be |
//! |---|---|
//! | **Listening** — the person is speaking | anything, as the model chooses |
//! | **Free** — nothing of Zen's queued | anything, for [`FREE_TOKENS`] word pieces since the person's line began; then only the pad |
//! | **Forced** — Zen's words queued | the pad, or the next queued piece |
//!
//! Free lets the front end open — "mm", "yeah, so" — with no facts of its
//! own, and the cap keeps one that ignores its prompt from answering itself.
//! Forced lets it choose *when* — a pause or the next piece — never *what*.
//!
//! Where every token is admitted, the call's sampler picks one, as the model
//! is sampled unforced. Where a pair is, the better of the two is taken: the
//! pair is gathered and compared on the logits' device, so nothing but the
//! chosen token comes back.

use std::collections::VecDeque;

use candle::{IndexOp, Result, Tensor, D};

use crate::generation::LogitsProcessor;

/// Word pieces the front end may say of its own once the person's line
/// began, before Zen's words arrive.
pub const FREE_TOKENS: usize = 6;

/// What the filter admits this step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admit {
    /// Every token.
    Any,
    /// The pad alone.
    Pad,
    /// The pad or the next queued piece.
    PadOr(u32),
}

/// The front end's text state for one call.
#[derive(Debug, Clone)]
pub struct TextForcing {
    pad: u32,
    queue: VecDeque<u32>,
    listening: bool,
    /// Pieces said of its own since the person's line began.
    free_said: usize,
    /// Queued pieces spoken since the queue last started, for cutting a
    /// spoken reply where an interruption left it.
    spoken: usize,
}

impl TextForcing {
    pub fn new(pad: u32) -> Self {
        Self {
            pad,
            queue: VecDeque::new(),
            listening: false,
            free_said: 0,
            spoken: 0,
        }
    }

    /// The person started or stopped speaking. A line beginning resets the
    /// count of pieces the front end may say of its own.
    pub fn set_listening(&mut self, listening: bool) {
        if listening && !self.listening {
            self.free_said = 0;
        }
        self.listening = listening;
    }

    /// Queue Zen's word pieces, in the front end's vocabulary.
    pub fn push(&mut self, pieces: impl IntoIterator<Item = u32>) {
        self.queue.extend(pieces);
    }

    /// Drop what is queued — an interruption — and say how many queued pieces
    /// were spoken.
    pub fn clear(&mut self) -> usize {
        self.queue.clear();
        std::mem::take(&mut self.spoken)
    }

    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    /// What this step admits.
    pub fn admit(&self) -> Admit {
        if self.listening {
            Admit::Any
        } else if let Some(&next) = self.queue.front() {
            Admit::PadOr(next)
        } else if self.free_said < FREE_TOKENS {
            Admit::Any
        } else {
            Admit::Pad
        }
    }

    /// Choose this step's token from `logits`, `[text_card]`, `sampler`
    /// picking where any token is admitted, and advance: a forced piece chosen
    /// leaves the queue, a free piece counts against the cap.
    pub fn choose(&mut self, logits: &Tensor, sampler: &mut LogitsProcessor) -> Result<u32> {
        let admit = self.admit();
        let token = match admit {
            Admit::Any => sampler.sample(logits)?,
            Admit::Pad => self.pad,
            Admit::PadOr(next) => {
                let pair = Tensor::new(&[self.pad, next], logits.device())?;
                let i = logits
                    .index_select(&pair, 0)?
                    .argmax(D::Minus1)?
                    .to_scalar::<u32>()?;
                if i == 0 {
                    self.pad
                } else {
                    next
                }
            }
        };
        match admit {
            Admit::PadOr(next) if token == next => {
                self.queue.pop_front();
                self.spoken += 1;
            }
            Admit::Any if !self.listening && token != self.pad => self.free_said += 1,
            _ => {}
        }
        Ok(token)
    }
}

/// `logits` with one row per slot, `[slots, text_card]`: each slot's choice,
/// with its own sampler.
pub fn choose_all(
    forcing: &mut [TextForcing],
    samplers: &mut [LogitsProcessor],
    logits: &Tensor,
) -> Result<Vec<u32>> {
    forcing
        .iter_mut()
        .zip(samplers.iter_mut())
        .enumerate()
        .map(|(s, (f, sampler))| f.choose(&logits.i(s)?, sampler))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::Sampling;
    use candle::Device;

    const PAD: u32 = 3;

    /// Logits over eight tokens, highest at `top`, the pad second.
    fn logits(top: u32) -> Tensor {
        let mut v = vec![0.0f32; 8];
        v[top as usize] = 5.0;
        v[PAD as usize] = v[PAD as usize].max(2.0);
        Tensor::new(v, &Device::Cpu).unwrap()
    }

    /// A sampler that takes the top token, so a free choice is exact.
    fn greedy() -> LogitsProcessor {
        LogitsProcessor::from_sampling(0, Sampling::ArgMax)
    }

    /// **Listening admits anything**: the model's own top token, whatever is
    /// queued.
    #[test]
    fn listening_admits_any_token() {
        let (mut f, mut s) = (TextForcing::new(PAD), greedy());
        f.push([6]);
        f.set_listening(true);
        assert_eq!(f.admit(), Admit::Any);
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), 1);
        assert_eq!(
            f.queued(),
            1,
            "a listening step takes nothing from the queue"
        );
    }

    /// **Free admits anything for six pieces, then only the pad**; pads do
    /// not count, and the next line resets the count.
    #[test]
    fn free_admits_six_pieces_then_the_pad() {
        let (mut f, mut s) = (TextForcing::new(PAD), greedy());
        f.set_listening(true);
        f.set_listening(false);
        for _ in 0..FREE_TOKENS {
            assert_eq!(f.choose(&logits(PAD), &mut s).unwrap(), PAD);
            assert_eq!(f.choose(&logits(1), &mut s).unwrap(), 1);
        }
        assert_eq!(f.admit(), Admit::Pad);
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), PAD);
        f.set_listening(true);
        f.set_listening(false);
        assert_eq!(f.admit(), Admit::Any);
    }

    /// **Forced admits the pad or the next piece, nothing else**: the model's
    /// top token is neither, so the better of the two is taken; the piece
    /// leaves the queue only when it is said, and is counted as spoken.
    #[test]
    fn forced_admits_the_pad_or_the_next_piece() {
        let (mut f, mut s) = (TextForcing::new(PAD), greedy());
        f.push([6, 7]);
        assert_eq!(f.admit(), Admit::PadOr(6));
        // Top token 1 is not admitted; the pad (2.0) beats piece 6 (0.0).
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), PAD);
        assert_eq!(f.queued(), 2);
        // Piece 6 on top is said.
        assert_eq!(f.choose(&logits(6), &mut s).unwrap(), 6);
        assert_eq!(f.admit(), Admit::PadOr(7));
        // An interruption drops the rest and reports one piece spoken.
        assert_eq!(f.clear(), 1);
        assert_eq!(f.queued(), 0);
    }

    /// Each slot chooses from its own row.
    #[test]
    fn each_slot_chooses_from_its_row() {
        let rows = Tensor::stack(&[logits(1), logits(5)], 0).unwrap();
        let mut f = vec![TextForcing::new(PAD), TextForcing::new(PAD)];
        let mut s = vec![greedy(), greedy()];
        f[1].push([5]);
        assert_eq!(choose_all(&mut f, &mut s, &rows).unwrap(), [1, 5]);
    }
}
