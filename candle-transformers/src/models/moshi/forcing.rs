//! The text-forcing filter (`docs/npcd_discord_voice.md` §7.3): what the front
//! end's text token may be at a step, and which it is.
//!
//! The front end's text stream is what it is about to say, so choosing it
//! chooses its words. The stream is pads between words, and each word opens
//! with the end-of-padding token on the step before its first piece; the
//! word's pieces follow on consecutive steps. Each step's token comes from
//! one of four states:
//!
//! | State | The token may be |
//! |---|---|
//! | **Saying** — a queued word is open | its next piece |
//! | **Forced** — Zen's words queued, the person quiet | the pad, or the end of padding, which opens the next word; after [`WAIT_STEPS`] pads, the end of padding |
//! | **Own** — otherwise | anything, for [`FREE_TOKENS`] word pieces since the person began speaking; then only the pad |
//!
//! Own lets the front end back-channel while the person speaks and open when
//! they stop — "mm", "yeah, so" — with no facts of its own; the cap keeps one
//! that ignores its prompt from answering itself, over the person or after
//! them. Forced lets it choose *when* — a pause or the next word — never
//! *what*, and the pause is its own for at most [`WAIT_STEPS`]: then the
//! filter opens the word. A front end that has already answered in its own
//! words does not hand itself another turn, and would never say Zen's.
//!
//! Where every token is admitted, the call's sampler picks one, as the model
//! is sampled unforced. Where a pair is, the better of the two is taken: the
//! pair is gathered and compared on the logits' device, so nothing but the
//! chosen token comes back.

use std::collections::VecDeque;

use candle::{IndexOp, Result, Tensor, D};

use crate::generation::LogitsProcessor;

/// Word pieces the front end may say of its own once the person began
/// speaking: back-channels over them, and an opening after.
pub const FREE_TOKENS: usize = 6;
/// Steps the front end may pause before Zen's next word, 320 ms, before the
/// filter opens it.
pub const WAIT_STEPS: usize = 4;

/// What the filter admits this step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admit {
    /// Every token.
    Any,
    /// The pad alone.
    Pad,
    /// The pad, or the end of padding, which opens the next queued word.
    PadOrOpen,
    /// The end of padding alone: the pause has run its length.
    Open,
    /// The open word's next piece alone.
    Piece(u32),
}

/// The front end's text state for one call.
#[derive(Debug, Clone)]
pub struct TextForcing {
    pad: u32,
    epad: u32,
    /// Zen's words not yet opened, each its pieces.
    queue: VecDeque<Vec<u32>>,
    /// The open word's pieces still to say.
    word: VecDeque<u32>,
    listening: bool,
    /// Steps paused with a word queued and the person quiet.
    waited: usize,
    /// Pieces said of its own since the person began speaking.
    free_said: usize,
    /// Queued pieces spoken since the queue last started, for cutting a
    /// spoken reply where an interruption left it.
    spoken: usize,
}

impl TextForcing {
    /// The filter over a text stream whose pad is `pad` and whose end of
    /// padding is `epad`. A call opens before the person has spoken, so with
    /// nothing of its own to say: the allowance starts spent.
    pub fn new(pad: u32, epad: u32) -> Self {
        Self {
            pad,
            epad,
            queue: VecDeque::new(),
            word: VecDeque::new(),
            listening: false,
            waited: 0,
            free_said: FREE_TOKENS,
            spoken: 0,
        }
    }

    /// The person started or stopped speaking. Starting resets the count of
    /// pieces the front end may say of its own; either starts the pause
    /// before Zen's next word afresh.
    pub fn set_listening(&mut self, listening: bool) {
        if listening && !self.listening {
            self.free_said = 0;
        }
        self.listening = listening;
        self.waited = 0;
    }

    /// Queue Zen's words, each its pieces in the front end's vocabulary. Words
    /// pushed onto an empty queue start it again, so the count of pieces spoken
    /// is this reply's alone.
    pub fn push(&mut self, words: impl IntoIterator<Item = Vec<u32>>) {
        if self.queued() == 0 {
            self.spoken = 0;
        }
        self.queue
            .extend(words.into_iter().filter(|w| !w.is_empty()));
    }

    /// Drop what is queued, the open word with it — an interruption — and
    /// say how many queued pieces were spoken.
    pub fn clear(&mut self) -> usize {
        self.queue.clear();
        self.word.clear();
        std::mem::take(&mut self.spoken)
    }

    /// Pieces queued and not yet said, the open word's included.
    pub fn queued(&self) -> usize {
        self.word.len() + self.queue.iter().map(Vec::len).sum::<usize>()
    }

    /// What this step admits.
    pub fn admit(&self) -> Admit {
        if let Some(&next) = self.word.front() {
            Admit::Piece(next)
        } else if !self.listening && !self.queue.is_empty() {
            if self.waited < WAIT_STEPS {
                Admit::PadOrOpen
            } else {
                Admit::Open
            }
        } else if self.free_said < FREE_TOKENS {
            Admit::Any
        } else {
            Admit::Pad
        }
    }

    /// Choose this step's token from `logits`, `[text_card]`, `sampler`
    /// picking where any token is admitted, and advance: the end of padding
    /// opens the next queued word, a forced piece leaves it, and a piece of
    /// its own counts against the cap.
    pub fn choose(&mut self, logits: &Tensor, sampler: &mut LogitsProcessor) -> Result<u32> {
        Ok(match self.admit() {
            Admit::Any => {
                let token = sampler.sample(logits)?;
                if token != self.pad && token != self.epad {
                    self.free_said += 1;
                }
                token
            }
            Admit::Pad => self.pad,
            Admit::PadOrOpen => {
                let pair = Tensor::new(&[self.pad, self.epad], logits.device())?;
                let open = logits
                    .index_select(&pair, 0)?
                    .argmax(D::Minus1)?
                    .to_scalar::<u32>()?
                    == 1;
                if open {
                    self.open()
                } else {
                    self.waited += 1;
                    self.pad
                }
            }
            Admit::Open => self.open(),
            Admit::Piece(next) => {
                self.word.pop_front();
                self.spoken += 1;
                next
            }
        })
    }

    /// Open the next queued word: the end of padding.
    fn open(&mut self) -> u32 {
        self.word = self.queue.pop_front().unwrap_or_default().into();
        self.waited = 0;
        self.epad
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
    const EPAD: u32 = 0;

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

    fn forcing() -> (TextForcing, LogitsProcessor) {
        (TextForcing::new(PAD, EPAD), greedy())
    }

    /// **Listening admits the model's own token**: its top token, whatever is
    /// queued — Zen's words wait for the person to stop.
    #[test]
    fn listening_admits_any_token() {
        let (mut f, mut s) = forcing();
        f.push([vec![6]]);
        f.set_listening(true);
        assert_eq!(f.admit(), Admit::Any);
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), 1);
        assert_eq!(
            f.queued(),
            1,
            "a listening step takes nothing from the queue"
        );
    }

    /// **The front end's own words are six pieces, then only the pad**; pads
    /// and the end of padding do not count, and the person speaking again
    /// resets the count.
    #[test]
    fn free_admits_six_pieces_then_the_pad() {
        let (mut f, mut s) = forcing();
        assert_eq!(
            f.admit(),
            Admit::Pad,
            "a call opens before the person spoke"
        );
        f.set_listening(true);
        f.set_listening(false);
        for _ in 0..FREE_TOKENS {
            assert_eq!(f.choose(&logits(PAD), &mut s).unwrap(), PAD);
            assert_eq!(f.choose(&logits(EPAD), &mut s).unwrap(), EPAD);
            assert_eq!(f.choose(&logits(1), &mut s).unwrap(), 1);
        }
        assert_eq!(f.admit(), Admit::Pad);
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), PAD);
        f.set_listening(true);
        f.set_listening(false);
        assert_eq!(f.admit(), Admit::Any);
    }

    /// **The cap holds over the person's speech**: a front end answering
    /// while they talk has said its six pieces, and says nothing more of its
    /// own until they start again.
    #[test]
    fn the_cap_holds_while_listening() {
        let (mut f, mut s) = forcing();
        f.set_listening(true);
        for _ in 0..FREE_TOKENS {
            assert_eq!(f.choose(&logits(1), &mut s).unwrap(), 1);
        }
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), PAD);
        f.set_listening(false);
        assert_eq!(f.admit(), Admit::Pad, "stopping does not reset it");
    }

    /// **Forced admits the pad or the end of padding, and the end of padding
    /// opens the next word, whose pieces are said in order**: the model's top
    /// token is neither, so the better of the two is taken; a word leaves the
    /// queue piece by piece, each counted as spoken.
    #[test]
    fn forced_opens_each_word_and_says_its_pieces() {
        let (mut f, mut s) = forcing();
        f.push([vec![6, 7], vec![5]]);
        assert_eq!(f.admit(), Admit::PadOrOpen);
        // Top token 1 is not admitted; the pad (2.0) beats the end of padding (0.0).
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), PAD);
        assert_eq!(f.queued(), 3);
        // The end of padding on top opens the first word.
        assert_eq!(f.choose(&logits(EPAD), &mut s).unwrap(), EPAD);
        // Its pieces follow whatever the model would have chosen.
        assert_eq!(f.choose(&logits(PAD), &mut s).unwrap(), 6);
        assert_eq!(f.admit(), Admit::Piece(7));
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), 7);
        assert_eq!(f.admit(), Admit::PadOrOpen);
        assert_eq!(f.queued(), 1);
        // An interruption drops the rest and reports two pieces spoken.
        assert_eq!(f.clear(), 2);
        assert_eq!(f.queued(), 0);
    }

    /// **The spoken count is the current reply's**: a reply said through, then
    /// a second one interrupted after one piece, reports the one piece of the
    /// second, not every piece since the call began.
    #[test]
    fn the_spoken_count_starts_again_with_each_reply() {
        let (mut f, mut s) = forcing();
        f.push([vec![6, 7]]);
        f.choose(&logits(EPAD), &mut s).unwrap();
        f.choose(&logits(1), &mut s).unwrap();
        f.choose(&logits(1), &mut s).unwrap();
        assert_eq!(f.queued(), 0, "the first reply is said through");
        f.push([vec![5, 4]]);
        f.choose(&logits(EPAD), &mut s).unwrap();
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), 5);
        assert_eq!(f.clear(), 1, "one piece of the second reply");
    }

    /// **The pause before a word is the model's for four steps**: then the
    /// filter opens the word, and the next word's pause starts afresh.
    #[test]
    fn a_pause_runs_four_steps_then_the_word_opens() {
        let (mut f, mut s) = forcing();
        f.push([vec![6], vec![7]]);
        for _ in 0..WAIT_STEPS {
            assert_eq!(f.choose(&logits(PAD), &mut s).unwrap(), PAD);
        }
        assert_eq!(f.admit(), Admit::Open);
        assert_eq!(f.choose(&logits(PAD), &mut s).unwrap(), EPAD);
        assert_eq!(f.choose(&logits(PAD), &mut s).unwrap(), 6);
        assert_eq!(f.admit(), Admit::PadOrOpen);
        f.choose(&logits(PAD), &mut s).unwrap();
        f.set_listening(false);
        assert_eq!(f.admit(), Admit::PadOrOpen, "the pause starts afresh");
    }

    /// **An open word is said through, even over the person's speech**; an
    /// interruption is the call's to make, by clearing.
    #[test]
    fn an_open_word_is_said_through() {
        let (mut f, mut s) = forcing();
        f.push([vec![6, 7]]);
        f.choose(&logits(EPAD), &mut s).unwrap();
        f.choose(&logits(1), &mut s).unwrap();
        f.set_listening(true);
        assert_eq!(f.choose(&logits(1), &mut s).unwrap(), 7);
        assert_eq!(f.admit(), Admit::Any);
    }

    /// Each slot chooses from its own row.
    #[test]
    fn each_slot_chooses_from_its_row() {
        let rows = Tensor::stack(&[logits(1), logits(EPAD)], 0).unwrap();
        let mut f = vec![TextForcing::new(PAD, EPAD), TextForcing::new(PAD, EPAD)];
        let mut s = vec![greedy(), greedy()];
        f[0].set_listening(true);
        f[1].push([vec![5]]);
        assert_eq!(choose_all(&mut f, &mut s, &rows).unwrap(), [1, EPAD]);
    }
}
