//! Kyutai's decoding loop (`moshi-core`'s `asr.rs`), greedy: codes in, word
//! pieces out.
//!
//! Each step feeds the model:
//! - **the previous step's codes.** The audio runs one step behind: the first
//!   step reads the pad code (one past a codebook's codes) in every codebook;
//! - **its own previous word piece,** the text start token (one past the
//!   vocabulary) at the first step.
//!
//! The argmax is the step's word piece. Piece 3 is the pad and piece 0 a word's
//! end; every other piece is part of a word. The words run about half a second
//! behind the speech, so the last ones are written only once the audio after
//! them is fed — a caller transcribing a recording ends it with silence.

use candle::{DType, Device, IndexOp, Result, D};

use super::model::Stt;

/// The pad and word-end pieces, which carry no text.
const PAD: u32 = 3;
const WORD_END: u32 = 0;

/// The extra head whose first class is the end of the person's turn.
///
/// All four heads' first classes rise once the person has stopped — pauses
/// over longer and longer horizons, by their spread. This one separates the
/// two best on real speech (`tests_speech::the_end_of_a_turn_is_heard`): at
/// most 0.086 averaged over an utterance, at least 0.973 half a second after
/// it, against head 0's 0.307 during the third utterance's speech, which would
/// end a line mid-sentence.
pub const END_OF_TURN_HEAD: usize = 2;

/// What a recording said.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    /// Every word piece, in order.
    pub pieces: Vec<u32>,
    /// Per step, each extra head's probability of its first class.
    pub extra: Vec<Vec<f32>>,
}

impl Stt {
    /// Transcribe one recording's codes, `codes[k][t]` for each of the 32
    /// codebooks, in one call slot on `dev`.
    pub fn transcribe(&self, codes: &[Vec<u32>], dev: &Device) -> Result<Transcript> {
        let cfg = self.config();
        if codes.len() != cfg.audio_codebooks {
            candle::bail!(
                "the transcriber reads {} codebooks, got {}",
                cfg.audio_codebooks,
                codes.len()
            );
        }
        let frames = codes.first().map_or(0, Vec::len);
        let mut cache = self.new_cache(1, dev)?;
        let mut previous = cfg.text_start();
        let mut pieces = Vec::new();
        let mut extra = Vec::with_capacity(frames);
        for t in 0..frames {
            let mut frame = Vec::with_capacity(1 + codes.len());
            frame.push(Some(previous));
            frame.extend(codes.iter().map(|row| {
                Some(if t == 0 {
                    cfg.audio_start()
                } else {
                    row[t - 1]
                })
            }));
            let step = self.step(&[frame], &mut cache)?;
            let piece = step.text.i(0)?.argmax(D::Minus1)?.to_scalar::<u32>()?;
            if piece != PAD && piece != WORD_END {
                pieces.push(piece);
            }
            // Read back to the host as F32, whatever the activations' type.
            extra.push(
                step.extra
                    .iter()
                    .map(|h| h.i((0, 0))?.to_dtype(DType::F32)?.to_scalar::<f32>())
                    .collect::<Result<_>>()?,
            );
            previous = piece;
        }
        Ok(Transcript { pieces, extra })
    }
}
