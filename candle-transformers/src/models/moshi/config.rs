//! PersonaPlex-7B's shape: the temporal transformer over frames, the depth
//! transformer over one frame's codebooks, and the streams they read and write.
//!
//! The figures are the released checkpoint's (`nvidia/personaplex-7b-v1`, read
//! from its tensor table and from its reference loader). PersonaPlex is Moshi
//! with the depth transformer predicting both audio streams: sixteen codebooks,
//! eight of its own voice and eight of the person's.

/// One transformer's shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransformerShape {
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    /// The gated FFN's hidden width: `linear_in` is `2 × ffn_hidden` rows.
    pub ffn_hidden: usize,
    /// Positions an attention reads back, itself included.
    pub context: usize,
}

impl TransformerShape {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.num_heads
    }
}

/// The front end's configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Over frames, with RoPE; one position a frame.
    pub temporal: TransformerShape,
    /// Over one frame's codebooks; no positional embedding, weights per step.
    pub depth: TransformerShape,
    /// Text tokens the model emits; its input table has one more, the start
    /// token.
    pub text_card: usize,
    /// Codes per audio codebook; the input tables have one more, the start
    /// token.
    pub audio_card: usize,
    /// Audio codebooks the temporal transformer reads: its own, then the
    /// person's.
    pub audio_codebooks: usize,
    /// Codebooks the depth transformer predicts a frame.
    pub depth_steps: usize,
    /// Per stream, text first then each audio codebook: frames a stream runs
    /// behind the frame it belongs to.
    pub delays: Vec<usize>,
    /// The text pad token, in the tokenizer's own vocabulary.
    pub text_pad: u32,
    /// RoPE's maximum period.
    pub rope_max_period: f64,
    /// The RMS norms' epsilon. They compute in F32.
    pub norm_eps: f64,
}

impl Config {
    /// `nvidia/personaplex-7b-v1`.
    pub fn personaplex_7b() -> Self {
        Self {
            temporal: TransformerShape {
                d_model: 4096,
                num_heads: 32,
                num_layers: 32,
                ffn_hidden: 11264,
                context: 2048,
            },
            depth: TransformerShape {
                d_model: 1024,
                num_heads: 16,
                num_layers: 6,
                ffn_hidden: 2816,
                context: 16,
            },
            text_card: 32000,
            audio_card: 2048,
            audio_codebooks: 16,
            depth_steps: 16,
            delays: vec![0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
            text_pad: 3,
            rope_max_period: 10_000.0,
            norm_eps: 1e-8,
        }
    }

    /// Streams in a frame: text, then every audio codebook.
    pub fn streams(&self) -> usize {
        1 + self.audio_codebooks
    }

    /// The text start token: one past the emitted vocabulary.
    pub fn text_start(&self) -> u32 {
        self.text_card as u32
    }

    /// The audio start token: one past a codebook's codes.
    pub fn audio_start(&self) -> u32 {
        self.audio_card as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The figures the checkpoint's tensor table fixes: `in_proj` is
    /// `3 × d_model` rows, `linear_in` `2 × ffn_hidden`, the depth transformer's
    /// attention stacked once per step.
    #[test]
    fn the_shape_is_the_checkpoints() {
        let c = Config::personaplex_7b();
        assert_eq!(3 * c.temporal.d_model, 12288);
        assert_eq!(2 * c.temporal.ffn_hidden, 22528);
        assert_eq!(c.temporal.head_dim(), 128);
        assert_eq!(c.depth_steps * 3 * c.depth.d_model, 49152);
        assert_eq!(c.depth_steps * c.depth.d_model, 16384);
        assert_eq!(2 * c.depth.ffn_hidden, 5632);
        assert_eq!(c.depth.head_dim(), 64);
        assert_eq!(c.streams(), 17);
        assert_eq!(c.delays.len(), c.streams());
        assert_eq!((c.text_start(), c.audio_start()), (32000, 2048));
    }
}
