//! The per-row dials the sampling kernel reads, in the exact layout of its C
//! twin.
//!
//! The kernel reads these entries back as the C struct, so every field is a
//! 4-byte `f32`, `i32` or `u32` with no padding, and a compile-time check pins
//! the size. A plain row samples at its temperature and truncation with every
//! penalty, ramp and segment path off; a caller with penalties fills those
//! fields in over it. A segment-close token of -1 turns that path off for the
//! row alone, and a draft of -1 makes the row test none.

use super::TypicalAcceptance;

/// Per-row sampling dials, uploaded as a `[rows]` array and read by the kernel
/// at `seq_dials[row]`, so every row samples on its own config.
///
/// **The C twin is `SeqDials` in `batched_sampling/sampling_types.cuh`.** The
/// kernel reads these bytes back as that struct, so the field order and types
/// here must match it exactly. The EOS id, the row stride and the live
/// vocabulary are not here: they are the same across a launch and stay scalar.
///
/// `typical_draft` is the proposal a speculative verify row tests (-1 on any
/// other row), accepted on `typical_eps`/`typical_delta` when the sample did
/// not land on it ([`TypicalAcceptance`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeqDials {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: i32,
    pub dry_range: i32,
    pub eos_boost: f32,
    pub eos_ramp_start: i32,
    pub eos_ramp_len: i32,
    pub eos_boost_max_multiplier: f32,
    pub cross_turn_penalty: f32,
    pub segment_close_boost: f32,
    pub segment_close_token_id: i32,
    pub segment_close_ramp_start: i32,
    pub segment_close_ramp_len: i32,
    pub segment_close_max_multiplier: f32,
    pub segment_temp_boost: f32,
    pub typical_draft: i32,
    pub typical_eps: f32,
    pub typical_delta: f32,
    /// The row of the logits block this entry samples. A dispatch whose other
    /// rows are resolved elsewhere (a grammar allow-list) hands the kernel the
    /// whole block and names each kernel row's source here, rather than
    /// gathering the kernel rows into a compacted copy first.
    pub logits_row: i32,
    /// The device address of the row's allowed-token bitmap, low word first,
    /// or zero for none.
    pub allowed_bits_lo: u32,
    pub allowed_bits_hi: u32,
}

// The kernel reads this struct as a flat run of 4-byte words, one struct per
// row, and casts back to the identically laid-out CUDA `SeqDials`. If the size
// drifts from the CUDA side the kernel reads a row at the wrong stride, so pin
// it: 27 fields × 4 bytes.
const _: () = assert!(std::mem::size_of::<SeqDials>() == 108);

impl SeqDials {
    /// A row of logits block row `logits_row` sampled at `temperature`, top-k
    /// `top_k` (0 = off) and nucleus `top_p` (1.0 = off), with every penalty,
    /// EOS ramp and segment path off and no draft to test. A temperature of
    /// zero is the row's argmax.
    pub fn plain(temperature: f32, top_k: i32, top_p: f32, logits_row: usize) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_range: 0,
            eos_boost: 0.0,
            eos_ramp_start: 0,
            eos_ramp_len: 0,
            eos_boost_max_multiplier: 0.0,
            cross_turn_penalty: 0.0,
            segment_close_boost: 0.0,
            segment_close_token_id: -1,
            segment_close_ramp_start: 0,
            segment_close_ramp_len: 0,
            segment_close_max_multiplier: 0.0,
            segment_temp_boost: 0.0,
            typical_draft: -1,
            typical_eps: 0.0,
            typical_delta: 0.0,
            logits_row: logits_row as i32,
            allowed_bits_lo: 0,
            allowed_bits_hi: 0,
        }
    }

    /// This row is a speculative verify row testing `draft` on `typical`. A
    /// `None` draft leaves the row a plain one.
    pub fn with_draft(mut self, draft: Option<u32>, typical: TypicalAcceptance) -> Self {
        if let Some(d) = draft {
            self.typical_draft = d as i32;
            self.typical_eps = typical.epsilon;
            self.typical_delta = typical.delta;
        }
        self
    }

    /// `dials` as the 4-byte words the kernel reads.
    pub fn words(dials: &[SeqDials]) -> &[i32] {
        const WORDS: usize = std::mem::size_of::<SeqDials>() / 4;
        // SAFETY: `SeqDials` is `#[repr(C)]` with only 4-byte fields and no
        // padding, so a contiguous slice of them is a valid `[i32]` of
        // `len * WORDS` words at the same alignment.
        unsafe { std::slice::from_raw_parts(dials.as_ptr() as *const i32, dials.len() * WORDS) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain row's words, as the kernel reads them: the sampling dials, then
    /// every penalty neutral, the segment-close token -1, no draft, its row.
    #[test]
    fn a_plain_rows_words_are_the_kernels_neutral_dials() {
        let d = SeqDials::plain(0.7, 20, 0.8, 3);
        let words = SeqDials::words(std::slice::from_ref(&d));
        let f = |x: f32| x.to_bits() as i32;
        assert_eq!(
            words,
            &[
                f(0.7),
                20,
                f(0.8),
                f(1.0),
                f(0.0),
                f(0.0),
                f(0.0),
                f(1.75),
                2,
                0,
                f(0.0),
                0,
                0,
                f(0.0),
                f(0.0),
                f(0.0),
                -1,
                0,
                0,
                f(0.0),
                f(0.0),
                -1,
                f(0.0),
                f(0.0),
                3,
                0,
                0,
            ]
        );
    }

    /// A draft sets the three typical words and nothing else; no draft
    /// leaves the row plain.
    #[test]
    fn a_draft_sets_only_the_typical_words() {
        let plain = SeqDials::plain(0.7, 20, 0.8, 1);
        let drafted = plain.with_draft(Some(77), TypicalAcceptance::MEDUSA);
        assert_eq!(
            (
                drafted.typical_draft,
                drafted.typical_eps,
                drafted.typical_delta
            ),
            (77, 0.09, 0.3)
        );
        assert_eq!(
            SeqDials {
                typical_draft: -1,
                typical_eps: 0.0,
                typical_delta: 0.0,
                ..drafted
            },
            plain
        );
        assert_eq!(plain.with_draft(None, TypicalAcceptance::MEDUSA), plain);
    }
}
