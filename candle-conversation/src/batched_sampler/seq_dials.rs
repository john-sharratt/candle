//! Each row's kernel dials, read from its config.
//!
//! Each row samples on its own config, so one row's EOS ramp or temperature
//! cannot reach another row in a wave that mixes configs. Building a row
//! resolves the same optional settings the scalar path resolves, so a row in a
//! mixed wave behaves as it would in a uniform one. A segment-close token of -1
//! turns that path off for the row alone.
//!
//! Before per-row dials existed the kernel took these dials as scalars from the
//! first row's config and applied them to the whole launch, so a wave that
//! mixed configs — a deliberating turn beside an impulsive one, a narrator
//! beside a reflection — sampled every row at whichever config sorted first,
//! and one row's EOS ramp could cut another's turn off after a single token.

use super::*;

/// Read one row's dials from its config, resolving the same Option/gate logic
/// the scalar path applies (DRY defaults, the dynamic-EOS gate, the
/// segment-close-active gate) so a per-row wave behaves identically to a
/// uniform one row-for-row. The row samples `logits_row` of the dispatch's
/// logits block, and tests no draft until [`SeqDials::with_draft`] gives it
/// one.
pub(super) fn dials_from_config(c: &SamplingConfig, logits_row: usize) -> SeqDials {
    let (dry_multiplier, dry_base, dry_allowed_length, dry_range) = match &c.dry {
        Some(d) => (d.multiplier, d.base, d.allowed_length, d.range),
        None => (0.0, 1.75, 2, 0),
    };
    let (eos_ramp_start, eos_ramp_len, eos_boost_max_multiplier) = if c.dynamic_eos_boost {
        (c.eos_ramp_start, c.eos_ramp_len, c.eos_boost_max_multiplier)
    } else {
        (0, 0, 0.0)
    };
    let (
        segment_close_boost,
        segment_close_token_id,
        segment_close_ramp_start,
        segment_close_ramp_len,
        segment_close_max_multiplier,
    ) = if c.segment_close_boost != 0.0 && c.segment_close_token_id >= 0 {
        (
            c.segment_close_boost,
            c.segment_close_token_id,
            c.segment_close_ramp_start,
            c.segment_close_ramp_len,
            c.segment_close_max_multiplier,
        )
    } else {
        // Disabled for this row: -1 token id keeps the kernel's per-row
        // segment-close path off even when a co-batched row has it on.
        (0.0, -1, 0, 0, 0.0)
    };
    SeqDials {
        repeat_penalty: c.repeat_penalty,
        frequency_penalty: c.frequency_penalty,
        presence_penalty: c.presence_penalty,
        dry_multiplier,
        dry_base,
        dry_allowed_length,
        dry_range,
        eos_boost: c.eos_boost,
        eos_ramp_start,
        eos_ramp_len,
        eos_boost_max_multiplier,
        cross_turn_penalty: c.cross_turn_penalty,
        segment_close_boost,
        segment_close_token_id,
        segment_close_ramp_start,
        segment_close_ramp_len,
        segment_close_max_multiplier,
        segment_temp_boost: c.segment_temp_boost,
        ..SeqDials::plain(c.temperature, c.top_k, c.top_p, logits_row)
    }
}
