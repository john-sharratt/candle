//! Version-2 signatures for tests and offline harnesses: a record, a history, a
//! stored window and a probe, each from a fill value or a seed, under
//! Qwen4Exp's parameters. A seeded record is a real signature of a real Q, and
//! the seeded probe of the same seed is the probe that finds it.

use std::sync::Arc;

use super::super::SigWindow;
use super::capture::sign_token;
use super::models::qwen4exp;
use super::probe::{live_rows, ProbeRows};
use super::record::{encode_history, SigRecord, SIG_BYTES};
use super::SIG_LAYERS;

/// Publish Qwen4Exp's parameters as this process's, as an engine would: every
/// fixture is stamped with them.
pub fn activate() {
    super::set_active_params(qwen4exp::params());
}

/// A record every byte of which is `fill`.
pub fn record(fill: u8) -> SigRecord {
    SigRecord([fill; SIG_BYTES])
}

/// A history of `sigs`, stamped with Qwen4Exp's parameters.
pub fn history(sigs: &[SigRecord]) -> Vec<u8> {
    encode_history(&qwen4exp::params(), sigs)
}

/// A stored window holding `sigs`.
pub fn window(sigs: &[SigRecord]) -> SigWindow {
    SigWindow::new(Arc::from(history(sigs))).expect("a stored window")
}

/// A probe token whose every value is `fill`, at scale 1.
pub fn probe(fill: i8) -> ProbeRows {
    ProbeRows {
        values: std::array::from_fn(|_| vec![fill; 512]),
        scales: std::array::from_fn(|_| vec![1.0; 2]),
    }
}

/// A token's Q at the three signed layers from `seed`: every value a multiple
/// of ⅛ from −8 to 8, from a hash.
pub fn seeded_q(seed: u64) -> [Vec<f32>; SIG_LAYERS] {
    [0u64, 1, 2].map(|l| {
        (0..512u64)
            .map(|d| {
                let mut x = seed
                    .wrapping_mul(1_000_003)
                    .wrapping_add(l * 7_919)
                    .wrapping_add(d * 104_729);
                x ^= x >> 13;
                x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                x ^= x >> 29;
                ((x % 129) as f32 - 64.0) / 8.0
            })
            .collect()
    })
}

/// The record of the token whose Q is [`seeded_q`]`(seed)`, its token id the
/// seed's low 32 bits.
pub fn seeded_record(seed: u64) -> SigRecord {
    let q = seeded_q(seed);
    sign_token(&qwen4exp::params(), [&q[0], &q[1], &q[2]], seed as u32)
}

/// The live probe rows of the token whose Q is [`seeded_q`]`(seed)`: the
/// probe that finds [`seeded_record`]`(seed)`.
pub fn seeded_rows(seed: u64) -> ProbeRows {
    let q = seeded_q(seed);
    live_rows(&qwen4exp::params(), [&q[0], &q[1], &q[2]])
}

const _: () = assert!(SIG_LAYERS == 3);
