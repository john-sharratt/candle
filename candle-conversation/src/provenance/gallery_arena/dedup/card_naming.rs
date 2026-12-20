//! The codebook's naming of many turns at once on the card
//! (`prov_dedup_codes.cu`, `docs/gallery_dedup.md` §2).
//!
//! The turns' sign words — 24 a token, the part of a record the codebook names
//! it by — go up in batches of [`BATCH_TOKENS`], each batch one naming (four
//! launches), and each turn's codes come back in its own place. The naming is
//! the host's ([`Codebook::code`]) exactly: integer distances, the first code
//! on a tie.

use std::ffi::c_void;
use std::time::{Duration, Instant};

use candle::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
use candle::cuda_backend::{Held, WrapErr};
use candle::{CudaDevice, Result};
use candle_kernels::provenance::{prov_dedup_codes_scratch, run_prov_dedup_codes};
use rayon::prelude::*;

use super::super::turn_sigs::SIGN_WORDS_PER_TOKEN;
use super::super::TurnSigs;
use super::Codebook;

/// Tokens one naming takes, at most: 48 MiB of sign words, so its launches
/// fill the card. A turn longer than this is named alone.
pub const BATCH_TOKENS: usize = 1 << 18;

/// Turns' codes, in their order, and where the time went: reading their
/// signatures, and naming them on the card (the upload, the launches and the
/// codes back).
pub(super) struct Named {
    pub codes: Vec<Vec<u32>>,
    pub read: Duration,
    pub name: Duration,
}

/// A codebook's tables on the card, uploaded once for every naming of a call.
pub(in super::super) struct CardBook {
    coarse: Held<u64>,
    fine: Held<u64>,
    fine_start: Held<i32>,
    n_coarse: usize,
    fanout: usize,
}

impl CardBook {
    /// `book`'s tables, on `dev`.
    pub(in super::super) fn upload(dev: &CudaDevice, book: &Codebook) -> Result<Self> {
        if book.width() != SIGN_WORDS_PER_TOKEN {
            candle::bail!(
                "dedup naming: a codebook of {} words a token, a signature carries \
                 {SIGN_WORDS_PER_TOKEN}",
                book.width()
            );
        }
        let (fine, fine_start) = book.fine_table();
        Ok(Self {
            coarse: Held::from_host(dev, book.coarse())?,
            // A codebook whose every fine code is empty still passes the
            // kernel a table to point at.
            fine: Held::from_host(dev, if fine.is_empty() { &[0u64][..] } else { &fine })?,
            fine_start: Held::from_host(dev, &fine_start)?,
            n_coarse: book.coarse().len() / book.width(),
            fanout: book.fanout(),
        })
    }
}

/// The codes of `words` — tokens' sign words, [`SIGN_WORDS_PER_TOKEN`] a
/// token, at most [`BATCH_TOKENS`] tokens — named by `book` in one naming.
pub(in super::super) fn name_words(
    dev: &CudaDevice,
    book: &CardBook,
    words: &[u64],
) -> Result<Vec<u32>> {
    let n = words.len() / SIGN_WORDS_PER_TOKEN;
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > BATCH_TOKENS || !words.len().is_multiple_of(SIGN_WORDS_PER_TOKEN) {
        candle::bail!(
            "dedup naming: {} words is not a naming of at most {BATCH_TOKENS} tokens",
            words.len()
        );
    }
    let stream = dev.cuda_stream();
    let _eager = dev.pause_capture()?;
    let d_words = Held::from_host(dev, words)?;
    // SAFETY: the launches write every code, and nothing of the scratch is read
    // before they write it.
    let mut d_codes = unsafe { Held::<u32>::alloc(dev, n)? };
    let mut d_scratch =
        unsafe { Held::<u8>::alloc(dev, prov_dedup_codes_scratch(n as i32).max(1))? };
    let rc = {
        let (p_words, _a) = d_words.device_ptr(&stream);
        let (p_coarse, _b) = book.coarse.device_ptr(&stream);
        let (p_fine, _c) = book.fine.device_ptr(&stream);
        let (p_start, _d) = book.fine_start.device_ptr(&stream);
        let (p_scratch, _e) = d_scratch.device_ptr_mut(&stream);
        let (p_codes, _f) = d_codes.device_ptr_mut(&stream);
        // SAFETY: every buffer is sized as the launcher's contract states:
        // records of 24 words with the signs at word 0, the codebook's tables,
        // the scratch from `prov_dedup_codes_scratch`.
        unsafe {
            run_prov_dedup_codes(
                p_words as *const u64,
                SIGN_WORDS_PER_TOKEN as i32,
                0,
                n as i32,
                p_coarse as *const u64,
                book.n_coarse as i32,
                p_fine as *const u64,
                p_start as *const i32,
                book.fanout as i32,
                p_scratch as *mut c_void,
                p_codes as *mut u32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        let _ = stream.synchronize();
        candle::bail!("dedup naming: run_prov_dedup_codes returned {rc} over {n} tokens");
    }
    stream.memcpy_dtov(&*d_codes).w()
}

/// Every token of `turns` named by `book`, on `dev`.
pub(super) fn name_on_card(
    dev: &CudaDevice,
    book: &Codebook,
    turns: &[TurnSigs<'_>],
) -> Result<Named> {
    if turns.is_empty() {
        return Ok(Named {
            codes: Vec::new(),
            read: Duration::ZERO,
            name: Duration::ZERO,
        });
    }
    let card = CardBook::upload(dev, book)?;
    let mut named = Named {
        codes: Vec::with_capacity(turns.len()),
        read: Duration::ZERO,
        name: Duration::ZERO,
    };
    let mut at = 0;
    while at < turns.len() {
        // The batch: turns until the next would pass BATCH_TOKENS, one at
        // least.
        let mut end = at;
        let mut tokens = 0;
        while end < turns.len() && (end == at || tokens + turns[end].len() <= BATCH_TOKENS) {
            tokens += turns[end].len();
            end += 1;
        }
        let batch = &turns[at..end];
        at = end;

        let t_read = Instant::now();
        let parts: Vec<Vec<u64>> = batch.par_iter().map(TurnSigs::sign_words).collect();
        let lens: Vec<usize> = parts
            .iter()
            .map(|p| p.len() / SIGN_WORDS_PER_TOKEN)
            .collect();
        let words: Vec<u64> = parts.concat();
        named.read += t_read.elapsed();

        let t_name = Instant::now();
        let codes = name_words(dev, &card, &words)?;
        named.name += t_name.elapsed();
        let mut rest = codes.as_slice();
        for len in lens {
            let (turn, tail) = rest.split_at(len);
            named.codes.push(turn.to_vec());
            rest = tail;
        }
    }
    Ok(named)
}

#[cfg(test)]
mod tests {
    use candle::Device;

    use super::*;
    use crate::provenance::sig_v2::record::SIGNS_AT;
    use crate::provenance::sig_v2::{SigRecord, SIG_BYTES};

    /// A record whose sign words come from `seed`, its other bytes `seed` too.
    fn record(seed: u64) -> SigRecord {
        let mut r = SigRecord([seed as u8; SIG_BYTES]);
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for w in 0..SIGN_WORDS_PER_TOKEN {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            r.0[SIGNS_AT + 8 * w..SIGNS_AT + 8 * (w + 1)].copy_from_slice(&x.to_le_bytes());
        }
        r
    }

    /// **The card names every token as the host does**, across namings: a
    /// codebook trained on 3,000 tokens, then turns of 150,000, 100,000 and
    /// 40,000 tokens — the first two one naming, the third a second, a turn
    /// never split — every 97th token a training token, so codes are met
    /// exactly, and each token's code equal to [`Codebook::code`]'s.
    #[test]
    fn the_card_names_every_token_as_the_host() {
        let Ok(Device::Cuda(dev)) = Device::cuda_if_available(0) else {
            return;
        };
        let train: Vec<SigRecord> = (0..3_000).map(|s| record(s * 7 + 1)).collect();
        let points: Vec<u64> = TurnSigs::from(&train).sign_words();
        let book = Codebook::train(&points, SIGN_WORDS_PER_TOKEN, 64, 64, 4, 0x5eed_c0de);
        let turns: Vec<Vec<SigRecord>> = [150_000u64, 100_000, 40_000]
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                (0..n)
                    .map(|t| {
                        if t % 97 == 0 {
                            train[(t % 3_000) as usize].clone()
                        } else {
                            record(i as u64 * 1_000_003 + t)
                        }
                    })
                    .collect()
            })
            .collect();
        let views: Vec<TurnSigs<'_>> = turns.iter().map(TurnSigs::from).collect();
        let named = name_on_card(&dev, &book, &views).unwrap();
        assert_eq!(named.codes.len(), 3);
        for (turn, codes) in turns.iter().zip(&named.codes) {
            let host: Vec<u32> = book.codes(&TurnSigs::from(turn).sign_words());
            assert_eq!(codes.len(), turn.len());
            assert_eq!(*codes, host);
        }
    }
}
