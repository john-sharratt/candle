//! Two captures of the same questions, compared record by record: whether the
//! question's tokens are the same, and how far its signatures agree at each
//! signed layer — the sign bits, the level bits, the scale bytes. A question
//! captured twice through the same route reads its tokens the same way and
//! signs them the same way; where it does not, what changed between the
//! captures is in the model's context, not in the question.

use std::path::Path;

use candle_conversation::provenance::sig_v2::{SigRecord, SIG_LAYERS};

use crate::battery::read_questions;
use crate::captured::{read_captured, read_captured_sigs};

/// Sign bits a layer: two heads of 256 places.
const SIGN_BITS: usize = 2 * 256;
/// Level bits a layer.
const LEVEL_BITS: usize = 128;

/// How two captures of one question's tokens agree.
#[derive(Debug, Clone, PartialEq)]
pub struct Diff {
    /// The question tokens each capture holds.
    pub tokens: (usize, usize),
    /// Whether the two hold the same token ids, in order.
    pub same_tokens: bool,
    /// Per layer, the fraction of sign bits that agree, over the shorter run.
    pub signs: [f64; SIG_LAYERS],
    /// Per layer, the fraction of level bits that agree.
    pub levels: [f64; SIG_LAYERS],
    /// The fraction of records whose seven scale bytes are equal.
    pub scales: f64,
}

/// `a` and `b`, a question's records in each capture, compared over the
/// tokens both hold.
pub fn compare(a: &[SigRecord], b: &[SigRecord]) -> Diff {
    let n = a.len().min(b.len());
    let same_tokens = a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.token() == y.token());
    let mut signs = [0f64; SIG_LAYERS];
    let mut levels = [0f64; SIG_LAYERS];
    let mut scales = 0usize;
    for (x, y) in a.iter().zip(b).take(n) {
        for l in 0..SIG_LAYERS {
            let s = (0..2)
                .flat_map(|h| (0..256).map(move |p| (h, p)))
                .filter(|&(h, p)| x.sign(l, h, p) == y.sign(l, h, p))
                .count();
            signs[l] += s as f64;
            let v = (0..LEVEL_BITS)
                .filter(|&g| x.level(l, g) == y.level(l, g))
                .count();
            levels[l] += v as f64;
        }
        if x.0[..7] == y.0[..7] {
            scales += 1;
        }
    }
    let per = |total: f64, bits: usize| {
        if n == 0 {
            0.0
        } else {
            total / (n * bits) as f64
        }
    };
    Diff {
        tokens: (a.len(), b.len()),
        same_tokens,
        signs: signs.map(|s| per(s, SIGN_BITS)),
        levels: levels.map(|v| per(v, LEVEL_BITS)),
        scales: if n == 0 {
            0.0
        } else {
            scales as f64 / n as f64
        },
    }
}

/// The question's own records of `dir`'s capture of `id`: its first
/// `question` tokens' signatures.
fn question_records(dir: &Path, id: &str) -> anyhow::Result<Option<Vec<SigRecord>>> {
    let Some((_, n)) = read_captured(dir, id)? else {
        return Ok(None);
    };
    Ok(read_captured_sigs(dir, id)?.map(|s| s.into_iter().take(n).collect()))
}

pub fn run(old: &Path, new: &Path, questions_file: &Path) -> anyhow::Result<()> {
    println!("  id    tokens      same  signs L15/L43/L47      levels L15/L43/L47     scales");
    for q in read_questions(&[questions_file], usize::MAX)? {
        let (Some(a), Some(b)) = (question_records(old, &q.id)?, question_records(new, &q.id)?)
        else {
            continue;
        };
        let d = compare(&a, &b);
        println!(
            "  {:5} {:>4}/{:<4} {:>5}  {:.3} {:.3} {:.3}    {:.3} {:.3} {:.3}    {:.3}",
            q.id,
            d.tokens.0,
            d.tokens.1,
            d.same_tokens,
            d.signs[0],
            d.signs[1],
            d.signs[2],
            d.levels[0],
            d.levels[1],
            d.levels[2],
            d.scales,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::provenance::sig_v2::record::{LEVELS_AT, SIGNS_AT};

    fn record(token: u32, fill: u8) -> SigRecord {
        let mut r = SigRecord::default();
        r.0[0] = 120;
        r.0[8..12].copy_from_slice(&token.to_le_bytes());
        for b in &mut r.0[LEVELS_AT..] {
            *b = fill;
        }
        r
    }

    /// **The same records agree everywhere.**
    #[test]
    fn a_capture_against_itself_agrees_everywhere() {
        let a = vec![record(7, 0xA5), record(9, 0x0F)];
        let d = compare(&a, &a);
        assert_eq!(d.tokens, (2, 2));
        assert!(d.same_tokens);
        assert_eq!(d.signs, [1.0; SIG_LAYERS]);
        assert_eq!(d.levels, [1.0; SIG_LAYERS]);
        assert_eq!(d.scales, 1.0);
    }

    /// **One flipped sign byte of L15's first head is 8 of its 512 bits on
    /// that token; another token id is another question; a scale byte apart
    /// is a record whose scales differ.**
    #[test]
    fn flipped_bits_are_counted_where_they_fall() {
        let a = vec![record(7, 0x00), record(9, 0x00)];
        let mut b = a.clone();
        b[0].0[SIGNS_AT] = 0xFF;
        b[1].0[8] = 10;
        b[1].0[3] = 1;
        let d = compare(&a, &b);
        assert!(!d.same_tokens);
        assert_eq!(d.signs[0], 1.0 - 8.0 / (2.0 * 512.0));
        assert_eq!(d.signs[1], 1.0);
        assert_eq!(d.levels, [1.0; SIG_LAYERS]);
        assert_eq!(d.scales, 0.5);
    }
}
