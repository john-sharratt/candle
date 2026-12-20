//! A sealed slot's corrected sections read less their classes' fitted mean
//! displacements (`attention/class_offset.rs`), written into a copy of the
//! sealed capture for a transplant to decode over: what the kernels applying
//! the per-class correction would read (`docs/kv_placed_unmask_theory.md` §4,
//! Tier A), with no fresh rows.

use super::attention::class_offset::ClassOffsets;
use super::attention::rope::Rotary;
use super::class_core::class_of;
use super::pair::Matched;
use crate::{ChunkValues, ChunkWrite, ConversationEngine, KvSide};

/// One KV layer's writes for `side`: every chunk of the corrected sections,
/// each row less its class's mean — K's in the dims that never rotate, V's
/// whole. A class no fitting row held is left as sealed.
pub fn class_writes(
    chunks: &[ChunkValues],
    matched: &Matched,
    offsets: &ClassOffsets,
    rotary: &Rotary,
    layer: usize,
    n_kv_head: usize,
    side: KvSide,
) -> anyhow::Result<Vec<ChunkWrite>> {
    let d = rotary.head_dim();
    let mut writes = Vec::new();
    let mut row = 0usize;
    for &(first, end) in &matched.sealed {
        for c in first..end {
            let chunk = chunks
                .get(c)
                .ok_or_else(|| anyhow::anyhow!("chunk {c} of {}", chunks.len()))?;
            let tokens = chunk.tokens;
            anyhow::ensure!(
                chunk.values.len() == n_kv_head * tokens * d,
                "chunk {c}: {} values for {n_kv_head} heads × {tokens} tokens × {d}",
                chunk.values.len()
            );
            let mut values = chunk.values.clone();
            for t in 0..tokens {
                let place = matched.places.get(row + t).ok_or_else(|| {
                    anyhow::anyhow!("row {} of {} places", row + t, matched.places.len())
                })?;
                let class = class_of(place);
                for h in 0..n_kv_head {
                    let Some((k, v)) = offsets.means(rotary, layer, h, class) else {
                        continue;
                    };
                    let mean = match side {
                        KvSide::K => k,
                        KvSide::V => v,
                    };
                    let at = (h * tokens + t) * d;
                    for (x, m) in values[at..at + d].iter_mut().zip(&mean) {
                        *x -= *m as f32;
                    }
                }
            }
            row += tokens;
            writes.push(ChunkWrite {
                chunk: c,
                side,
                values,
            });
        }
    }
    anyhow::ensure!(
        row == matched.places.len(),
        "the corrected chunks hold {row} rows, the places {}",
        matched.places.len()
    );
    Ok(writes)
}

/// A fork of the sealed capture with its corrected sections' `sides` read
/// less their classes' fitted means at every KV layer `matched` spans: the
/// fork's id and the writes refused.
pub fn class_capture(
    engine: &ConversationEngine,
    sealed: u64,
    matched: &Matched,
    offsets: &ClassOffsets,
    sides: &[KvSide],
) -> anyhow::Result<(u64, usize)> {
    let (pairs, theta) = engine
        .rotary()
        .ok_or_else(|| anyhow::anyhow!("this model does not report its rotary base"))?;
    let fork = engine
        .fork_capture(sealed)
        .map_err(|e| anyhow::anyhow!("forking the capture: {e}"))?;
    let mut refused = 0;
    let out = (|| -> anyhow::Result<()> {
        for layer in 0..matched.layers {
            let mut writes = Vec::new();
            for &side in sides {
                let read = engine
                    .read_capture_values(sealed, layer, side)
                    .map_err(|e| anyhow::anyhow!("reading layer {layer}'s {side:?}: {e}"))?;
                let rotary = Rotary::new(pairs, theta, read.head_dim)?;
                writes.extend(class_writes(
                    &read.chunks,
                    matched,
                    offsets,
                    &rotary,
                    layer,
                    read.n_kv_head,
                    side,
                )?);
            }
            refused += engine
                .correct_capture_layer(fork, layer, writes)
                .map_err(|e| anyhow::anyhow!("correcting layer {layer}: {e}"))?;
        }
        Ok(())
    })();
    if let Err(e) = out {
        engine.release_capture(fork);
        return Err(e);
    }
    Ok((fork, refused))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading_adapter::breakdown::RowPlace;

    /// **Each row takes its own class's mean, K in the flat dims only**: one
    /// head of 2 dims (no rotary pair, both flat), a section of two rows in one
    /// chunk, rows of offsets 0 and 9 — two classes with means fitted apart.
    #[test]
    fn each_row_takes_its_own_classes_mean() {
        let place = |offset| RowPlace {
            offset,
            ordinal: 0,
            kind: "section".into(),
        };
        let (a, b) = (class_of(&place(0)), class_of(&place(9)));
        assert_ne!(a, b);
        let mut fit = ClassOffsets::default();
        fit.add(0, 0, a, &[1.0, 1.0], &[0.5, 0.0]);
        fit.add(0, 0, b, &[2.0, 0.0], &[0.0, 0.5]);
        let m = Matched {
            sealed: vec![(1, 2)],
            fresh: vec![(1, 2)],
            layers: 1,
            rows: 2,
            places: vec![place(0), place(9)],
            heads: vec![String::new()],
            fresh_reader: 2,
        };
        let chunks = vec![
            ChunkValues {
                tokens: 1,
                values: vec![9.0, 9.0],
            },
            ChunkValues {
                tokens: 2,
                values: vec![3.0, 3.0, 5.0, 5.0],
            },
        ];
        let r = Rotary::new(0, 10000.0, 2).unwrap();
        let k = class_writes(&chunks, &m, &fit, &r, 0, 1, KvSide::K).unwrap();
        assert_eq!(k.len(), 1);
        assert_eq!((k[0].chunk, k[0].side), (1, KvSide::K));
        assert_eq!(k[0].values, vec![2.0, 2.0, 3.0, 5.0]);
        let v = class_writes(&chunks, &m, &fit, &r, 0, 1, KvSide::V).unwrap();
        assert_eq!(v[0].values, vec![2.5, 3.0, 5.0, 4.5]);
        // A class no fitting row held is read as sealed.
        let empty = ClassOffsets::default();
        let k = class_writes(&chunks, &m, &empty, &r, 0, 1, KvSide::K).unwrap();
        assert_eq!(k[0].values, vec![3.0, 3.0, 5.0, 5.0]);
    }
}
