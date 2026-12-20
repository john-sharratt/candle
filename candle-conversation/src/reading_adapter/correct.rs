//! The reading adapter's trial (`docs/kv_reading_adapter.md` §9): a sealed
//! slot's placed sections corrected on the host by fitted class cores — K's,
//! V's or both — and written into a copy of the slot's capture, which a
//! transplant then gives to a slot to decode over. It reads exactly what a
//! kernel applying the same correction would read, and needs no kernel.
//!
//! Only the corrected sections are written ([`super::pair::corrected`]); every
//! other chunk of the copy holds the sealed K/V as the slot read it.

use super::breakdown::RowPlace;
use super::class_core::{class_of, HeadCore};
use super::pair::Matched;
use crate::{ChunkValues, ChunkWrite, ConversationEngine, KvSide};

/// One KV layer's writes for `side`: every chunk of the corrected sections
/// `ranges` — `(first, end)` chunks, in order — its tokens taken as
/// `places`' rows in that order, each head's row `x` written as
/// `x + cores[head].correction(x, class)`.
pub fn layer_writes(
    chunks: &[ChunkValues],
    ranges: &[(usize, usize)],
    places: &[RowPlace],
    cores: &[HeadCore],
    head_dim: usize,
    side: KvSide,
) -> anyhow::Result<Vec<ChunkWrite>> {
    let n_kv_head = cores.len();
    let mut writes = Vec::new();
    let mut row = 0usize;
    for &(first, end) in ranges {
        for c in first..end {
            let chunk = chunks
                .get(c)
                .ok_or_else(|| anyhow::anyhow!("chunk {c} of {} chunks", chunks.len()))?;
            let tokens = chunk.tokens;
            anyhow::ensure!(
                chunk.values.len() == n_kv_head * tokens * head_dim,
                "chunk {c}: {} values for {n_kv_head} heads × {tokens} tokens × {head_dim}",
                chunk.values.len()
            );
            let mut values = chunk.values.clone();
            for t in 0..tokens {
                let place = places
                    .get(row + t)
                    .ok_or_else(|| anyhow::anyhow!("row {} of {} places", row + t, places.len()))?;
                let class = class_of(place);
                for (h, core) in cores.iter().enumerate() {
                    let at = (h * tokens + t) * head_dim;
                    let x = &chunk.values[at..at + head_dim];
                    let delta = core.correction(x, class);
                    for (v, d) in values[at..at + head_dim].iter_mut().zip(delta) {
                        *v += d;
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
        row == places.len(),
        "the corrected chunks hold {row} rows, the places {}",
        places.len()
    );
    Ok(writes)
}

/// The cores a trial corrects each side with: per KV layer, per KV head.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrialCores<'a> {
    pub k: Option<&'a [Vec<HeadCore>]>,
    pub v: Option<&'a [Vec<HeadCore>]>,
}

/// A fork of `capture` with `matched`'s corrected sections corrected by
/// `cores` at every KV layer `matched` spans: the fork's id, and how many
/// chunk writes were refused for landing on bands the corpus holds.
pub fn correct_capture(
    engine: &ConversationEngine,
    capture: u64,
    matched: &Matched,
    cores: TrialCores<'_>,
) -> anyhow::Result<(u64, usize)> {
    let fork = engine
        .fork_capture(capture)
        .map_err(|e| anyhow::anyhow!("forking the capture: {e}"))?;
    let mut refused = 0;
    let out = (|| -> anyhow::Result<()> {
        for layer in 0..matched.layers {
            let mut writes = Vec::new();
            for (side, cores) in [(KvSide::K, cores.k), (KvSide::V, cores.v)] {
                let Some(cores) = cores else { continue };
                let heads = cores
                    .get(layer)
                    .ok_or_else(|| anyhow::anyhow!("no {side:?} cores for layer {layer}"))?;
                let read = engine
                    .read_capture_values(capture, layer, side)
                    .map_err(|e| anyhow::anyhow!("reading layer {layer}'s {side:?}: {e}"))?;
                writes.extend(layer_writes(
                    &read.chunks,
                    &matched.sealed,
                    &matched.places,
                    heads,
                    read.head_dim,
                    side,
                )?);
            }
            if !writes.is_empty() {
                refused += engine
                    .correct_capture_layer(fork, layer, writes)
                    .map_err(|e| anyhow::anyhow!("correcting layer {layer}: {e}"))?;
            }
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
    use super::super::class_core::Layout;
    use super::*;

    /// A d = 2 core of rank 1 whose shared map doubles the first axis and
    /// whose class 1 core adds `x₀` to the second: `δ = (x₀, x₀·[c = 1])`.
    fn core() -> HeadCore {
        let layout = Layout {
            d: 2,
            r: 1,
            classes: 2,
        };
        HeadCore {
            layout,
            a: vec![1.0, 0.0],
            w_x: vec![1.0, 0.0, 0.0, 0.0],
            w_core: vec![0.0, 0.0, 0.0, 1.0],
            ridge: 0.0,
            held: 0.0,
            held_energy: 0.0,
        }
    }

    fn place(offset: usize, ordinal: usize, kind: &str) -> RowPlace {
        RowPlace {
            offset,
            ordinal,
            kind: kind.to_string(),
        }
    }

    /// **Each corrected row is `x + δ` by its own class, and only the
    /// corrected chunks are written**: one head, a chunk outside the ranges
    /// left alone, the section's two chunks written in row order.
    #[test]
    fn each_corrected_row_takes_its_own_classes_correction() {
        let chunks = vec![
            ChunkValues {
                tokens: 1,
                values: vec![9.0, 9.0],
            },
            ChunkValues {
                tokens: 2,
                values: vec![1.0, 10.0, 2.0, 20.0],
            },
            ChunkValues {
                tokens: 1,
                values: vec![3.0, 30.0],
            },
        ];
        // Class of offset 0, ordinal 0, not a member is 0; a member's is 1.
        let places = [
            place(0, 0, "tools"),
            place(1, 0, "tools"),
            place(2, 0, "section"),
        ];
        assert_eq!(class_of(&places[0]), 0);
        assert_eq!(class_of(&places[2]), 1);
        let writes = layer_writes(&chunks, &[(1, 3)], &places, &[core()], 2, KvSide::V).unwrap();
        assert_eq!(writes.len(), 2);
        assert_eq!((writes[0].chunk, writes[0].side), (1, KvSide::V));
        assert_eq!(writes[0].values, vec![2.0, 10.0, 4.0, 20.0]);
        assert_eq!(writes[1].chunk, 2);
        assert_eq!(writes[1].values, vec![6.0, 33.0]);
    }

    /// **Rows and places that disagree are refused.**
    #[test]
    fn rows_and_places_that_disagree_are_refused() {
        let chunks = vec![ChunkValues {
            tokens: 2,
            values: vec![0.0; 4],
        }];
        let places = [place(0, 0, "tools")];
        assert!(layer_writes(&chunks, &[(0, 1)], &places, &[core()], 2, KvSide::K).is_err());
    }
}
