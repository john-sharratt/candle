//! An arm's first-KV-layer K given to a fork of the sealed slot's capture,
//! for a transplant to decode over: every corrected section's rows laid over
//! the sealed slot's chunks as they cut it, every other chunk and layer as the
//! capture holds them.

use crate::reading_adapter::offset::lay_rows;
use crate::reading_adapter::pair::Matched;
use crate::{ChunkValues, ChunkWrite, ConversationEngine, KvSide};

/// The writes that give the corrected sections of `matched` the rows `rows`
/// (per section, per head `[row·d]`) on the first KV layer's K, over the
/// sealed slot's chunks `sealed`.
pub fn arm_writes(
    sealed: &[ChunkValues],
    matched: &Matched,
    rows: &[Vec<Vec<f32>>],
    head_dim: usize,
) -> anyhow::Result<Vec<ChunkWrite>> {
    anyhow::ensure!(
        rows.len() == matched.sealed.len(),
        "{} sections of rows for {} corrected sections",
        rows.len(),
        matched.sealed.len()
    );
    let mut writes = Vec::new();
    for (range, section) in matched.sealed.iter().zip(rows) {
        writes.extend(lay_rows(
            sealed,
            *range,
            section,
            head_dim,
            KvSide::K,
            |_, _| {},
        )?);
    }
    Ok(writes)
}

/// A fork of capture `sealed` with `writes` laid over its first KV layer: the
/// fork's id, to decode over and release. A write the copy refuses fails it.
pub fn arm_capture(
    engine: &ConversationEngine,
    sealed: u64,
    writes: Vec<ChunkWrite>,
) -> anyhow::Result<u64> {
    let fork = engine
        .fork_capture(sealed)
        .map_err(|e| anyhow::anyhow!("forking the capture: {e}"))?;
    match engine.correct_capture_layer(fork, 0, writes) {
        Ok(0) => Ok(fork),
        Ok(refused) => {
            engine.release_capture(fork);
            anyhow::bail!("the copy refused {refused} writes")
        }
        Err(e) => {
            engine.release_capture(fork);
            anyhow::bail!("correcting the first KV layer: {e}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each section's rows are cut the sealed slot's way**: one head of dim
    /// 1; a section over sealed chunks 1..3 of 2 and 1 tokens, another over
    /// chunk 4 of 1.
    #[test]
    fn each_sections_rows_are_cut_the_sealed_way() {
        let chunk = |tokens| ChunkValues {
            tokens,
            values: vec![0.0; tokens],
        };
        let sealed = vec![chunk(3), chunk(2), chunk(1), chunk(5), chunk(1)];
        let matched = Matched {
            sealed: vec![(1, 3), (4, 5)],
            fresh: vec![(1, 3), (4, 5)],
            layers: 1,
            rows: 4,
            places: Vec::new(),
            heads: Vec::new(),
            fresh_reader: 5,
        };
        let rows = vec![vec![vec![1.0, 2.0, 3.0]], vec![vec![4.0]]];
        let w = arm_writes(&sealed, &matched, &rows, 1).unwrap();
        let got: Vec<(usize, Vec<f32>)> = w.iter().map(|w| (w.chunk, w.values.clone())).collect();
        assert_eq!(
            got,
            vec![(1, vec![1.0, 2.0]), (2, vec![3.0]), (4, vec![4.0])]
        );
        assert!(w.iter().all(|w| w.side == KvSide::K));
        assert!(arm_writes(&sealed, &matched, &rows[..1], 1).is_err());
    }
}
