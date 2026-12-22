//! The records a section's seal writes, its own layers laid over them.

use candle_nn::kv_cache::SealedSequence;

/// Lay `own` over the first `own.len()` layers of `sealed`, the per-layer
/// records of one section's rows: layer `i` becomes `own[i]`.
///
/// Every layer of a sealed section must cut its rows into the same chunk
/// windows, which a restore, a splice and a compaction rely on
/// (`assert_sealed_layers_aligned`), so an own layer whose windows are not its
/// sealed layer's is refused, naming the first chunk the two part at, and
/// `sealed` is left as it was.
pub(in super::super) fn splice_own_layers(
    sealed: &mut [SealedSequence],
    own: Vec<SealedSequence>,
) -> Result<(), String> {
    if own.len() > sealed.len() {
        return Err(format!(
            "{} own layers for a section sealed on {}",
            own.len(),
            sealed.len()
        ));
    }
    let windows = |s: &SealedSequence| -> Vec<(u16, u16)> {
        s.chunks.iter().map(|c| (c.offset, c.token_count)).collect()
    };
    for (layer, (mine, stored)) in own.iter().zip(sealed.iter()).enumerate() {
        let (a, b) = (windows(mine), windows(stored));
        if a != b {
            let at = a
                .iter()
                .zip(&b)
                .position(|(x, y)| x != y)
                .unwrap_or(a.len().min(b.len()));
            return Err(format!(
                "own KV layer {layer} cuts the section's {} rows into {} chunks, the seal into {}; \
                 they part at chunk {at} ({:?} against {:?})",
                stored.token_count,
                a.len(),
                b.len(),
                a.get(at),
                b.get(at)
            ));
        }
    }
    for (slot, mine) in sealed.iter_mut().zip(own) {
        *slot = mine;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use candle_nn::kv_cache::{ArenaLocation, ChunkGid, HeadGids, SealedChunk};

    use super::*;

    fn layer(raw: i64, windows: &[(u16, u16)]) -> SealedSequence {
        let chunks: Vec<SealedChunk> = windows
            .iter()
            .enumerate()
            .map(|(i, &(offset, token_count))| SealedChunk {
                gids: HeadGids::uniform(ChunkGid::detached(raw + i as i64), 1),
                offset,
                token_count,
                k_pal: Arc::new(Vec::new()),
                v_pal: Arc::new(Vec::new()),
                k_scale: Arc::new(Vec::new()),
                v_scale: Arc::new(Vec::new()),
                k_fmt: Arc::new(Vec::new()),
                v_fmt: Arc::new(Vec::new()),
                byte_size: 0,
                meta: None,
                sig_parts: None,
            })
            .collect();
        SealedSequence {
            token_count: windows.iter().map(|w| w.1 as usize).sum(),
            chunks,
            chunk_size: 32,
            location: ArenaLocation::Gpu,
        }
    }

    fn first_gid(s: &SealedSequence) -> i64 {
        s.chunks[0].gids.k_gid_pal(0, 0).raw()
    }

    /// The own layers take the first layers' places; the layers above keep
    /// the prefixed prefill's chunks.
    #[test]
    fn the_own_layers_replace_the_first_and_the_rest_stand() {
        let windows = [(0, 32), (0, 7)];
        let mut sealed = vec![
            layer(10, &windows),
            layer(20, &windows),
            layer(30, &windows),
        ];
        splice_own_layers(
            &mut sealed,
            vec![layer(100, &windows), layer(200, &windows)],
        )
        .unwrap();
        assert_eq!(
            sealed.iter().map(first_gid).collect::<Vec<_>>(),
            vec![100, 200, 30]
        );
        assert_eq!(sealed[0].token_count, 39);
    }

    /// An own layer cut into other windows is refused, and nothing is laid.
    #[test]
    fn an_own_layer_in_other_windows_is_refused_whole() {
        let mut sealed = vec![layer(10, &[(0, 32), (0, 7)]), layer(20, &[(0, 32), (0, 7)])];
        let err = splice_own_layers(
            &mut sealed,
            vec![
                layer(100, &[(0, 32), (0, 7)]),
                layer(200, &[(0, 32), (0, 6)]),
            ],
        )
        .unwrap_err();
        assert!(err.contains("own KV layer 1"), "{err}");
        assert!(err.contains("chunk 1"), "{err}");
        assert_eq!(
            sealed.iter().map(first_gid).collect::<Vec<_>>(),
            vec![10, 20]
        );
    }

    /// No own layers leave the seal as the prefill wrote it.
    #[test]
    fn no_own_layers_leave_the_seal_as_written() {
        let mut sealed = vec![layer(10, &[(0, 5)])];
        splice_own_layers(&mut sealed, Vec::new()).unwrap();
        assert_eq!(first_gid(&sealed[0]), 10);
    }
}
