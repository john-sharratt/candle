//! A head laid over its section's stored layers.
//!
//! Every layer of a placed section must cut its rows into the same chunk
//! windows (`assert_sealed_layers_aligned`), so a head covers whole chunks of
//! the section and is refused where its own windows differ.

use std::ops::Range;
use std::sync::Arc;

use candle_nn::kv_cache::SealedSequence;
use candle_transformers::models::sealed_injection::reconcile_sealed_prefix;

/// `sealed`, a section's layers, each holding the same chunks. A record can
/// carry a trailing empty chunk on some layers alone, which an injection drops
/// and a splice would keep, every later chunk of those layers then one index
/// further on than the rest. Refused when the layers part over rows.
pub(super) fn aligned(
    sealed: Arc<Vec<SealedSequence>>,
) -> Result<Arc<Vec<SealedSequence>>, String> {
    let Some(cut) = reconcile_sealed_prefix(&sealed) else {
        return Ok(sealed);
    };
    let rows =
        |s: &SealedSequence| -> usize { s.chunks.iter().map(|c| usize::from(c.token_count)).sum() };
    match sealed.iter().zip(&cut).find(|(s, c)| rows(s) != rows(c)) {
        Some((s, c)) => Err(format!(
            "its layers cut its rows apart, {} of {} in common",
            rows(c),
            rows(s)
        )),
        None => Ok(Arc::new(cut)),
    }
}

/// How much of a section its head covers: the chunks from its front that hold
/// at least `head` tokens, or all of them, and the tokens they hold.
pub(super) fn head_extent(stored: &SealedSequence, head: usize) -> (usize, usize) {
    let mut tokens = 0;
    for (i, c) in stored.chunks.iter().enumerate() {
        if tokens >= head {
            return (i, tokens);
        }
        tokens += usize::from(c.token_count);
    }
    (stored.chunks.len(), tokens)
}

/// The first `chunks` chunks of `stored`, holding `tokens` tokens.
pub(super) fn leading(stored: &SealedSequence, chunks: usize, tokens: usize) -> SealedSequence {
    SealedSequence {
        token_count: tokens,
        ..cut(stored, 0..chunks)
    }
}

/// `stored`'s chunks `chunks`.
pub(super) fn cut(stored: &SealedSequence, chunks: Range<usize>) -> SealedSequence {
    let chunks = stored.chunks[chunks].to_vec();
    SealedSequence {
        token_count: chunks.iter().map(|c| usize::from(c.token_count)).sum(),
        chunks,
        chunk_size: stored.chunk_size,
        location: stored.location,
    }
}

/// `stored`, a section's layers, with `head` — rows of its lowest layers, chunk
/// `j` of them the section's chunk `at[j]` — in place of theirs. Refused, naming
/// the first chunk the two part at, when they cut the section apart.
pub(super) fn headed(
    stored: &[SealedSequence],
    head: &[SealedSequence],
    at: &[usize],
) -> Result<Vec<SealedSequence>, String> {
    if head.len() > stored.len() {
        return Err(format!(
            "a head of {} layers for a section sealed on {}",
            head.len(),
            stored.len()
        ));
    }
    let mut out = stored.to_vec();
    for (layer, (mine, theirs)) in head.iter().zip(out.iter_mut()).enumerate() {
        if mine.chunks.len() != at.len() {
            return Err(format!(
                "KV layer {layer}: a head of {} chunk(s) laid at {}",
                mine.chunks.len(),
                at.len()
            ));
        }
        let apart = at.iter().zip(&mine.chunks).find(|(&i, c)| {
            theirs
                .chunks
                .get(i)
                .is_none_or(|t| (t.offset, t.token_count) != (c.offset, c.token_count))
        });
        if let Some((&i, c)) = apart {
            return Err(format!(
                "KV layer {layer}: a head's chunk {i} holds {} token(s) at {}, the section's {:?}",
                c.token_count,
                c.offset,
                theirs.chunks.get(i).map(|t| (t.offset, t.token_count)),
            ));
        }
        for (&i, c) in at.iter().zip(&mine.chunks) {
            theirs.chunks[i] = c.clone();
        }
    }
    Ok(out)
}

/// `heads`, each its lowest layers, as one sequence a layer of a stack of
/// `n_layers`: every head's chunks one after another, nothing on the layers
/// above theirs. `None` for no head.
pub(super) fn joined(
    heads: &[Vec<SealedSequence>],
    n_layers: usize,
) -> Option<Vec<SealedSequence>> {
    let of = heads.first()?.first()?;
    Some(
        (0..n_layers)
            .map(|layer| {
                let parts = || heads.iter().filter_map(|h| h.get(layer));
                SealedSequence {
                    chunks: parts().flat_map(|s| s.chunks.iter().cloned()).collect(),
                    token_count: parts().map(|s| s.token_count).sum(),
                    chunk_size: of.chunk_size,
                    location: of.location,
                }
            })
            .collect(),
    )
}

/// `all`, what [`joined`] made of `heads`, cut back into them.
pub(super) fn parted(
    all: &[SealedSequence],
    heads: &[Vec<SealedSequence>],
) -> Vec<Vec<SealedSequence>> {
    let mut at = vec![0; all.len()];
    heads
        .iter()
        .map(|head| {
            head.iter()
                .zip(all)
                .zip(&mut at)
                .map(|((mine, all), at)| {
                    let from = *at;
                    *at += mine.chunks.len();
                    SealedSequence {
                        chunks: all.chunks[from..*at].to_vec(),
                        ..mine.clone()
                    }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use candle_nn::kv_cache::{ArenaLocation, SealedChunk};

    use super::*;
    use crate::substrate::residence::own_device_frees;

    fn layer(base: i64, widths: &[u16]) -> SealedSequence {
        SealedSequence {
            chunks: widths
                .iter()
                .enumerate()
                .map(|(i, &w)| SealedChunk::for_test(base + i as i64, w))
                .collect(),
            token_count: widths.iter().map(|&w| usize::from(w)).sum(),
            chunk_size: 32,
            location: ArenaLocation::Gpu,
        }
    }

    fn raws(s: &SealedSequence) -> Vec<i64> {
        s.chunks
            .iter()
            .map(|c| c.gids.as_slice()[0].raw())
            .collect()
    }

    /// **An empty chunk some layers end in is dropped, and rows are not**: on
    /// BlackWorld (2026-12-24) one such chunk, spliced back, left three layers
    /// 21 rows longer than the rest and every head after it refused.
    #[test]
    fn an_empty_tail_chunk_is_dropped_and_rows_are_not() {
        own_device_frees();
        let out = aligned(Arc::new(vec![layer(1, &[32, 5, 0]), layer(9, &[32, 5])])).unwrap();
        assert_eq!(out[0].chunks.len(), 2);
        assert_eq!(out[1].chunks.len(), 2);
        assert!(aligned(Arc::new(vec![layer(1, &[32, 5]), layer(9, &[32])])).is_err());
    }

    /// **A head covers whole chunks**: thirty-two of 32 tokens of a longer
    /// section, and the whole of a shorter one, its partial chunk included.
    #[test]
    fn a_head_covers_whole_chunks() {
        own_device_frees();
        assert_eq!(head_extent(&layer(0, &[32; 40]), 1024), (32, 1024));
        assert_eq!(head_extent(&layer(0, &[32, 32, 9]), 1024), (3, 73));
        assert_eq!(head_extent(&layer(0, &[32; 16]), 1024), (16, 512));
        assert_eq!(head_extent(&layer(0, &[]), 1024), (0, 0));
    }

    /// **The head's chunks stand in front of the section's on its layers
    /// alone**; the rest of those layers, and every layer above, are the
    /// section's.
    #[test]
    fn a_head_stands_on_its_layers_alone() {
        own_device_frees();
        let stored = [layer(100, &[32, 32, 5]), layer(200, &[32, 32, 5])];
        let head = [layer(900, &[32, 32])];
        let out = headed(&stored, &head, &[0, 1]).unwrap();
        assert_eq!(raws(&out[0]), vec![900, 901, 102]);
        assert_eq!(raws(&out[1]), vec![200, 201, 202]);
        assert_eq!(out[0].token_count, 69);
    }

    /// **A head cut apart from its section is refused**, and so is one of more
    /// layers than the section has.
    #[test]
    fn a_head_cut_apart_is_refused() {
        own_device_frees();
        let stored = [layer(100, &[32, 5])];
        assert!(headed(&stored, &[layer(900, &[31])], &[0]).is_err());
        assert!(headed(&stored, &[layer(900, &[32, 5, 1])], &[0, 1, 2]).is_err());
        assert!(headed(&stored, &[layer(900, &[32])], &[0, 1]).is_err());
        let two = [layer(1, &[32]), layer(2, &[32])];
        assert!(headed(&stored, &two, &[0]).is_err());
    }

    /// **Rows laid further in take only their own chunks' places.**
    #[test]
    fn rows_laid_further_in_leave_the_rest() {
        own_device_frees();
        let stored = [layer(100, &[32, 32, 32, 7])];
        let out = headed(&stored, &[layer(900, &[32, 7])], &[1, 3]).unwrap();
        assert_eq!(raws(&out[0]), vec![100, 900, 102, 901]);
        assert_eq!(out[0].token_count, 103);
        assert_eq!(raws(&cut(&stored[0], 1..3)), vec![101, 102]);
        assert_eq!(cut(&stored[0], 2..4).token_count, 39);
    }

    /// **Heads joined for one launch come back as they were**, each its own
    /// chunks and tokens on its own layers, and the layers above hold nothing.
    #[test]
    fn heads_joined_come_apart_again() {
        own_device_frees();
        let heads = vec![
            vec![layer(10, &[32, 7]), layer(20, &[32, 7])],
            vec![layer(30, &[32]), layer(40, &[32])],
        ];
        let all = joined(&heads, 3).expect("two heads");
        let shape = |s: &SealedSequence| (s.chunks.len(), s.token_count);
        assert_eq!(
            all.iter().map(shape).collect::<Vec<_>>(),
            [(3, 71), (3, 71), (0, 0)]
        );
        let back = parted(&all, &heads);
        let gids = |h: &[SealedSequence]| -> Vec<Vec<String>> {
            h.iter()
                .map(|s| s.chunks.iter().map(|c| format!("{c:?}")).collect())
                .collect()
        };
        for (mine, theirs) in heads.iter().zip(&back) {
            assert_eq!(gids(mine), gids(theirs));
            assert_eq!(
                mine.iter().map(shape).collect::<Vec<_>>(),
                theirs.iter().map(shape).collect::<Vec<_>>()
            );
        }
        assert!(joined(&[], 3).is_none());
    }
}
