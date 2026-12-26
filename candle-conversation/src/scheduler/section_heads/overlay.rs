//! A section as it is read: its live rows laid over its sealed layers
//! (`docs/knots_and_twigs.md` §3.5).
//!
//! The live rows of a pass stand in chunks filled one after another, whatever sections
//! they are of. A section takes slices of them where its live tokens are, and slices of
//! its sealed chunks around them. Every layer of a slot is cut alike: they share one
//! position map, which names where in its chunk each token is.

use std::ops::Range;
use std::sync::Arc;

use candle_nn::kv_cache::{SealedChunk, SealedSequence};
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

/// Tokens of a section that lie in one sealed chunk and, when they are live, in one
/// live chunk: where they start in each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    len: u16,
    sealed: (usize, u16),
    pub(super) live: Option<(usize, u16)>,
}

/// Where chunks of `widths` tokens hold token `at`, and how many more from there.
fn find(widths: &[u16], at: usize) -> Option<(usize, u16, u16)> {
    let mut from = 0;
    for (i, &w) in widths.iter().enumerate() {
        let w = usize::from(w);
        if at < from + w {
            return Some((i, (at - from) as u16, (from + w - at) as u16));
        }
        from += w;
    }
    None
}

/// A section whose sealed chunks hold `sealed` tokens, cut where any edge falls: a
/// chunk's, a span's of `spans`, ascending and apart, or that of a live chunk, of
/// `live` tokens, that the spans take in order.
pub(super) fn pieces(
    sealed: &[u16],
    live: &[u16],
    spans: &[Range<usize>],
) -> Result<Vec<Piece>, String> {
    let sum = |w: &[u16]| w.iter().map(|&w| usize::from(w)).sum::<usize>();
    let (tokens, wanted) = (sum(sealed), spans.iter().map(|s| s.len()).sum::<usize>());
    if wanted != sum(live) || spans.last().is_some_and(|s| s.end > tokens) {
        return Err(format!(
            "{} live tokens for the {wanted} of {spans:?} in a section of {tokens}",
            sum(live)
        ));
    }
    let mut out = Vec::new();
    let (mut at, mut taken, mut next) = (0, 0, 0);
    while at < tokens {
        while spans.get(next).is_some_and(|s| s.end <= at) {
            next += 1;
        }
        let (chunk, from, left) = find(sealed, at).ok_or("a section past its chunks")?;
        let span = spans.get(next).filter(|s| s.start <= at);
        let edge = match (span, spans.get(next)) {
            (Some(s), _) => s.end,
            (None, Some(s)) => s.start,
            (None, None) => tokens,
        };
        let mut len = left.min((edge - at).min(usize::from(u16::MAX)) as u16);
        let live = match span {
            Some(_) => {
                let (chunk, from, left) = find(live, taken).ok_or("live rows past their chunks")?;
                len = len.min(left);
                taken += usize::from(len);
                Some((chunk, from))
            }
            None => None,
        };
        out.push(Piece {
            len,
            sealed: (chunk, from),
            live,
        });
        at += usize::from(len);
    }
    Ok(out)
}

/// The tokens each chunk of `s` holds.
pub(super) fn widths(s: &SealedSequence) -> Vec<u16> {
    s.chunks.iter().map(|c| c.token_count).collect()
}

/// `len` tokens of `chunk` from its `from`th.
fn slice(chunk: &SealedChunk, from: u16, len: u16) -> SealedChunk {
    SealedChunk {
        offset: chunk.offset + from,
        token_count: len,
        byte_size: chunk.byte_size * u64::from(len) / u64::from(chunk.token_count.max(1)),
        ..chunk.clone()
    }
}

fn sequence(of: &SealedSequence, chunks: Vec<SealedChunk>) -> SealedSequence {
    SealedSequence {
        token_count: chunks.iter().map(|c| usize::from(c.token_count)).sum(),
        chunks,
        chunk_size: of.chunk_size,
        location: of.location,
    }
}

/// `sealed`, a section's layers, with `live`, rows of each, where `spans` say. Without
/// `bodies`, the live tokens alone. A section with nothing live is given none.
pub(super) fn laid(
    sealed: &[SealedSequence],
    live: &[SealedSequence],
    spans: &[Range<usize>],
    bodies: bool,
) -> Result<Vec<SealedSequence>, String> {
    let Some(first) = sealed.first() else {
        return Ok(Vec::new());
    };
    if live.len() != sealed.len() && !(live.is_empty() && spans.is_empty()) {
        return Err(format!(
            "live rows on {} layers of a section sealed on {}",
            live.len(),
            sealed.len()
        ));
    }
    let shape = live.first().map(widths).unwrap_or_default();
    let cut = pieces(&widths(first), &shape, spans)?;
    if let Some(layer) = live.iter().position(|l| widths(l) != shape) {
        return Err(format!(
            "KV layer {layer}: live rows cut apart from layer 0's"
        ));
    }
    if let Some(layer) = sealed.iter().position(|l| widths(l) != widths(first)) {
        return Err(format!(
            "KV layer {layer}: sealed rows cut apart from layer 0's"
        ));
    }
    Ok(sealed
        .iter()
        .enumerate()
        .map(|(layer, sealed)| {
            let chunks = cut
                .iter()
                .filter(|p| bodies || p.live.is_some())
                .map(|p| match (p.live, live.get(layer)) {
                    (Some((chunk, from)), Some(live)) => slice(&live.chunks[chunk], from, p.len),
                    _ => slice(&sealed.chunks[p.sealed.0], p.sealed.1, p.len),
                })
                .collect();
            sequence(sealed, chunks)
        })
        .collect())
}

/// Tokens `tokens` of each layer of `rows`.
pub(super) fn part(rows: &[SealedSequence], tokens: &Range<usize>) -> Vec<SealedSequence> {
    rows.iter()
        .map(|layer| {
            let mut chunks = Vec::new();
            let mut at = 0;
            for c in &layer.chunks {
                let end = at + usize::from(c.token_count);
                let (from, to) = (tokens.start.max(at), tokens.end.min(end));
                if from < to {
                    chunks.push(slice(c, (from - at) as u16, (to - from) as u16));
                }
                at = end;
            }
            sequence(layer, chunks)
        })
        .collect()
}

/// The chunks `slices` are of, in order, each as much of it as the slices that meet in
/// it hold: what [`part`] cut, whole again.
pub(super) fn whole(slices: impl Iterator<Item = SealedChunk>) -> Vec<SealedChunk> {
    let mut out: Vec<SealedChunk> = Vec::new();
    let id = |c: &SealedChunk| c.gids.as_slice().first().map(|g| g.raw());
    for c in slices {
        match out.last_mut() {
            Some(l) if id(l) == id(&c) && l.offset + l.token_count == c.offset => {
                l.token_count += c.token_count;
                l.byte_size += c.byte_size;
            }
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use candle_nn::kv_cache::ArenaLocation;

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

    /// Each chunk's id, where the slice starts in it, and its tokens.
    fn read(s: &SealedSequence) -> Vec<(i64, u16, u16)> {
        s.chunks
            .iter()
            .map(|c| (c.gids.as_slice()[0].raw(), c.offset, c.token_count))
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

    /// **A section is cut at every edge**: its header's end at 40, a fence at 70..75,
    /// its own chunks' at 32 and 64, and the live chunks', which hold 20, 32 and then
    /// what is left of the 45 live tokens.
    #[test]
    fn a_section_is_cut_at_every_edge() {
        own_device_frees();
        let sealed = [layer(100, &[32, 32, 20]), layer(200, &[32, 32, 20])];
        let open = [layer(900, &[32, 32, 32]), layer(800, &[32, 32, 32])];
        let live = part(&open, &(12..57));
        let out = laid(&sealed, &live, &[0..40, 70..75], true).unwrap();
        let cut = |live: i64, sealed: i64| {
            [
                (live, 12, 20),
                (live + 1, 0, 12),
                (live + 1, 12, 8),
                (sealed + 1, 8, 24),
                (sealed + 2, 0, 6),
                (live + 1, 20, 5),
                (sealed + 2, 11, 9),
            ]
        };
        assert_eq!(read(&out[0]), cut(900, 100));
        assert_eq!(read(&out[1]), cut(800, 200));
        // Cut alike on every layer: a slot has one position map.
        assert!(reconcile_sealed_prefix(&out).is_none());
        assert_eq!((out[0].token_count, out[1].token_count), (84, 84));
        let bare = laid(&sealed, &live, &[0..40, 70..75], false).unwrap();
        assert_eq!(bare[0].token_count, 45);
        // Rows that do not fill the spans, or not on every layer.
        assert!(laid(&sealed, &live, &[0..40], true).is_err());
        assert!(laid(&sealed, &live[..1], &[0..40, 70..75], true).is_err());
        // Nothing live is the section as it was sealed.
        let same = laid(&sealed, &[], &[], true).unwrap();
        assert_eq!(read(&same[1]), read(&sealed[1]));
    }

    /// **The slices of a pass's chunks are those chunks again**, two sections' that
    /// meet inside one with them.
    #[test]
    fn slices_that_meet_are_their_chunk_again() {
        own_device_frees();
        let pass = [layer(900, &[32, 32, 6])];
        let slices = [0..20, 20..45, 45..70]
            .iter()
            .flat_map(|r| part(&pass, r).remove(0).chunks);
        let back = sequence(&pass[0], whole(slices));
        assert_eq!(read(&back), [(900, 0, 32), (901, 0, 32), (902, 0, 6)]);
        assert_eq!(back.token_count, 70);
    }
}
