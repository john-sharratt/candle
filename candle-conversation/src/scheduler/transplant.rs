//! One slot's prompt K/V or index given to another
//! ([`SchedulerRequest::Transplant`]): what tells a fault in the K/V a slot
//! attends over from a fault in the index that chooses what it attends to.
//!
//! A slot described at its turn's end ([`SchedulerRequest::DescribeAtSeal`])
//! is captured with it — its chunks on every layer, their handles held so the
//! seal emptying the slot frees nothing, and its index pages. A second slot
//! holding the same prompt in the same chunk windows can then take the
//! captured chunks in place of its own, the captured pages in place of its
//! index, or both, before its own turn decodes over them.

use candle_nn::kv_cache::{rewrite_sealed, KvSide, SealedChunk, SealedSequence, Sweep};

use super::*;

/// A described slot's chunks on every layer and its index pages, each page
/// with the tokens it covers.
pub(super) struct SlotCapture {
    pub(super) layers: Vec<SealedSequence>,
    pub(super) pages: Vec<(usize, Vec<u8>)>,
}

impl SlotCapture {
    /// Install the sweep's replacement for the captured chunks, if any of them
    /// moved. **A capture is a holder like any other**: it keeps its chunks
    /// alive past the slot's seal for as long as transplants may ask for it, so
    /// a compaction that does not visit it copies those chunks, finds nobody
    /// naming the copies, and plans the same moves again on the next pass. The
    /// index pages name no chunk and do not move.
    pub(super) fn rewrite_for_compaction(
        &mut self,
        sweep: &mut Sweep<'_>,
    ) -> candle::Result<usize> {
        match rewrite_sealed(&self.layers, sweep)? {
            Some(next) => {
                self.layers = next;
                Ok(1)
            }
            None => Ok(0),
        }
    }
}

/// How many of the leading items, of the token widths `widths`, make exactly
/// `tokens`: the chunks — or pages — a prompt of `tokens` occupies. Refused
/// when no prefix sums to it.
pub(super) fn leading_covering(
    widths: &[usize],
    tokens: usize,
) -> Result<usize, ConversationError> {
    let mut held = 0;
    for (i, &w) in widths.iter().enumerate() {
        if held == tokens {
            return Ok(i);
        }
        held += w;
        if held > tokens {
            break;
        }
    }
    if held == tokens {
        return Ok(widths.len());
    }
    Err(ConversationError::Channel(format!(
        "transplant: no leading run of {widths_len} widths makes {tokens} tokens",
        widths_len = widths.len()
    )))
}

/// The first `n` chunks of `captured`, each one `own` names taken from `ours`
/// instead. `window` is a chunk's `(offset, tokens)`: a chunk kept from `ours`
/// must lie in the captured one's window, or the slot does not hold the same
/// prompt in the same chunks and the mix is refused.
pub(super) fn mixed_chunks<T: Clone>(
    captured: &[T],
    ours: &[T],
    n: usize,
    own: &[usize],
    window: impl Fn(&T) -> (u16, u16),
) -> Result<Vec<T>, ConversationError> {
    let mut out: Vec<T> = captured[..n].to_vec();
    for &i in own {
        let (Some(c), Some(o)) = (captured.get(i).filter(|_| i < n), ours.get(i)) else {
            return Err(ConversationError::Channel(format!(
                "transplant: chunk {i} kept as the slot's own is past the prompt's {n} \
                 chunks or the slot's {} chunks",
                ours.len()
            )));
        };
        if window(c) != window(o) {
            return Err(ConversationError::Channel(format!(
                "transplant: chunk {i} is {:?} on the slot but {:?} in the capture",
                window(o),
                window(c)
            )));
        }
        out[i] = o.clone();
    }
    Ok(out)
}

/// The first `n` chunks of `captured` with their `kept` side taken from the
/// same chunk of `ours` ([`SealedChunk::with_side_of`]), except those `own`
/// names, which are `ours` whole; and how many were taken whole from the
/// capture instead.
///
/// A chunk splits only where both slots hold the same window. A placed
/// section always does — both lay it in its own chunks — but the two can cut
/// a run of live glue differently, and such a chunk, or one past the slot's
/// own, is the capture's whole.
pub(super) fn side_kept_chunks(
    captured: &[SealedChunk],
    ours: &[SealedChunk],
    n: usize,
    own: &[usize],
    kept: KvSide,
    elems_per_chunk: usize,
) -> Result<(Vec<SealedChunk>, usize), ConversationError> {
    let mut out = mixed_chunks(captured, ours, n, own, |c| (c.offset, c.token_count))?;
    let mut whole = 0;
    for (i, chunk) in out.iter_mut().enumerate() {
        if own.contains(&i) {
            continue;
        }
        match ours.get(i) {
            Some(o) if (o.offset, o.token_count) == (chunk.offset, chunk.token_count) => {
                *chunk = chunk.with_side_of(o, kept, elems_per_chunk).map_err(|e| {
                    ConversationError::Channel(format!("transplant: chunk {i}: {e}"))
                })?;
            }
            _ => whole += 1,
        }
    }
    Ok((out, whole))
}

/// The chunks KV layer `layer` keeps of the slot's own: `own` on the layers
/// below `own_layers`, none above; `own` on every layer when `None`.
pub(super) fn own_on_layer(own: &[usize], own_layers: Option<usize>, layer: usize) -> &[usize] {
    match own_layers {
        Some(n) if layer >= n => &[],
        _ => own,
    }
}

impl Scheduler {
    /// Give `slot`, holding the first `prompt_tokens` of the captured slot's
    /// prompt in the same windows, the capture's K/V for them (`kv`), its
    /// index pages for them (`index`), or both. With `kv`, the chunks
    /// `own_chunks` names keep the slot's own K/V on the KV layers below
    /// `own_layers` ([`own_on_layer`]), and with `kept_side` every
    /// other keeps the slot's own side of it. The capture stays until it is
    /// released ([`SchedulerRequest::ReleaseCapture`]), so one described slot
    /// can be given to as many slots as ask for it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn transplant(
        &mut self,
        slot: SequenceId,
        capture: u64,
        prompt_tokens: usize,
        kv: bool,
        index: bool,
        own_chunks: &[usize],
        own_layers: Option<usize>,
        kept_side: Option<KvSide>,
    ) -> Result<(), ConversationError> {
        let cap = self
            .captures
            .get(&capture)
            .ok_or_else(|| ConversationError::Channel(format!("no capture {capture}")))?;
        if kv {
            let backings = self.session.backings();
            for (layer, (backing, sealed)) in backings.iter().zip(&cap.layers).enumerate() {
                let own_chunks = own_on_layer(own_chunks, own_layers, layer);
                let widths: Vec<usize> = sealed
                    .chunks
                    .iter()
                    .map(|c| c.token_count as usize)
                    .collect();
                let n = leading_covering(&widths, prompt_tokens)?;
                let mut prompt = sealed.clone();
                if own_chunks.is_empty() && kept_side.is_none() {
                    prompt.chunks.truncate(n);
                } else {
                    // The slot's own chunks, held before it is cut back: what
                    // the kept anchors and the kept side are read from.
                    let ours = backing
                        .record_turn(slot.0)
                        .map_err(ConversationError::Model)?;
                    prompt.chunks = match kept_side {
                        Some(side) => {
                            let (chunks, whole) = side_kept_chunks(
                                &sealed.chunks,
                                &ours.chunks,
                                n,
                                own_chunks,
                                side,
                                backing.elems_per_chunk(),
                            )?;
                            tracing::info!(
                                kept = ?side,
                                chunks = n,
                                whole,
                                "transplant: each chunk keeps the slot's own side but those \
                                 the two slots cut apart, taken whole"
                            );
                            chunks
                        }
                        None => mixed_chunks(&sealed.chunks, &ours.chunks, n, own_chunks, |c| {
                            (c.offset, c.token_count)
                        })?,
                    };
                }
                prompt.token_count = prompt_tokens;
                backing
                    .truncate_sequence_to_blocks(slot.0, 0)
                    .map_err(ConversationError::Model)?;
                backing
                    .inject_sealed_at_tail(slot.0, &prompt)
                    .map_err(ConversationError::Model)?;
            }
        }
        if index {
            let widths: Vec<usize> = cap.pages.iter().map(|(t, _)| *t).collect();
            let n = leading_covering(&widths, prompt_tokens)?;
            self.model
                .reset_positional_state(slot.0)
                .map_err(ConversationError::Model)?;
            for (_, page) in &cap.pages[..n] {
                self.model
                    .push_positional_state(slot.0, page, &PieceKey::of(page))
                    .map_err(ConversationError::Model)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A prompt takes the leading items that sum to it exactly**, an empty
    /// item at its end left with what follows.
    #[test]
    fn a_prompt_takes_the_leading_items_that_sum_to_it() {
        assert_eq!(leading_covering(&[32, 8, 0, 5, 20], 40).unwrap(), 2);
        assert_eq!(leading_covering(&[32, 8, 5], 45).unwrap(), 3);
        assert_eq!(leading_covering(&[3, 273], 0).unwrap(), 0);
    }

    /// **A capture is a holder the sweep reaches**: a captured chunk that moved
    /// comes back naming its destination, and the sweep counts it rewritten — so
    /// the pass that moved it does not find it unwitnessed and plan it again.
    #[test]
    fn a_capture_is_swept() {
        use std::sync::Arc;

        use candle_nn::kv_cache::{
            ArenaLocation, ChunkGid, CompactionMap, HeadGids, SealedChunk, GID_STRIDE,
        };

        use crate::substrate::residence::own_device_frees;

        own_device_frees();
        let at = |raw: i64| SealedSequence {
            chunks: vec![SealedChunk {
                gids: HeadGids::uniform(ChunkGid::detached(raw), 1),
                offset: 0,
                token_count: 32,
                k_pal: Arc::new(Vec::new()),
                v_pal: Arc::new(Vec::new()),
                k_scale: Arc::new(Vec::new()),
                v_scale: Arc::new(Vec::new()),
                k_fmt: Arc::new(Vec::new()),
                v_fmt: Arc::new(Vec::new()),
                byte_size: 0,
                meta: None,
                sig_parts: None,
            }],
            token_count: 32,
            chunk_size: 32,
            location: ArenaLocation::Gpu,
        };
        let src = (5 * GID_STRIDE + 2) as i64;
        let dst = (GID_STRIDE + 1) as i64;
        let mut capture = SlotCapture {
            layers: vec![at(src)],
            pages: Vec::new(),
        };
        let mut map = CompactionMap::new();
        map.insert(src, ChunkGid::detached(dst), 0x4000);
        let mut sweep = Sweep::new(&map);
        assert_eq!(capture.rewrite_for_compaction(&mut sweep).unwrap(), 1);
        assert_eq!(capture.layers[0].chunks[0].gids.as_slice()[0].raw(), dst);
        assert_eq!(sweep.allocations_rewritten(), 1);
    }

    /// **The named chunks are the slot's own, every other the capture's**, cut
    /// to the prompt.
    #[test]
    fn the_named_chunks_are_the_slots_own() {
        let captured = [("c0", 0, 32), ("c1", 0, 32), ("c2", 0, 5), ("c3", 0, 9)];
        let ours = [("o0", 0, 32), ("o1", 0, 32), ("o2", 0, 5), ("o3", 0, 9)];
        let window = |c: &(&str, u16, u16)| (c.1, c.2);
        let mixed = mixed_chunks(&captured, &ours, 3, &[0, 2], window).unwrap();
        let names: Vec<&str> = mixed.iter().map(|c| c.0).collect();
        assert_eq!(names, vec!["o0", "c1", "o2"]);
        let none = mixed_chunks(&captured, &ours, 3, &[], window).unwrap();
        let names: Vec<&str> = none.iter().map(|c| c.0).collect();
        assert_eq!(names, vec!["c0", "c1", "c2"]);
    }

    /// **The kept chunks are the slot's own on the lowest layers alone** when
    /// a count of layers is given, and on every layer when none is.
    #[test]
    fn the_kept_chunks_stop_at_the_layer_named() {
        let own = [0, 4];
        let kept = |layers: Option<usize>| -> Vec<usize> {
            (0..4)
                .map(|l| own_on_layer(&own, layers, l).len())
                .collect()
        };
        assert_eq!(kept(None), vec![2, 2, 2, 2]);
        assert_eq!(kept(Some(0)), vec![0, 0, 0, 0]);
        assert_eq!(kept(Some(1)), vec![2, 0, 0, 0]);
        assert_eq!(kept(Some(3)), vec![2, 2, 2, 0]);
        assert_eq!(kept(Some(9)), vec![2, 2, 2, 2]);
    }

    /// **A kept chunk past the prompt, or in another window, is refused.**
    #[test]
    fn a_kept_chunk_out_of_place_is_refused() {
        let captured = [("c0", 0, 32), ("c1", 0, 7)];
        let ours = [("o0", 0, 32), ("o1", 0, 8)];
        let window = |c: &(&str, u16, u16)| (c.1, c.2);
        assert!(mixed_chunks(&captured, &ours, 1, &[1], window).is_err());
        assert!(mixed_chunks(&captured, &ours, 2, &[1], window).is_err());
        assert!(mixed_chunks(&captured, &ours[..1], 2, &[1], window).is_err());
    }

    /// A one-head chunk whose every band is a detached gid numbered from
    /// `base`, over the window `(0, tokens)`.
    fn banded(base: i64, tokens: u16) -> SealedChunk {
        use std::sync::Arc;

        use candle_nn::kv_cache::{ArenaFormatTag, ChunkGid, HeadGids};

        SealedChunk {
            gids: HeadGids::from_vec((0..8).map(|i| ChunkGid::detached(base + i)).collect()),
            k_fmt: Arc::new(vec![ArenaFormatTag::F16.as_u8(); 4]),
            v_fmt: Arc::new(vec![ArenaFormatTag::F16.as_u8(); 4]),
            ..SealedChunk::for_test(base, tokens)
        }
    }

    /// **A kept side is the slot's own in every chunk taken, and an own chunk
    /// is the slot's whole**: K slots are the even gids, V the odd.
    #[test]
    fn a_kept_side_is_the_slots_own_in_every_chunk() {
        use crate::substrate::residence::own_device_frees;

        own_device_frees();
        let captured = [banded(100, 32), banded(200, 32), banded(300, 5)];
        let ours = [banded(1000, 32), banded(2000, 32), banded(3000, 5)];
        let raws =
            |c: &SealedChunk| -> Vec<i64> { c.gids.as_slice().iter().map(|g| g.raw()).collect() };
        let (got, whole) = side_kept_chunks(&captured, &ours, 3, &[1], KvSide::K, 32).unwrap();
        assert_eq!(whole, 0);
        let mix = |k: i64, v: i64| -> Vec<i64> {
            (0..8)
                .map(|i| if i % 2 == 0 { k + i } else { v + i })
                .collect()
        };
        assert_eq!(raws(&got[0]), mix(1000, 100), "own K, the capture's V");
        assert_eq!(raws(&got[1]), raws(&ours[1]), "an own chunk whole");
        assert_eq!(raws(&got[2]), mix(3000, 300));
        let (v, _) = side_kept_chunks(&captured, &ours, 2, &[], KvSide::V, 32).unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!(raws(&v[0]), mix(100, 1000), "the capture's K, own V");
    }

    /// **A chunk the two slots cut apart is the capture's whole**, and
    /// counted: a glue run the sealed slot packs in one chunk and the slot in
    /// pieces.
    #[test]
    fn a_chunk_cut_apart_is_the_captures_whole() {
        use crate::substrate::residence::own_device_frees;

        own_device_frees();
        let captured = [banded(100, 32), banded(200, 32)];
        let ours = [banded(1000, 32), banded(2000, 1)];
        let (got, whole) = side_kept_chunks(&captured, &ours, 2, &[], KvSide::K, 32).unwrap();
        assert_eq!(whole, 1);
        let raws: Vec<i64> = got[1].gids.as_slice().iter().map(|g| g.raw()).collect();
        assert_eq!(raws, (200..208).collect::<Vec<i64>>());
    }

    /// **A prompt that ends inside an item is refused.**
    #[test]
    fn a_prompt_ending_inside_an_item_is_refused() {
        assert!(leading_covering(&[32, 8], 36).is_err());
        assert!(leading_covering(&[32], 40).is_err());
    }
}
