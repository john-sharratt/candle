//! Describes what a slot holds at its turn's end, before its seal: every K/V
//! chunk on every layer — its window and the format of each `(head, palette)`
//! band — and every page of the model's per-position index, with the tokens
//! it covers ([`SchedulerRequest::DescribeAtSeal`]).
//!
//! Taken where the turn's view has been finalized onto its parent and nothing
//! has been sealed, re-quantized or truncated, so two slots described here are
//! compared exactly as their last forward read them.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use candle_nn::kv_cache::ArenaFormatTag;
use serde::Serialize;

use super::transplant::SlotCapture;
use super::*;

/// One chunk of a slot: its window, and its bands' formats on every layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChunkLayout {
    /// The window's start within its physical chunk.
    pub offset: u16,
    /// Valid tokens in the window.
    pub tokens: u16,
    /// Per layer, the K bands' format tags in `(head, palette)` order
    /// ([`format_name`] reads one); empty for a chunk that names none.
    pub k: Vec<Vec<u8>>,
    /// The same for V.
    pub v: Vec<Vec<u8>>,
    /// Whether every layer holds this chunk with the same window.
    pub layers_agree: bool,
}

/// One page of the model's per-position index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct IndexPage {
    pub tokens: usize,
    pub bytes: usize,
    /// A hash of the page's bytes, to tell two equal-length pages apart.
    pub hash: u64,
}

/// What a slot holds at its turn's end.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SlotLayout {
    /// The slot's depth in tokens.
    pub depth: usize,
    /// The tokens the model's per-position state covers.
    pub index_coverage: Option<usize>,
    pub index_pages: Vec<IndexPage>,
    pub chunks: Vec<ChunkLayout>,
    /// The id the slot's chunks and pages are held under for a transplant
    /// ([`SchedulerRequest::Transplant`]) until it is released.
    pub capture: u64,
}

/// A band's format tag by name.
pub fn format_name(tag: u8) -> String {
    format!("{:?}", ArenaFormatTag::from_u8(tag))
}

/// Where each piece of a prompt lies among a slot's `chunks`: `(first, end)`
/// per piece, from the chunks' token counts and the pieces' `piece_tokens`.
/// Chunks after the last piece — the turn — are left out; an empty chunk after
/// a piece belongs to it; a chunk holding two pieces' tokens is refused.
pub fn piece_chunks(
    chunks: &[ChunkLayout],
    piece_tokens: &[usize],
) -> Result<Vec<(usize, usize)>, String> {
    let mut out = Vec::with_capacity(piece_tokens.len());
    let mut at = 0;
    for (i, &want) in piece_tokens.iter().enumerate() {
        let first = at;
        let mut held = 0;
        while held < want {
            let c = chunks
                .get(at)
                .ok_or_else(|| format!("piece {i}: the slot ran out at {held} of {want} tokens"))?;
            held += c.tokens as usize;
            at += 1;
        }
        if held != want {
            return Err(format!(
                "piece {i} ends inside chunk {} ({held} tokens against {want})",
                at - 1
            ));
        }
        while chunks.get(at).is_some_and(|c| c.tokens == 0) {
            at += 1;
        }
        out.push((first, at));
    }
    Ok(out)
}

impl Scheduler {
    /// Describe `slot` as it stands ([`SlotLayout`]), and what was read to
    /// describe it — its chunks on every layer and its index pages — as a
    /// [`SlotCapture`] another slot can be given.
    pub(super) fn describe_slot(
        &self,
        slot: SequenceId,
    ) -> Result<(SlotLayout, SlotCapture), ConversationError> {
        let backings = self.session.backings();
        let mut per_layer = Vec::with_capacity(backings.len());
        for backing in backings.iter() {
            per_layer.push(
                backing
                    .record_turn(slot.0)
                    .map_err(ConversationError::Model)?,
            );
        }
        let first = per_layer
            .first()
            .ok_or_else(|| ConversationError::Channel("describe_slot: no layers".into()))?;
        let chunks = (0..first.chunks.len())
            .map(|i| {
                let c = &first.chunks[i];
                let layers_agree = per_layer.iter().all(|s| {
                    s.chunks
                        .get(i)
                        .is_some_and(|o| o.offset == c.offset && o.token_count == c.token_count)
                });
                ChunkLayout {
                    offset: c.offset,
                    tokens: c.token_count,
                    k: per_layer
                        .iter()
                        .map(|s| s.chunks.get(i).map_or(Vec::new(), |o| o.k_fmt.to_vec()))
                        .collect(),
                    v: per_layer
                        .iter()
                        .map(|s| s.chunks.get(i).map_or(Vec::new(), |o| o.v_fmt.to_vec()))
                        .collect(),
                    layers_agree,
                }
            })
            .collect();
        let depth = self.session.sequence_offset(slot.0).unwrap_or(0);
        let pages = self
            .model
            .seal_positional_tail_span(slot.0, depth)
            .map_err(ConversationError::Model)?;
        let index_pages = pages
            .iter()
            .map(|(tokens, page)| {
                let mut h = DefaultHasher::new();
                page.hash(&mut h);
                IndexPage {
                    tokens: *tokens,
                    bytes: page.len(),
                    hash: h.finish(),
                }
            })
            .collect();
        let layout = SlotLayout {
            depth,
            index_coverage: self.model.positional_coverage(slot.0),
            index_pages,
            chunks,
            capture: 0,
        };
        Ok((
            layout,
            SlotCapture {
                layers: per_layer,
                pages,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A tag reads as its format's name.**
    #[test]
    fn a_tag_reads_as_its_formats_name() {
        assert_eq!(format_name(ArenaFormatTag::Q4_0.as_u8()), "Q4_0");
        assert_eq!(format_name(ArenaFormatTag::Q8_0.as_u8()), "Q8_0");
    }

    fn chunk(tokens: u16) -> ChunkLayout {
        ChunkLayout {
            offset: 0,
            tokens,
            k: vec![vec![2, 2]],
            v: vec![vec![2, 2]],
            layers_agree: true,
        }
    }

    /// **Each piece takes the chunks its tokens filled**; the turn's chunks
    /// after the last piece are left out, and a writer left empty after a
    /// piece goes with it.
    #[test]
    fn each_piece_takes_the_chunks_its_tokens_filled() {
        let chunks = [chunk(32), chunk(8), chunk(5), chunk(0), chunk(20)];
        assert_eq!(
            piece_chunks(&chunks, &[40, 5]).unwrap(),
            vec![(0, 2), (2, 4)]
        );
    }

    /// **A chunk holding two pieces' tokens is refused**, naming the chunk.
    #[test]
    fn a_chunk_shared_by_two_pieces_is_refused() {
        let err = piece_chunks(&[chunk(32), chunk(13)], &[40, 5]).unwrap_err();
        assert!(err.contains("ends inside chunk 1"), "{err}");
    }
}
