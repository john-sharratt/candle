//! The fresh side of a reading pair, and the placed sections matched between
//! the two slots (`docs/kv_reading_adapter.md` §5.1).
//!
//! Given a projection's sealed side — its prompt laid out, and the slot that
//! read it described at its turn's end — the same prompt is prefilled piece by
//! piece on a bare slot, every piece native in its own chunks, and the same
//! user half after it. Each placed section then lies in matching chunks on
//! both slots, and its V is read from each capture a KV layer at a time.

use anyhow::Context;

use super::breakdown::RowPlace;
use super::context::{section_context, SectionContext};
use super::rows::{gather_rows, LayerRows};
use crate::{
    piece_chunks, CaptureValues, ConversationEngine, KvSide, PieceKind, PromptDump, SlotLayout,
    SpanQuant,
};

/// Whether a piece of a prompt is placed: K/V spliced in from a sealed
/// section (`docs/kv_reading_adapter.md` §3.3). Glue, the conversation's own
/// turns and the reader's text are live.
pub fn placed(kind: PieceKind) -> bool {
    kind == PieceKind::Section
}

/// The prompt's pieces the adapter corrects: every placed piece but the
/// first. The first section opens the prompt and was sealed behind exactly
/// what it is read behind, so its stored K/V is the K/V a fresh prefill
/// writes, and it is read base (`docs/kv_reading_adapter.md` §3.3).
pub fn corrected(kinds: &[PieceKind]) -> Vec<usize> {
    (0..kinds.len())
        .filter(|&i| placed(kinds[i]))
        .skip(1)
        .collect()
}

/// Where the placed sections lie on each slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matched {
    /// Each corrected section's `(first, end)` chunks on the sealed slot:
    /// every placed section but the first ([`corrected`]).
    pub sealed: Vec<(usize, usize)>,
    /// The same on the fresh slot.
    pub fresh: Vec<(usize, usize)>,
    /// KV layers fitted: the leading ones the slots hold, up to the ones the
    /// model's adapter corrects (`ConversationEngine::reading_adapter_layers`),
    /// a draft head's included (`docs/kv_reading_adapter.md` §3.3).
    pub layers: usize,
    /// Placed tokens.
    pub rows: usize,
    /// Where each placed token sits, in row order.
    pub places: Vec<RowPlace>,
    /// The opening of each corrected section's text, up to [`HEAD_CHARS`]:
    /// enough to name the file a knowledge-base member holds.
    pub heads: Vec<String>,
    /// The first chunk of the fresh slot past the prompt: the reader's text.
    pub fresh_reader: usize,
}

/// Characters of a corrected section's text kept in [`Matched::heads`].
pub const HEAD_CHARS: usize = 512;

/// The placed sections of `dump`, cut out of the `sealed` and `fresh` slots,
/// at the first `trunk` KV layers: the ones the adapter corrects.
pub fn matched(
    dump: &PromptDump,
    sealed: &SlotLayout,
    fresh: &SlotLayout,
    trunk: usize,
) -> anyhow::Result<Matched> {
    let pieces: Vec<_> = dump
        .pieces
        .iter()
        .filter(|p| !p.token_ids.is_empty())
        .collect();
    let tokens: Vec<usize> = pieces.iter().map(|p| p.token_ids.len()).collect();
    let sealed_all = piece_chunks(&sealed.chunks, &tokens)
        .map_err(|e| anyhow::anyhow!("the sealed slot's pieces: {e}"))?;
    let fresh_all = piece_chunks(&fresh.chunks, &tokens)
        .map_err(|e| anyhow::anyhow!("the fresh slot's pieces: {e}"))?;
    let layers = sealed.chunks.first().map_or(0, |c| c.v.len());
    anyhow::ensure!(
        fresh.chunks.first().map_or(0, |c| c.v.len()) == layers,
        "the two slots hold different KV layer counts"
    );
    let layers = layers.min(trunk);
    let kinds: Vec<PieceKind> = pieces.iter().map(|p| p.kind).collect();
    let at = corrected(&kinds);
    let places = at
        .iter()
        .enumerate()
        .flat_map(|(ordinal, &i)| {
            let kind = RowPlace::kind_of(&pieces[i].name);
            (0..tokens[i]).map(move |offset| RowPlace {
                offset,
                ordinal,
                kind: kind.clone(),
            })
        })
        .collect();
    Ok(Matched {
        sealed: at.iter().map(|&i| sealed_all[i]).collect(),
        fresh: at.iter().map(|&i| fresh_all[i]).collect(),
        layers,
        rows: at.iter().map(|&i| tokens[i]).sum(),
        places,
        heads: at
            .iter()
            .map(|&i| pieces[i].text.chars().take(HEAD_CHARS).collect())
            .collect(),
        fresh_reader: fresh_all.last().map_or(0, |&(_, end)| end),
    })
}

/// A projection's two slots, the fresh one held until the pair is dropped.
pub struct ReadingPair<'a> {
    engine: &'a ConversationEngine,
    sealed_capture: u64,
    fresh_capture: u64,
    pub matched: Matched,
}

impl<'a> ReadingPair<'a> {
    /// Prefill `dump` and `user_half` fresh, and match their placed sections
    /// against `sealed`, the slot that read them sealed. `sealed`'s capture
    /// stays its owner's.
    pub fn new(
        engine: &'a ConversationEngine,
        dump: &PromptDump,
        sealed: &SlotLayout,
        user_half: &[u32],
    ) -> anyhow::Result<Self> {
        let pieces: Vec<(Vec<u32>, SpanQuant)> = dump
            .pieces
            .iter()
            .map(|p| (p.token_ids.clone(), SpanQuant::Native))
            .collect();
        let fresh = engine
            .infer_raw_token_ids_swapped(&pieces, None, None, user_half, 1)
            .map_err(|e| anyhow::anyhow!("the fresh prefill: {e}"))?;
        let layout = fresh.layout.context("the fresh slot was not described")?;
        let adapted = engine.reading_adapter_layers();
        if adapted == 0 {
            engine.release_capture(layout.capture);
            anyhow::bail!("this model's attention applies no reading adapter");
        }
        match matched(dump, sealed, &layout, adapted) {
            Ok(matched) => Ok(Self {
                engine,
                sealed_capture: sealed.capture,
                fresh_capture: layout.capture,
                matched,
            }),
            Err(e) => {
                engine.release_capture(layout.capture);
                Err(e)
            }
        }
    }

    /// The engine both slots were read on.
    pub fn engine(&self) -> &'a ConversationEngine {
        self.engine
    }

    /// The sealed slot's capture and the fresh slot's.
    pub fn captures(&self) -> (u64, u64) {
        (self.sealed_capture, self.fresh_capture)
    }

    /// KV layer `layer`'s placed rows of `side`, sealed and fresh.
    pub fn layer(&self, layer: usize, side: KvSide) -> anyhow::Result<LayerRows> {
        let (sealed, fresh) = self.read(layer, side)?;
        self.rows(layer, &sealed, &fresh)
    }

    /// KV layer `layer`'s placed rows of `side`, and what precedes each
    /// corrected section in the slot that read it sealed.
    pub fn layer_with_context(
        &self,
        layer: usize,
        side: KvSide,
    ) -> anyhow::Result<(LayerRows, SectionContext)> {
        let (sealed, fresh) = self.read(layer, side)?;
        let rows = self.rows(layer, &sealed, &fresh)?;
        let firsts: Vec<usize> = self
            .matched
            .sealed
            .iter()
            .map(|&(first, _)| first)
            .collect();
        let context = section_context(&sealed.chunks, &firsts, rows.n_kv_head, rows.head_dim)?;
        Ok((rows, context))
    }

    /// Both slots' `side` of KV layer `layer`.
    fn read(&self, layer: usize, side: KvSide) -> anyhow::Result<(CaptureValues, CaptureValues)> {
        let read = |capture: u64| -> anyhow::Result<CaptureValues> {
            self.engine
                .read_capture_values(capture, layer, side)
                .map_err(|e| anyhow::anyhow!("reading layer {layer}'s {side:?}: {e}"))
        };
        Ok((read(self.sealed_capture)?, read(self.fresh_capture)?))
    }

    /// The corrected rows of `sealed` and `fresh`, one KV layer's side.
    fn rows(
        &self,
        layer: usize,
        sealed: &CaptureValues,
        fresh: &CaptureValues,
    ) -> anyhow::Result<LayerRows> {
        anyhow::ensure!(
            (sealed.n_kv_head, sealed.head_dim) == (fresh.n_kv_head, fresh.head_dim),
            "the two slots' heads differ"
        );
        let (n_kv_head, head_dim) = (sealed.n_kv_head, sealed.head_dim);
        let sealed_rows = gather_rows(&sealed.chunks, &self.matched.sealed, n_kv_head, head_dim)?;
        let fresh_rows = gather_rows(&fresh.chunks, &self.matched.fresh, n_kv_head, head_dim)?;
        let count = |rows: &[Vec<f32>]| rows.first().map_or(0, |r| r.len() / head_dim.max(1));
        let rows = count(&sealed_rows);
        anyhow::ensure!(
            rows == self.matched.rows && count(&fresh_rows) == rows,
            "layer {layer}: {rows} sealed placed rows, {} fresh, {} expected",
            count(&fresh_rows),
            self.matched.rows
        );
        Ok(LayerRows {
            n_kv_head,
            head_dim,
            rows,
            sealed: sealed_rows,
            fresh: fresh_rows,
        })
    }
}

/// The fresh slot's capture is released with the pair.
impl Drop for ReadingPair<'_> {
    fn drop(&mut self) {
        self.engine.release_capture(self.fresh_capture);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChunkLayout, PromptPiece};

    fn piece(kind: PieceKind, tokens: usize) -> PromptPiece {
        named(kind, tokens, "")
    }

    fn named(kind: PieceKind, tokens: usize, name: &str) -> PromptPiece {
        PromptPiece {
            kind,
            name: name.to_string(),
            section_id: None,
            timeline: None,
            index: None,
            role: None,
            score: 0.0,
            qualified: false,
            token_count: tokens,
            positions: tokens,
            token_ids: vec![1; tokens],
            text: String::new(),
        }
    }

    fn slot(chunk_tokens: &[u16]) -> SlotLayout {
        SlotLayout {
            depth: 0,
            index_coverage: None,
            index_pages: Vec::new(),
            chunks: chunk_tokens
                .iter()
                .map(|&tokens| ChunkLayout {
                    offset: 0,
                    tokens,
                    k: vec![Vec::new(); 3],
                    v: vec![Vec::new(); 3],
                    layers_agree: true,
                })
                .collect(),
            capture: 0,
        }
    }

    /// **Only sections after the first are matched**, each in the chunks its
    /// tokens fill on its own slot; glue, turns, an empty hole and the first
    /// section, sealed as it is read, are not.
    #[test]
    fn only_sections_after_the_first_are_matched() {
        let dump = PromptDump {
            pieces: vec![
                piece(PieceKind::Section, 2),
                piece(PieceKind::Glue, 3),
                piece(PieceKind::Section, 40),
                piece(PieceKind::Hole, 0),
                piece(PieceKind::Turn, 5),
                piece(PieceKind::Section, 7),
            ],
            token_count: 57,
            token_ids: vec![1; 57],
            text: String::new(),
        };
        let sealed = slot(&[2, 3, 32, 8, 5, 7, 4]);
        let fresh = slot(&[2, 3, 32, 8, 0, 5, 7]);
        let m = matched(&dump, &sealed, &fresh, 3).unwrap();
        assert_eq!(m.sealed, vec![(2, 4), (5, 6)]);
        assert_eq!(m.fresh, vec![(2, 5), (6, 7)]);
        assert_eq!(m.layers, 3);
        assert_eq!(m.rows, 47);
        assert_eq!(m.fresh_reader, 7);
        assert_eq!(m.heads, vec![String::new(), String::new()]);
    }

    /// **A corrected section's head is its text's opening**, cut at
    /// [`HEAD_CHARS`] characters.
    #[test]
    fn a_sections_head_is_its_texts_opening() {
        let mut long = named(PieceKind::Section, 3, "section#7");
        long.text = format!("// src/lib.rs\n{}", "é".repeat(HEAD_CHARS));
        let dump = PromptDump {
            pieces: vec![piece(PieceKind::Section, 2), long],
            token_count: 5,
            token_ids: vec![1; 5],
            text: String::new(),
        };
        let m = matched(&dump, &slot(&[2, 3]), &slot(&[2, 3]), 3).unwrap();
        assert_eq!(m.heads[0].chars().count(), HEAD_CHARS);
        assert!(m.heads[0].starts_with("// src/lib.rs\né"));
    }

    /// **The first placed piece is read base, wherever it stands.**
    #[test]
    fn the_first_section_is_not_corrected() {
        use PieceKind::{Glue, Section, Turn};
        assert_eq!(
            corrected(&[Glue, Section, Section, Turn, Section]),
            vec![2, 4]
        );
        assert_eq!(corrected(&[Section]), Vec::<usize>::new());
        assert_eq!(corrected(&[Turn, Glue]), Vec::<usize>::new());
    }

    /// **Each corrected token is placed by its offset in its section, the
    /// section's ordinal among those corrected, and its collection.**
    #[test]
    fn each_corrected_token_has_its_place() {
        let dump = PromptDump {
            pieces: vec![
                named(PieceKind::Section, 1, "system_open"),
                named(PieceKind::Section, 2, "tools/read"),
                named(PieceKind::Glue, 1, "glue"),
                named(PieceKind::Section, 3, "files/src/main.rs#0"),
            ],
            token_count: 7,
            token_ids: vec![1; 7],
            text: String::new(),
        };
        let m = matched(&dump, &slot(&[1, 2, 1, 3]), &slot(&[1, 2, 1, 3]), 3).unwrap();
        let place = |offset, ordinal, kind: &str| RowPlace {
            offset,
            ordinal,
            kind: kind.to_string(),
        };
        assert_eq!(
            m.places,
            vec![
                place(0, 0, "tools"),
                place(1, 0, "tools"),
                place(0, 1, "files"),
                place(1, 1, "files"),
                place(2, 1, "files"),
            ]
        );
    }

    /// **A draft head's KV layer is not fitted**: the layers matched stop at
    /// the trunk's.
    #[test]
    fn the_draft_heads_layer_is_left_out() {
        let dump = PromptDump {
            pieces: vec![piece(PieceKind::Section, 4)],
            token_count: 4,
            token_ids: vec![1; 4],
            text: String::new(),
        };
        let m = matched(&dump, &slot(&[4]), &slot(&[4]), 2).unwrap();
        assert_eq!(m.layers, 2);
    }

    /// **Slots that hold different layer counts are refused.**
    #[test]
    fn different_layer_counts_are_refused() {
        let dump = PromptDump {
            pieces: vec![piece(PieceKind::Section, 4)],
            token_count: 4,
            token_ids: vec![1; 4],
            text: String::new(),
        };
        let mut fresh = slot(&[4]);
        fresh.chunks[0].v.pop();
        assert!(matched(&dump, &slot(&[4]), &fresh, 3).is_err());
    }
}
