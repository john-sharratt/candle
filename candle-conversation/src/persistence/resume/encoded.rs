//! A turn's chunks made ready for the log off its owner: each chunk's payload
//! encoded, and its golden checked against the bytes about to be written.
//!
//! Both read every byte of the turn and touch no state. On the log's owner
//! they held every other write on the substrate behind them — a section seal
//! there was seen holding it 2–22 s while BlackWorld's records waited to be
//! applied (WhiteWorld, 2026-12-23). Made here first, the owner only stamps
//! and appends what is ready ([`super::persist_encoded_chunks`]).

use super::super::appends::check_chunk_golden;
use super::super::streams::StreamId;
use super::super::{PersistenceError, Result};
use super::{flat_chunk_index, TurnChunkGrid};

/// One chunk ready for the log: where it goes on the stream's flat index, the
/// `Chunk` record's header fields, and its encoded payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedChunk {
    pub flat: u64,
    /// A single representative K format (sub-band 0) for quick inspection;
    /// the authoritative per-sub-band maps are in the payload.
    pub header_fmt: u8,
    pub token_count: u16,
    pub golden: u32,
    pub payload: Vec<u8>,
}

/// A turn's chunks ready for the log, per layer, in the grid's order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncodedTurnChunks {
    layers: Vec<Vec<EncodedChunk>>,
}

impl EncodedTurnChunks {
    /// Encode every chunk of `grid`, a turn of stream `stream_id`, and check
    /// each one's golden against the bytes it encoded to. Every layer must
    /// have the same chunk count — the architecture seals all layers in
    /// lockstep.
    pub fn encode(stream_id: StreamId, grid: &TurnChunkGrid) -> Result<Self> {
        let chunks_per_layer = grid.chunks_per_layer();
        let mut layers = Vec::with_capacity(grid.n_layers());
        for (layer_idx, layer) in grid.iter_layers().enumerate() {
            if layer.len() != chunks_per_layer {
                return Err(PersistenceError::Corrupt(format!(
                    "layer {layer_idx} has {} chunks, expected {chunks_per_layer}",
                    layer.len()
                )));
            }
            let mut encoded = Vec::with_capacity(layer.len());
            for (chunk_idx, image) in layer.iter().enumerate() {
                let flat = flat_chunk_index(layer_idx, chunk_idx, chunks_per_layer);
                let payload = image.payload.encode();
                check_chunk_golden(stream_id.0, flat, image.golden, &payload);
                encoded.push(EncodedChunk {
                    flat,
                    header_fmt: image.payload.k_formats.first().copied().unwrap_or(0),
                    token_count: image.token_count,
                    golden: image.golden,
                    payload,
                });
            }
            layers.push(encoded);
        }
        Ok(Self { layers })
    }

    /// Each layer's chunks, in order.
    pub fn layers(&self) -> impl ExactSizeIterator<Item = &[EncodedChunk]> {
        self.layers.iter().map(Vec::as_slice)
    }

    /// The bytes of every encoded payload: what the write will put on disk,
    /// less the records' headers and padding.
    pub fn bytes(&self) -> usize {
        self.layers.iter().flatten().map(|c| c.payload.len()).sum()
    }

    /// True when no layer has a chunk.
    pub fn is_empty(&self) -> bool {
        self.layers.iter().all(Vec::is_empty)
    }
}

#[cfg(test)]
mod tests {
    use super::super::ChunkImage;
    use super::*;
    use crate::persistence::record::ChunkPayload;

    fn image(seed: u8, k_format: u8) -> ChunkImage {
        ChunkImage {
            token_count: 32 - seed as u16,
            golden: 0,
            payload: ChunkPayload {
                offset: 0,
                k_formats: vec![k_format, 9],
                v_formats: vec![5],
                k_pal: vec![seed],
                v_pal: vec![seed],
                k_scale: vec![1.0],
                v_scale: vec![0.5],
                kv_bytes: vec![seed; 64],
            },
        }
    }

    /// **Each chunk goes where the grid puts it, encoded as the codec
    /// encodes it**: two layers of two chunks land at flat 0–3 in layer
    /// order, each with its first K format, its token count, and exactly
    /// the payload's own encoding.
    #[test]
    fn a_grid_encodes_in_its_flat_order() {
        let grid = TurnChunkGrid::new(vec![
            vec![image(1, 4), image(2, 6)],
            vec![image(3, 7), image(4, 8)],
        ]);
        let encoded = EncodedTurnChunks::encode(StreamId(9), &grid).unwrap();
        let got: Vec<(u64, u8, u16)> = encoded
            .layers()
            .flatten()
            .map(|c| (c.flat, c.header_fmt, c.token_count))
            .collect();
        assert_eq!(got, vec![(0, 4, 31), (1, 6, 30), (2, 7, 29), (3, 8, 28)]);
        let images: Vec<&ChunkImage> = grid.iter_layers().flatten().collect();
        for (chunk, image) in encoded.layers().flatten().zip(images) {
            assert_eq!(chunk.payload, image.payload.encode());
        }
        let total: usize = encoded.layers().flatten().map(|c| c.payload.len()).sum();
        assert_eq!(encoded.bytes(), total);
        assert!(!encoded.is_empty());
        assert!(
            EncodedTurnChunks::encode(StreamId(9), &TurnChunkGrid::default())
                .unwrap()
                .is_empty()
        );
    }

    /// **Layers of different lengths are refused**, as the append refused
    /// them: the architecture seals every layer in lockstep.
    #[test]
    fn a_ragged_grid_is_refused() {
        let grid = TurnChunkGrid::new(vec![vec![image(1, 4), image(2, 4)], vec![image(3, 4)]]);
        let err = EncodedTurnChunks::encode(StreamId(9), &grid).unwrap_err();
        assert_eq!(
            err.to_string(),
            "corrupt persistence data: layer 1 has 1 chunks, expected 2"
        );
    }
}
