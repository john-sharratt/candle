//! What the model's own selection reads of a run of sections for one question
//! (`docs/provenance_selection_v2.md` §9.11): the blocks its queries chose of
//! those the run offered them.
//!
//! The rate is free of length, as a conversation round's is
//! (`docs/hit_driven_projection.md` §6.4): a long section offers more blocks and
//! is not read better for it.

use candle_transformers::models::qwen4exp::paged_index::key_places;

use crate::index_pages::StoredPages;
use crate::provenance::gallery_arena::{LayerKeys, INDEX_DIM};

/// A run's blocks chosen and offered, over every query token and layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IndexReading {
    pub hits: u32,
    pub offered: u32,
}

impl IndexReading {
    /// The share of what it offered that was chosen; negative infinity for a run
    /// that offered nothing.
    pub fn rate(&self) -> f32 {
        match self.offered {
            0 => f32::NEG_INFINITY,
            n => self.hits as f32 / n as f32,
        }
    }
}

/// Where `page` — a section's one page — holds its keys at each of `layers`. A
/// layer the page has no key of is left out.
pub fn layer_keys(page: &StoredPages, layers: &[u32]) -> candle::Result<Vec<LayerKeys>> {
    let places = key_places(page.bytes())?;
    let mut out = Vec::with_capacity(layers.len());
    for &layer in layers {
        let Some(p) = places.get(layer as usize).filter(|p| p.rows > 0) else {
            continue;
        };
        if p.dim != INDEX_DIM {
            candle::bail!(
                "phase 3: index layer {layer} holds keys of {} channels, not {INDEX_DIM}",
                p.dim
            );
        }
        out.push(LayerKeys {
            layer,
            keys: p.rows,
            codes: p.codes.clone(),
            scales: p.scales.clone(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use candle_transformers::models::qwen4exp::key_q8::Q8Keys;
    use candle_transformers::models::qwen4exp::paged_index::{encode_aux, SealedIndex};

    use super::*;

    /// **A run reads by its rate**: 30 blocks of 120 and 30 of 60 read a quarter
    /// and a half, and one that offered nothing reads below any that did.
    #[test]
    fn a_run_reads_by_its_rate() {
        let read = |hits, offered| IndexReading { hits, offered }.rate();
        assert_eq!((read(30, 120), read(30, 60)), (0.25, 0.5));
        assert_eq!(read(0, 9), 0.0);
        assert_eq!(IndexReading::default().rate(), f32::NEG_INFINITY);
    }

    /// **A page names where its keys lie**: layers of 3 and 0 rows and one of 2;
    /// the ranges hold those keys' own codes and scales, and the empty layer and
    /// one past the page are left out.
    #[test]
    fn a_page_names_where_its_keys_lie() {
        let layer = |rows: usize, seed: f32| {
            let values: Vec<f32> = (0..rows * INDEX_DIM)
                .map(|i| seed + (i % 17) as f32)
                .collect();
            SealedIndex {
                keys: Q8Keys::quantize(&values, INDEX_DIM),
                last_cells: if rows == 0 { 0 } else { 4 },
                open: Vec::new(),
            }
        };
        let layers = [layer(3, 1.0), layer(0, 0.0), layer(2, -9.0)];
        let page = StoredPages::new(encode_aux(&[7, 7, 7], &layers).unwrap());
        let keys = layer_keys(&page, &[0, 1, 2, 9]).unwrap();
        assert_eq!(
            keys.iter().map(|k| (k.layer, k.keys)).collect::<Vec<_>>(),
            vec![(0, 3), (2, 2)]
        );
        for (k, l) in keys.iter().zip([&layers[0], &layers[2]]) {
            assert_eq!(page.bytes()[k.codes.clone()], l.keys.codes[..]);
            let scales: Vec<u8> = l.keys.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
            assert_eq!(page.bytes()[k.scales.clone()], scales[..]);
        }
    }
}
