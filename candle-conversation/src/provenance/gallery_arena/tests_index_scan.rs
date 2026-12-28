//! Phase 3's launches against their definition on the host: every query ranks
//! every block its question's sections offer by `Σ_heads max(⟨q_h, k⟩, 0)` over
//! the stored keys, and its best 512 are hits for the sections that hold them.

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use candle_transformers::models::qwen4exp::key_q8::Q8Keys;
    use candle_transformers::models::qwen4exp::paged_index::{encode_aux, SealedIndex};

    use super::super::tests_arena::tests::gallery_pool;
    use super::super::{
        GalleryArena, IndexStage, LayerQueries, SectionIndex, INDEX_DIM, INDEX_HEADS, INDEX_ROW,
    };
    use crate::card_alone::cuda_alone;
    use crate::index_pages::StoredPages;
    use crate::provenance::three_phase::index_reading::layer_keys;

    /// Blocks a query reads of its candidates.
    const READ: usize = 512;

    /// A value in ±1 from a hash.
    fn value(a: usize, b: usize) -> f32 {
        let mut x = (a * 1_000_003 + b * 7_919) as u64;
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 29;
        ((x % 20_001) as f32 - 10_000.0) / 10_000.0
    }

    /// A section of `rows[l]` keys at layer `l`: its stored page and the keys as
    /// stored.
    fn section(seed: usize, rows: &[usize]) -> (Arc<StoredPages>, Vec<Q8Keys>) {
        let keys: Vec<Q8Keys> = rows
            .iter()
            .enumerate()
            .map(|(l, &n)| {
                let v: Vec<f32> = (0..n * INDEX_DIM)
                    .map(|i| value(seed * 10 + l, i))
                    .collect();
                Q8Keys::quantize(&v, INDEX_DIM)
            })
            .collect();
        let layers: Vec<SealedIndex> = keys
            .iter()
            .map(|k| SealedIndex {
                keys: k.clone(),
                last_cells: usize::from(!k.is_empty()) * 4,
                open: Vec::new(),
            })
            .collect();
        let page = StoredPages::new(encode_aux(&[1, 2, 3], &layers).unwrap());
        (Arc::new(page), keys)
    }

    /// The definition: each of `reads`' sections' hits by `queries` over `keys`.
    fn reference(queries: &[f32], keys: &[&Q8Keys]) -> Vec<u32> {
        let rows: Vec<(usize, Vec<f32>)> = keys
            .iter()
            .enumerate()
            .flat_map(|(s, k)| {
                let flat = k.dequantize();
                flat.chunks_exact(INDEX_DIM)
                    .map(move |r| (s, r.to_vec()))
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut hits = vec![0u32; keys.len()];
        for q in queries.chunks_exact(INDEX_ROW) {
            let mut scored: Vec<(f64, usize)> = rows
                .iter()
                .enumerate()
                .map(|(i, (_, k))| {
                    let score = (0..INDEX_HEADS)
                        .map(|h| {
                            q[h * INDEX_DIM..][..INDEX_DIM]
                                .iter()
                                .zip(k)
                                .map(|(a, b)| *a as f64 * *b as f64)
                                .sum::<f64>()
                                .max(0.0)
                        })
                        .sum();
                    (score, i)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for &(_, i) in scored.iter().take(READ) {
                hits[rows[i].0] += 1;
            }
        }
        hits
    }

    /// **The launches count what the definition counts.** Four sections of 700,
    /// 90, 400 and 300 keys at layers 0 and 2, the last with none at layer 2;
    /// two questions of 64 and 3 queries, the first reading every section, the
    /// second the last two, out of order. A question whose sections offer more
    /// blocks than a query reads leaves some out; one that offers fewer reads
    /// them all, which `offered` counts.
    #[test]
    fn the_launches_count_what_the_definition_counts() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let shapes = [[700, 5, 700], [90, 5, 90], [400, 5, 400], [300, 5, 0]];
        let built: Vec<_> = shapes
            .iter()
            .enumerate()
            .map(|(i, r)| section(i + 1, r))
            .collect();
        let layers = [0u32, 2];
        let sections: Vec<SectionIndex> = built
            .iter()
            .map(|(page, _)| SectionIndex {
                layers: layer_keys(page, &layers).unwrap(),
                page: Arc::clone(page),
            })
            .collect();
        let ask = |seed: usize, rows: usize| -> Vec<LayerQueries> {
            layers
                .iter()
                .map(|&layer| LayerQueries {
                    layer,
                    values: (0..rows * INDEX_ROW)
                        .map(|i| value(900 + seed * 10 + layer as usize, i))
                        .collect(),
                })
                .collect()
        };
        let queries = [ask(1, 64), ask(2, 3)];
        let reads = [vec![0, 1, 2, 3], vec![3, 2]];
        let stage = IndexStage::lay(&sections, &layers);
        let scan = arena.index_scan(&stage, &queries, &reads).unwrap();

        for (q, read) in reads.iter().enumerate() {
            let mut want = vec![0u32; read.len()];
            let mut offered = vec![0u32; read.len()];
            for own in &queries[q] {
                let keys: Vec<&Q8Keys> = read
                    .iter()
                    .map(|&s| &built[s].1[own.layer as usize])
                    .collect();
                for (w, n) in want.iter_mut().zip(reference(&own.values, &keys)) {
                    *w += n;
                }
                for (o, k) in offered.iter_mut().zip(&keys) {
                    *o += (k.n_rows() * own.rows()) as u32;
                }
            }
            assert_eq!(scan.offered[q], offered, "question {q}");
            // A block at the edge of the 512 may fall either side of a float
            // sum's rounding: one a query at each layer.
            let slack = (queries[q][0].rows() * layers.len()) as u32;
            let off: u32 = scan.hits[q]
                .iter()
                .zip(&want)
                .map(|(a, b)| a.abs_diff(*b))
                .sum();
            assert!(off <= slack / 8, "{:?} against {want:?}", scan.hits[q]);
            assert_eq!(
                scan.hits[q].iter().sum::<u32>(),
                want.iter().sum::<u32>(),
                "every query reads its whole budget"
            );
        }
        // The second question's 700 blocks at layer 0 pass the budget; its 400
        // at layer 2 are all read.
        assert_eq!(scan.hits[1].iter().sum::<u32>(), 3 * (512 + 400));
        let again = arena.index_scan(&stage, &queries, &reads).unwrap();
        assert_eq!((again.hits, again.offered), (scan.hits, scan.offered));
    }

    /// **The order the sections stand in does not change what is read of them**:
    /// the same sections read forwards and backwards give each the same hits.
    #[test]
    fn the_order_of_the_sections_changes_nothing() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let sections: Vec<SectionIndex> = (0..5)
            .map(|i| {
                let (page, _) = section(40 + i, &[260 + 30 * i]);
                SectionIndex {
                    layers: layer_keys(&page, &[0]).unwrap(),
                    page,
                }
            })
            .collect();
        let stage = IndexStage::lay(&sections, &[0]);
        let queries = vec![LayerQueries {
            layer: 0,
            values: (0..20 * INDEX_ROW).map(|i| value(77, i)).collect(),
        }];
        let read = |order: Vec<usize>| {
            arena
                .index_scan(&stage, std::slice::from_ref(&queries), &[order])
                .unwrap()
                .hits
                .remove(0)
        };
        let forwards = read(vec![0, 1, 2, 3, 4]);
        let mut backwards = read(vec![4, 3, 2, 1, 0]);
        backwards.reverse();
        assert_eq!(forwards, backwards);
        assert_eq!(forwards.iter().sum::<u32>(), 20 * READ as u32);
    }

    /// **A question of too many rows, or of a section never laid, is refused.**
    #[test]
    fn a_question_past_the_launch_is_refused() {
        let Some(device) = cuda_alone(0) else {
            return;
        };
        let _pool = gallery_pool();
        let arena = GalleryArena::new(&device).unwrap();
        let (page, _) = section(1, &[8]);
        let sections = [SectionIndex {
            layers: layer_keys(&page, &[0]).unwrap(),
            page,
        }];
        let stage = IndexStage::lay(&sections, &[0]);
        let ask = |rows: usize| {
            vec![vec![LayerQueries {
                layer: 0,
                values: vec![0.5; rows * INDEX_ROW],
            }]]
        };
        assert!(arena.index_scan(&stage, &ask(65), &[vec![0]]).is_err());
        assert!(arena.index_scan(&stage, &ask(2), &[vec![1]]).is_err());
        assert!(arena.index_scan(&stage, &ask(2), &[]).is_err());
        let scan = arena.index_scan(&stage, &ask(2), &[vec![0]]).unwrap();
        assert_eq!((scan.hits, scan.offered), (vec![vec![16]], vec![vec![16]]));
    }
}
