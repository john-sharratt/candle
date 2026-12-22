//! Each placed section prefilled alone, from an empty state through every
//! layer, and its K and V laid over a reading slot's at the KV layers, sides
//! and dims a reading arm names ([`crate::reading_adapter::arm`]).
//!
//! A section prefilled alone is its own tokens' function and nothing else's,
//! so its rows are kept by section for every slot that places it
//! ([`StandaloneCache`]).

use std::collections::HashMap;
use std::sync::Arc;

use candle_nn::kv_cache::{ChunkValues, ChunkWrite, KvSide};
use half::f16;

use super::layer_zero_writes::rows_per_head;
use super::*;
use crate::reading_adapter::arm::{quantize_roundtrip, LayerTake, Quant};

/// The most rows the cache keeps before it starts over.
const CACHE_ROWS: usize = 120_000;

/// One section prefilled alone: per KV layer, per head, `[row·head_dim]`.
pub(in crate::scheduler) struct Standalone {
    pub rows: usize,
    pub k: Vec<Vec<Vec<f16>>>,
    pub v: Vec<Vec<Vec<f16>>>,
}

/// Placed sections' standalone rows, by section.
#[derive(Default)]
pub(in crate::scheduler) struct StandaloneCache {
    by_section: HashMap<SectionId, Arc<Standalone>>,
    rows: usize,
}

impl StandaloneCache {
    pub(in crate::scheduler) fn get(&self, id: SectionId) -> Option<Arc<Standalone>> {
        self.by_section.get(&id).cloned()
    }

    pub(in crate::scheduler) fn put(&mut self, id: SectionId, s: Arc<Standalone>) {
        if self.rows + s.rows > CACHE_ROWS {
            self.by_section.clear();
            self.rows = 0;
        }
        self.rows += s.rows;
        self.by_section.insert(id, s);
    }
}

fn halves(heads: Vec<Vec<f32>>) -> Vec<Vec<f16>> {
    heads
        .into_iter()
        .map(|h| h.into_iter().map(f16::from_f32).collect())
        .collect()
}

/// `tokens` prefilled on a scratch sequence of their own, from an empty
/// state, through every layer in passes of `pass`: each KV layer's K and V.
pub(in crate::scheduler) fn prefill_alone(
    session: &mut BatchedInferenceSession,
    model: &mut Box<dyn ManagedBatchedModel + Send>,
    tokens: &[u32],
    n_layers: usize,
    pass: usize,
) -> Result<Standalone, ConversationError> {
    let seq = session
        .create_sequence()
        .map_err(ConversationError::Model)?;
    let run = (|| -> candle::Result<Standalone> {
        model.claim_carried_state(seq)?;
        for part in tokens.chunks(pass.max(1)) {
            let input = Tensor::new(part, &Device::Cpu)?.unsqueeze(0)?;
            let mut residual = model.claim_residual(session, part.len())?;
            model.forward_wave(
                session,
                &[],
                &[],
                &[seq],
                &[input],
                &[],
                &[],
                0,
                n_layers,
                Some(&mut residual),
            )?;
        }
        let mut k = Vec::new();
        let mut v = Vec::new();
        for backing in session.backings() {
            let (n_kv_head, head_dim) = (backing.n_kv_head(), backing.head_dim());
            let sealed = backing.record_turn(seq)?;
            let ks = backing.read_sealed_values(&sealed, KvSide::K)?;
            let rows: usize = ks.iter().map(|c| c.tokens).sum();
            if rows != tokens.len() {
                // A KV layer the forward does not write (a draft head's).
                break;
            }
            let vs = backing.read_sealed_values(&sealed, KvSide::V)?;
            k.push(halves(rows_per_head(&ks, n_kv_head, head_dim)));
            v.push(halves(rows_per_head(&vs, n_kv_head, head_dim)));
        }
        Ok(Standalone {
            rows: tokens.len(),
            k,
            v,
        })
    })();
    let _ = model.release_sequence(seq);
    let _ = session.free_sequence(seq);
    run.map_err(ConversationError::Model)
}

/// One of the slot's chunks at a layer the arm takes: its index, the prompt
/// row it starts at, and its K and V as stored (each read only if a part of
/// it is taken).
pub(super) struct LayerChunk {
    pub index: usize,
    pub first_row: usize,
    pub tokens: usize,
    pub k: Option<ChunkValues>,
    pub v: Option<ChunkValues>,
}

/// The writes that give `chunks` the standalone rows `take` names at
/// `layer`: each prompt row a placed section holds (`rows[r]` its section's
/// index in `sections` and its row in it) takes the section's K in the flat
/// dims, the rotary pairs or both, and its V, each row's taken values through
/// `quant` in runs of 32 when it names one; every other row keeps its own.
#[allow(clippy::too_many_arguments)]
pub(super) fn standalone_writes(
    chunks: &[LayerChunk],
    rows: &[Option<(usize, usize)>],
    sections: &[Arc<Standalone>],
    layer: usize,
    take: LayerTake,
    quant: Option<Quant>,
    flat: &[bool],
    n_kv_head: usize,
    head_dim: usize,
) -> Vec<ChunkWrite> {
    let dims: Vec<usize> = (0..head_dim)
        .filter(|&d| (flat[d] && take.k_flat) || (!flat[d] && take.k_rotary))
        .collect();
    let all: Vec<usize> = (0..head_dim).collect();
    let mut writes = Vec::new();
    for c in chunks {
        if let Some(k) = &c.k {
            if !dims.is_empty() {
                let lay = Lay {
                    chunk: c,
                    rows,
                    sections,
                    layer,
                    k: true,
                    dims: &dims,
                    quant,
                    n_kv_head,
                    head_dim,
                };
                writes.push(ChunkWrite {
                    chunk: c.index,
                    side: KvSide::K,
                    values: lay.over(k),
                });
            }
        }
        if let (Some(v), true) = (&c.v, take.v) {
            let lay = Lay {
                chunk: c,
                rows,
                sections,
                layer,
                k: false,
                dims: &all,
                quant,
                n_kv_head,
                head_dim,
            };
            writes.push(ChunkWrite {
                chunk: c.index,
                side: KvSide::V,
                values: lay.over(v),
            });
        }
    }
    writes
}

/// One chunk's rows laid over from the sections' standalone K (`k`) or V,
/// in `dims`.
struct Lay<'a> {
    chunk: &'a LayerChunk,
    rows: &'a [Option<(usize, usize)>],
    sections: &'a [Arc<Standalone>],
    layer: usize,
    k: bool,
    dims: &'a [usize],
    quant: Option<Quant>,
    n_kv_head: usize,
    head_dim: usize,
}

impl Lay<'_> {
    fn over(&self, stored: &ChunkValues) -> Vec<f32> {
        let (c, d) = (self.chunk, self.head_dim);
        let mut values = stored.values.clone();
        for h in 0..self.n_kv_head {
            for t in 0..c.tokens {
                let Some(Some((s, o))) = self.rows.get(c.first_row + t) else {
                    continue;
                };
                let section = &self.sections[*s];
                let side = if self.k { &section.k } else { &section.v };
                let src = &side[self.layer][h];
                let dst = (h * c.tokens + t) * d;
                let mut run: Vec<f32> =
                    self.dims.iter().map(|&j| src[o * d + j].to_f32()).collect();
                if let Some(q) = self.quant {
                    quantize_roundtrip(&mut run, q);
                }
                for (&j, &x) in self.dims.iter().zip(&run) {
                    values[dst + j] = x;
                }
            }
        }
        values
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(k: Vec<f32>, v: Vec<f32>) -> Arc<Standalone> {
        let h = |x: Vec<f32>| vec![vec![x.into_iter().map(f16::from_f32).collect()]];
        Arc::new(Standalone {
            rows: 2,
            k: h(k),
            v: h(v),
        })
    }

    fn chunk(
        index: usize,
        first_row: usize,
        tokens: usize,
        k: Vec<f32>,
        v: Vec<f32>,
    ) -> LayerChunk {
        LayerChunk {
            index,
            first_row,
            tokens,
            k: Some(ChunkValues { tokens, values: k }),
            v: Some(ChunkValues { tokens, values: v }),
        }
    }

    /// **A section's rows take its standalone K in the dims taken, and its V
    /// whole**: one head of 2 dims, dim 1 flat; prompt rows 0–2, row 0 glue
    /// and rows 1–2 the section's rows 0–1. Taking the flat K and V, the glue
    /// row keeps its own; the section's take K dim 1 and both V dims.
    #[test]
    fn a_sections_rows_take_its_standalone_parts() {
        let s = section(vec![5., 6., 7., 8.], vec![50., 60., 70., 80.]);
        let take = LayerTake {
            layer: 0,
            k_flat: true,
            k_rotary: false,
            v: true,
        };
        let rows = [None, Some((0, 0)), Some((0, 1))];
        let c = chunk(3, 0, 3, vec![0., 1., 2., 3., 4., 5.], vec![9.; 6]);
        let writes = standalone_writes(&[c], &rows, &[s], 0, take, None, &[false, true], 1, 2);
        assert_eq!(
            writes,
            vec![
                ChunkWrite {
                    chunk: 3,
                    side: KvSide::K,
                    values: vec![0., 1., 2., 6., 4., 8.],
                },
                ChunkWrite {
                    chunk: 3,
                    side: KvSide::V,
                    values: vec![9., 9., 50., 60., 70., 80.],
                },
            ]
        );
    }

    /// **Nothing taken, nothing written; the rotary pairs alone are dim 0**: a
    /// take of neither side writes nothing, and of the rotary pairs alone
    /// writes K dim 0 of the section's row.
    #[test]
    fn a_take_writes_only_what_it_names() {
        let s = section(vec![5., 6., 7., 8.], vec![0.; 4]);
        let none = LayerTake {
            layer: 0,
            k_flat: false,
            k_rotary: false,
            v: false,
        };
        let rows = [Some((0, 1))];
        let c = || chunk(0, 0, 1, vec![1., 2.], vec![3., 4.]);
        assert!(standalone_writes(
            &[c()],
            &rows,
            &[s.clone()],
            0,
            none,
            None,
            &[false, true],
            1,
            2
        )
        .is_empty());
        let rotary = LayerTake {
            k_rotary: true,
            ..none
        };
        let w = standalone_writes(&[c()], &rows, &[s], 0, rotary, None, &[false, true], 1, 2);
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].values, vec![7., 2.]);
    }

    /// **The taken values go through the format before they are laid**: a V
    /// row of [−16, 3] taken whole through Q4_0 (scale 2) is laid as [−16, 4].
    #[test]
    fn the_taken_values_go_through_the_format() {
        let s = section(vec![0.; 4], vec![0., 0., -16., 3.]);
        let take = LayerTake {
            layer: 0,
            k_flat: false,
            k_rotary: false,
            v: true,
        };
        let c = chunk(0, 0, 1, vec![1., 2.], vec![5., 6.]);
        let w = standalone_writes(
            &[c],
            &[Some((0, 1))],
            &[s],
            0,
            take,
            Some(Quant::Q4_0),
            &[false, true],
            1,
            2,
        );
        assert_eq!(w[0].values, vec![-16., 4.]);
    }
}
