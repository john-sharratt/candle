//! The sequences of a wave whose rows stand inside their slots
//! (`docs/knots_and_twigs.md` §3.4).
//!
//! To the recurrence, the embeddings and the experts one is a prefill span like any
//! other, its input packed. At an attention layer its rows are many over one slot:
//! they select from the sequence's index up to their own positions, nothing appended
//! to it, and attend over one set of slot tables. They are the last of a wave's
//! spans, so what serves the others takes the rows ahead of theirs.

use std::ops::Range;

use candle::quantized::pinned_staging::Generation;
use candle::wave_provenance::WaveTicket;
use candle_nn::kv_cache::WaveGeneration;

use super::*;
use crate::models::batched_layer::forward_attn_shared;
use crate::models::prefill_utils::SharedRows;
use crate::models::qwen4exp::indexer::select_shared;

/// One placed sequence of a wave.
pub(in super::super) struct PlacedSpan {
    /// Its place among the wave's sequences.
    pub at: usize,
    pub seq: usize,
    /// Its rows among the wave's.
    pub rows: Range<usize>,
    shared: SharedRows,
    /// Each row's position and tokens.
    placed: Vec<(usize, usize)>,
}

/// How many of `places`, a wave's prefill sequences in order, write past their ends:
/// the ones that stand inside their slots must follow them all.
pub(super) fn ordinary(places: &[Option<Arc<[SharedRow]>>]) -> Result<usize> {
    let n = places.iter().take_while(|p| p.is_none()).count();
    match places[n..].iter().all(Option::is_some) {
        true => Ok(n),
        false => candle::bail!("a wave's placed prefills must follow its others"),
    }
}

impl PlacedSpan {
    /// Sequence `seq`, `at` among the wave's, `rows` its rows, standing at `places` of
    /// the slot `cache` is a layer of.
    pub(super) fn new(
        (at, seq, rows): (usize, usize, Range<usize>),
        places: &[SharedRow],
        cache: &KvCache,
        generation: &Generation,
        device: &Device,
        forward: Option<WaveTicket>,
    ) -> Result<Self> {
        let held: usize = places.iter().map(|p| p.len).sum();
        if held != rows.len() {
            candle::bail!("sequence {seq}: {} rows for places of {held}", rows.len());
        }
        Ok(Self {
            at,
            seq,
            rows,
            shared: SharedRows::new(cache, places.to_vec(), generation, device, forward)?,
            placed: places.iter().map(|p| (p.position, p.len)).collect(),
        })
    }
}

impl Qwen4ExpBatched {
    /// The attention of `span`'s rows at KV layer `kv`, whose activations are its rows
    /// of `h`, over `cache` and `index`, that layer's of its sequence. `runs` is the
    /// slot's positions against its tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn placed_attention<'w>(
        &self,
        layer: &Qwen4ExpAttentionLayer<'_>,
        (indexer, ratio): (&IndexerWeights, usize),
        span: &PlacedSpan,
        h: &Tensor,
        cache: &mut KvCache,
        index: &IndexCache,
        runs: Option<&[[u32; 2]]>,
        generation: &Generation,
        wave: Option<&'w WaveGeneration>,
    ) -> Result<LiveTensor<'w>> {
        let cfg = &self.model.cfg;
        let n = span.rows.len();
        let h = h.narrow(0, span.rows.start, n)?;
        expect_dense_view(&h, "q4e placed attention rows")?;
        let sel = select_shared(
            index,
            ratio,
            indexer,
            self.index_rope(),
            &h,
            &span.placed,
            runs,
            &cfg.indexer,
            cfg.rms_norm_eps,
            &self.model.device,
            wave.map(|w| w.ticket()),
        )?;
        let x = TensorCat::from_cat_tensor(h.reshape((1, n, cfg.hidden_size))?, 0)?;
        forward_attn_shared(
            layer,
            cache,
            &x,
            &span.shared,
            &self.rope,
            false,
            generation,
            sel.as_ref(),
            wave,
        )?
        .reshape((n, cfg.hidden_size))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Placed prefills follow the others**, all of them or none.
    #[test]
    fn placed_prefills_follow_the_others() {
        let row = SharedRow {
            token: 0,
            position: 0,
            len: 4,
        };
        let inside = || Some(Arc::from([row]));
        assert_eq!(ordinary(&[]).unwrap(), 0);
        assert_eq!(ordinary(&[None, None]).unwrap(), 2);
        assert_eq!(ordinary(&[None, inside(), inside()]).unwrap(), 1);
        assert!(ordinary(&[inside(), None]).is_err());
    }
}
