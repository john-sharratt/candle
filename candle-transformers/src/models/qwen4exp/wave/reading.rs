//! The class bias on this model (`docs/kv_placed_unmask.md` §9): its class
//! offsets and each sequence's class table.
//!
//! The offsets are allocated with the model, one buffer per engine instance,
//! over every KV layer a slot holds — the trunk's attention layers and, after
//! them, the draft head's. They are zero until fitted offsets are loaded
//! (`docs/kv_placed_unmask_theory.md` §4); from then every wave and draft walk
//! biases the placed sections' scores by them. A load writes in place on the
//! device's stream, ordered after every wave already issued.

use candle::cuda_backend::wave_provenance::WaveTicket;

use super::*;
use crate::models::qwen4exp::config::Qwen4ExpConfig;

impl Qwen4ExpBatched {
    /// The model's class offsets: zero over every KV layer, the draft head's
    /// included, on `device`'s held ground, bound to no launch until fitted.
    pub(super) fn offsets_buffer(
        cfg: &Qwen4ExpConfig,
        device: &Device,
    ) -> Result<Arc<OffsetsBuffer>> {
        // `Qwen4ExpConfig::kv_layers`: the trunk's, then one per draft head.
        let attention = cfg.n_attention_layers() + cfg.num_mtp_layers;
        if !matches!(device, Device::Cuda(_)) {
            candle::bail!("the class bias runs on a CUDA device");
        }
        let buffer = OffsetsBuffer::zero(attention, cfg.num_kv_heads, cfg.attn_head_dim, device)?;
        tracing::info!(
            target: "candle_transformers::reading_adapter",
            layers = attention,
            bytes = buffer.bytes(),
            "the class offsets' buffer: bound to no launch until offsets are loaded",
        );
        Ok(Arc::new(buffer))
    }

    /// Load `offsets` into the class offsets' buffer — every wave after it
    /// biases the placed sections it reads — or with `None` put the zeros back
    /// and bind none.
    pub fn install_reading_offsets(&self, offsets: Option<&OffsetsHost>) -> Result<()> {
        match offsets {
            Some(host) => self.reading_offsets.load(host),
            None => self.reading_offsets.reset(),
        }
    }

    /// The class bias of the group whose sequences are `seqs`: none while no
    /// offsets are fitted or no sequence has a class table.
    pub(crate) fn class_bias(
        &self,
        seqs: &[usize],
        ticket: Option<WaveTicket>,
    ) -> Result<Option<WaveAdapter>> {
        WaveAdapter::build(
            &self.reading_tables,
            seqs,
            &self.reading_offsets,
            &self.model.device,
            ticket,
        )
    }

    /// `seq`'s class table, as its placement declared it.
    pub fn set_reading_classes(&self, seq: usize, bytes: &[u8]) -> Result<()> {
        self.reading_tables.declare(seq, bytes, &self.model.device)
    }
}
