//! The reading adapter on this model (`docs/kv_reading_adapter.md` §3.3): its
//! buffer, each sequence's class table, and the widths the geometry prices it
//! at.
//!
//! The buffer is allocated with the model, one per engine instance, over every
//! KV layer a slot holds — the trunk's attention layers and, after them, the
//! draft head's, which reads the same placed sections in its wave pass and its
//! draft walk — and holds the identity until a fitted adapter is loaded into
//! it. Every wave's attention reads it, so the geometry prices
//! the prefill scratch from load. A load writes in place on the device's
//! stream, ordered after every wave already issued.

use super::*;
use crate::models::prefill_utils::prefill_split_rows;
use crate::models::qwen4exp::config::Qwen4ExpConfig;

impl Qwen4ExpBatched {
    /// The model's adapter buffer and the widths its scratch is priced at:
    /// the identity over every KV layer, the draft head's included, on
    /// `device`'s held ground.
    pub(super) fn reading_buffer(
        cfg: &Qwen4ExpConfig,
        device: &Device,
    ) -> Result<(Arc<AdapterBuffer>, ReadingAdapterWidths)> {
        // `Qwen4ExpConfig::kv_layers`: the trunk's, then one per draft head.
        let attention = cfg.n_attention_layers() + cfg.num_mtp_layers;
        let sm = match device {
            Device::Cuda(d) => d.multiprocessor_count()?,
            _ => candle::bail!("the reading adapter runs on a CUDA device"),
        };
        let buffer =
            AdapterBuffer::identity(attention, cfg.num_kv_heads, cfg.attn_head_dim, device)?;
        tracing::info!(
            target: "candle_transformers::reading_adapter",
            layers = attention,
            bytes = buffer.bytes(),
            "the reading adapter's buffer: the identity until an adapter is loaded",
        );
        let widths = ReadingAdapterWidths {
            split_rows: prefill_split_rows(cfg.attn_head_dim, sm),
        };
        Ok((Arc::new(buffer), widths))
    }

    /// Load `adapter` into the buffer, or with `None` put the identity back.
    pub fn install_reading_adapter(&self, adapter: Option<&AdapterHost>) -> Result<()> {
        match adapter {
            Some(host) => self.reading_weights.load(host),
            None => self.reading_weights.reset(),
        }
    }

    /// `seq`'s class table, as its placement declared it.
    pub fn set_reading_classes(&self, seq: usize, bytes: &[u8]) -> Result<()> {
        self.reading_tables.declare(seq, bytes, &self.model.device)
    }
}
