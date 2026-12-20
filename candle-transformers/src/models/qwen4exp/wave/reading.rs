//! The reading adapter on this model (`docs/kv_reading_adapter.md` §3.3): its
//! buffers and each sequence's class table.
//!
//! Both buffers are allocated with the model, one per engine instance, over
//! every KV layer a slot holds — the trunk's attention layers and, after them,
//! the draft head's. The class core's holds the identity until a fitted core is
//! loaded into it, and no launch binds it: its decode class-sum scratch has no
//! bound under a QSA selection (§3.3). The class offsets' is zero until fitted
//! offsets are loaded (`docs/kv_placed_unmask_theory.md` §4); from then every
//! wave and draft walk biases the placed sections' scores by them, which takes
//! no scratch. A load writes in place on the device's stream, ordered after
//! every wave already issued.

use candle::cuda_backend::wave_provenance::WaveTicket;

use super::*;
use crate::models::qwen4exp::config::Qwen4ExpConfig;

impl Qwen4ExpBatched {
    /// The model's adapter buffer: the identity over every KV layer, the
    /// draft head's included, on `device`'s held ground.
    pub(super) fn reading_buffer(
        cfg: &Qwen4ExpConfig,
        device: &Device,
    ) -> Result<Arc<AdapterBuffer>> {
        // `Qwen4ExpConfig::kv_layers`: the trunk's, then one per draft head.
        let attention = cfg.n_attention_layers() + cfg.num_mtp_layers;
        if !matches!(device, Device::Cuda(_)) {
            candle::bail!("the reading adapter runs on a CUDA device");
        }
        let buffer =
            AdapterBuffer::identity(attention, cfg.num_kv_heads, cfg.attn_head_dim, device)?;
        tracing::info!(
            target: "candle_transformers::reading_adapter",
            layers = attention,
            bytes = buffer.bytes(),
            "the reading adapter's buffer: the identity until an adapter is loaded",
        );
        Ok(Arc::new(buffer))
    }

    /// The model's class offsets: zero over every KV layer, the draft head's
    /// included, on `device`'s held ground, bound to no launch until fitted.
    pub(super) fn offsets_buffer(
        cfg: &Qwen4ExpConfig,
        device: &Device,
    ) -> Result<Arc<OffsetsBuffer>> {
        let attention = cfg.n_attention_layers() + cfg.num_mtp_layers;
        let buffer = OffsetsBuffer::zero(attention, cfg.num_kv_heads, cfg.attn_head_dim, device)?;
        tracing::info!(
            target: "candle_transformers::reading_adapter",
            layers = attention,
            bytes = buffer.bytes(),
            "the class offsets' buffer: bound to no launch until offsets are loaded",
        );
        Ok(Arc::new(buffer))
    }

    /// Load `adapter` into the buffer, or with `None` put the identity back.
    pub fn install_reading_adapter(&self, adapter: Option<&AdapterHost>) -> Result<()> {
        match adapter {
            Some(host) => self.reading_weights.load(host),
            None => self.reading_weights.reset(),
        }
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

    /// What the plan prices for the class bias: each forward's class tables,
    /// no class sums.
    pub(super) fn reading_widths(&self) -> ReadingAdapterWidths {
        ReadingAdapterWidths {
            split_rows: 0,
            class_sums: false,
        }
    }

    /// `seq`'s class table, as its placement declared it.
    pub fn set_reading_classes(&self, seq: usize, bytes: &[u8]) -> Result<()> {
        self.reading_tables.declare(seq, bytes, &self.model.device)
    }
}
