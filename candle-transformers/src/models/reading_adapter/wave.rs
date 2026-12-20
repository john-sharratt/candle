//! One wave group's class bias (`docs/kv_placed_unmask_theory.md` §4, Tier A):
//! its sequences' class tables gathered into the array a launch reads — an
//! address and a length per sequence, in the group's order — and the model's
//! class offsets, from which each attention layer's launch arguments are read.
//!
//! Built once per forward for each group, on the forward span
//! (`WaveBuffer::ReadingClassTables`), and read by every attention layer. A
//! group none of whose sequences has a table, or a model with no fitted
//! offsets, has none: it runs the base kernels. Each launch computes its rows'
//! biases once ahead of the attention (`reading_adapter_cbias.cuh`): decode's
//! into a pool of the launcher's, prefill's into the carve the plan prices
//! (`reading_adapter_bias_bytes`).

use std::sync::Arc;

use candle::cuda_backend::wave_provenance::WaveTicket;
use candle::{Device, Result, Tensor};

use super::offsets::OffsetsBuffer;
use super::tables::{ClassTable, ClassTables};
use crate::models::prefill_utils::AdapterLaunch;
use crate::models::slot_state::tensor_u8_device_ptr;
use crate::models::wave_buffers::wave_from_vec_ticketed;

/// The launch array of `entries` (a table's address and length, or none per
/// sequence): two little-endian `u64` a sequence, `0, 0` for none.
pub fn table_pairs(entries: &[Option<(u64, usize)>]) -> Vec<u8> {
    entries
        .iter()
        .flat_map(|e| {
            let (addr, len) = e.unwrap_or((0, 0));
            [addr, len as u64]
        })
        .flat_map(u64::to_le_bytes)
        .collect()
}

/// The buffer's layer a launch at `layer` reads, its group of caches starting
/// at the buffer's `first`.
pub fn layer_of(first: usize, layer: usize) -> usize {
    first + layer
}

/// A group's class bias for one forward.
pub struct WaveAdapter {
    slot_cls: Tensor,
    // The tables the array points at, held until the forward's launches are
    // enqueued.
    _tables: Vec<ClassTable>,
    offsets: Arc<OffsetsBuffer>,
    /// The buffer's layer a launch's layer 0 reads: 0 for a wave, whose
    /// launches name the KV layer itself, and the draft head's layer for a
    /// draft walk, whose caches start there.
    first_layer: usize,
}

impl WaveAdapter {
    /// The class bias of the group whose sequences are `seqs`, in order, under
    /// the model's `offsets`: none when no offsets are fitted or no sequence
    /// has a table.
    pub fn build(
        tables: &ClassTables,
        seqs: &[usize],
        offsets: &Arc<OffsetsBuffer>,
        device: &Device,
        ticket: Option<WaveTicket>,
    ) -> Result<Option<Self>> {
        if !offsets.fitted() {
            return Ok(None);
        }
        let held = tables.snapshot(seqs)?;
        if held.iter().all(Option::is_none) {
            return Ok(None);
        }
        let entries = held
            .iter()
            .map(|t| t.as_ref().map(|t| Ok((t.address()?, t.len()))).transpose())
            .collect::<Result<Vec<_>>>()?;
        let pairs = table_pairs(&entries);
        let n = pairs.len();
        Ok(Some(Self {
            slot_cls: wave_from_vec_ticketed(pairs, n, device, ticket)?,
            _tables: held.into_iter().flatten().collect(),
            offsets: Arc::clone(offsets),
            first_layer: 0,
        }))
    }

    /// The same adapter read from the buffer's layer `kv` on: for launches
    /// whose layer index counts from a group of caches starting there.
    pub fn from_layer(self, kv: usize) -> Self {
        Self {
            first_layer: kv,
            ..self
        }
    }

    /// Launch layer `layer`'s arguments — the class tables and the layer's
    /// class offsets — none for a KV layer the offsets do not hold.
    pub fn launch(&self, layer: usize) -> Result<Option<AdapterLaunch>> {
        let kv = layer_of(self.first_layer, layer);
        let Some(cls_k) = self.offsets.address(kv)? else {
            return Ok(None);
        };
        Ok(Some(AdapterLaunch {
            slot_cls: tensor_u8_device_ptr(&self.slot_cls)?,
            cls_k,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A sequence's pair is its table's address and length**, little-endian,
    /// and one with none is two zeros.
    #[test]
    fn a_sequences_pair_is_its_tables_address_and_length() {
        let got = table_pairs(&[Some((0x1122_3344_5566_7788, 5)), None]);
        let mut want = Vec::new();
        want.extend(0x1122_3344_5566_7788u64.to_le_bytes());
        want.extend(5u64.to_le_bytes());
        want.extend([0u8; 16]);
        assert_eq!(got, want);
    }

    /// **A draft walk's layer 0 is the head's KV layer**: a wave reads the
    /// layer it names, a walk from the head's layer reads that layer.
    #[test]
    fn a_walks_layer_zero_is_the_heads() {
        assert_eq!(layer_of(0, 7), 7);
        assert_eq!(layer_of(10, 0), 10);
    }
}
