//! Lending the zone's guest block on the pipeline thread, and taking it back
//! (`docs/voice_ground_compaction.md` §3.3–§3.4).
//!
//! The block sits in the zone's fixed prefix, directly above the pinned rows, so
//! the boundary never moves for it: lending trades its experts out as a
//! retraction of the block's length would and leaves its slots a gap at the same
//! addresses every time. It runs where a retraction runs — between forwards,
//! under the pass lock, behind a device-wide quiesce with the ring drained — so
//! no invocation still holds an address the lend changes, and the live table is
//! retargeted before the guest may write a byte. A return moves no byte: the
//! guest is done with the block before it asks, and the slots go back on the
//! free list as the lowest free indices, refilled first.

use super::pipeline::PipelineState;
use candle::cuda_backend::graph::Quiet;
use candle::{Device, Result};
use candle_nn::kv_cache::set_weight_lent;
use std::sync::atomic::Ordering;
use std::time::Instant;

impl PipelineState {
    /// Lend the guest block ([`super::types::BoundaryAsk::LendBlock`]) and
    /// answer the bytes lent — the block's whole length, also when it was
    /// already lent, and zero when the zone has none.
    pub(super) fn lend_block(&mut self, quiet: &Quiet) -> Result<u64> {
        let Device::Cuda(cd) = &self.device else {
            return Ok(0);
        };
        let stream = cd.cuda_stream();
        let slot_bytes = self.inner.zone.slot_bytes();
        if self.inner.zone.lent() > 0 {
            return Ok((self.inner.zone.lent() * slot_bytes) as u64);
        }
        if self.inner.zone.block().is_empty() {
            return Ok(0);
        }
        let started = Instant::now();
        self.quiesce_before_handover(quiet)?;
        self.drain_ring(self.routed_served.load(Ordering::Acquire))?;
        let Some(plan) = self.inner.lend_block() else {
            return Ok(0);
        };
        self.perform_plan(&plan)?;
        let lent = self.inner.zone.lent() * slot_bytes;
        set_weight_lent(&stream, lent)?;
        // The lent bytes and the smaller residency reach the readers now, not
        // at the next routed layer.
        self.publish_gauges();
        let block = self.inner.zone.block();
        tracing::info!(
            target: "candle_transformers::expert_lre",
            slots = block.len(),
            first_slot = block.start,
            base = format!("{:#x}", self.inner.slot_base(block.end - 1)),
            lent_mib = lent >> 20,
            relocated = plan.relocate.len(),
            displaced = plan.displace.len(),
            evicted = plan.evict.len(),
            ms = started.elapsed().as_millis() as u64,
            "expert cache: guest block lent"
        );
        Ok(lent as u64)
    }

    /// Take the lent block back ([`super::types::BoundaryAsk::ReturnBlock`]).
    /// Answers zero, as every move that concedes nothing does.
    pub(super) fn return_block(&mut self) -> Result<u64> {
        let Device::Cuda(cd) = &self.device else {
            return Ok(0);
        };
        if !self.inner.return_block() {
            return Ok(0);
        }
        set_weight_lent(&cd.cuda_stream(), 0)?;
        self.publish_gauges();
        tracing::info!(
            target: "candle_transformers::expert_lre",
            slots = self.inner.zone.block().len(),
            "expert cache: guest block returned"
        );
        Ok(0)
    }
}
