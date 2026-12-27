//! A stated size for the KV span, for a card shared with another process.
//!
//! The span is claimed whole when the first KV cache is built. A process that
//! states nothing is given the test span, or all but a margin of what the card
//! has free when that is less, which on a card another process fills is nearly
//! everything left on it. [`state_span`] installs a governor whose measurement
//! is the span asked for, so the harness takes that and no more.

use std::sync::Arc;

use candle::cuda_backend::graph::graph_budget_bytes;
use candle::vram::{self, GovernorConfig, ProbeKind, VramGovernor, VramProbe, VramReading};
use candle::{Device, Result};
use candle_nn::kv_cache::WAVE_SPAN_BYTES;

/// A measurement that always reads the same headroom.
struct Stated(VramReading);

impl VramProbe for Stated {
    fn read(&self) -> Result<VramReading> {
        Ok(self.0)
    }
}

/// Have the KV span claim `mib` MiB. Call before the first KV cache is built.
pub fn state_span(device: &Device, mib: u64) -> Result<()> {
    let span = mib << 20;
    if span <= WAVE_SPAN_BYTES as u64 {
        candle::bail!(
            "a span of {mib} MiB does not hold the {} MiB every span keeps for a wave",
            WAVE_SPAN_BYTES >> 20
        );
    }
    let (_, total) = device.mem_get_info()?;
    let config = GovernorConfig::defaults_ignoring_env();
    // What the span leaves outside itself is taken off the reading, so it is
    // added here and the difference is the span.
    let headroom = span + config.scratch_margin + graph_budget_bytes()?;
    let probe = Stated(VramReading::new(headroom, total as u64, ProbeKind::Cuda));
    vram::install(Arc::new(VramGovernor::new(0, Box::new(probe), config)));
    Ok(())
}
