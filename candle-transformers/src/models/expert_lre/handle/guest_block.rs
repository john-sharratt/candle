//! The guest block's handle: where it is, and lending it to the guest and taking
//! it back (`docs/voice_ground_compaction.md` §3).
//!
//! The block's addresses are fixed for the process, so a guest that mounts on it
//! places the same tensors at the same addresses on every mount and captures its
//! graphs once. Lending runs on the pipeline thread between forwards, and a
//! refusal there is not an error: the caller asks again, as a guest drain's
//! restore does. A return is answered at once.

use super::*;

impl ExpertCache {
    /// The device bytes of the zone's guest block, or `None` when this device
    /// has none. The same range for the life of the process.
    pub fn guest_block(&self) -> Option<Range<u64>> {
        (!self.guest_block.is_empty()).then(|| self.guest_block.clone())
    }

    /// Lend the guest block: its experts move out or are dropped, and its bytes
    /// are the guest's until [`Self::return_guest_block`]. Answers whether the
    /// block is lent now — `false` when the device has none, or when it could
    /// not be lent yet (a wave live, an invocation unserved, a capture
    /// recording), which the caller meets by asking again.
    ///
    /// Blocks on the pipeline thread's reply.
    pub fn lend_guest_block(&self) -> bool {
        if self.guest_block.is_empty() {
            return false;
        }
        let (response_tx, response_rx) = mpsc::sync_channel(1);
        if !self.send(PipelineMessage::RenegotiateBoundary {
            ask: BoundaryAsk::LendBlock,
            response_tx,
        }) {
            return false;
        }
        response_rx.recv().unwrap_or(0) > 0
    }

    /// Take the guest block back. The guest has finished with it — every kernel
    /// it launched on the block has completed — before it calls this. Blocks on
    /// the pipeline thread's reply.
    pub fn return_guest_block(&self) {
        if self.guest_block.is_empty() {
            return;
        }
        let (response_tx, response_rx) = mpsc::sync_channel(1);
        if self.send(PipelineMessage::RenegotiateBoundary {
            ask: BoundaryAsk::ReturnBlock,
            response_tx,
        }) {
            let _ = response_rx.recv();
        }
    }
}
