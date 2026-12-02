//! Finds where each block's signature layer parts come from.
//!
//! Q is stored beside K in the R16 chunk, so a block whose K is still R16 and
//! GPU-backed contributes its band pointers for the capture kernel
//! ([`ChunkedKvBacking::run_prov_sig_layer`]). A block the gap has already
//! converted contributes the parts it captured, and a block with neither is
//! left out.

use super::*;

impl ChunkedKvBacking {
    /// Where each of a sequence's blocks' signature layer parts come from, in
    /// block order: the R16 K-chunk base pointers the capture kernel reads Q
    /// from (Q is co-located in the K chunk at +64 per dim-group),
    /// `[head][palette]` device addresses, for a block whose K is still R16 and
    /// GPU-backed — the filter [`Self::gather_r16_kv_probe`] uses, so all layers
    /// of a scope resolve alike — or the parts the gap captured for a block it
    /// has since converted ([`ProvSource::Signed`]). A block with neither has
    /// nothing to give and is left out. Empty on non-CUDA.
    pub fn provenance_sources(
        &self,
        batch_idx: usize,
        block_range: Option<(usize, usize)>,
    ) -> Result<Vec<(usize, ProvSource)>> {
        use crate::kv_cache::arena_table::ArenaFormatTag;

        let Device::Cuda(_) = &self.inner.device else {
            return Ok(Vec::new());
        };

        // (absolute_block_idx, [(k_ai, k_ci, tag)], captured parts) — Q side
        // only (co-located with K).
        type BlockQ = (usize, Vec<(usize, usize, ArenaFormatTag)>, Option<SigParts>);
        let block_gids: Vec<BlockQ> = {
            let state = self
                .state
                .read()
                .map_err(|_| candle::Error::Msg("chunked state lock poisoned".into()))?;
            let slot = match state.sequences.get(batch_idx).and_then(|s| s.as_ref()) {
                Some(s) => s,
                None => return Ok(Vec::new()),
            };
            let chunks = slot.chunks_slice();
            let (lo, hi) = match block_range {
                Some((l, h)) => (l.min(chunks.len()), h.min(chunks.len())),
                None => (0, chunks.len()),
            };
            if hi <= lo {
                return Ok(Vec::new());
            }
            chunks[lo..hi]
                .iter()
                .enumerate()
                .map(|(i, cw)| {
                    // K side only (Q is co-located), each band with its own tag.
                    let gids: Vec<(usize, usize, ArenaFormatTag)> = cw
                        .bands()
                        .step_by(2)
                        .map(|(g, tag)| (g.arena_idx(), g.chunk_idx(), tag))
                        .collect();
                    (lo + i, gids, cw.sig_parts.clone())
                })
                .collect()
        };
        if block_gids.is_empty() {
            return Ok(Vec::new());
        }

        // Resolve only the arenas this scope's gids actually reference (a couple),
        // not the whole arena table — the bulk of this path's per-scope cost.
        let needed: std::collections::HashSet<usize> = block_gids
            .iter()
            .flat_map(|(_, gids, _)| gids.iter().map(|&(k_ai, ..)| k_ai))
            .collect();
        let arena_info = self.inner.resolve_arena_info_for(&needed)?;
        let mut out = Vec::with_capacity(block_gids.len());
        for (block_idx, head_gids, sig_parts) in block_gids {
            // Q from the bands while every (h,p) K side is R16 and GPU-backed —
            // same filter as `gather_r16_kv_probe`, so layers stay aligned. The
            // R16-ness is the chunk answering; the residency is the arena.
            let readable = head_gids.iter().all(|&(k_ai, _, k_tag)| {
                k_tag == ArenaFormatTag::R16
                    && arena_info.get(k_ai).is_some_and(|a| a.base_ptr != 0)
            });
            if readable {
                let ptrs = head_gids
                    .iter()
                    .map(|&(k_ai, k_ci, _)| {
                        let k_arena = &arena_info[k_ai];
                        k_arena.base_ptr as i64 + k_ci as i64 * k_arena.chunk_byte_stride
                    })
                    .collect();
                out.push((block_idx, ProvSource::Q(ptrs)));
            } else if let Some(parts) = sig_parts {
                // Converted after the gap captured its parts.
                out.push((block_idx, ProvSource::Signed(parts)));
            }
        }
        Ok(out)
    }
}
