//! Gathers the per-token provenance data that retrieval scores the paged cache
//! by: raw R16 chunk contents, and each block's signature layer parts on the
//! model's signed layers (`docs/provenance_selection_v2.md` §9.1).
//!
//! Parts are captured on the device, so only the parts come back to the host:
//! a block whose K is still R16 is read by the capture kernel, and a block the
//! gap has converted gives the parts it saved. Every signed layer of a scope
//! must present the same block set.

use super::*;

/// One R16 chunk's unpacked contents: `(block_idx, k_flat, v_flat, q_flat)`.
///
/// Each flat vec holds `n_kv_head × N_PALETTE × CHUNK_SIZE × sub_head_dim`
/// values in `[head][palette][token][sub_dim]` order. `block_idx` is absolute,
/// so a caller can place the chunk even though non-R16 chunks leave gaps.
pub type R16ChunkDump = (usize, Vec<f32>, Vec<f32>, Vec<f32>);

/// A scope's signature layer parts, produced by
/// [`BatchedInferenceSession::gather_sig_parts`]: `[table][block][slot]`,
/// [`SIG_PART_BYTES`] each, for the signed layers in their tables' order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvSigParts {
    /// The parts, table-major, then block, then slot.
    pub parts: Vec<u8>,
    /// Absolute chunk indices captured (identical across the signed layers).
    pub block_indices: Vec<usize>,
    /// Signed layers, one place table each.
    pub n_tables: usize,
}

impl ProvSigParts {
    /// Slot `slot` of the block at `block_pos` (in [`Self::block_indices`]) on
    /// table `table`: its [`SIG_PART_BYTES`].
    pub fn part(&self, table: usize, block_pos: usize, slot: usize) -> &[u8] {
        let at =
            ((table * self.block_indices.len() + block_pos) * CHUNK_SIZE + slot) * SIG_PART_BYTES;
        &self.parts[at..at + SIG_PART_BYTES]
    }
}

/// A scope's signature sources, resolved by
/// [`BatchedInferenceSession::resolve_provenance_sources`] and captured by
/// [`BatchedInferenceSession::capture_sig_parts`].
pub struct ProvSources {
    /// Per signed layer, in table order, each block's source, in block order.
    pub layers: Vec<Vec<ProvSource>>,
    /// Absolute chunk indices resolved (identical across the signed layers).
    pub blocks: Vec<usize>,
}

/// A scope's parts in [`ProvSigParts`] order — table-major, then block —
/// taking a [`ProvSource::Q`] block's parts from `read` (the capture's output
/// over every `Q` block, in the same order) and a [`ProvSource::Signed`]
/// block's from its saved parts. `None` when `read` is not exactly the `Q`
/// blocks' parts or a saved block is not one block of parts long.
pub fn lay_out_sig_parts(layers: &[Vec<ProvSource>], read: &[u8]) -> Option<Vec<u8>> {
    let block = SigCapture::block_bytes();
    let blocks = layers.first().map_or(0, Vec::len);
    let mut parts = Vec::with_capacity(layers.len() * blocks * block);
    let mut from_kernel = read.chunks_exact(block);
    if !from_kernel.remainder().is_empty() {
        return None;
    }
    for source in layers.iter().flatten() {
        let bytes: &[u8] = match source {
            ProvSource::Q(_) => from_kernel.next()?,
            ProvSource::Signed(saved) if saved.len() == block => saved,
            ProvSource::Signed(_) => return None,
        };
        parts.extend_from_slice(bytes);
    }
    from_kernel.next().is_none().then_some(parts)
}

impl BatchedInferenceSession {
    /// Dump raw K, V, and Q float data for R16 chunks of a sequence.
    ///
    /// Returns one `(block_idx, k_flat, v_flat, q_flat)` per R16 chunk
    /// whose K side resides in an R16 quantized arena.  Non-R16 chunks
    /// are skipped (creating gaps); each tuple carries the absolute
    /// block index so callers can reconstruct the position.
    ///
    /// Layout of each flat vec: `[head][palette][token][sub_dim]` —
    /// `n_kv_head × N_PALETTE × CHUNK_SIZE × sub_head_dim` values.
    /// `block_range = None` walks every chunk in the sequence; `Some((lo,
    /// hi))` walks only chunks in `[lo, hi)`. `layer_idx` selects which
    /// layer's backing to read.
    pub fn dump_r16_kv_for_provenance(
        &self,
        seq_idx: usize,
        layer_idx: usize,
        block_range: Option<(usize, usize)>,
    ) -> candle::Result<Vec<R16ChunkDump>> {
        match self.backings.get(layer_idx) {
            Some(backing) => backing.dump_sequence_r16_kv_chunks(seq_idx, block_range),
            None => Ok(vec![]),
        }
    }

    /// Fast CUDA gather of a layer's R16 chunks: a single kernel and one
    /// DtoH copy, where [`Self::dump_r16_kv_for_provenance`] reads chunk by
    /// chunk.
    #[cfg(feature = "cuda")]
    pub fn gather_r16_kv_for_provenance(
        &self,
        seq_idx: usize,
        layer_idx: usize,
        block_range: Option<(usize, usize)>,
    ) -> candle::Result<Vec<R16ChunkDump>> {
        match self.backings.get(layer_idx) {
            Some(backing) => backing.gather_r16_kv_probe(seq_idx, block_range),
            None => Ok(vec![]),
        }
    }

    /// [`Self::gather_r16_kv_for_provenance`] for each of `layer_indices`, in
    /// order.
    #[cfg(feature = "cuda")]
    pub fn gather_r16_kv_provenance_layers(
        &self,
        seq_idx: usize,
        layer_indices: &[usize],
        block_range: Option<(usize, usize)>,
    ) -> candle::Result<Vec<Vec<R16ChunkDump>>> {
        layer_indices
            .iter()
            .map(|&layer_idx| match self.backings.get(layer_idx) {
                Some(backing) => backing.gather_r16_kv_probe(seq_idx, block_range),
                None => Ok(vec![]),
            })
            .collect()
    }

    /// The model's signature capture, `None` for a model that signs nothing.
    pub fn sig_capture(&self) -> Option<&SigCapture> {
        self.sig_capture.as_deref()
    }

    /// Hand the session the model's signature capture, before its first
    /// forward: the seal and the probe read signature parts by it, and the
    /// gap saves the parts of the blocks it converts. The gap's state is made
    /// again with it — nothing is in flight before the first forward, so its
    /// scratch is allocated with nothing to wait behind.
    pub fn set_sig_capture(&mut self, capture: Option<Arc<SigCapture>>) -> Result<()> {
        if let Some(cap) = &capture {
            if cap.table_of.len() > self.backings.len() {
                candle::bail!(
                    "signature capture: {} layers named, the session has {}",
                    cap.table_of.len(),
                    self.backings.len()
                );
            }
        }
        #[cfg(feature = "cuda")]
        {
            if self.gap.as_ref().is_some_and(GapCycle::is_outstanding) {
                candle::bail!("signature capture: set while a gap is outstanding");
            }
            self.sig_capture = capture;
            self.gap = None;
            self.ensure_gap()
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.sig_capture = capture;
            Ok(())
        }
    }

    /// A scope's signature layer parts: its sources resolved, then captured.
    /// `None` when the model signs nothing, the scope has no block with Q or
    /// saved parts, or the signed layers' block sets disagree.
    pub fn gather_sig_parts(
        &self,
        seq_idx: usize,
        block_range: Option<(usize, usize)>,
    ) -> candle::Result<Option<ProvSigParts>> {
        let Some(sources) = self.resolve_provenance_sources(seq_idx, block_range)? else {
            return Ok(None);
        };
        self.capture_sig_parts(&sources).map(Some)
    }

    /// Capture a resolved scope: one kernel launch over every R16 block of
    /// every signed layer, then each block's parts laid into the
    /// [`ProvSigParts`] order — the kernel's for a block read from Q, the
    /// gap's saved parts for a block it converted.
    pub fn capture_sig_parts(&self, sources: &ProvSources) -> candle::Result<ProvSigParts> {
        let cap = self.sig_capture.as_deref().ok_or_else(|| {
            candle::Error::Msg("signature capture: the model signs nothing".into())
        })?;
        let mut q_ptrs = Vec::new();
        let mut job_table = Vec::new();
        for (table, layer) in sources.layers.iter().enumerate() {
            for source in layer {
                if let ProvSource::Q(ptrs) = source {
                    q_ptrs.extend_from_slice(ptrs);
                    job_table.push(table as u8);
                }
            }
        }
        let read = self.run_prov_sig_layer(cap, &q_ptrs, &job_table)?;
        let parts = lay_out_sig_parts(&sources.layers, &read).ok_or_else(|| {
            candle::Error::Msg(format!(
                "signature capture: {} bytes read for {} blocks read from Q, or a saved \
                 block of another size",
                read.len(),
                job_table.len()
            ))
        })?;
        Ok(ProvSigParts {
            parts,
            block_indices: sources.blocks.clone(),
            n_tables: sources.layers.len(),
        })
    }

    /// Resolve where every signed layer's blocks take their parts from — R16
    /// Q addresses or the gap's saved parts — plus the block index set,
    /// identical across the signed layers, in the capture's table order.
    /// Split from the launch so the caller times the two apart. `None` when
    /// the model signs nothing, when not CUDA, when a signed layer has no
    /// block with Q or saved parts, or when the layers' block sets disagree.
    pub fn resolve_provenance_sources(
        &self,
        seq_idx: usize,
        block_range: Option<(usize, usize)>,
    ) -> candle::Result<Option<ProvSources>> {
        let Some(cap) = self.sig_capture.as_deref() else {
            return Ok(None);
        };
        let signed = cap.signed_layers();
        let mut by_table: Vec<(u8, usize)> = signed
            .iter()
            .map(|&l| (cap.table(l).expect("a signed layer"), l))
            .collect();
        by_table.sort_unstable();
        let mut layers: Vec<Vec<ProvSource>> = Vec::with_capacity(by_table.len());
        let mut block_indices: Option<Vec<usize>> = None;
        for (_, layer) in by_table {
            let Some(backing) = self.backings.get(layer) else {
                return Ok(None);
            };
            let (blocks, sources): (Vec<usize>, Vec<ProvSource>) = backing
                .provenance_sources(seq_idx, block_range)?
                .into_iter()
                .unzip();
            if blocks.is_empty() {
                return Ok(None);
            }
            match &block_indices {
                None => block_indices = Some(blocks),
                Some(prev) if *prev != blocks => return Ok(None),
                _ => {}
            }
            layers.push(sources);
        }
        match block_indices {
            Some(blocks) if !blocks.is_empty() => Ok(Some(ProvSources { layers, blocks })),
            _ => Ok(None),
        }
    }

    /// Launch the capture kernel over already-resolved (concatenated) Q-chunk
    /// pointers — one kernel and one D2H for the whole batch.
    #[cfg(feature = "cuda")]
    pub fn run_prov_sig_layer(
        &self,
        cap: &SigCapture,
        q_ptrs: &[i64],
        job_table: &[u8],
    ) -> candle::Result<Vec<u8>> {
        match self.backings.first() {
            Some(b) => b.run_prov_sig_layer(cap, q_ptrs, job_table),
            None => Ok(Vec::new()),
        }
    }

    /// Without CUDA no block has a GPU-backed Q, so a scope resolves to none
    /// and nothing is captured.
    #[cfg(not(feature = "cuda"))]
    pub fn run_prov_sig_layer(
        &self,
        _cap: &SigCapture,
        q_ptrs: &[i64],
        _job_table: &[u8],
    ) -> candle::Result<Vec<u8>> {
        if q_ptrs.is_empty() {
            Ok(Vec::new())
        } else {
            candle::bail!("signature capture: the kernel runs on a CUDA device")
        }
    }

    /// Per-chunk `(offset, len, cum_before)` real-token window for a sequence — the
    /// exact layout attention reads, so a provenance / diagnostic gather can check
    /// only real slots and skip partial-chunk padding. Chunk structure is identical
    /// across layer backings, so layer 0 is authoritative.
    pub fn provenance_chunk_layout(
        &self,
        seq_idx: usize,
        seq_offset: usize,
    ) -> Vec<(u16, u16, usize)> {
        self.backings
            .first()
            .map(|b| b.provenance_chunk_layout(seq_idx, seq_offset))
            .unwrap_or_default()
    }
}
