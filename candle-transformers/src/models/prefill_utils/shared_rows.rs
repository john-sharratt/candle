//! Many prefill rows over one slot, each writing in a place inside it
//! (`docs/knots_and_twigs.md` §3.4).
//!
//! A row reads the slot up to its own last token and writes its keys and values
//! where the slot already holds that many tokens, in chunks laid there to be
//! written. The slot's tables are built once: one position map for the forward,
//! one slice array a layer, and a header a row that names both.
//!
//! **Written first, then read.** The rows' keys and values are all known before
//! any row attends. One launch, selecting nothing, writes them; the next reads.
//! In a single launch a row would race the ones ahead of it for what they write.

use candle::cuda_backend::wave_provenance::WaveTicket;
use candle_nn::kv_cache::LiveChunkRef;

use super::shared_row::SharedRow;
use super::*;

/// The tokens a block of the selection that names none is said to hold: the
/// kernel takes only the ratios it is built for, and reads no block to use it.
const NO_BLOCKS_RATIO: usize = 4;

/// How the heads of an attention layer are laid, and how it rotates.
#[derive(Clone, Copy)]
pub struct SharedAttention<'a> {
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub rope: &'a RopeRungs,
    pub rope_interleaved: bool,
}

/// The tables every layer of a forward reads for its rows over one slot.
pub struct SharedRows {
    rows: Vec<SharedRow>,
    lens: Vec<usize>,
    tokens_ahead: Vec<usize>,
    /// The slot's tokens and slices the map was built over.
    tokens: usize,
    slices: usize,
    /// Held for the forward: every layer's headers name it.
    map: GpuBuf,
    starts: Tensor,
    lens_dev: Tensor,
    reach: Tensor,
    /// The selection under which no row reads anything.
    nothing: QsaSelection,
}

/// The slot's live chunks as the map is built from them, and the ones a row may
/// write in.
struct SlotChunks {
    layout: Vec<(u16, u16)>,
    writable: Vec<bool>,
}

impl SlotChunks {
    fn of(cache: &KvCache) -> Self {
        let (mut layout, mut writable) = (Vec::new(), Vec::new());
        cache.k_cache().chunked_visit_live_chunks(|it| {
            for c in it {
                layout.push((c.offset, c.token_count));
                writable.push(takes_writes(&c));
            }
        });
        Self { layout, writable }
    }

    fn tokens(&self) -> usize {
        self.layout.iter().map(|c| usize::from(c.1)).sum()
    }
}

fn takes_writes(c: &LiveChunkRef<'_>) -> bool {
    let k = c
        .k_fmt
        .iter()
        .all(|&t| ArenaFormatTag::from_u8(t).takes_active_k_writes());
    let v = c
        .v_fmt
        .iter()
        .all(|&t| ArenaFormatTag::from_u8(t).takes_active_v_writes());
    k && v
}

/// `rows` in order, none meeting the next, all inside `tokens`; and every chunk
/// of `chunks` one of them stands in takes writes. A sealed chunk drops what is
/// stored to it with nothing faulting, so it is refused here.
fn check_rows(rows: &[SharedRow], chunks: &[(u16, u16)], writable: &[bool]) -> Result<()> {
    let tokens: usize = chunks.iter().map(|c| usize::from(c.1)).sum();
    let mut end = 0;
    for r in rows {
        if r.len == 0 || r.token < end || r.end() > tokens || r.position < r.token {
            candle::bail!("shared rows: {r:?} after token {end} of a slot of {tokens}");
        }
        end = r.end();
    }
    let (mut at, mut next) = (0usize, 0usize);
    for (i, (&(_, held), &open)) in chunks.iter().zip(writable).enumerate() {
        let last = at + usize::from(held);
        while next < rows.len() && rows[next].end() <= at {
            next += 1;
        }
        if !open && next < rows.len() && rows[next].token < last {
            candle::bail!(
                "shared rows: {:?} stands in chunk {i}, tokens {at} to {last}, which takes no \
                 writes",
                rows[next]
            );
        }
        at = last;
    }
    Ok(())
}

impl SharedRows {
    /// The tables of `rows` over the slot of `cache`, any one layer's: every layer
    /// of a slot holds the same tokens in the same chunks.
    pub fn new(
        cache: &KvCache,
        rows: Vec<SharedRow>,
        generation: &Generation,
        device: &Device,
        ticket: Option<WaveTicket>,
    ) -> Result<Self> {
        if rows.is_empty() {
            candle::bail!("shared rows: none");
        }
        let chunks = SlotChunks::of(cache);
        check_rows(&rows, &chunks.layout, &chunks.writable)?;
        let (tokens, slices) = (chunks.tokens(), chunks.layout.len());
        let map = SlotTokenLayout::new(chunks.layout, 0, CHUNK_SIZE).position_map();
        let bytes: Vec<u8> = map.iter().flat_map(|e| e.to_le_bytes()).collect();
        let mut pinned = generation.alloc(bytes.len())?;
        pinned.copy_from_slice(&bytes);
        let map = generation.submit_resident(pinned)?;

        let lens: Vec<usize> = rows.iter().map(|r| r.len).collect();
        let total: usize = lens.iter().sum();
        let mut starts = vec![0u32];
        for &len in &lens {
            starts.push(starts[starts.len() - 1] + len as u32);
        }
        let put = |v: Vec<u32>| {
            let n = v.len();
            wave_from_vec_ticketed(v, n, device, ticket)
        };
        let nothing = QsaSelection::new(
            put(vec![0; total])?.reshape((total, 1))?,
            put(vec![0; total])?,
            NO_BLOCKS_RATIO,
        )?;
        Ok(Self {
            starts: put(starts)?,
            lens_dev: put(lens.iter().map(|&l| l as u32).collect())?,
            reach: put(rows.iter().map(|r| r.end() as u32).collect())?,
            tokens_ahead: rows.iter().map(|r| r.token).collect(),
            rows,
            lens,
            tokens,
            slices,
            map,
            nothing,
        })
    }

    /// What the tables of `rows` rows of `tokens` tokens carve on the forward's span:
    /// where each starts, how long it is and how far it reads, and the selection that
    /// names nothing.
    pub fn table_bytes(rows: usize, tokens: usize) -> usize {
        let words = |n: usize| (n * 4).next_multiple_of(BUMP_ALIGNMENT);
        words(rows + 1) + 2 * words(rows) + 2 * words(tokens)
    }

    /// What a layer carves on its attention's span for `rows` beside an ordinary
    /// prefill of as many tokens: the headers, and the launch that writes, its context
    /// and its stage as wide as the one that reads.
    pub fn layer_bytes(
        rows: &[SharedRow],
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
    ) -> usize {
        let of = |f: fn(&SharedRow) -> usize| rows.iter().map(f).collect::<Vec<_>>();
        let (lens, ahead) = (of(|r| r.len), of(|r| r.token));
        let tokens: usize = lens.iter().sum();
        let stage = PrefillKvStageLayout::new(
            &lens,
            &ahead,
            n_head,
            n_kv_head,
            head_dim,
            PrefillLaunchBounds::PRODUCTION,
        );
        let context = tokens * n_head * head_dim * DType::BF16.size_in_bytes();
        [rows.len() * SLOT_HEADER_BYTES, context, stage.bytes()]
            .iter()
            .map(|b| b.next_multiple_of(BUMP_ALIGNMENT))
            .sum()
    }

    /// Write the rows' `k` and `v` into `cache`'s slot, a layer of the one these
    /// tables are of, then attend with `q` through `sel`, the slot's sealed tokens
    /// and every row ahead as just written. All three are packed in the rows'
    /// order.
    pub fn attend<'w>(
        &self,
        wave: Option<&'w WaveGeneration>,
        cache: &mut KvCache,
        (q, k, v): (&LiveTensor<'_>, &LiveTensor<'_>, &LiveTensor<'_>),
        shape: SharedAttention<'_>,
        generation: &Generation,
        sel: Option<&QsaSelection>,
    ) -> Result<LiveTensor<'w>> {
        let arenas = cache
            .k_cache()
            .chunked_resolve_arena_info()
            .ok_or_else(|| candle::Error::Msg("shared rows: no chunked slot".into()))??;
        let (slots, _pins, _) =
            KvCache::sync_chunked_slot_states(&[&mut *cache], &[self.tokens], &arenas, generation)?;
        let (slices_ptr, n_slices, write_slice) = slots[0];
        if n_slices as usize != self.slices {
            candle::bail!(
                "shared rows: a layer of {n_slices} slices under a map of {}",
                self.slices
            );
        }
        let mut headers = Vec::with_capacity(self.rows.len() * SLOT_HEADER_BYTES);
        for r in &self.rows {
            SlotHeaderHost {
                n_slices,
                write_slice,
                slices_ptr,
                position_map_ptr: self.map.dev_ptr(),
                rope_rung: shape.rope.rung_for(r.position + r.len)?,
                fresh_pos: r.position as u32,
            }
            .write(&mut headers);
        }
        let n = headers.len();
        let headers = wave_from_vec_ticketed(headers, n, q.device(), wave.map(|w| w.ticket()))?;
        let headers_ptr = tensor_u8_device_ptr(&headers)?;
        let launch = |sel: Option<&QsaSelection>| {
            paged_prefill_attn_varlen_chunks(
                wave,
                q,
                &self.starts,
                &self.lens_dev,
                &self.reach,
                k,
                v,
                headers_ptr,
                q.dtype(),
                shape.n_head,
                shape.n_kv_head,
                shape.head_dim,
                1.0 / (shape.head_dim as f32).sqrt(),
                shape.rope,
                shape.rope_interleaved,
                self.lens.iter().copied().max().unwrap_or(0),
                PrefillLaunchCut::new(
                    &self.lens,
                    &self.tokens_ahead,
                    shape.n_head,
                    shape.n_kv_head,
                    shape.head_dim,
                    PrefillLaunchBounds::PRODUCTION,
                ),
                sel,
            )
        };
        launch(Some(&self.nothing))?;
        launch(sel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(token: usize, len: usize) -> SharedRow {
        SharedRow {
            token,
            position: token,
            len,
        }
    }

    /// Three chunks of 32 tokens, the middle one open.
    const CHUNKS: [(u16, u16); 3] = [(0, 32), (0, 32), (0, 32)];
    const OPEN: [bool; 3] = [false, true, false];

    /// **A row stands only where the slot takes writes**: whole or in part of the
    /// open chunk, never over its edge into a sealed one.
    #[test]
    fn a_row_stands_only_where_the_slot_takes_writes() {
        let ok = |rows: &[SharedRow]| check_rows(rows, &CHUNKS, &OPEN).is_ok();
        assert!(ok(&[row(32, 32)]));
        assert!(ok(&[row(33, 5), row(40, 24)]));
        assert!(!ok(&[row(31, 2)]));
        assert!(!ok(&[row(60, 5)]));
        assert!(!ok(&[row(33, 5), row(70, 5)]));
    }

    /// **Rows come in order, apart, inside the slot, and none empty.**
    #[test]
    fn rows_come_in_order_apart_and_inside() {
        let open = [true; 3];
        let ok = |rows: &[SharedRow]| check_rows(rows, &CHUNKS, &open).is_ok();
        assert!(ok(&[row(0, 10), row(10, 86)]));
        assert!(!ok(&[row(0, 10), row(9, 5)]));
        assert!(!ok(&[row(50, 5), row(0, 5)]));
        assert!(!ok(&[row(90, 7)]));
        assert!(!ok(&[row(4, 0)]));
        let behind = SharedRow {
            token: 8,
            position: 7,
            len: 4,
        };
        assert!(!ok(&[behind]));
    }
}
