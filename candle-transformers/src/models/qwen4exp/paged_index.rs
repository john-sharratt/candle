//! A sequence's QSA index reconstructed from per-turn pieces.
//!
//! The live [`IndexCache`](super::indexer::IndexCache) is one growing buffer,
//! which is right while a sequence decodes: rows are appended in order and the
//! scorer reads the whole live prefix as one more page.
//!
//! A resumed conversation has no such buffer. Its index arrives as the sealed
//! pieces of the turns the projection selected — separately allocated, in
//! whatever order those turns were sealed, and **ragged**: the last row of a
//! piece covers fewer than `ratio` tokens, because a turn boundary does not land
//! on a block boundary. `T mod ratio` is left over, and the K/V's own
//! partial-chunk padding does not help because the index counts real tokens
//! while the chunk pads dead ones.
//!
//! So the reconstruction is **logical**. The pages stay where the turn records
//! put them and a descriptor table names them; nothing is concatenated. That
//! matters because the alternative — materialising the window — copies every
//! key of every selected turn on the step that reconstructs, which at
//! conversational depth is the largest copy on that path and buys the scorer
//! nothing it cannot already read (hot-path invariant 2b).
//!
//! # What "ragged" costs, and where it is paid
//!
//! Exactly one place: the per-query candidate count. Rows remain ordered by
//! token position, so "wholly below this query" is still a **prefix** however
//! wide each row is — only the mapping from a position to that prefix changes,
//! from `(pos + 1) / ratio` to a walk over the pages' widths. That walk happens
//! here, on the host, where the page table already lives, and the kernel is
//! handed the resulting `cnt` and never sees a width at all.

use candle::{Device, Result, Tensor};

use super::indexer::IndexCache;
use super::key_q8::{blocks, Fidelity, KeyPlanes, Q8Keys};
use super::resident_page::ResidentPage;
#[cfg(feature = "cuda")]
use crate::models::operand_guard::expect_dense;
#[cfg(feature = "cuda")]
use crate::models::rope_schedule::FactoredRope;
use std::ops::Range;
use std::sync::Arc;

/// One page of a reconstructed index — a single turn's sealed rows.
///
/// **A page is position-free, and that is what makes it injectable.** Its rows
/// are the pooled, normed, **un-rotated** block keys of one sealed unit — the
/// index's counterpart to K stored without RoPE. The position is the placement,
/// and the scorer rotates each row at it as it reads the row.
#[derive(Debug, Clone)]
pub struct IndexPage {
    /// `[rows, head_dim]` F32, the turn's pooled, normed block keys — the
    /// values a window is built from. The window stores them as the index
    /// does, Q8_0, and both its kernel and its oracle score what that holds.
    pub keys: Tensor,
    /// Tokens the page's LAST row covers, in `1..=ratio`. Every earlier row
    /// covers `ratio`. This is the whole of the ragged case: a turn of `T`
    /// tokens seals `ceil(T / ratio)` rows whose last one is `T - (rows-1)·ratio`
    /// wide.
    pub last_cells: usize,
}

impl IndexPage {
    /// A page over `keys` (`[rows, head_dim]`) whose last row covers
    /// `last_cells` tokens.
    pub fn new(keys: Tensor, last_cells: usize) -> Self {
        Self { keys, last_cells }
    }

    pub fn rows(&self) -> Result<usize> {
        self.keys.dim(0)
    }

    /// Tokens this page covers: full rows at `ratio`, plus the short last one.
    pub fn tokens(&self, ratio: usize) -> Result<usize> {
        let r = self.rows()?;
        Ok(if r == 0 {
            0
        } else {
            (r - 1) * ratio + self.last_cells
        })
    }
}

/// A logical index window over placed pages — the reference harness the
/// `qsa_score_paged` kernel is gated against (`tests/qsa_paged_index_tests.rs`).
pub struct PagedIndex {
    pages: Vec<IndexPage>,
    /// Each page's absolute position, ascending and non-overlapping.
    bases: Vec<usize>,
    /// Exclusive prefix sum of page row counts; `page_first[P]` is the total.
    page_first: Vec<u32>,
    /// Each page's token width, resolved at construction where `ratio` is in
    /// hand.
    page_tokens: Vec<usize>,
    /// The position past the last page — where a live tail would open.
    end: usize,
    ratio: usize,
    device: Device,
    /// Device copies of the descriptor table, built once per window: one entry
    /// per chunk of every page, and the exclusive prefix of rows over them.
    pages_tbl: Option<Tensor>,
    first_tbl: Option<Tensor>,
    n_chunks: usize,
    /// Every page resident as the index holds one: Q8_0, its codes written in
    /// the layout the scorer reads, `[head_dim/16, rows, 16]` a chunk —
    /// channel-blocked, so a warp scoring `n` consecutive candidates reads
    /// `n × 16` contiguous bytes per step.
    placed: Vec<Arc<ResidentPage>>,
}

impl PagedIndex {
    /// Build a window over `(page, base)` pairs — each page and the absolute
    /// position it occupies.
    ///
    /// Bases must **ascend and not overlap**. A hole between two pages is legal
    /// and means exactly what it says: that span carries no index rows. It used
    /// to be refused, because the candidate prefix was derived from a running
    /// token total and a page that did not continue the previous one shifted
    /// every later row's visibility — positions are now read off the page, so
    /// there is nothing left to shift.
    pub fn new(placed: Vec<(IndexPage, usize)>, ratio: usize, device: &Device) -> Result<Self> {
        if ratio == 0 {
            candle::bail!("paged index: ratio must be positive");
        }
        // A page with no rows covers no tokens, so dropping it is exactly
        // equivalent — and keeping it is not. `page_first` would then hold a
        // duplicate, which breaks the strict ascent the page search's loop
        // invariant depends on: a candidate could resolve to the empty page and
        // read from a buffer with no rows in it.
        let mut keep = Ok(());
        let mut placed: Vec<(IndexPage, usize)> = placed;
        placed.retain(|(p, _)| match p.rows() {
            Ok(r) => r > 0,
            Err(e) => {
                if keep.is_ok() {
                    keep = Err(e);
                }
                true
            }
        });
        keep?;

        let mut pages = Vec::with_capacity(placed.len());
        let mut bases = Vec::with_capacity(placed.len());
        let mut page_first = Vec::with_capacity(placed.len() + 1);
        let mut page_tokens = Vec::with_capacity(placed.len());
        page_first.push(0u32);
        let mut rows_acc = 0usize;
        let mut end = 0usize;
        for (i, (p, base)) in placed.into_iter().enumerate() {
            let r = p.rows()?;
            if !(1..=ratio).contains(&p.last_cells) {
                candle::bail!(
                    "paged index: page {i} declares {} cells in its last row, outside 1..={ratio}",
                    p.last_cells
                );
            }
            if base < end {
                candle::bail!(
                    "paged index: page {i} opens at token {base} but the page before it runs to \
                     {end} — pages must ascend and may not overlap"
                );
            }
            let tokens = p.tokens(ratio)?;
            rows_acc += r;
            end = base + tokens;
            page_first.push(rows_acc as u32);
            page_tokens.push(tokens);
            bases.push(base);
            pages.push(p);
        }
        Ok(Self {
            pages,
            bases,
            page_first,
            page_tokens,
            end,
            ratio,
            device: device.clone(),
            pages_tbl: None,
            first_tbl: None,
            n_chunks: 0,
            placed: Vec::new(),
        })
    }

    /// A window holding one live cache's rows — the degenerate single-page case,
    /// which is what a sequence that has not been reconstructed looks like.
    pub fn from_live(cache: &IndexCache, ratio: usize, device: &Device) -> Result<Self> {
        let (n, d) = (cache.live_blocks(), cache.head_dim());
        let rows = Tensor::from_vec(cache.live_rows_host()?.dequantize(), (n, d), device)?;
        let last_cells = if n == 0 { 1 } else { ratio };
        Self::new(vec![(IndexPage::new(rows, last_cells), 0)], ratio, device)
    }

    pub fn total_rows(&self) -> usize {
        *self.page_first.last().unwrap_or(&0) as usize
    }

    /// The position past the last page.
    pub fn total_tokens(&self) -> usize {
        self.end
    }

    pub fn pages(&self) -> &[IndexPage] {
        &self.pages
    }

    /// Candidate rows wholly at or below `pos` — the ragged replacement for
    /// `(pos + 1) / ratio`.
    ///
    /// A row is a candidate when its whole span sits at or before the query, so
    /// this counts full pages while their token total fits, then the whole rows
    /// inside the page the position lands in. Identical to the uniform formula
    /// when every page is a multiple of `ratio`.
    pub fn candidates_at(&self, pos: usize) -> usize {
        let limit = pos + 1;
        if limit > self.end {
            return self.total_rows();
        }
        // The last page opening at or before `pos`, found by BASE — so a
        // position landing in a hole between two pages resolves to the page
        // before it, with all of that page's rows below.
        let p = match self.bases.binary_search(&limit) {
            // A page opening exactly at `limit` opens after `pos`.
            Ok(i) => return self.page_first[i] as usize,
            Err(0) => return 0,
            Err(i) => i - 1,
        };
        let base_rows = self.page_first[p] as usize;
        let inside = limit - self.bases[p];
        // Whole rows of this page that fit. The page's last row is short, so it
        // only counts when the position reaches the page's full token span.
        let page_rows = self.pages[p].rows().unwrap_or(0);
        let all = if inside >= self.page_tokens[p] {
            page_rows
        } else {
            (inside / self.ratio).min(page_rows.saturating_sub(1))
        };
        base_rows + all
    }

    /// Write every page in the scorer's channel-blocked layout and materialise
    /// the descriptor table. Idempotent.
    #[cfg(feature = "cuda")]
    pub fn build_tables(&mut self) -> Result<()> {
        use candle_kernels::simple::qsa_score_paged::PAGE_WORDS;

        if self.pages_tbl.is_some() {
            return Ok(());
        }
        // Table building runs outside a forward; no phase is open.
        let stored = self.stored_keys()?;
        let host: Vec<(&Q8Keys, usize)> = stored
            .iter()
            .zip(&self.pages)
            .map(|(k, p)| (k, p.last_cells))
            .collect();
        let head_dim = stored.first().map_or(0, |k| k.dim);
        self.placed = ResidentPage::place_host(&host, head_dim, &self.device)?;
        let mut desc: Vec<i64> = Vec::with_capacity(self.pages.len().max(1) * PAGE_WORDS);
        let mut first: Vec<u32> = vec![0];
        let mut end = 0u32;
        for (i, page) in self.placed.iter().enumerate() {
            // A page's rows are consecutive global rows, so every chunk of it
            // shares the page's rotation offset.
            let delta = self.bases[i] as i64 - self.page_first[i] as i64 * self.ratio as i64;
            for chunk in page.descriptors()? {
                desc.extend([
                    chunk.ptr as i64,
                    chunk.scales as i64,
                    chunk.group_stride,
                    chunk.row_stride,
                    delta,
                ]);
                end += chunk.rows as u32;
                first.push(end);
            }
        }
        self.n_chunks = first.len() - 1;
        if desc.is_empty() {
            desc.extend([0i64; PAGE_WORDS]);
        }
        let n = desc.len();
        self.pages_tbl = Some(Tensor::from_vec(desc, (n,), &self.device)?);
        let n_first = first.len();
        self.first_tbl = Some(Tensor::from_vec(first, (n_first,), &self.device)?);
        Ok(())
    }

    /// Every page's keys as the index stores them.
    fn stored_keys(&self) -> Result<Vec<Q8Keys>> {
        self.pages
            .iter()
            .map(|p| {
                let (_, d) = p.keys.dims2()?;
                Ok(Q8Keys::quantize(
                    &p.keys.flatten_all()?.to_vec1::<f32>()?,
                    d,
                ))
            })
            .collect()
    }

    /// Score `q` against this window, writing `[rows, total_rows()]` into `out`.
    ///
    /// `q` is already rotated at each row's position (`indexer::rotate_rows`);
    /// the kernel rotates every key at its own position from `rope`'s rung
    /// `rung`, the window's sequence's. `qpos` are
    /// the queries' absolute token positions; the per-row candidate prefix is
    /// derived from them here so the kernel stays width-agnostic.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn score_rows(
        &mut self,
        q: &Tensor,
        qpos: &[usize],
        n_heads: usize,
        head_dim: usize,
        out: &Tensor,
        out_stride: usize,
        row_base: usize,
        rope: &FactoredRope,
        rung: u32,
    ) -> Result<Vec<u32>> {
        use candle_kernels::simple::qsa_score_paged::run_qsa_score_paged;

        let (t, qh, qd) = q.dims3()?;
        if t != qpos.len() {
            candle::bail!("paged score: {t} rows against {} positions", qpos.len());
        }
        if qh != n_heads || qd != head_dim {
            candle::bail!(
                "paged score: queries are [{t}, {qh}, {qd}] against [_, {n_heads}, {head_dim}]"
            );
        }
        let cand: Vec<u32> = qpos.iter().map(|&p| self.candidates_at(p) as u32).collect();
        if t == 0 || self.total_rows() == 0 {
            return Ok(cand);
        }
        self.build_tables()?;
        let q = q.reshape((t * n_heads, head_dim))?;
        expect_dense(&q, "paged score queries")?;
        let cnt = Tensor::from_vec(cand.clone(), (t,), &self.device)?;
        let table = rope.table(rung)?;

        let Device::Cuda(cuda) = &self.device else {
            candle::bail!("paged score: runs on CUDA");
        };
        let stream = cuda.cuda_stream();
        let raw = stream.cu_stream() as *mut std::ffi::c_void;
        candle::set_kernel_breadcrumb("run_qsa_score_paged", file!(), line!());
        unsafe {
            run_qsa_score_paged(
                super::indexer::tensor_ptr(&q)? as *const f32,
                super::indexer::i64_ptr(self.pages_tbl.as_ref().unwrap())? as *const i64,
                super::indexer::u32_ptr(self.first_tbl.as_ref().unwrap())? as *const u32,
                super::indexer::u32_ptr(&cnt)? as *const u32,
                super::indexer::tensor_ptr(&table)? as *const f32,
                super::indexer::tensor_ptr(rope.steps(rung, self.ratio)?)? as *const f32,
                super::indexer::tensor_ptr(out)? as *mut f32,
                t as i32,
                n_heads as i32,
                head_dim as i32,
                self.total_rows() as i32,
                self.n_chunks as i32,
                rope.pairs() as i32,
                self.ratio as i32,
                out_stride as i64,
                row_base as i64,
                raw,
            );
        }
        Ok(cand)
    }

    /// The CPU oracle: the same expression, evaluated eagerly in f64, over the
    /// values the stored Q8_0 keys hold.
    ///
    /// Deliberately the naive form — each key rotated at its own position from
    /// the f64 sine and cosine of the exact angle, then one dot product at a
    /// time, in row order — so it agrees with the kernel only if the kernel is
    /// right, rather than by sharing an implementation with it. `q` is the
    /// same rotated queries the kernel takes; `inv_freq` are the frequencies
    /// the kernel's table was built from.
    pub fn score_reference(
        &self,
        q: &Tensor,
        qpos: &[usize],
        n_heads: usize,
        head_dim: usize,
        inv_freq: &[f32],
    ) -> Result<Vec<f64>> {
        let t = qpos.len();
        let n = self.total_rows();
        let pairs = inv_freq.len();
        let qv = q.flatten_all()?.to_vec1::<f32>()?;
        // Every key rotated at its own position: row `j` of a page at
        // `base + j·ratio`.
        let mut keys: Vec<f64> = Vec::with_capacity(n * head_dim);
        // The values the stored keys hold, which is what the kernel scores.
        let stored = self.stored_keys()?;
        for ((p, &base), q8) in self.pages.iter().zip(&self.bases).zip(&stored) {
            let rows = p.rows()?;
            let kv = q8.dequantize();
            for j in 0..rows {
                let pos = (base + j * self.ratio) as f64;
                let row = &kv[j * head_dim..(j + 1) * head_dim];
                let mut out: Vec<f64> = row.iter().map(|&x| x as f64).collect();
                for (i, &w) in inv_freq.iter().enumerate() {
                    let (s, c) = (pos * w as f64).sin_cos();
                    let (lo, hi) = (row[i] as f64, row[i + pairs] as f64);
                    out[i] = lo * c - hi * s;
                    out[i + pairs] = hi * c + lo * s;
                }
                keys.extend(out);
            }
        }
        let mut out = vec![-1e30f64; t * n];
        for (r, &pos) in qpos.iter().enumerate() {
            let valid = self.candidates_at(pos);
            for g in 0..valid.min(n) {
                let mut s = 0f64;
                for h in 0..n_heads {
                    let qb = (r * n_heads + h) * head_dim;
                    let mut d = 0f64;
                    for c in 0..head_dim {
                        d += qv[qb + c] as f64 * keys[g * head_dim + c];
                    }
                    s += d.max(0.0);
                }
                out[r * n + g] = s;
            }
        }
        Ok(out)
    }
}

/// Which of a sequence's pages a trailing span of `tokens` tokens reaches back
/// into, and what those pages plus the live tail actually cover.
///
/// Returns `(first_page, covered)`: the seal takes pages `[first_page, N)` plus
/// the live tail, and `covered` is the tokens that set spans.
///
/// **A page is indivisible, so the walk never takes one that would reach back
/// past the span's start.** Taking a page to satisfy a few residual tokens
/// drags its whole width in, and those rows then describe tokens the span does
/// not own — which is worse than leaving the residue uncovered, because the
/// surplus rows claim positions the borrowing slot does not hold and are
/// selected against without erroring. A shortfall is at least visible: it is the
/// direction `score_rows` refuses on.
///
/// So the walk stops when the next page is wider than what is still needed, and
/// `covered` may fall short of `tokens`. It may also exceed it without any page
/// being taken, when the live tail alone already over-spans. Either way the
/// caller is told, which is why `covered` is returned rather than assumed.
///
/// **This is the fix for a measured regression.** Before it, a turn whose live
/// tail covered three fewer tokens than its K/V pulled in an entire preceding
/// 323-token page, and every projection borrowing that turn carried an index 320
/// tokens wider than the turn. Against the committed baseline on the same
/// workload that was the difference between "index 3 past" and "index 323 past"
/// on every ingest slot — and it only appeared once page cuts split a turn's
/// rows so that a walk-back was needed at all.
///
/// A free function so the boundary arithmetic is testable without a device,
/// exactly as `front_evict_count` is for the eviction ring. Every input here is
/// a token count; nothing touches a tensor.
pub fn tail_span_pages(page_widths: &[usize], tail_tokens: usize, tokens: usize) -> (usize, usize) {
    let mut need = tokens.saturating_sub(tail_tokens);
    let mut first_page = page_widths.len();
    let mut covered = tail_tokens;
    while need > 0 && first_page > 0 {
        let width = page_widths[first_page - 1];
        // Taking this page would reach back past the span's own start.
        if width > need {
            break;
        }
        first_page -= 1;
        covered += width;
        need -= width;
    }
    (first_page, covered)
}

/// One attention layer's index as a turn record carries it: the completed rows,
/// plus the tokens that had not yet completed a row when the seal ran.
///
/// **The open block is the whole reason this is not just an [`IndexPage`].** A
/// turn ends where its text ends, so `T mod ratio` tokens are carried in the
/// cache's open buffer rather than pooled into a row. Persisting only the
/// completed rows loses them, and the loss is not a rounding error: the live
/// cache's arithmetic is `n_blocks · ratio + n_open == T`, so a sequence
/// restored with `n_open = 0` stands at `n_blocks · ratio` while its K/V stands
/// at `T`. Every row appended afterwards is pooled over the wrong tokens, and
/// the scorer's `(pos + 1) / ratio` addresses the wrong block — for the rest of
/// the conversation, silently, because both sides remain internally consistent.
///
/// So the open rows travel too, and a resume rebuilds the cache exactly rather
/// than approximately.
///
/// **Host data, and only host data.** A record is on its way to or from the log
/// or a projection's injection, and a device tensor here was a buffer from the
/// CUDA pool per layer per piece — outside the span, and made again on every
/// projection. The device side of a page is a
/// [`ResidentPage`](super::resident_page::ResidentPage), placed from these rows.
#[derive(Debug, Clone, PartialEq)]
pub struct SealedIndex {
    /// The completed, pooled, normed, un-rotated block keys, as the index
    /// stores them: Q8_0, both planes row-major.
    pub keys: Q8Keys,
    /// Tokens the last row covers, in `1..=ratio`.
    pub last_cells: usize,
    /// `[n_open, dim]` row-major F32 — the raw, un-pooled rows of the trailing
    /// partial block. Empty when the turn happened to end on a boundary.
    pub open: Vec<f32>,
}

impl SealedIndex {
    /// The keys' width.
    pub fn dim(&self) -> usize {
        self.keys.dim
    }

    /// Completed rows.
    pub fn n_rows(&self) -> usize {
        self.keys.n_rows()
    }

    /// Carried open rows.
    pub fn n_open(&self) -> usize {
        self.open.len().checked_div(self.keys.dim).unwrap_or(0)
    }

    /// Tokens the completed rows cover: full rows at `ratio`, plus the short last
    /// one.
    pub fn page_tokens(&self, ratio: usize) -> usize {
        match self.n_rows() {
            0 => 0,
            r => (r - 1) * ratio + self.last_cells,
        }
    }
}

/// Wire version of the carried-state container.
///
/// Version 4: each layer's completed rows are un-rotated **Q8_0** keys, as the
/// index stores them, beside its `F32` open block. A version-3 record held the
/// keys as `F32`; this build does not read it, and says what does
/// ([`F32_INDEX_VERSION`]).
pub const AUX_VERSION: u32 = 4;
/// The version whose completed rows were `F32` — what
/// `substrate_inspect migrate-index-q8` rewrites as [`AUX_VERSION`].
pub const F32_INDEX_VERSION: u32 = 3;
/// Everything this architecture carries that is not a DeltaNet layer stack,
/// as one opaque blob for the turn record's auxiliary slot.
///
/// **A container, not a struct**, because the two things inside it answer to
/// different owners: the PLE window is the model's, and the index pages are one
/// per attention layer. Length-prefixing each section means a later carried
/// class can be appended without the persistence layer — which never parses
/// this — learning anything about it.
///
/// Sits beside the DeltaNet snapshot in the same record rather than in a stream
/// of its own: the two describe the same instant of the same sequence, and a
/// resume that installed one without the other would be precisely the
/// state-without-KV mismatch the whole path exists to remove.
pub fn encode_aux(ple: &[u8], layers: &[SealedIndex]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(&AUX_VERSION.to_le_bytes());
    out.extend_from_slice(&(ple.len() as u32).to_le_bytes());
    out.extend_from_slice(ple);
    out.extend_from_slice(&(layers.len() as u32).to_le_bytes());
    for s in layers {
        let blob = encode_page(s)?;
        out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&blob);
    }
    Ok(out)
}

/// Read back what [`encode_aux`] wrote: the PLE bytes and one sealed index per
/// attention layer.
pub fn decode_aux(blob: &[u8]) -> Result<(Vec<u8>, Vec<SealedIndex>)> {
    let (ple, sections) = aux_parts(blob)?;
    let pages = sections
        .into_iter()
        .map(decode_page)
        .collect::<Result<Vec<_>>>()?;
    Ok((ple.to_vec(), pages))
}

/// The parts of `blob`'s pages that cover each of `parts`' tokens of its piece,
/// each as a piece of its own: every layer's rows over them, at that layer's
/// `ratios`. A row pools `ratio` tokens from the piece's start, so a part opens on
/// a row of every layer and closes on one, or where the piece does.
pub fn aux_parts_of(blob: &[u8], parts: &[Range<usize>], ratios: &[usize]) -> Result<Vec<Vec<u8>>> {
    let (_, layers) = decode_aux(blob)?;
    parts
        .iter()
        .map(|tokens| aux_part(&layers, tokens.clone(), ratios))
        .collect()
}

fn aux_part(layers: &[SealedIndex], tokens: Range<usize>, ratios: &[usize]) -> Result<Vec<u8>> {
    if layers.len() != ratios.len() {
        candle::bail!(
            "index part: a piece of {} layers against {} ratios",
            layers.len(),
            ratios.len()
        );
    }
    let parts = layers
        .iter()
        .zip(ratios)
        .map(|(page, &ratio)| {
            if ratio == 0 {
                return Ok(page.clone());
            }
            let whole = page.page_tokens(ratio);
            let opens = tokens.start.is_multiple_of(ratio);
            let closes = tokens.end == whole || tokens.end.is_multiple_of(ratio);
            if tokens.is_empty() || tokens.end > whole || !opens || !closes {
                candle::bail!(
                    "index part: tokens {tokens:?} of a page of {whole} do not fall on its \
                     rows of {ratio}"
                );
            }
            let (first, end) = (tokens.start / ratio, tokens.end.div_ceil(ratio));
            let (codes, scales) = page.keys.rows(first, end - first);
            let keys = Q8Keys::from_planes(codes.to_vec(), scales.to_vec(), page.dim())
                .map_err(candle::Error::Msg)?;
            Ok(SealedIndex {
                keys,
                last_cells: tokens.len() - (end - first - 1) * ratio,
                open: Vec::new(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    encode_aux(&[], &parts)
}

/// What [`encode_aux`] wrote, unparsed: the PLE bytes and each attention
/// layer's section, in layer order. A reader that wants some of the layers
/// decodes those alone ([`decode_page`]), and one that only sizes them reads
/// their headers ([`section_rows`]): a container holds every layer, and the
/// pool places the sampled few.
pub fn aux_parts(blob: &[u8]) -> Result<(&[u8], Vec<&[u8]>)> {
    let u32_at = |o: usize| -> Result<u32> {
        let b = blob
            .get(o..o + 4)
            .ok_or_else(|| candle::Error::Msg("aux blob: truncated".into()))?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let version = u32_at(0)?;
    if version == F32_INDEX_VERSION {
        candle::bail!(
            "aux blob: version {version} was written before the index was Q8_0 — run \
             `substrate_inspect migrate-index-q8` on this store"
        );
    }
    if version != AUX_VERSION {
        candle::bail!("aux blob: version {version} unknown (this build reads {AUX_VERSION})");
    }
    let ple_len = u32_at(4)? as usize;
    let ple_end = 8 + ple_len;
    let ple = blob
        .get(8..ple_end)
        .ok_or_else(|| candle::Error::Msg("aux blob: PLE section truncated".into()))?;
    let n_pages = u32_at(ple_end)? as usize;
    let mut off = ple_end + 4;
    let mut sections = Vec::with_capacity(n_pages);
    for i in 0..n_pages {
        let len = u32_at(off)? as usize;
        off += 4;
        let section = blob
            .get(off..off + len)
            .ok_or_else(|| candle::Error::Msg(format!("aux blob: page {i} truncated")))?;
        sections.push(section);
        off += len;
    }
    Ok((ple, sections))
}

/// Where a layer's completed keys lie in a container's bytes: `rows` codes of `dim`,
/// then their scales — what a reader that copies them to the card takes, with nothing
/// decoded between.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyPlaces {
    pub rows: usize,
    pub dim: usize,
    pub codes: Range<usize>,
    pub scales: Range<usize>,
}

/// Each attention layer's [`KeyPlaces`] in `blob`, in layer order.
pub fn key_places(blob: &[u8]) -> Result<Vec<KeyPlaces>> {
    let (_, sections) = aux_parts(blob)?;
    sections
        .into_iter()
        .enumerate()
        .map(|(layer, section)| {
            let (rows, dim, _, _) = page_header(section)?;
            let at = section.as_ptr() as usize - blob.as_ptr() as usize + 16;
            let codes = at..at + rows * dim;
            let scales = codes.end..codes.end + rows * blocks(dim) * 2;
            if scales.end > at - 16 + section.len() {
                candle::bail!("index page: layer {layer} holds fewer than its {rows} rows");
            }
            Ok(KeyPlaces {
                rows,
                dim,
                codes,
                scales,
            })
        })
        .collect()
}

/// The completed rows a layer's section holds, from its header alone.
pub fn section_rows(section: &[u8]) -> Result<usize> {
    Ok(page_header(section)?.0)
}

/// The tokens a layer's section's completed rows cover at `ratio`, from its
/// header alone — the width the page is placed at, so the distance it moves
/// the index past where it opens.
pub fn section_tokens(section: &[u8], ratio: usize) -> Result<usize> {
    let (rows, _, last_cells, _) = page_header(section)?;
    Ok(match rows {
        0 => 0,
        r => (r - 1) * ratio + last_cells,
    })
}

/// A layer's completed rows and its open block: `rows, dim, last_cells, n_open`
/// as little-endian `u32`, then the codes `[rows, dim]`, the scales
/// `[rows, blocks(dim)]` as little-endian `f16` bits, and the open block as
/// little-endian `F32`.
pub fn encode_page(s: &SealedIndex) -> Result<Vec<u8>> {
    let dim = s.keys.dim;
    if dim == 0 && !(s.keys.is_empty() && s.open.is_empty()) {
        candle::bail!("index page: rows with no width");
    }
    let nb = blocks(dim);
    if dim > 0
        && (!s.keys.codes.len().is_multiple_of(dim)
            || s.keys.scales.len() != s.n_rows() * nb
            || !s.open.len().is_multiple_of(dim))
    {
        candle::bail!(
            "index page: {} codes, {} scales and {} open values against a {dim}-wide page",
            s.keys.codes.len(),
            s.keys.scales.len(),
            s.open.len(),
        );
    }
    let mut out =
        Vec::with_capacity(16 + s.keys.codes.len() + s.keys.scales.len() * 2 + s.open.len() * 4);
    out.extend_from_slice(&(s.n_rows() as u32).to_le_bytes());
    out.extend_from_slice(&(dim as u32).to_le_bytes());
    out.extend_from_slice(&(s.last_cells as u32).to_le_bytes());
    out.extend_from_slice(&(s.n_open() as u32).to_le_bytes());
    out.extend_from_slice(&s.keys.codes);
    for v in &s.keys.scales {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in &s.open {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// The four header words of a layer's section: `(rows, dim, last_cells,
/// n_open)`.
fn page_header(blob: &[u8]) -> Result<(usize, usize, usize, usize)> {
    let u32_at = |o: usize| -> Result<usize> {
        let b = blob
            .get(o..o + 4)
            .ok_or_else(|| candle::Error::Msg("index page: blob truncated".into()))?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    Ok((u32_at(0)?, u32_at(4)?, u32_at(8)?, u32_at(12)?))
}

/// Little-endian `F32` values, converted in one pass over 4-byte chunks.
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Read back what [`encode_page`] wrote.
///
/// The codes are taken as they stand and the rest converted in one pass. A
/// page is thousands of rows, and a bounds-checked read per value was once the
/// larger part of every injection's host time.
/// A page's completed rows as borrowed planes of `blob`, and the tokens its
/// last row covers: what [`decode_page`] copies out, read in place. Refused as
/// [`decode_page`] refuses a short blob.
pub fn page_planes(blob: &[u8]) -> Result<(KeyPlanes<'_>, usize)> {
    let (rows, dim, last_cells, n_open) = page_header(blob)?;
    let codes = rows * dim;
    let scales = rows * blocks(dim) * 2;
    let want = 16 + codes + scales + n_open * dim * 4;
    if blob.len() < want {
        candle::bail!(
            "index page: blob is {} bytes but [{rows}, {dim}] with {n_open} open rows needs \
             {want}",
            blob.len()
        );
    }
    let at = 16 + codes;
    Ok((
        KeyPlanes {
            codes: &blob[16..at],
            scales: &blob[at..at + scales],
            dim,
        },
        last_cells,
    ))
}

pub fn decode_page(blob: &[u8]) -> Result<SealedIndex> {
    let (rows, dim, last_cells, n_open) = page_header(blob)?;
    let codes = rows * dim;
    let scales = rows * blocks(dim) * 2;
    let open = n_open * dim * 4;
    let want = 16 + codes + scales + open;
    if blob.len() < want {
        candle::bail!(
            "index page: blob is {} bytes but [{rows}, {dim}] with {n_open} open rows needs \
             {want}",
            blob.len()
        );
    }
    let at = 16 + codes;
    Ok(SealedIndex {
        keys: Q8Keys {
            codes: blob[16..at].to_vec(),
            scales: blob[at..at + scales]
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect(),
            dim,
        },
        last_cells,
        open: floats(&blob[at + scales..want]),
    })
}

/// A layer's section as [`F32_INDEX_VERSION`] wrote it — its completed rows
/// `F32` — read and quantized: what a migration turns into [`encode_page`]'s
/// bytes. How closely the quantized keys hold the `F32` ones is added to
/// `fidelity`.
fn decode_f32_page(blob: &[u8], fidelity: &mut Fidelity) -> Result<SealedIndex> {
    let (rows, dim, last_cells, n_open) = page_header(blob)?;
    let n = rows * dim * 4;
    let want = 16 + n + n_open * dim * 4;
    if blob.len() != want {
        candle::bail!(
            "index page: an F32 blob is {} bytes but [{rows}, {dim}] with {n_open} open rows \
             is {want}",
            blob.len()
        );
    }
    let rows = floats(&blob[16..16 + n]);
    let keys = Q8Keys::quantize(&rows, dim);
    fidelity.add(&rows, &keys);
    Ok(SealedIndex {
        keys,
        last_cells,
        open: floats(&blob[16 + n..want]),
    })
}

/// What [`migrate_aux`] found a container to be.
#[derive(Debug, Clone, PartialEq)]
pub enum AuxMigration {
    /// Already [`AUX_VERSION`]: nothing to do.
    Current,
    /// Written at [`F32_INDEX_VERSION`]; `bytes` are the container at
    /// [`AUX_VERSION`], every completed key quantized, and `fidelity` how
    /// closely those keys hold the `F32` ones.
    Migrated { bytes: Vec<u8>, fidelity: Fidelity },
}

/// Rewrite an aux container whose index keys are `F32` as one whose keys are
/// Q8_0 — the PLE bytes, each layer's widths and its open block unchanged.
///
/// The one reader of [`F32_INDEX_VERSION`]: the daemon refuses that version
/// ([`decode_aux`]), and `substrate_inspect migrate-index-q8` comes here.
///
/// **Strict about the container's own shape**, at either version: the sections
/// must account for every byte. A migration is handed payloads it has to tell
/// apart by structure — a section's page is one container, a turn's is a framed
/// list of them — and bytes that merely begin with a version word are not one.
pub fn migrate_aux(blob: &[u8]) -> Result<AuxMigration> {
    let u32_at = |o: usize| -> Result<u32> {
        let b = blob
            .get(o..o + 4)
            .ok_or_else(|| candle::Error::Msg("aux blob: truncated".into()))?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let version = u32_at(0)?;
    if version != AUX_VERSION && version != F32_INDEX_VERSION {
        candle::bail!(
            "aux blob: version {version} is neither {F32_INDEX_VERSION} nor {AUX_VERSION}"
        );
    }
    let ple_len = u32_at(4)? as usize;
    let ple_end = 8 + ple_len;
    let ple = blob
        .get(8..ple_end)
        .ok_or_else(|| candle::Error::Msg("aux blob: PLE section truncated".into()))?;
    let n_pages = u32_at(ple_end)? as usize;
    let mut off = ple_end + 4;
    let mut sections = Vec::with_capacity(n_pages.min(blob.len() / 4));
    for i in 0..n_pages {
        let len = u32_at(off)? as usize;
        off += 4;
        sections.push(
            blob.get(off..off + len)
                .ok_or_else(|| candle::Error::Msg(format!("aux blob: page {i} truncated")))?,
        );
        off += len;
    }
    if off != blob.len() {
        candle::bail!(
            "aux blob: {n_pages} page(s) account for {off} of {} bytes",
            blob.len()
        );
    }
    if version == AUX_VERSION {
        for (i, s) in sections.iter().enumerate() {
            let page = decode_page(s)?;
            let want =
                16 + page.keys.codes.len() + page.keys.scales.len() * 2 + page.open.len() * 4;
            if s.len() != want {
                candle::bail!("aux blob: page {i} is {} bytes but holds {want}", s.len());
            }
        }
        return Ok(AuxMigration::Current);
    }
    let mut fidelity = Fidelity::default();
    let layers = sections
        .iter()
        .map(|s| decode_f32_page(s, &mut fidelity))
        .collect::<Result<Vec<_>>>()?;
    Ok(AuxMigration::Migrated {
        bytes: encode_aux(ple, &layers)?,
        fidelity,
    })
}

#[cfg(test)]
mod page_planes_tests {
    use super::super::index_keys::scale_bytes;
    use super::super::key_q8::Q8Keys;
    use super::{
        aux_parts_of, decode_aux, decode_page, encode_aux, encode_page, page_planes,
        section_tokens, SealedIndex,
    };

    /// **A part of a piece's page is its rows over those tokens**: of 4 rows of
    /// 4 covering 14 tokens, 4..12 are the middle two whole and 8..14 the last
    /// two with their short end; a cut off a row, past the page or empty is
    /// refused, and a layer that indexes nothing passes as it is.
    #[test]
    fn a_part_of_a_page_is_its_rows_over_those_tokens() {
        let dim = 32;
        let page = SealedIndex {
            keys: Q8Keys {
                codes: (0..4 * dim).map(|i| i as u8).collect(),
                scales: vec![10, 11, 12, 13],
                dim,
            },
            last_cells: 2,
            open: Vec::new(),
        };
        let bare = SealedIndex {
            keys: Q8Keys::empty(dim),
            last_cells: 1,
            open: Vec::new(),
        };
        let blob = encode_aux(&[1, 2], &[page.clone(), bare.clone()]).unwrap();
        let part = |r| {
            aux_parts_of(&blob, std::slice::from_ref(&r), &[4, 0])
                .map(|b| decode_aux(&b[0]).unwrap().1)
        };
        let mid = part(4..12).unwrap();
        assert_eq!(mid[0].keys.scales, [11, 12]);
        assert_eq!(mid[0].keys.codes, page.keys.codes[dim..3 * dim]);
        assert_eq!(mid[0].last_cells, 4);
        assert_eq!(mid[1], bare);
        let end = part(8..14).unwrap();
        assert_eq!(
            (end[0].keys.scales.as_slice(), end[0].last_cells),
            (&[12u16, 13][..], 2)
        );
        assert!(part(2..8).is_err());
        assert!(part(4..10).is_err());
        assert!(part(8..16).is_err());
        assert!(part(4..4).is_err());
    }

    /// **A section's width is its header's**: three rows of 4 with a last row
    /// of 1 cover 9 tokens, the open rows past them none; no rows cover none.
    #[test]
    fn a_sections_width_is_read_from_its_header() {
        let mut header = Vec::new();
        for w in [3u32, 64, 1, 2] {
            header.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(section_tokens(&header, 4).unwrap(), 9);
        let empty = [0u8; 16];
        assert_eq!(section_tokens(&empty, 4).unwrap(), 0);
        assert!(section_tokens(&header[..12], 4).is_err());
    }

    /// **The planes read in place are the bytes a decode copies out**: the
    /// codes as they are, the scales as their little-endian bytes, the same
    /// last-row width; and a blob cut short is refused as the decode refuses it.
    #[test]
    fn a_pages_planes_are_its_decoded_keys_in_place() {
        let dim = 64;
        let page = SealedIndex {
            keys: Q8Keys {
                codes: (0..3 * dim).map(|i| (i * 7) as u8).collect(),
                scales: vec![0x3C00, 0x3800, 0x4000, 0x4200, 0x3400, 0x3E00],
                dim,
            },
            last_cells: 5,
            open: vec![0.5; dim],
        };
        let blob = encode_page(&page).unwrap();
        let decoded = decode_page(&blob).unwrap();
        let (planes, last) = page_planes(&blob).unwrap();
        assert_eq!(last, 5);
        assert_eq!(planes.dim, dim);
        assert_eq!(planes.n_rows(), 3);
        assert_eq!(planes.codes, &decoded.keys.codes[..]);
        assert_eq!(planes.scales, &scale_bytes(&decoded.keys.scales)[..]);
        assert_eq!(
            planes.scales,
            &[0x00, 0x3C, 0x00, 0x38, 0x00, 0x40, 0x00, 0x42, 0x00, 0x34, 0x00, 0x3E][..]
        );
        let (codes, scales) = planes.rows(1, 2);
        assert_eq!(codes, &decoded.keys.codes[dim..3 * dim]);
        assert_eq!(scales, &planes.scales[4..12]);
        assert!(page_planes(&blob[..blob.len() - dim * 4 - 1]).is_err());
    }
}

#[cfg(test)]
mod tail_span_tests {
    use super::tail_span_pages;

    /// A turn's rows are sealed by WIDTH — the seal walks back from the live
    /// tail over whole pages until the turn is covered. These pin what that walk
    /// covers, because **the pages it returns become the turn's stored index**,
    /// and a projection borrowing the turn pushes exactly them. If they span
    /// more tokens than the turn holds, its index claims positions the turn does
    /// not own; if fewer, part of the turn is unindexed. Either way the slot
    /// diverges from its K/V, silently below the QSA identity threshold and as a
    /// refused select above it.
    ///
    /// `covered == tokens` is therefore the contract, and every case below says
    /// whether the walk can honour it.
    /// The whole turn is still in the live tail — the common case, and the one
    /// that is always exact.
    #[test]
    fn a_turn_inside_the_live_tail_takes_no_pages() {
        assert_eq!(tail_span_pages(&[100, 200], 50, 50), (2, 50));
        // Zero-width turn: nothing to cover, nothing taken.
        assert_eq!(tail_span_pages(&[100], 50, 0), (1, 50));
        // No pages at all (a sequence that forwarded everything it holds).
        assert_eq!(tail_span_pages(&[], 40, 40), (0, 40));
    }

    /// A turn whose rows were split across page boundaries by reprojection —
    /// the case width-based sealing exists for. Exact whenever the turn begins
    /// on a page boundary.
    #[test]
    fn a_turn_spanning_whole_pages_is_exact() {
        // tail 30 + page[1]=70 == 100.
        assert_eq!(tail_span_pages(&[300, 70], 30, 100), (1, 100));
        // tail 30 + page[2]=70 + page[1]=100 == 200.
        assert_eq!(tail_span_pages(&[300, 100, 70], 30, 200), (1, 200));
        // The turn is the whole sequence: every page plus the tail.
        assert_eq!(tail_span_pages(&[300, 100, 70], 30, 500), (0, 500));
    }

    /// **The regression, and the rule that fixes it.** A turn whose live tail
    /// falls a few tokens short of its K/V must NOT drag in a whole preceding
    /// page to make up the difference.
    ///
    /// These are the live numbers. An ingest turn 323 tokens wide, whose tail
    /// covers 3 fewer, sat beside a preceding 323-token page. Taking that page
    /// made the turn's stored index span 320 tokens more than the turn — the
    /// exact difference between the committed baseline ("index 3 past") and this
    /// branch ("index 323 past") on every ingest slot, measured on the daemon.
    #[test]
    fn a_small_shortfall_never_drags_in_a_whole_page() {
        // 3 tokens still needed, a 323-token page behind: refuse it.
        let (first, covered) = tail_span_pages(&[323, 323], 320, 323);
        assert_eq!(
            first, 2,
            "the walk must not step back for a 3-token residue"
        );
        assert_eq!(covered, 320, "so the tail alone is what the turn seals");
        assert!(
            covered <= 323,
            "over-spanning is the direction that claims positions the slot does \
             not hold, and is selected against without erroring"
        );

        // One token short: same refusal.
        assert_eq!(tail_span_pages(&[323, 323], 322, 323), (2, 322));
    }

    /// **The measured failure, both halves of it, at the live numbers.**
    ///
    /// A repo_map ingest slot held a 323-token projected prefix in the index's
    /// live tail, then prefilled a 53-token turn into the same tail and decoded
    /// 2 tokens — a 55-token turn whose rows did not begin on a page boundary.
    /// Whichever way the walk resolves that, it is wrong, and this pins both so
    /// neither can come back as a "fix" for the other:
    ///
    /// - the tail alone spans 378 for a 55-token turn — over by exactly the
    ///   prefix, which is the original `index 323 past` on every borrowed turn;
    /// - closing the tail first makes one 376-token page the walk must refuse,
    ///   leaving 2 — the `index 53 short` it became.
    ///
    /// The cure is neither arithmetic: it is the page boundary at the turn's
    /// start (`apply_segments_finish`), after which the third case holds and
    /// `covered == tokens` exactly.
    #[test]
    fn a_turn_sharing_a_tail_with_its_prefix_cannot_be_sealed_either_way() {
        // (a) No boundary at all: the tail holds prefix + turn.
        let (first, covered) = tail_span_pages(&[], 323 + 53 + 2, 55);
        assert_eq!(first, 0);
        assert_eq!(
            covered, 378,
            "the tail alone over-spans by the whole prefix"
        );
        assert_eq!(covered - 55, 323, "which is the 323 measured on the daemon");

        // (b) Boundary in the wrong place: prefix and turn prefill closed
        // together into one 376-token page, leaving only the decoded tail.
        let (first, covered) = tail_span_pages(&[376], 2, 55);
        assert_eq!(
            first, 1,
            "the walk must refuse a page 376 wide for 53 needed"
        );
        assert_eq!(covered, 2, "so the turn seals almost no rows");

        // (c) Boundary at the turn's start — what the fix installs. The prefix
        // is its own page and the turn's rows are the tail, exactly.
        let (first, covered) = tail_span_pages(&[323], 55, 55);
        assert_eq!(
            (first, covered),
            (1, 55),
            "exact: no page taken, no residue"
        );

        // (d) …and it stays exact once the turn's own cuts split it further:
        // [prefix][turn prefill][reasoning] as pages, the answer as the tail.
        let (first, covered) = tail_span_pages(&[323, 53, 30], 25, 108);
        assert_eq!(
            first, 1,
            "takes the turn's own pages and stops at the prefix"
        );
        assert_eq!(covered, 108, "53 + 30 + 25 — the turn, exactly");
    }

    /// **The pages are right; the width they are asked for is short.**
    ///
    /// A real layout, copied from a daemon run: an ingest turn whose index ends
    /// `[…, 988, 5]` over a live tail of 69, sealed against a `turn_token_count`
    /// of 1057. The walk covers 74 and refuses the 988 — and `988 + 69 == 1057`
    /// exactly, which is what makes the small page look like an interloper.
    ///
    /// The discriminating fact is the second half: hand the SAME page list the
    /// width that includes that page and the walk lands exact, with no residue
    /// and no page refused. So the cut positions, the widths and the walk are
    /// all self-consistent, and the only quantity that does not fit is the
    /// turn's own token count. Whatever produces the 5-token page produces real
    /// rows for real forwarded tokens; the count the seal is given omits them.
    ///
    /// This held on 44 of 44 sealed turns in one run, with the small page
    /// varying (5, 6, 7) — so it tracks content, and is not a fixed marker.
    #[test]
    fn the_same_pages_seal_exactly_once_the_width_includes_every_one_of_them() {
        const PAGES: &[usize] = &[
            3, 4, 59, 47, 9, 14, 108, 49, 234, 4, 284, 398, 4, 2, 53, 2, 142, 2, 988, 5,
        ];
        const TAIL: usize = 69;

        // The count the seal was actually given — the K/V chunk sum.
        let (first, covered) = tail_span_pages(PAGES, TAIL, 1057);
        assert_eq!(first, PAGES.len() - 1, "only the 5-token page is taken");
        assert_eq!(covered, TAIL + 5, "matching the run's covered=74");
        assert_eq!(
            988 + TAIL,
            1057,
            "the refused page plus the tail IS the count"
        );

        // The same pages, asked for the width that also covers the 5.
        let (first, covered) = tail_span_pages(PAGES, TAIL, 988 + 5 + TAIL);
        assert_eq!(
            (first, covered),
            (PAGES.len() - 2, 1062),
            "exact: both of the turn's own pages taken, nothing refused"
        );
    }

    /// **A turn whose user half was prefilled during projection needs a
    /// boundary there, not only at the view carve.**
    ///
    /// The numbers are a daemon run's, verbatim: `turn_token_count=324`,
    /// `reasoning=(296, 3)`, live tail 28, sealed `widths=[7, 28]`, `covered=35`.
    /// The turn is a 289-token user message, then a 7-token assistant header
    /// forwarded on the view, then 28 decoded tokens.
    ///
    /// With a boundary only at the carve, the user half has already been
    /// prefilled onto the parent and is closed into the prefix's page — so the
    /// turn's own "prefill" page is just the 7-token header, and the walk refuses
    /// the page holding its user message. With a boundary before the deferred
    /// user prefill as well, the same turn seals exactly.
    #[test]
    fn a_prefilled_user_half_needs_its_own_boundary_or_it_seals_with_the_prefix() {
        const PREFIX: usize = 1000;
        const USER: usize = 289;
        const HEADER: usize = 7;
        const DECODED: usize = 28;
        const TURN: usize = USER + HEADER + DECODED;
        assert_eq!(TURN, 324, "the turn the run sealed");

        // Only the carve closes: the user half is inside the prefix's page.
        let (first, covered) = tail_span_pages(&[PREFIX + USER, HEADER], DECODED, TURN);
        assert_eq!(first, 1, "the page holding the user message is refused");
        assert_eq!(
            covered,
            HEADER + DECODED,
            "reproducing the run's covered=35 exactly"
        );

        // Both boundaries close: prefix, user half, header — then the tail.
        let (first, covered) = tail_span_pages(&[PREFIX, USER, HEADER], DECODED, TURN);
        assert_eq!(
            first, 1,
            "stops at the prefix, taking both of the turn's pages"
        );
        assert_eq!(covered, TURN, "the turn, exactly");
    }

    /// The residue is bounded by the page that was refused, never by the whole
    /// sequence: the walk still takes every page it can fully justify.
    #[test]
    fn the_walk_takes_every_page_it_can_justify_before_stopping() {
        // Needs 175: takes 100 and 70 (=170), then refuses the 300.
        let (first, covered) = tail_span_pages(&[300, 100, 70], 30, 205);
        assert_eq!(first, 1);
        assert_eq!(covered, 30 + 70 + 100);
        assert!(covered <= 205);
    }

    /// The mirror: a live tail WIDER than the turn. No page is taken, but the
    /// tail alone already over-spans — width-based sealing cannot be exact here
    /// either, and the caller is told rather than left to assume.
    #[test]
    fn a_tail_wider_than_the_turn_over_spans_without_walking() {
        assert_eq!(tail_span_pages(&[100], 60, 50), (1, 60));
        assert_eq!(tail_span_pages(&[], 60, 50), (0, 60));
    }

    /// Asking for more than the sequence holds takes every page and stops,
    /// rather than looping or panicking.
    #[test]
    fn a_span_past_the_whole_sequence_stops_at_the_first_page() {
        assert_eq!(tail_span_pages(&[10, 20], 5, 10_000), (0, 35));
    }

    /// Zero-width pages are taken freely — they cost nothing and cover nothing —
    /// and never stall the walk. The refusal still applies to the real page
    /// behind them: 10 tokens of residue does not justify a 50-token page, so
    /// the walk stops there having taken only the empties.
    #[test]
    fn zero_width_pages_do_not_stall_the_walk() {
        assert_eq!(tail_span_pages(&[50, 0, 0], 10, 20), (1, 10));
        // Nothing needed at all: no page is taken, empty or otherwise.
        assert_eq!(tail_span_pages(&[0, 0], 10, 10), (2, 10));
    }

    /// **The invariant, over the whole input space.** For any page layout, tail
    /// and span, the walk must never reach back past the span's start — the one
    /// direction that silently corrupts a borrowing slot. The only permitted
    /// over-span is a live tail that already exceeds the request before any page
    /// is considered, which no choice of pages can undo.
    #[test]
    fn the_walk_never_reaches_back_past_the_span_start() {
        let layouts: [&[usize]; 6] = [
            &[],
            &[1],
            &[323, 323],
            &[300, 100, 70],
            &[7, 7, 7, 7],
            &[1000, 1, 1000, 1],
        ];
        for pages in layouts {
            for tail in 0..40usize {
                for tokens in 0..80usize {
                    let (first, covered) = tail_span_pages(pages, tail, tokens);
                    assert!(first <= pages.len());
                    let taken: usize = pages[first..].iter().sum();
                    assert_eq!(
                        covered,
                        tail + taken,
                        "covered must be the tail plus exactly the pages taken"
                    );
                    if tail <= tokens {
                        assert!(
                            covered <= tokens,
                            "pages={pages:?} tail={tail} tokens={tokens} over-spanned \
                             to {covered}"
                        );
                    } else {
                        assert_eq!(
                            covered, tail,
                            "an over-wide tail must not additionally take pages"
                        );
                    }
                }
            }
        }
    }
}
