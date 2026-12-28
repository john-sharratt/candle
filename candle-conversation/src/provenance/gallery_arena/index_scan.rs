//! Phase 3 on the card (`docs/provenance_selection_v2.md` §9.11): which blocks
//! of a question's candidate sections the model's own selection would read, by
//! the shadow scan's kernel (`qsa_shadow.cu`).
//!
//! The kernel ranks a run of stored index keys for a query as the selection
//! ranks a slot's, and counts the blocks inside the query's budget for the
//! piece each belongs to. Here a question is a span, its candidates' keys are
//! one window as wide as all of them, and each section is a piece. Its queries
//! come un-rotated and the launch names no rotated channel, so every section is
//! ranked from the same place, whatever its order.
//!
//! The keys come from the sections' index pages, laid on the host by the asking
//! thread ([`IndexStage::lay`]) and copied to the launch's own carve of the
//! transient tier, one launch a layer: phase 3 costs the card only the keys it
//! reads and only while it reads them.

use std::ffi::c_void;
use std::ops::Range;
use std::ptr::null;
use std::sync::Arc;
use std::time::Instant;

use candle::{Device, Result};
use candle_kernels::simple::qsa_hits::KEEP_SLOTS;
use candle_kernels::simple::qsa_shadow::{
    run_qsa_shadow, ShadowSpan, SHADOW_PAGE_WORDS, SHADOW_SPAN_WORDS,
};
use candle_kernels::simple::qsa_topk::CUT_WORDS;
use rayon::prelude::*;

use super::staged::upload;
use super::transient::{read_back, zero, Transient};
use super::GalleryArena;
use crate::index_pages::StoredPages;

/// The index's heads and their width.
pub const INDEX_HEADS: usize = 4;
pub const INDEX_DIM: usize = 128;
/// Words a query row holds: every head's query, end to end.
pub const INDEX_ROW: usize = INDEX_HEADS * INDEX_DIM;
/// Tokens a key covers.
const INDEX_RATIO: usize = 4;
/// Bytes between a key's 16-channel groups, and between keys.
const GROUP_STRIDE: i64 = 16;
/// Tokens of the candidates a query reads: the model's own selection budget.
const READ_TOKENS: usize = 2_048;
/// Words a counter set holds past its hits (`qsa_shadow.cu`).
const COUNTER_TAIL: usize = 3;
/// Every plane starts on this many bytes.
const PLANE_ALIGN: usize = 16;

/// One layer's keys within a section's index page: where its codes and its
/// scales lie in the page's bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerKeys {
    pub layer: u32,
    pub keys: usize,
    pub codes: Range<usize>,
    pub scales: Range<usize>,
}

/// A section's index page and the layers of it phase 3 reads.
#[derive(Debug, Clone)]
pub struct SectionIndex {
    pub page: Arc<StoredPages>,
    pub layers: Vec<LayerKeys>,
}

/// One question's queries at one layer, un-rotated: [`INDEX_ROW`] a row, at
/// most [`KEEP_SLOTS`] rows.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LayerQueries {
    pub layer: u32,
    pub values: Vec<f32>,
}

impl LayerQueries {
    /// Query rows held.
    pub fn rows(&self) -> usize {
        self.values.len() / INDEX_ROW
    }
}

/// One layer's keys of every section, laid end to end on the host.
struct StagedLayer {
    layer: u32,
    host: Vec<u8>,
    /// Each section's keys, and where its codes and scales start; no keys for a
    /// section the layer holds none of.
    at: Vec<(usize, usize, usize)>,
}

/// Sections' keys laid for the launches, a layer at a time — host work with no
/// part of the arena in it, so the asking thread does it.
pub struct IndexStage {
    layers: Vec<StagedLayer>,
    pub lay_ms: f64,
}

impl IndexStage {
    /// `sections`' keys at each of `layers`.
    pub fn lay(sections: &[SectionIndex], layers: &[u32]) -> Self {
        let t = Instant::now();
        let layers = layers.iter().map(|&l| lay_layer(sections, l)).collect();
        Self {
            layers,
            lay_ms: t.elapsed().as_secs_f64() * 1e3,
        }
    }
}

fn lay_layer(sections: &[SectionIndex], layer: u32) -> StagedLayer {
    let held: Vec<Option<&LayerKeys>> = sections
        .iter()
        .map(|s| s.layers.iter().find(|l| l.layer == layer))
        .collect();
    let mut total = 0usize;
    let at: Vec<(usize, usize, usize)> = held
        .iter()
        .map(|keys| {
            let Some(k) = keys else {
                return (0, 0, 0);
            };
            let codes = total;
            let scales = codes + k.codes.len().next_multiple_of(PLANE_ALIGN);
            total = scales + k.scales.len().next_multiple_of(PLANE_ALIGN);
            (k.keys, codes, scales)
        })
        .collect();
    let mut host = vec![0u8; total];
    // Each section's bytes, cut off the front in turn, filled on a thread each.
    let mut parts: Vec<(&SectionIndex, &LayerKeys, &mut [u8])> = Vec::new();
    let mut rest = host.as_mut_slice();
    for (s, keys) in sections.iter().zip(&held) {
        if let Some(k) = keys {
            let width = k.codes.len().next_multiple_of(PLANE_ALIGN)
                + k.scales.len().next_multiple_of(PLANE_ALIGN);
            let (own, tail) = rest.split_at_mut(width);
            parts.push((s, k, own));
            rest = tail;
        }
    }
    parts.into_par_iter().for_each(|(s, k, own)| {
        let bytes = s.page.bytes();
        let scales = k.codes.len().next_multiple_of(PLANE_ALIGN);
        own[..k.codes.len()].copy_from_slice(&bytes[k.codes.clone()]);
        own[scales..scales + k.scales.len()].copy_from_slice(&bytes[k.scales.clone()]);
    });
    StagedLayer { layer, host, at }
}

/// What phase 3's launches counted and cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IndexScan {
    /// `[question][section it reads]`: the blocks of the section its queries
    /// chose, over every query and layer.
    pub hits: Vec<Vec<u32>>,
    /// `[question][section it reads]`: the blocks there were to choose, once a
    /// query and layer.
    pub offered: Vec<Vec<u32>>,
    pub upload_ms: f64,
    pub kernel_ms: f64,
}

/// One question at one layer: its queries and the candidate keys it reads.
struct Span<'a> {
    question: usize,
    queries: &'a LayerQueries,
    /// Each candidate with keys at the layer: its place among the question's
    /// sections, its keys, and where its codes and scales start.
    held: Vec<(usize, usize, usize, usize)>,
}

/// A launch's words, and where each part of them starts.
struct Tables {
    /// Every span's query records, then every span's row maps.
    records: Vec<u32>,
    maps_at: usize,
}

/// The kept-query records of `spans` as the kernel reads them — [`KEEP_SLOTS`]
/// a span, each the query and its cut record — then each span's section a key.
/// A query cuts nothing and ranks every key its span offers.
fn tables(spans: &[Span<'_>]) -> Tables {
    let rec = INDEX_ROW + CUT_WORDS;
    let mut records = vec![0u32; spans.len() * KEEP_SLOTS * rec];
    for (span, own) in spans.iter().zip(records.chunks_exact_mut(KEEP_SLOTS * rec)) {
        let offered: usize = span.held.iter().map(|h| h.1).sum();
        for (row, slot) in span
            .queries
            .values
            .chunks_exact(INDEX_ROW)
            .zip(own.chunks_exact_mut(rec))
        {
            for (w, v) in slot.iter_mut().zip(row) {
                *w = v.to_bits();
            }
            slot[INDEX_ROW] = f32::NEG_INFINITY.to_bits();
            slot[INDEX_ROW + 2] = offered as u32;
            slot[INDEX_ROW + 3] = (INDEX_RATIO - 1) as u32;
        }
    }
    let maps_at = records.len();
    for span in spans {
        for (i, &(_, keys, ..)) in span.held.iter().enumerate() {
            records.extend(std::iter::repeat_n(i as u32, keys));
        }
    }
    Tables { records, maps_at }
}

impl GalleryArena {
    /// Count what each question's queries choose of the sections it reads:
    /// `reads[q]` indexes the sections `stage` was laid for, `queries[q]` its
    /// queries at each layer it holds.
    pub fn index_scan(
        &self,
        stage: &IndexStage,
        queries: &[Vec<LayerQueries>],
        reads: &[Vec<usize>],
    ) -> Result<IndexScan> {
        if queries.len() != reads.len() {
            candle::bail!(
                "phase 3: {} questions' queries against {} questions' sections",
                queries.len(),
                reads.len()
            );
        }
        let mut scan = IndexScan {
            hits: reads.iter().map(|r| vec![0; r.len()]).collect(),
            offered: reads.iter().map(|r| vec![0; r.len()]).collect(),
            ..IndexScan::default()
        };
        for staged in &stage.layers {
            let mut spans: Vec<Span<'_>> = Vec::new();
            for (question, (layers, read)) in queries.iter().zip(reads).enumerate() {
                let Some(own) = layers.iter().find(|l| l.layer == staged.layer) else {
                    continue;
                };
                let rows = own.rows();
                if rows > KEEP_SLOTS || own.values.len() != rows * INDEX_ROW {
                    candle::bail!(
                        "phase 3: question {question} holds {} query values at layer {}, not \
                         at most {KEEP_SLOTS} rows of {INDEX_ROW}",
                        own.values.len(),
                        own.layer
                    );
                }
                let mut held = Vec::with_capacity(read.len());
                for (i, &s) in read.iter().enumerate() {
                    let Some(&(keys, codes, scales)) = staged.at.get(s) else {
                        candle::bail!(
                            "phase 3: question {question} reads section {s} of {}",
                            staged.at.len()
                        );
                    };
                    if keys > 0 {
                        held.push((i, keys, codes, scales));
                        scan.offered[question][i] += (keys * rows) as u32;
                    }
                }
                if rows > 0 && !held.is_empty() {
                    spans.push(Span {
                        question,
                        queries: own,
                        held,
                    });
                }
            }
            if !spans.is_empty() {
                self.launch_index(&staged.host, &spans, &mut scan)?;
            }
        }
        Ok(scan)
    }

    /// One layer's launch over `spans`, their hits and its time added to
    /// `scan`.
    fn launch_index(&self, host: &[u8], spans: &[Span<'_>], scan: &mut IndexScan) -> Result<()> {
        let Device::Cuda(dev) = &self.device else {
            candle::bail!("phase 3 requires CUDA");
        };
        let t = Instant::now();
        let stream = dev.cuda_stream();
        let rec = INDEX_ROW + CUT_WORDS;
        let Tables { records, maps_at } = tables(spans);
        let pages: usize = spans.iter().map(|s| s.held.len()).sum();
        let span_words = spans.len() * SHADOW_SPAN_WORDS;
        let table_words = span_words + pages * SHADOW_PAGE_WORDS * 2 + pages + spans.len();
        let counter_words = pages + spans.len() * COUNTER_TAIL;
        let tier = Transient::open(
            &stream,
            &[
                host.len(),
                records.len() * 4,
                table_words * 4,
                counter_words * 4,
            ],
        )?;
        let p_keys = tier.carve(host.len())?;
        let p_records = tier.carve(records.len() * 4)?;
        let p_table = tier.carve(table_words * 4)?;
        let p_counters = tier.carve(counter_words * 4)?;

        // The spans, every span's page descriptors, then every span's prefixes.
        let mut table: Vec<u32> = Vec::with_capacity(table_words);
        let mut firsts: Vec<u32> = Vec::with_capacity(pages + spans.len());
        let mut descriptors: Vec<u32> = Vec::with_capacity(pages * SHADOW_PAGE_WORDS * 2);
        let firsts_at = span_words + pages * SHADOW_PAGE_WORDS * 2;
        let (mut map_at, mut counter_at) = (maps_at, 0usize);
        for (i, span) in spans.iter().enumerate() {
            let rows = span.queries.rows();
            let mask = if rows == 64 {
                u64::MAX
            } else {
                (1 << rows) - 1
            };
            let offered: usize = span.held.iter().map(|h| h.1).sum();
            table.extend(
                ShadowSpan {
                    keep: (p_records + (i * KEEP_SLOTS * rec * 4) as u64) as *const u32,
                    row_map: (p_records + (map_at * 4) as u64) as *const u32,
                    counters: (p_counters + (counter_at * 4) as u64) as *mut u32,
                    // No channel is rotated, so no table is read.
                    tab: null(),
                    pages_off: (span_words + descriptors.len()) as u32,
                    first_off: (firsts_at + firsts.len()) as u32,
                    n_rows: offered as u32,
                    n_pages: span.held.len() as u32,
                    n_pieces: span.held.len() as u32,
                    mask_lo: mask as u32,
                    mask_hi: (mask >> 32) as u32,
                    pad: 0,
                }
                .words(),
            );
            let mut row = 0u32;
            firsts.push(row);
            for &(_, keys, codes, scales) in &span.held {
                let page: [i64; SHADOW_PAGE_WORDS] = [
                    (p_keys + codes as u64) as i64,
                    (p_keys + scales as u64) as i64,
                    GROUP_STRIDE,
                    INDEX_DIM as i64,
                    0,
                ];
                for w in page {
                    descriptors.push(w as u64 as u32);
                    descriptors.push((w as u64 >> 32) as u32);
                }
                row += keys as u32;
                firsts.push(row);
            }
            map_at += offered;
            counter_at += span.held.len() + COUNTER_TAIL;
        }
        table.extend(descriptors);
        table.extend(firsts);

        let _eager = dev.pause_capture()?;
        // SAFETY: each range is this launch's own carve, sized above, written and
        // read on this stream; the spans name only addresses within them.
        unsafe {
            upload(dev, &stream, p_keys, host)?;
            upload(dev, &stream, p_records, &records)?;
            upload(dev, &stream, p_table, &table)?;
            zero(&stream, p_counters, counter_words * 4)?;
        }
        scan.upload_ms += t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        candle::set_kernel_breadcrumb("run_qsa_shadow (phase 3)", file!(), line!());
        // SAFETY: the table holds every span and what each names, in carves that
        // stand until the counters are read back below. One window a query: it
        // ranks as many keys as its span offers.
        let counted = unsafe {
            run_qsa_shadow(
                p_table as *const c_void,
                spans.len() as i32,
                1,
                INDEX_HEADS as i32,
                INDEX_DIM as i32,
                0,
                INDEX_RATIO as i32,
                READ_TOKENS as i32,
                stream.cu_stream() as *mut c_void,
            );
            read_back::<u32>(&stream, p_counters, counter_words)?
        };
        drop(tier);
        let mut at = 0usize;
        for span in spans {
            for (&(i, ..), &n) in span.held.iter().zip(&counted[at..]) {
                scan.hits[span.question][i] += n;
            }
            at += span.held.len() + COUNTER_TAIL;
        }
        scan.kernel_ms += t.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
}
