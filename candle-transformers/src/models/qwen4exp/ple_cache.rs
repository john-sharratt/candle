//! The PLE row cache: a bounded, **non-pinned** RAM cache of quantized table
//! rows in front of the NVMe-resident 320M-row n-gram table — §0.1's module.
//!
//! Rows are cached in their **on-disk quantized form** (Q8_0: five 34-byte
//! blocks per 160-wide row, 170 bytes), never dequantized here. That is the
//! §0.2-style capacity argument applied to the cache: 2 GB holds ~12.6M
//! quantized rows against ~1.6M dequantized ones, and the row is consumed by
//! an upload whose cheapest form *is* the quantized record — the engine
//! transfers the gathered records and dequantizes on the card
//! (`simple/ple_gather_dequant.cu`), so caching wider would be a pessimum on
//! both axes. Non-pinned deliberately: pinning it would compete with the
//! expert cache's warm tier for the same pool, and the per-token transfer is
//! ~2.7 KB — pageable is fine (§0.1). Its size is the machine's
//! ([`super::ple_cache_size`]): 2 GB at least, a twelfth of host RAM where
//! that is more.
//!
//! Structure: a slot arena of fixed-stride records plus a row-id → slot map,
//! with CLOCK (second-chance) eviction — an LRU approximation whose metadata
//! is one byte per slot, because at ~12.6M entries a linked LRU's pointers
//! would cost more than the records. The counters exist to answer §8 item 4
//! (hit rate against real traffic) — they report, they do not steer.

#[cfg(feature = "cuda")]
use std::ffi::c_void;
use std::sync::Mutex;

#[cfg(feature = "cuda")]
use candle::cuda_backend::cudarc::driver::DevicePtr;
use candle::quantized::GgmlDType;
#[cfg(feature = "cuda")]
use candle::wave_provenance::WaveTicket;
use candle::Result;
#[cfg(feature = "cuda")]
use candle::{DType, Storage, Tensor};
#[cfg(feature = "cuda")]
use candle_kernels::simple::ple_gather_dequant::{run_ple_dequant_q5_0, run_ple_dequant_q8};

use crate::models::profile::span as profile_span;
#[cfg(feature = "cuda")]
use crate::models::wave_buffers::{wave_empty_ticketed, wave_from_vec_ticketed};

/// The most misses a gather reads that its profile span counts as a decode
/// step's rather than a prompt's: sixteen rows a token, a verify block's few
/// tokens a sequence, a wave's few sequences.
const SMALL_FETCH: usize = 512;

/// Hit/miss/eviction counters — the §8-item-4 instrument.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PleCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl PleCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Where table rows come from on a miss: a positioned read of the row's
/// quantized record. The disk implementation wraps the GGUF slab; tests use
/// an in-memory table.
pub trait PleRowFetch: Send + Sync {
    /// Read row `id`'s record into `dst` (exactly `record_bytes` long).
    fn fetch(&self, id: u32, dst: &mut [u8]) -> Result<()>;

    /// Read every `ids[i]`'s record into the `i`th `record_bytes` of `dst` —
    /// one gather's misses, as one batch. Reads them one at a time unless the
    /// source can do better; the disk source reads them together.
    fn fetch_many(&self, ids: &[u32], dst: &mut [u8]) -> Result<()> {
        let rb = dst.len() / ids.len().max(1);
        for (i, &id) in ids.iter().enumerate() {
            self.fetch(id, &mut dst[i * rb..(i + 1) * rb])?;
        }
        Ok(())
    }

    /// Read rows `first..first + n` into `dst`, back to back — a run of the
    /// table in order. Row by row unless the source can do better; the disk
    /// source reads the run in long sequential reads.
    fn fetch_range(&self, first: u32, n: u32, dst: &mut [u8]) -> Result<()> {
        let ids: Vec<u32> = (first..first + n).collect();
        self.fetch_many(&ids, dst)
    }
}

/// Where the forward's PLE rows are gathered from: the bounded row cache
/// ([`PleRowCache`]), or the whole table held in RAM
/// ([`super::ple_resident::ResidentTable`]) on a machine whose share of RAM
/// holds it.
pub trait PleRows: Send + Sync {
    /// Gather `ids`' records into one contiguous buffer (`ids.len() ×
    /// record_bytes`), reading what is not held off the disk.
    fn gather(&self, ids: &[u32], out: &mut Vec<u8>) -> Result<()>;

    /// Whether every row of `ids` is held now.
    fn holds_all(&self, ids: &[u32]) -> bool;

    fn stats(&self) -> PleCacheStats;
}

impl<F: PleRowFetch> PleRows for PleRowCache<F> {
    fn gather(&self, ids: &[u32], out: &mut Vec<u8>) -> Result<()> {
        PleRowCache::gather(self, ids, out)
    }

    fn holds_all(&self, ids: &[u32]) -> bool {
        PleRowCache::holds_all(self, ids)
    }

    fn stats(&self) -> PleCacheStats {
        PleRowCache::stats(self)
    }
}

struct CacheState {
    /// Slot arena, `slots × stride` bytes.
    arena: Vec<u8>,
    /// row id → slot index.
    map: ahash::HashMap<u32, u32>,
    /// slot index → row id (for eviction's map removal). `u32::MAX` = empty.
    owner: Vec<u32>,
    /// CLOCK reference bits.
    referenced: Vec<u8>,
    /// CLOCK hand.
    hand: usize,
    /// Next never-used slot (fill before the clock starts evicting).
    frontier: usize,
    stats: PleCacheStats,
}

/// The bounded row cache. Interior-mutable behind one mutex: gathers come
/// from the forward's thread alone, 16 rows per token, so a sharded map would
/// buy contention headroom no caller has asked for. What a gather costs is its
/// misses' disk reads, which [`Self::gather`] batches.
pub struct PleRowCache<F: PleRowFetch> {
    fetch: F,
    record_bytes: usize,
    state: Mutex<CacheState>,
}

impl<F: PleRowFetch> PleRowCache<F> {
    /// A cache of at most `capacity_bytes` of row records (arena bytes; the
    /// map/metadata overhead is ~13 bytes/slot on top and is deliberately not
    /// counted against the budget — the budget names the figure §0.1 states).
    pub fn new(fetch: F, record_bytes: usize, capacity_bytes: usize) -> Result<Self> {
        if record_bytes == 0 {
            candle::bail!("ple cache: zero record size");
        }
        let slots = capacity_bytes / record_bytes;
        if slots == 0 {
            candle::bail!(
                "ple cache: capacity {capacity_bytes} below one {record_bytes}-byte record"
            );
        }
        Ok(Self {
            fetch,
            record_bytes,
            state: Mutex::new(CacheState {
                arena: vec![0u8; slots * record_bytes],
                map: ahash::HashMap::default(),
                owner: vec![u32::MAX; slots],
                referenced: vec![0u8; slots],
                hand: 0,
                frontier: 0,
                stats: PleCacheStats::default(),
            }),
        })
    }

    /// Gather `ids`' records into one contiguous buffer (`ids.len() ×
    /// record_bytes`), reading through the cache. This is the buffer the
    /// engine uploads verbatim; the oracle dequantizes it host-side.
    ///
    /// **Every miss is read in one batch.** The table is hashed n-grams over
    /// 320M rows, so a prompt's rows are mostly misses, and read one at a time
    /// each waited its own NVMe round trip on the forward's thread: about 90k
    /// rows for a 5.7k-token wave, ~4 s with the GPU idle behind it (npcd's
    /// mind ingest, Flash-Next on an RTX 3090 — three such gaps in 30 s of
    /// Nsight). So hits are copied out first, each distinct miss is listed
    /// once and fetched together ([`PleRowFetch::fetch_many`]), and only then
    /// are the misses cached — so an eviction they cause cannot touch a row
    /// this gather has already copied.
    ///
    /// **The disk reads run with the cache unlocked.** A prompt's gather of
    /// tens of thousands of rows reads for seconds, and with the lock held
    /// across it every other thread's gather — a decode step's sixteen rows a
    /// token on the forward's own thread — would wait out the whole read. The
    /// hits are copied out under the lock, the misses read without it, and
    /// only their insertion takes it again; a row another gather cached
    /// meanwhile is not cached twice.
    pub fn gather(&self, ids: &[u32], out: &mut Vec<u8>) -> Result<()> {
        let rb = self.record_bytes;
        out.clear();
        out.resize(ids.len() * rb, 0);
        let mut missing: Vec<u32> = Vec::new();
        // (output position, index into `missing`) for every position a miss fills.
        let mut wants: Vec<(usize, usize)> = Vec::new();
        {
            let lock_span = profile_span("ple:cache_lock");
            let mut st = self.state.lock().expect("ple cache poisoned");
            lock_span.end();
            let st = &mut *st;
            let mut listed: ahash::HashMap<u32, usize> = ahash::HashMap::default();
            for (pos, &id) in ids.iter().enumerate() {
                if let Some(&s) = st.map.get(&id) {
                    st.stats.hits += 1;
                    let s = s as usize;
                    st.referenced[s] = 1;
                    out[pos * rb..(pos + 1) * rb].copy_from_slice(&st.arena[s * rb..(s + 1) * rb]);
                    continue;
                }
                let at = match listed.get(&id) {
                    // A repeat of a row this gather already reads: served by that read.
                    Some(&at) => {
                        st.stats.hits += 1;
                        at
                    }
                    None => {
                        st.stats.misses += 1;
                        missing.push(id);
                        listed.insert(id, missing.len() - 1);
                        missing.len() - 1
                    }
                };
                wants.push((pos, at));
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let mut fetched = vec![0u8; missing.len() * rb];
        {
            // A decode step's few rows apart from a prompt's thousands, so the
            // one the forward's latency rides on reads as itself.
            let _fetch = profile_span(match missing.len() {
                0..=SMALL_FETCH => "ple:fetch:step",
                _ => "ple:fetch:bulk",
            });
            self.fetch.fetch_many(&missing, &mut fetched)?;
        }
        for &(pos, at) in &wants {
            out[pos * rb..(pos + 1) * rb].copy_from_slice(&fetched[at * rb..(at + 1) * rb]);
        }
        let mut st = self.state.lock().expect("ple cache poisoned");
        let st = &mut *st;
        for (at, &id) in missing.iter().enumerate() {
            if st.map.contains_key(&id) {
                continue;
            }
            let slot = if st.frontier < st.owner.len() {
                let s = st.frontier;
                st.frontier += 1;
                s
            } else {
                // CLOCK: sweep until an unreferenced slot turns up, clearing
                // reference bits as the hand passes.
                loop {
                    let s = st.hand;
                    st.hand = (st.hand + 1) % st.owner.len();
                    if st.referenced[s] == 0 {
                        break s;
                    }
                    st.referenced[s] = 0;
                }
            };
            if st.owner[slot] != u32::MAX {
                st.map.remove(&st.owner[slot]);
                st.stats.evictions += 1;
            }
            st.arena[slot * rb..(slot + 1) * rb].copy_from_slice(&fetched[at * rb..(at + 1) * rb]);
            st.owner[slot] = id;
            st.referenced[slot] = 1;
            st.map.insert(id, slot as u32);
        }
        Ok(())
    }

    /// Whether every row of `ids` is cached now.
    pub fn holds_all(&self, ids: &[u32]) -> bool {
        let st = self.state.lock().expect("ple cache poisoned");
        ids.iter().all(|id| st.map.contains_key(id))
    }

    pub fn stats(&self) -> PleCacheStats {
        self.state.lock().expect("ple cache poisoned").stats
    }

    pub fn record_bytes(&self) -> usize {
        self.record_bytes
    }
}

/// The AntiLoop / Flash-Next PLE geometry: a 160-wide Q8_0 row is 170 bytes (five
/// 34-byte blocks). The reference geometry the parity test pins; the device path
/// itself derives record bytes from the table's own dtype and width.
pub const RECORD_BYTES: usize = 170;
pub const RECORD_ELEMS: usize = 160;

/// Bytes in one gathered record of `n_elems` at `dtype` — `n_blocks × type_size`,
/// the same width `simple/ple_gather_dequant.cu` strides each row by. `n_elems`
/// must be a whole number of 32-element blocks.
pub fn record_bytes_for(dtype: GgmlDType, n_elems: usize) -> usize {
    (n_elems / dtype.block_size()) * dtype.type_size()
}

/// Upload gathered quantized records onto `root`'s arena and widen them there
/// (`simple/ple_gather_dequant.cu`): `[n_rows, n_elems]` F32 on the device, every
/// byte of it on the wave. The table's `dtype` picks the kernel — Q8_0 or Q5_0.
///
/// The engine's receive half of §0.1: the gathered records cross PCIe in quantized
/// form, into the wave's own memory, and are dequantized beside it.
#[cfg(feature = "cuda")]
pub fn dequant_rows_on_device(
    device: &candle::Device,
    records: Vec<u8>,
    n_rows: usize,
    dtype: GgmlDType,
    n_elems: usize,
    root: Option<WaveTicket>,
) -> Result<Tensor> {
    let record_bytes = record_bytes_for(dtype, n_elems);
    if records.len() != n_rows * record_bytes {
        candle::bail!(
            "ple gpu dequant: {} bytes for {n_rows} rows of {record_bytes} ({dtype:?}, {n_elems} wide)",
            records.len()
        );
    }
    let candle::Device::Cuda(dev) = device else {
        candle::bail!("ple gpu dequant: CUDA device required");
    };
    let rec = wave_from_vec_ticketed(records, (n_rows * record_bytes,), device, root)?;
    // Fully overwritten by the kernel (hot-path invariant 6).
    let out = wave_empty_ticketed((n_rows, n_elems), DType::F32, device, root)?;
    if n_rows == 0 {
        return Ok(out);
    }
    let stream = dev.cuda_stream();
    {
        let (rs, rl) = rec.storage_and_layout();
        let (os, ol) = out.storage_and_layout();
        let (Storage::Cuda(rc), Storage::Cuda(oc)) = (&*rs, &*os) else {
            candle::bail!("ple gpu dequant: operands left the device");
        };
        let rslice = rc.as_cuda_slice::<u8>()?.slice(rl.start_offset()..);
        let oslice = oc.as_cuda_slice::<f32>()?.slice(ol.start_offset()..);
        let (rp, _gr) = rslice.device_ptr(&stream);
        let (op, _go) = oslice.device_ptr(&stream);
        let rp = rp as *const u8;
        let op = op as *mut f32;
        let cu = stream.cu_stream() as *mut c_void;
        match dtype {
            GgmlDType::Q8_0 => {
                candle::set_kernel_breadcrumb("run_ple_dequant_q8", file!(), line!());
                unsafe { run_ple_dequant_q8(rp, op, n_rows as i32, n_elems as i32, cu) };
            }
            GgmlDType::Q5_0 => {
                candle::set_kernel_breadcrumb("run_ple_dequant_q5_0", file!(), line!());
                unsafe { run_ple_dequant_q5_0(rp, op, n_rows as i32, n_elems as i32, cu) };
            }
            other => candle::bail!("ple gpu dequant: unsupported table dtype {other:?}"),
        }
    }
    Ok(out)
}

/// [`dequant_rows_on_device`] with the widened rows read back to the host, so the
/// parity test can pin a kernel against its CPU codec bit for bit.
#[cfg(feature = "cuda")]
pub fn gpu_dequant_rows_to_host(
    device: &candle::Device,
    records: &[u8],
    n_rows: usize,
    dtype: GgmlDType,
    n_elems: usize,
) -> Result<Vec<f32>> {
    dequant_rows_on_device(device, records.to_vec(), n_rows, dtype, n_elems, None)?
        .flatten_all()?
        .to_vec1::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    /// A synthetic table whose row `id`'s record is a recognisable pattern,
    /// counting fetches so tests can see the disk traffic the cache saved, and
    /// recording each batch it was asked for.
    struct MemTable {
        fetches: AtomicU64,
        batches: Mutex<Vec<Vec<u32>>>,
    }

    impl PleRowFetch for MemTable {
        fn fetch(&self, id: u32, dst: &mut [u8]) -> Result<()> {
            self.fetches.fetch_add(1, Ordering::Relaxed);
            for (i, b) in dst.iter_mut().enumerate() {
                *b = (id as usize + i) as u8;
            }
            Ok(())
        }

        fn fetch_many(&self, ids: &[u32], dst: &mut [u8]) -> Result<()> {
            self.batches.lock().unwrap().push(ids.to_vec());
            let rb = dst.len() / ids.len();
            for (i, &id) in ids.iter().enumerate() {
                self.fetch(id, &mut dst[i * rb..(i + 1) * rb])?;
            }
            Ok(())
        }
    }

    fn cache(slots: usize) -> PleRowCache<MemTable> {
        let rb = 16usize;
        PleRowCache::new(
            MemTable {
                fetches: AtomicU64::new(0),
                batches: Mutex::new(Vec::new()),
            },
            rb,
            slots * rb,
        )
        .unwrap()
    }

    /// A gather reads its misses as one batch, each distinct row once, and the
    /// next gather asks only for what is not cached.
    #[test]
    fn a_gather_reads_its_misses_in_one_batch() {
        let c = cache(8);
        let mut out = Vec::new();
        c.gather(&[3, 5, 3, 9, 5], &mut out).unwrap();
        c.gather(&[3, 7, 9], &mut out).unwrap();
        assert_eq!(
            *c.fetch.batches.lock().unwrap(),
            vec![vec![3, 5, 9], vec![7]]
        );
        let rb = c.record_bytes();
        for (i, &id) in [3u32, 7, 9].iter().enumerate() {
            assert_eq!(&out[i * rb..(i + 1) * rb], record(id, rb), "row {id}");
        }
    }

    /// Misses that evict one another — more distinct rows than slots — still
    /// come back right, repeats included: the output is filled before any of
    /// them is cached.
    #[test]
    fn a_gather_wider_than_the_cache_returns_every_row() {
        let c = cache(2);
        let mut out = Vec::new();
        let ids = [1u32, 2, 3, 1, 4];
        c.gather(&ids, &mut out).unwrap();
        let rb = c.record_bytes();
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(&out[i * rb..(i + 1) * rb], record(id, rb), "position {i}");
        }
        let s = c.stats();
        assert_eq!((s.misses, s.hits, s.evictions), (4, 1, 2));
    }

    fn record(id: u32, rb: usize) -> Vec<u8> {
        (0..rb).map(|i| (id as usize + i) as u8).collect()
    }

    #[test]
    fn gather_returns_the_source_bytes_and_caches_repeats() {
        let c = cache(8);
        let mut out = Vec::new();
        c.gather(&[3, 5, 3, 9, 5], &mut out).unwrap();
        let rb = c.record_bytes();
        for (i, &id) in [3u32, 5, 3, 9, 5].iter().enumerate() {
            assert_eq!(&out[i * rb..(i + 1) * rb], record(id, rb), "row {id}");
        }
        let s = c.stats();
        assert_eq!(s.misses, 3, "three distinct rows");
        assert_eq!(s.hits, 2, "two repeats served from cache");
        assert_eq!(c.fetch.fetches.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn capacity_is_respected_and_eviction_recycles_slots() {
        let c = cache(4);
        let mut out = Vec::new();
        // Fill past capacity: 8 distinct rows through 4 slots.
        c.gather(&[0, 1, 2, 3, 4, 5, 6, 7], &mut out).unwrap();
        let s = c.stats();
        assert_eq!(s.misses, 8);
        assert_eq!(s.evictions, 4, "four slots recycled");
        // The arena never grew.
        assert_eq!(
            c.state.lock().unwrap().arena.len(),
            4 * c.record_bytes(),
            "cache grew past its budget"
        );
        // Whatever is resident still reads back correctly.
        c.gather(&[7], &mut out).unwrap();
        assert_eq!(&out[..c.record_bytes()], record(7, c.record_bytes()));
    }

    /// The on-card dequant must reproduce the CPU Q8_0 dequant bit-for-bit
    /// over real quantized records — the parity that lets the engine transfer
    /// rows quantized without a numerics question. Needs a GPU; the suite
    /// runs under `--features cuda` on machines that have one.
    #[test]
    fn gpu_dequant_matches_cpu_dequant_bit_for_bit() {
        use candle::quantized::{GgmlDType, QTensor};
        use candle::{Device, Tensor};

        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("ple gpu parity: no CUDA device visible; nothing proven here");
            return;
        };
        let n_rows = 64usize;
        let cpu = Device::Cpu;
        let mut lcg = 99u64;
        let vals: Vec<f32> = (0..n_rows * 160)
            .map(|_| {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((lcg >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            })
            .collect();
        let t = Tensor::from_vec(vals, (n_rows, 160), &cpu).unwrap();
        let q = QTensor::quantize(&t, GgmlDType::Q8_0).unwrap();
        let records = q.data().unwrap().to_vec();
        assert_eq!(records.len(), n_rows * 170);

        let want: Vec<f32> = q
            .dequantize(&cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let got =
            gpu_dequant_rows_to_host(&device, &records, n_rows, GgmlDType::Q8_0, 160).unwrap();
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g == w, "elem {i}: gpu {g} != cpu {w}");
        }
    }

    /// The Q5_0 gather kernel must reproduce the CPU Q5_0 codec bit-for-bit over
    /// real quantized records, at the Qwen4-35B-Uncensored 128-wide geometry (4
    /// blocks, 88 bytes/row). This is the receive-half numerics guarantee for the
    /// format the released Q4_K_M checkpoint ships its PLE table in.
    #[test]
    fn gpu_dequant_q5_0_matches_cpu_dequant_bit_for_bit() {
        use candle::quantized::{GgmlDType, QTensor};
        use candle::{Device, Tensor};

        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("ple gpu q5_0 parity: no CUDA device visible; nothing proven here");
            return;
        };
        let n_rows = 64usize;
        let n_elems = 128usize;
        let cpu = Device::Cpu;
        let mut lcg = 4321u64;
        let vals: Vec<f32> = (0..n_rows * n_elems)
            .map(|_| {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((lcg >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            })
            .collect();
        let t = Tensor::from_vec(vals, (n_rows, n_elems), &cpu).unwrap();
        let q = QTensor::quantize(&t, GgmlDType::Q5_0).unwrap();
        let records = q.data().unwrap().to_vec();
        assert_eq!(
            records.len(),
            n_rows * record_bytes_for(GgmlDType::Q5_0, n_elems)
        );
        assert_eq!(records.len(), n_rows * 88);

        let want: Vec<f32> = q
            .dequantize(&cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let got =
            gpu_dequant_rows_to_host(&device, &records, n_rows, GgmlDType::Q5_0, n_elems).unwrap();
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g == w, "elem {i}: gpu {g} != cpu {w}");
        }
    }

    /// Non-functional guard: the Q5_0 gather of a full token's worth of rows (16)
    /// at the 128-wide geometry stays well under a generous latency ceiling, and no
    /// slower than the equivalent-width Q8_0 gather — it moves 88 vs 136 bytes/row, so
    /// a regression that made it slower than Q8_0 is a real pathology, not noise. Timed
    /// as a warmed median over many launches; run it on a quiet machine.
    #[test]
    fn gpu_dequant_q5_0_latency_is_stable() {
        use candle::quantized::{GgmlDType, QTensor};
        use candle::{Device, Tensor};
        use std::time::Instant;

        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("ple q5_0 latency: no CUDA device visible; nothing proven here");
            return;
        };
        let n_rows = 16usize; // one token's gather
        let n_elems = 128usize;
        let cpu = Device::Cpu;
        let vals = vec![0.01f32; n_rows * n_elems];
        let t = Tensor::from_vec(vals, (n_rows, n_elems), &cpu).unwrap();
        let q8 = QTensor::quantize(&t, GgmlDType::Q8_0)
            .unwrap()
            .data()
            .unwrap()
            .to_vec();
        let q5 = QTensor::quantize(&t, GgmlDType::Q5_0)
            .unwrap()
            .data()
            .unwrap()
            .to_vec();

        let median = |records: &[u8], dtype: GgmlDType| -> f64 {
            // Warm up (kernel load, arena).
            for _ in 0..20 {
                gpu_dequant_rows_to_host(&device, records, n_rows, dtype, n_elems).unwrap();
            }
            let mut samples = Vec::new();
            for _ in 0..50 {
                let start = Instant::now();
                gpu_dequant_rows_to_host(&device, records, n_rows, dtype, n_elems).unwrap();
                samples.push(start.elapsed().as_secs_f64() * 1e6); // microseconds
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            samples[samples.len() / 2]
        };

        let us_q5 = median(&q5, GgmlDType::Q5_0);
        let us_q8 = median(&q8, GgmlDType::Q8_0);
        eprintln!("ple gather median (incl. readback): q5_0 {us_q5:.1}us, q8_0 {us_q8:.1}us");
        // Generous absolute ceiling — this launch is microseconds of compute; anything
        // near a millisecond means a regression (e.g. a stray sync or per-row loop).
        assert!(
            us_q5 < 2000.0,
            "q5_0 gather median {us_q5:.1}us over budget"
        );
        // Q5_0 moves fewer bytes than Q8_0 at the same width; allow headroom for
        // measurement noise but catch a true inversion.
        assert!(
            us_q5 < us_q8 * 2.0 + 200.0,
            "q5_0 gather ({us_q5:.1}us) unexpectedly slower than q8_0 ({us_q8:.1}us)"
        );
    }

    #[test]
    fn clock_keeps_a_row_touched_since_the_hand_last_passed() {
        // Second-chance semantics: a reference bit protects a row from the
        // sweep that follows it — not from every future sweep. So establish a
        // hand position first (one eviction clears the bits behind it), THEN
        // touch a row, THEN evict: the untouched row must go first.
        let c = cache(4);
        let mut out = Vec::new();
        c.gather(&[1, 2, 3, 4], &mut out).unwrap();
        // First eviction: all bits set → the hand clears them all, wraps, and
        // recycles slot 0 (row 1). Hand now sits past slot 0; bits are clear.
        c.gather(&[5], &mut out).unwrap();
        // Touch row 3: its bit is set again.
        c.gather(&[3], &mut out).unwrap();
        // Next eviction must take an untouched row (row 2, at the hand), not
        // the freshly touched row 3.
        c.gather(&[6], &mut out).unwrap();
        let before = c.stats();
        c.gather(&[3], &mut out).unwrap();
        let after = c.stats();
        assert_eq!(
            after.hits,
            before.hits + 1,
            "the touched row was evicted ahead of untouched ones"
        );
    }
}
