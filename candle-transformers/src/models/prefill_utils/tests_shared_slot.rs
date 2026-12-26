//! Checks that one prefill launch can serve many rows over one slot, each
//! writing into a gap in the middle of it (`docs/knots_and_twigs.md` §3.4).
//!
//! The rows share one slice array and one position map and differ in where they
//! begin, so each reads the slot up to its own tokens and writes at them. A
//! launch that selects nothing writes the gaps and reads nothing, which is how a
//! row comes to read what a row ahead of it wrote. The slot starts out holding
//! other values in its gaps, so a row that read a gap too early would show.

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::time::Instant;

    use candle::{DType, Device, Result, Tensor};
    use candle_nn::kv_cache::{
        ChunkedKvBacking, KvCache, PrefillLaunchBounds, PREFILL_KV_STAGE_CHUNK_POSITIONS,
        PREFILL_KV_STAGE_MIN_Q_LEN,
    };
    use candle_nn::rotary_emb::rope;

    use super::super::int8_prefill::paged_prefill_attn_varlen_chunks;
    use super::super::kv_stage::PrefillLaunchCut;
    use super::super::shared_row::SharedRow;
    use super::super::shared_rows::{SharedAttention, SharedRows};
    use super::super::tests_support::tests::{
        make_test_rope, max_abs_error, reference_attention, test_inv_freq,
    };
    use crate::models::gpu_test_lock::gpu_serial;
    use crate::models::qsa_selection::QsaSelection;
    use crate::models::slot_header::{SlotHeaderHost, SLOT_HEADER_BYTES};
    use crate::models::slot_state::{tensor_u8_device_ptr, SlotTokenLayout};

    const HEAD_DIM: usize = 256;
    const N_KV_HEAD: usize = 2;
    const RATIO: usize = 4;

    /// The first position of a row and how many tokens it holds.
    type Gap = (usize, usize);

    fn noise(heads: usize, len: usize, device: &Device) -> Result<Tensor> {
        Tensor::randn(0f32, 1f32, (len, heads, HEAD_DIM), device)?.to_dtype(DType::BF16)
    }

    /// `[len, heads, dim]` as the backing takes and gives it.
    fn by_head(t: &Tensor) -> Result<Tensor> {
        t.transpose(0, 1)?.unsqueeze(0)?.contiguous()
    }

    /// One slot whose every position holds a value.
    struct Slot {
        backing: ChunkedKvBacking,
        cache: KvCache,
        tokens: usize,
    }

    impl Slot {
        fn holding(k: &Tensor, v: &Tensor) -> Result<Self> {
            let tokens = k.dim(0)?;
            let backing = ChunkedKvBacking::new(
                1,
                N_KV_HEAD,
                HEAD_DIM,
                DType::BF16,
                k.device(),
                tokens + 32,
            )?;
            // An empty chunk follows, where a slot at work writes next.
            backing.ensure_for_offset(0, 0, tokens + 1)?;
            backing.write_contiguous(0, 0, &by_head(k)?, &by_head(v)?)?;
            let mut cache = KvCache::new(2, tokens);
            cache.force_dtype(DType::BF16);
            cache.set_chunked_backing(&backing, 0, None)?;
            cache.set_current_seq_len(tokens)?;
            Ok(Self {
                backing,
                cache,
                tokens,
            })
        }

        /// One launch of `gaps`' rows, `q`, `k` and `v` packed in their order,
        /// every header naming the one slice array and the one map.
        fn launch(
            &mut self,
            gaps: &[Gap],
            (q, k, v): (&Tensor, &Tensor, &Tensor),
            sel: Option<&QsaSelection>,
        ) -> Result<Tensor> {
            let device = q.device();
            let rungs = make_test_rope(HEAD_DIM, device)?;
            let generation = self.backing.begin_stager_generation_required();
            let arenas = self
                .cache
                .k_cache()
                .chunked_resolve_arena_info()
                .expect("a chunked cache")?;
            let (slots, _pins, _) = KvCache::sync_chunked_slot_states(
                &[&mut self.cache],
                &[self.tokens],
                &arenas,
                &generation,
            )?;
            let (slices_ptr, n_slices, write_slice) = slots[0];
            let mut chunks: Vec<(u16, u16)> = Vec::new();
            self.cache.k_cache().chunked_visit_live_chunks(|it| {
                chunks.extend(it.map(|c| (c.offset, c.token_count)))
            });
            let map = SlotTokenLayout::new(chunks, 0, 32).position_map();
            assert_eq!(map.len(), self.tokens, "the map covers the slot");
            let map: Vec<u8> = map.iter().flat_map(|e| e.to_le_bytes()).collect();
            let n = map.len();
            let map = Tensor::from_vec(map, n, device)?;
            let position_map_ptr = tensor_u8_device_ptr(&map)?;

            let mut headers = Vec::with_capacity(gaps.len() * SLOT_HEADER_BYTES);
            for &(at, len) in gaps {
                SlotHeaderHost {
                    n_slices,
                    write_slice,
                    slices_ptr,
                    position_map_ptr,
                    rope_rung: rungs.rung_for(at + len)?,
                    fresh_pos: at as u32,
                }
                .write(&mut headers);
            }
            let n = headers.len();
            let headers = Tensor::from_vec(headers, n, device)?;

            let q_lens: Vec<usize> = gaps.iter().map(|g| g.1).collect();
            let offsets: Vec<usize> = gaps.iter().map(|g| g.0).collect();
            let mut starts = vec![0u32];
            for &len in &q_lens {
                starts.push(starts.last().unwrap() + len as u32);
            }
            let u32s = |v: Vec<u32>| {
                let n = v.len();
                Tensor::from_vec(v, n, device)
            };
            let out = paged_prefill_attn_varlen_chunks(
                None,
                q,
                &u32s(starts)?,
                &u32s(q_lens.iter().map(|&l| l as u32).collect())?,
                &u32s(gaps.iter().map(|g| (g.0 + g.1) as u32).collect())?,
                k,
                v,
                tensor_u8_device_ptr(&headers)?,
                DType::BF16,
                q.dim(1)?,
                N_KV_HEAD,
                HEAD_DIM,
                1.0 / (HEAD_DIM as f32).sqrt(),
                &rungs,
                false,
                q_lens.iter().copied().max().unwrap(),
                PrefillLaunchCut::new(
                    &q_lens,
                    &offsets,
                    q.dim(1)?,
                    N_KV_HEAD,
                    HEAD_DIM,
                    PrefillLaunchBounds::PRODUCTION,
                ),
                sel,
            )?;
            // The headers, the map and the generation outlive the launch.
            device.synchronize()?;
            Ok(out)
        }

        /// `gaps`' rows written and then read, through production's tables.
        fn attend(
            &mut self,
            gaps: &[Gap],
            (q, k, v): (&Tensor, &Tensor, &Tensor),
            sel: Option<&QsaSelection>,
        ) -> Result<Tensor> {
            let device = q.device();
            let rungs = make_test_rope(HEAD_DIM, device)?;
            let generation = self.backing.begin_stager_generation_required();
            let rows = gaps
                .iter()
                .map(|&(at, len)| SharedRow {
                    token: at,
                    position: at,
                    len,
                })
                .collect();
            let shared = SharedRows::new(&self.cache, rows, &generation, device, None)?;
            let shape = SharedAttention {
                n_head: q.dim(1)?,
                n_kv_head: N_KV_HEAD,
                head_dim: HEAD_DIM,
                rope: &rungs,
                rope_interleaved: false,
            };
            let out = shared.attend(None, &mut self.cache, (q, k, v), shape, &generation, sel)?;
            // The tables and the generation outlive the launches.
            device.synchronize()?;
            Ok(out)
        }

        /// K and V of `[at, at + len)`, as bits.
        fn bits(&self, (at, len): Gap) -> Result<(Vec<f32>, Vec<f32>)> {
            let (k, v) = self.backing.read_contiguous(0, at, len)?;
            let bits = |t: Tensor| t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
            Ok((bits(k)?, bits(v)?))
        }
    }

    /// A selection under which no row reads a position.
    fn nothing(rows: usize, device: &Device) -> Result<QsaSelection> {
        QsaSelection::new(
            Tensor::zeros((rows, 1), DType::U32, device)?,
            Tensor::zeros(rows, DType::U32, device)?,
            RATIO,
        )
    }

    /// A selection under which each query of `gaps` reads the newest `most`
    /// blocks at or before itself.
    fn newest(gaps: &[Gap], most: usize, device: &Device) -> Result<QsaSelection> {
        let (mut entries, mut counts) = (Vec::new(), Vec::new());
        for pos in gaps.iter().flat_map(|&(at, len)| at..at + len) {
            let last = pos / RATIO;
            let first = (last + 1).saturating_sub(most);
            entries.extend((first..=last).map(|b| {
                let cells = if b == last { pos % RATIO } else { RATIO - 1 };
                (b << 2 | cells) as u32
            }));
            let n = last + 1 - first;
            entries.extend(std::iter::repeat_n(0, most - n));
            counts.push(n as u32);
        }
        let rows = counts.len();
        QsaSelection::new(
            Tensor::from_vec(entries, (rows, most), device)?,
            Tensor::from_vec(counts, rows, device)?,
            RATIO,
        )
    }

    /// Plain attention of the queries at `gap` over `k` and `v`, whole and in
    /// order, everything rotated at its own position.
    fn reference(q: &Tensor, k: &Tensor, v: &Tensor, (at, len): Gap) -> Result<Tensor> {
        let inv = test_inv_freq(HEAD_DIM);
        let rotated = |t: &Tensor, from: usize| -> Result<Tensor> {
            let n = t.dim(2)?;
            let angles: Vec<f64> = (from..from + n)
                .flat_map(|p| inv.iter().map(move |&f| p as f64 * f as f64))
                .collect();
            let table = |f: fn(f64) -> f64| {
                let v: Vec<f32> = angles.iter().map(|&a| f(a) as f32).collect();
                Tensor::from_vec(v, (n, HEAD_DIM / 2), t.device())
            };
            rope(
                &t.to_dtype(DType::F32)?,
                &table(f64::cos)?,
                &table(f64::sin)?,
            )
        };
        let k = by_head(&k.narrow(0, 0, at + len)?)?;
        let v = by_head(&v.narrow(0, 0, at + len)?)?;
        let heads = q.dim(1)?;
        let out = reference_attention(
            &rotated(&by_head(q)?, at)?,
            &rotated(&k, 0)?,
            &v,
            heads,
            N_KV_HEAD,
            HEAD_DIM,
            at,
        )?;
        out.squeeze(0)?.transpose(0, 1)?.contiguous()
    }

    /// `whole` with `gaps`' rows taken from `fresh`.
    fn filled(whole: &Tensor, fresh: &Tensor, gaps: &[Gap]) -> Result<Tensor> {
        let (mut parts, mut at, mut row) = (Vec::new(), 0, 0);
        for &(start, len) in gaps {
            if start > at {
                parts.push(whole.narrow(0, at, start - at)?);
            }
            parts.push(fresh.narrow(0, row, len)?);
            (at, row) = (start + len, row + len);
        }
        let end = whole.dim(0)?;
        if end > at {
            parts.push(whole.narrow(0, at, end - at)?);
        }
        Tensor::cat(&parts, 0)
    }

    /// **Rows sharing a slot are the rows computed one at a time, in order**
    /// ([`SharedRows`]). One launch fills the gaps and the next reads them: every
    /// row then sees the ones ahead of it as they are now, dense or through a
    /// selection. The gaps hold what was written, and every other position the
    /// bits it held. One gap is a chunk, one lies inside a chunk, one runs over
    /// two.
    #[test]
    fn rows_sharing_a_slot_are_the_rows_one_at_a_time() -> Result<()> {
        rows_are_themselves_alone(224, &[(32, 32), (70, 20), (120, 40)])
    }

    /// **A row long enough to be staged is a row like any other**, beside short ones and
    /// beside another: the launch stages the keys and values ahead of it.
    #[test]
    fn a_long_row_among_short_ones_is_itself_alone() -> Result<()> {
        let long = PREFILL_KV_STAGE_MIN_Q_LEN + 44;
        rows_are_themselves_alone(
            1408,
            &[(40, 20), (96, long), (440, 33), (600, long), (1300, 60)],
        )
    }

    fn rows_are_themselves_alone(tokens: usize, gaps: &[Gap]) -> Result<()> {
        let _gpu = gpu_serial();
        let device = Device::new_cuda(0)?;
        let heads = 8;
        let rows: usize = gaps.iter().map(|g| g.1).sum();
        let (k0, v0) = (
            noise(N_KV_HEAD, tokens, &device)?,
            noise(N_KV_HEAD, tokens, &device)?,
        );
        let q = noise(heads, rows, &device)?;
        let (k, v) = (
            noise(N_KV_HEAD, rows, &device)?,
            noise(N_KV_HEAD, rows, &device)?,
        );

        let mut shared = Slot::holding(&k0, &v0)?;
        // Everything between the gaps.
        let mut end = 0;
        let mut sealed: Vec<Gap> = Vec::new();
        for &(at, len) in gaps.iter().chain([&(tokens, 0)]) {
            if at > end {
                sealed.push((end, at - end));
            }
            end = at + len;
        }
        let stands = |s: &Slot| -> Result<Vec<_>> { sealed.iter().map(|&g| s.bits(g)).collect() };
        let before = stands(&shared)?;
        let dense = shared.attend(gaps, (&q, &k, &v), None)?;
        let mut row = 0;
        for &(at, len) in gaps {
            let want = |t: &Tensor| {
                by_head(&t.narrow(0, row, len)?)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()
            };
            assert!(
                shared.bits((at, len))? == (want(&k)?, want(&v)?),
                "gap {at}"
            );
            row += len;
        }
        let selected = shared.attend(
            gaps,
            (&q, &k, &v),
            Some(&newest(gaps, tokens / RATIO, &device)?),
        )?;
        assert!(before == stands(&shared)?);

        let mut alone = Slot::holding(&k0, &v0)?;
        let (k1, v1) = (filled(&k0, &k, gaps)?, filled(&v0, &v, gaps)?);
        let mut row = 0;
        for &gap in gaps {
            let part = |t: &Tensor| t.narrow(0, row, gap.1);
            let (q, k, v) = (part(&q)?, part(&k)?, part(&v)?);
            // The same row on a slot whose gaps were never filled.
            let unfilled = Slot::holding(&k0, &v0)?.launch(&[gap], (&q, &k, &v), None)?;
            let one = alone.launch(&[gap], (&q, &k, &v), None)?;
            let (dense, selected) = (part(&dense)?, part(&selected)?);
            let exact = reference(&q, &k1, &v1, gap)?;
            let far = max_abs_error(&unfilled, &one)?;
            let (d, s, r) = (
                max_abs_error(&dense, &one)?,
                max_abs_error(&selected, &one)?,
                max_abs_error(&dense, &exact)?,
            );
            println!(
                "gap {gap:?}: dense {d:.4} selected {s:.4} reference {r:.4} unfilled {far:.4}"
            );
            assert!(
                d < 0.05 && s < 0.05,
                "{gap:?}: {d} and {s} from the row alone"
            );
            assert!(r < 0.1, "{gap:?}: {r} from the reference");
            // The first row has none ahead of it; the others read theirs.
            assert_eq!(far > 0.05, gap != gaps[0], "{gap:?}: {far}");
            row += gap.1;
        }
        Ok(())
    }

    /// **Long rows are themselves alone past the first window of keys a launch stages**,
    /// where one is cut into windows and carries its softmax between them, a row for each
    /// long row and none for the short ones among them.
    #[test]
    fn long_rows_past_a_key_window_are_themselves_alone() -> Result<()> {
        let _gpu = gpu_serial();
        let device = Device::new_cuda(0)?;
        let (heads, tokens) = (16, 2 * PREFILL_KV_STAGE_CHUNK_POSITIONS + 4096);
        let long = PREFILL_KV_STAGE_MIN_Q_LEN + 44;
        let gaps = [
            (1000, 200),
            (20_000, long),
            (34_000, 40),
            (40_000, long),
            (50_001, 77),
            (66_000, long + 13),
            (69_000, 60),
        ];
        let rows: usize = gaps.iter().map(|g| g.1).sum();
        let (k0, v0) = (
            noise(N_KV_HEAD, tokens, &device)?,
            noise(N_KV_HEAD, tokens, &device)?,
        );
        let q = noise(heads, rows, &device)?;
        let (k, v) = (
            noise(N_KV_HEAD, rows, &device)?,
            noise(N_KV_HEAD, rows, &device)?,
        );
        let mut slot = Slot::holding(&k0, &v0)?;
        for most in [None, Some(512)] {
            let sel = |g: &[Gap]| most.map(|m| newest(g, m, &device)).transpose();
            let together = slot.attend(&gaps, (&q, &k, &v), sel(&gaps)?.as_ref())?;
            let mut row = 0;
            for gap in gaps {
                let part = |t: &Tensor| t.narrow(0, row, gap.1);
                let (q, k, v) = (part(&q)?, part(&k)?, part(&v)?);
                let alone = slot.launch(&[gap], (&q, &k, &v), sel(&[gap])?.as_ref())?;
                let d = max_abs_error(&part(&together)?, &alone)?;
                println!("{gap:?} of {tokens}, {most:?} blocks: {d:.4} from alone");
                assert!(d < 0.05, "{gap:?}: {d}");
                row += gap.1;
            }
        }
        Ok(())
    }

    /// What the launch that only writes costs beside the one that reads: 128
    /// anchors of 40 tokens over a slot of 65,536, 512 blocks a query. Run it
    /// alone, for the figures it prints.
    #[test]
    #[ignore = "a measurement: run it alone on a quiet card"]
    fn time_the_launch_that_selects_nothing() -> Result<()> {
        let _gpu = gpu_serial();
        let device = Device::new_cuda(0)?;
        let (heads, tokens) = (24, 65_536);
        let gaps: Vec<Gap> = (0..128).map(|i| (4096 + i * 480, 40)).collect();
        let rows = gaps.len() * 40;
        let mut slot = Slot::holding(
            &noise(N_KV_HEAD, tokens, &device)?,
            &noise(N_KV_HEAD, tokens, &device)?,
        )?;
        let q = noise(heads, rows, &device)?;
        let (k, v) = (
            noise(N_KV_HEAD, rows, &device)?,
            noise(N_KV_HEAD, rows, &device)?,
        );
        let (none, all) = (nothing(rows, &device)?, newest(&gaps, 512, &device)?);
        device.synchronize()?;
        for (label, sel) in [("nothing", &none), ("512 blocks", &all)] {
            let mut ms = Vec::new();
            for _ in 0..12 {
                let began = Instant::now();
                slot.launch(&gaps, (&q, &k, &v), Some(sel))?;
                ms.push(began.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(f64::total_cmp);
            println!(
                "{rows} rows, {label}: median {:.2} ms, least {:.2}",
                ms[6], ms[0]
            );
        }
        Ok(())
    }
}
