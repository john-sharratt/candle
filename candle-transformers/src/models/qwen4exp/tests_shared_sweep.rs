//! Rows computed inside a sequence, on the released model
//! (`docs/knots_and_twigs.md` §3.4): against the same tokens prefilled where they
//! stand.

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::cmp::Reverse;
    use std::collections::BTreeMap;
    use std::time::Instant;

    use candle::{DType, Device, Result, Tensor};
    use candle_nn::kv_cache::{
        ArenaFormatTag, CompressionPolicy, KvFormat, QuantFormat, SealedChunk, SealedSequence,
        CHUNK_SIZE,
    };

    use super::super::tests_gate::tests::{tokenizer_json, uncensored_pack};
    use super::super::{Qwen4ExpBatched, Qwen4ExpGpu};
    use crate::models::batched_inference::{
        BatchedConfig, BatchedInferenceSession, ManagedBatchedModel,
    };
    use crate::models::delta_net::ExportedLayerState;
    use crate::models::piece_key::PieceKey;
    use crate::models::prefill_utils::SharedRow;
    use crate::models::profile::{gpu_drain_blocking, pipeline_snapshot_and_reset};
    use crate::models::wave_driver::WaveSweep;

    /// The layers a sweep runs: all, the draft head behind them.
    const LAYERS: usize = 40;
    /// The last position the rope's first rung serves.
    const RUNG: usize = 262_144;
    /// The level production seals a section at.
    const LEVEL: u8 = 5;
    /// Tokens left empty ahead of a pass's first row in its first chunk.
    const LEAD: usize = 20;
    const TEXT: &str = include_str!("wave/wave_sweep.rs");

    fn prefill(
        model: &Qwen4ExpBatched,
        session: &mut BatchedInferenceSession,
        seq: usize,
        ids: &[u32],
    ) -> Result<()> {
        prefill_by(model, session, seq, ids, 1024)
    }

    /// Prefill `ids`, `width` tokens a wave.
    fn prefill_by(
        model: &Qwen4ExpBatched,
        session: &mut BatchedInferenceSession,
        seq: usize,
        ids: &[u32],
        width: usize,
    ) -> Result<()> {
        let n = ManagedBatchedModel::num_layers(model);
        for part in ids.chunks(width) {
            let t = Tensor::from_vec(part.to_vec(), (1, part.len()), &Device::Cpu)?;
            let step = model.forward_wave(session, &[], &[], &[seq], &[t], &[], &[], 0, n, None)?;
            drop(step);
            session.advance_sequence(seq, part.len())?;
        }
        Ok(())
    }

    /// The keys and values of `[at, at + len)` on every KV layer the sweep runs.
    fn rows_of(
        model: &Qwen4ExpBatched,
        session: &BatchedInferenceSession,
        seq: usize,
        at: usize,
        len: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let (_, kv) = model.kv_layer_range(0, LAYERS);
        let mut out = Vec::new();
        for backing in &session.backings()[..kv] {
            let (k, v) = backing.read_contiguous(seq, at, len)?;
            for t in [k, v] {
                out.push(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?);
            }
        }
        Ok(out)
    }

    /// How far `a` lies from `b`, each side of each layer: the length of the
    /// difference over `b`'s.
    fn apart(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<f32> {
        a.iter()
            .zip(b)
            .map(|(a, b)| {
                let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
                let n: f32 = b.iter().map(|y| y * y).sum();
                (d / n).sqrt()
            })
            .collect()
    }

    /// How far a layer's recurrent memory `a` lies from `b`, as [`apart`] has it.
    fn state_apart(a: &ExportedLayerState, b: &ExportedLayerState) -> f32 {
        let of = |s: &ExportedLayerState| -> Vec<f32> {
            let words = s.state.chunks_exact(4);
            words
                .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .collect()
        };
        worst(&apart(&[of(a)], &[of(b)]))
    }

    fn worst(v: &[f32]) -> f32 {
        v.iter().copied().fold(0.0, f32::max)
    }

    /// Prefill `rows`' tokens in their places in `seq`'s slot, on fresh chunks.
    fn place(
        model: &Qwen4ExpBatched,
        session: &mut BatchedInferenceSession,
        seq: usize,
        rows: &[SharedRow],
        ids: &[u32],
    ) -> Result<()> {
        // One chunk after another whatever row they are of, from inside the first, so a
        // row's slices start and end inside chunks.
        let all: usize = rows.iter().map(|r| r.len).sum();
        for backing in session.backings() {
            let open = backing.open_chunks(LEAD + all)?;
            let mut at = LEAD;
            for r in rows {
                let mut slices = Vec::new();
                let end = at + r.len;
                while at < end {
                    let from = at % CHUNK_SIZE;
                    let len = (CHUNK_SIZE - from).min(end - at);
                    slices.push(SealedChunk {
                        offset: from as u16,
                        token_count: len as u16,
                        ..open.chunks[at / CHUNK_SIZE].clone()
                    });
                    at += len;
                }
                let row = SealedSequence {
                    chunks: slices,
                    token_count: r.len,
                    ..open.clone()
                };
                // The blocks its tokens are now in: the ones before it may be more.
                let mut held = 0;
                let mut blocks = Vec::new();
                for (i, c) in backing.record_turn(seq)?.chunks.iter().enumerate() {
                    if held >= r.token && held < r.end() {
                        blocks.push(i);
                    }
                    held += usize::from(c.token_count);
                }
                let (from, to) = (blocks[0], blocks[blocks.len() - 1] + 1);
                backing.splice_sequence_blocks(seq, from, to, &row)?;
            }
        }
        session.trim_empty_tail_chunks(seq)?;
        for backing in session.backings() {
            backing.push_empty_writer_chunk(seq)?;
        }
        let input: Vec<u32> = rows
            .iter()
            .flat_map(|r| ids[r.token..r.end()].iter().copied())
            .collect();
        let n = input.len();
        let input = Tensor::from_vec(input, (1, n), &Device::Cpu)?;
        session.place_prefill(seq, rows.to_vec())?;
        let ran = model.forward_wave(
            session,
            &[],
            &[],
            &[seq],
            &[input],
            &[],
            &[],
            0,
            LAYERS,
            None,
        );
        session.prefill_landed(seq);
        ran.map(drop)
    }

    fn row(token: usize, len: usize) -> SharedRow {
        SharedRow {
            token,
            position: token,
            len,
        }
    }

    /// How many times over the text of the rows stands again after them.
    const FOLLOWING: usize = 6;

    /// The tokens a sequence holds ahead of its hole.
    const AHEAD: usize = 512;

    /// A sequence of `ids`, `hole` positions left empty behind the first [`AHEAD`].
    fn holding(
        model: &Qwen4ExpBatched,
        session: &mut BatchedInferenceSession,
        ids: &[u32],
        hole: usize,
    ) -> Result<usize> {
        let seq = session.create_sequence()?;
        prefill(model, session, seq, &ids[..AHEAD])?;
        if hole > 0 {
            model.close_positional_page(seq)?;
            session.trim_empty_tail_chunks(seq)?;
            session.seal_writer_boundary(seq)?;
            session.push_sequence_position_gap(seq, hole)?;
            model.push_positional_gap(seq, hole)?;
        }
        prefill(model, session, seq, &ids[AHEAD..])?;
        Ok(seq)
    }

    #[test]
    #[ignore = "loads the Qwen4-35B routed pack; GPU, the card alone. Run with: cargo test \
                --release --features cuda -p candle-transformers --lib \
                qwen4exp::tests_shared_sweep -- --ignored --nocapture --test-threads=1"]
    fn rows_inside_a_sequence_are_the_rows_prefilled_there() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let model = Qwen4ExpBatched::new(Qwen4ExpGpu::load(&uncensored_pack(&device)?, &device)?)?;
        let tok = tokenizers::Tokenizer::from_bytes(tokenizer_json()?.as_bytes())
            .map_err(|e| candle::Error::Msg(e.to_string()))?;
        let ids = tok
            .encode(TEXT, false)
            .map_err(|e| candle::Error::Msg(e.to_string()))?
            .get_ids()
            .to_vec();
        let mut session = model.create_batched_session(BatchedConfig::default())?;

        // A stretch of text cut into places that meet, against the same stretch
        // prefilled: the state runs on through both, so they are one computation.
        // Below the selection's budget and past it.
        let n = ids.len() / CHUNK_SIZE * CHUNK_SIZE;
        // And past the positions its rope's first rung serves, one row staged.
        let cases = [
            (1024, 256, 4, 0),
            (n - 512, 512, 8, 0),
            (n - 640, 640, 2, RUNG),
        ];
        for (at, len, cuts, hole) in cases {
            let whole = holding(&model, &mut session, &ids[..at], hole)?;
            prefill(&model, &mut session, whole, &ids[at..at + len])?;
            let truth = rows_of(&model, &session, whole, at, len)?;

            // The same tokens ahead, then the stretch as it was sealed, its index with
            // it, its rows not yet written.
            let inside = holding(&model, &mut session, &ids[..at], hole)?;
            let page = model
                .seal_positional_range(whole, at + hole)?
                .ok_or_else(|| candle::Error::msg("no index to seal"))?;
            model.close_positional_page(inside)?;
            model.push_positional_state(inside, &page, &PieceKey::of(&page))?;
            session.trim_empty_tail_chunks(inside)?;
            session.seal_writer_boundary(inside)?;
            let blocks = (at / CHUNK_SIZE, (at + len) / CHUNK_SIZE);
            let tail = session
                .backings()
                .iter()
                .map(|b| b.record_turn_blocks(whole, blocks.0, blocks.1))
                .collect::<Result<Vec<_>>>()?;
            session.inject_sealed_at_tail(inside, &tail)?;
            // Text after the last row, which no row sees.
            for _ in 0..FOLLOWING {
                session.inject_sealed_at_tail(inside, &tail)?;
                model.push_positional_state(inside, &page, &PieceKey::of(&page))?;
            }
            let step = len / cuts;
            let rows: Vec<SharedRow> = (0..cuts)
                .map(|i| SharedRow {
                    position: at + i * step + hole,
                    ..row(at + i * step, step)
                })
                .collect();
            place(&model, &mut session, inside, &rows, &ids)?;
            let got = apart(&rows_of(&model, &session, inside, at, len)?, &truth);
            println!("{len} tokens at {at} + {hole} in {cuts} places, from a prefill: {got:.5?}");
            assert!(worst(&got) < 0.05, "{got:?}");
        }

        // Rows spread through a sequence, each of its own length, on either side of the
        // rung's end: written where they stand, and nothing else.
        let hole = RUNG - n / 2;
        let deep = holding(&model, &mut session, &ids[..n], hole)?;
        session.trim_empty_tail_chunks(deep)?;
        session.seal_writer_boundary(deep)?;
        let sealed = rows_of(&model, &session, deep, 0, n)?;
        let rows: Vec<SharedRow> = (1..13)
            .map(|i| {
                let at = i * n / 14 / CHUNK_SIZE * CHUNK_SIZE;
                SharedRow {
                    position: at + hole,
                    ..row(at, CHUNK_SIZE * (1 + i % 9))
                }
            })
            .collect();
        device.synchronize()?;
        let began = Instant::now();
        place(&model, &mut session, deep, &rows, &ids)?;
        device.synchronize()?;
        println!("{} places in {n} tokens: {:?}", rows.len(), began.elapsed());
        let after = rows_of(&model, &session, deep, 0, n)?;
        let part = |of: &[Vec<f32>], r: SharedRow| -> Vec<Vec<f32>> {
            // `[1, heads, tokens, width]`, so a row is a stretch of each head.
            of.iter()
                .map(|t| {
                    let heads = model.model.cfg.num_kv_heads;
                    let width = t.len() / heads / n;
                    (0..heads)
                        .flat_map(|h| {
                            let at = (h * n + r.token) * width;
                            t[at..at + r.len * width].iter().copied()
                        })
                        .collect()
                })
                .collect()
        };
        let mut at = 0;
        for r in rows.iter().copied().chain([row(n, 0)]) {
            if r.token > at {
                let between = row(at, r.token - at);
                assert!(
                    part(&after, between) == part(&sealed, between),
                    "{between:?}"
                );
            }
            if r.len > 0 {
                assert!(part(&after, r) != part(&sealed, r), "{r:?} was not written");
            }
            at = r.end();
        }
        Ok(())
    }

    /// **What a pass of knots and fences costs in a range as deep as a conversation's**,
    /// beside a prefill of as many tokens at its end, over the range as it is stored: a
    /// text laid forty times over, 308,000 tokens, native, at production's level, and
    /// with every block in Q8. Each part of a pass is timed under the `profile` feature.
    #[test]
    #[ignore = "loads the Qwen4-35B routed pack; GPU, the card alone. Run with: cargo test \
                --release --features cuda,profile -p candle-transformers --lib \
                qwen4exp::tests_shared_sweep -- --ignored --nocapture --test-threads=1"]
    fn a_wave_of_rows_is_written_through_a_deep_range() -> Result<()> {
        const TIMES: usize = 40;
        /// Tokens of a pass, and of the prefill beside it.
        const PASS: usize = 6144;
        let device = Device::new_cuda(0)?;
        let model = Qwen4ExpBatched::new(Qwen4ExpGpu::load(&uncensored_pack(&device)?, &device)?)?;
        let tok = tokenizers::Tokenizer::from_bytes(tokenizer_json()?.as_bytes())
            .map_err(|e| candle::Error::Msg(e.to_string()))?;
        let mut ids = tok
            .encode(TEXT, false)
            .map_err(|e| candle::Error::Msg(e.to_string()))?
            .get_ids()
            .to_vec();
        let text = ids.len() / CHUNK_SIZE * CHUNK_SIZE;
        ids.truncate(text);
        let writer = KvFormat::Quantized(QuantFormat::R16);
        let mut session = model.create_batched_session(BatchedConfig {
            k_format: writer,
            v_format: writer,
            compression_level: Some(LEVEL),
            ..BatchedConfig::default()
        })?;
        let whole = session.create_sequence()?;
        prefill(&model, &mut session, whole, &ids)?;
        let page = model
            .seal_positional_range(whole, 0)?
            .ok_or_else(|| candle::Error::msg("no index to seal"))?;
        session.trim_empty_tail_chunks(whole)?;
        let native = session
            .backings()
            .iter()
            .map(|b| b.record_turn(whole))
            .collect::<Result<Vec<_>>>()?;
        let all: Vec<u32> = ids.iter().copied().cycle().take(text * TIMES).collect();

        // Knots of one to nine chunks, fences of one, as far apart as fills the range.
        let lens = [5, 1, 2, 1, 1, 1, 2, 1, 9, 1, 1, 2, 1, 1, 1, 1];
        let mut rows: Vec<SharedRow> = Vec::new();
        while rows.iter().map(|r| r.len).sum::<usize>() < PASS {
            let i = rows.len();
            rows.push(row(
                (i * 96 + 1) * CHUNK_SIZE,
                lens[i % lens.len()] * CHUNK_SIZE,
            ));
        }
        let bytes = |s: &[SealedSequence]| -> u64 {
            s.iter().flat_map(|l| &l.chunks).map(|c| c.byte_size).sum()
        };
        let timed = |what: &str, began: Instant| -> Result<()> {
            device.synchronize()?;
            gpu_drain_blocking();
            println!("{what}: {:?}", began.elapsed());
            let mut parts = pipeline_snapshot_and_reset().entries;
            parts.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (name, ms, count) in parts.iter().take(40) {
                println!("  {ms:9.1} ms {count:6} {name}");
            }
            Ok(())
        };
        let uniform = |format| {
            CompressionPolicy::new(LEVEL)
                .with_override_k_quant(Some(format))
                .with_override_v_quant(Some(format))
        };
        // How many heads of the blocks hold one format a side, which the kernel's
        // four-token decode asks for, and the formats those and the others hold.
        let shape = |layers: &[SealedSequence]| {
            let (mut one, mut heads) = (0usize, 0usize);
            let mut sides: BTreeMap<(char, Vec<u8>), usize> = BTreeMap::new();
            for c in layers.iter().flat_map(|l| &l.chunks) {
                for (k, v) in c.k_fmt.chunks(4).zip(c.v_fmt.chunks(4)) {
                    heads += 1;
                    let same = |f: &[u8]| f.iter().all(|t| *t == f[0]);
                    one += usize::from(same(k) && same(v));
                    *sides.entry(('k', k.to_vec())).or_default() += 1;
                    *sides.entry(('v', v.to_vec())).or_default() += 1;
                }
            }
            let mut sides: Vec<_> = sides.into_iter().collect();
            sides.sort_by_key(|(_, n)| Reverse(*n));
            println!("  {one} of {heads} heads in one format a side");
            for ((side, f), n) in sides.iter().take(12) {
                let names: Vec<_> = f.iter().map(|&t| ArenaFormatTag::from_u8(t)).collect();
                println!("  {n:7} {side} {names:?}");
            }
        };
        for (stored, policy) in [
            ("native", None),
            ("level 5", Some(CompressionPolicy::new(LEVEL))),
            ("q4", Some(uniform(QuantFormat::Q4_0))),
            ("q8", Some(uniform(QuantFormat::Q8_0))),
        ] {
            let mut sealed = native.clone();
            let began = Instant::now();
            if let Some(policy) = policy {
                while let Some(done) = session.gap_quantize_sealed(&policy, &sealed)? {
                    sealed = done.seqs;
                    if done.installed == 0 {
                        break;
                    }
                }
            }
            println!(
                "{stored}: {} bytes of {} in {:?}",
                bytes(&sealed),
                bytes(&native),
                began.elapsed()
            );
            shape(&sealed);
            // The rows enter on the state the text leaves.
            let deep = session.create_sequence()?;
            prefill(&model, &mut session, deep, &ids)?;
            model.close_positional_page(deep)?;
            session.trim_empty_tail_chunks(deep)?;
            session.seal_writer_boundary(deep)?;
            for _ in 1..TIMES {
                session.inject_sealed_at_tail(deep, &sealed)?;
                model.push_positional_state(deep, &page, &PieceKey::of(&page))?;
            }
            for round in 0..2 {
                pipeline_snapshot_and_reset();
                let began = Instant::now();
                prefill_by(&model, &mut session, deep, &all[..PASS], PASS)?;
                timed(
                    &format!("{stored}, {PASS} tokens at the end, {round}"),
                    began,
                )?;
            }
            let of: usize = rows.iter().map(|r| r.len).sum();
            let began = Instant::now();
            place(&model, &mut session, deep, &rows, &all)?;
            timed(
                &format!("{stored}, {of} tokens in {} places", rows.len()),
                began,
            )?;
            let at = rows[rows.len() - 1];
            let got = rows_of(&model, &session, deep, at.token, at.len)?;
            assert!(got.iter().flatten().all(|x| x.is_finite()));
            session.free_sequence(deep)?;
        }
        Ok(())
    }

    /// Files of this crate, one after another: a text that does not repeat.
    const FILES: [&str; 9] = [
        include_str!("wave/layers.rs"),
        include_str!("wave/recurrent.rs"),
        include_str!("wave/wave_sweep.rs"),
        include_str!("indexer/select.rs"),
        include_str!("indexer/cache.rs"),
        include_str!("wave/model_core.rs"),
        include_str!("indexer/score.rs"),
        include_str!("indexer/append.rs"),
        include_str!("model.rs"),
    ];

    /// **The state inside a run of live rows, from the last of them.** A run reads rows of
    /// 96 tokens, one in every 512 of a long text, on from the state its first 1,024
    /// leave. At a place in it the state is made again from the `n` live tokens before
    /// that place alone, started from nothing, from the first text's state and from the
    /// run's own last one, and the rows after are read on from it: how far each stands
    /// from the run's, and how far the rows' keys and values do.
    #[test]
    #[ignore = "loads the Qwen4-35B routed pack; GPU, the card alone. Run with: cargo test \
                --release --features cuda -p candle-transformers --lib \
                qwen4exp::tests_shared_sweep -- --ignored --nocapture --test-threads=1"]
    fn a_state_is_made_again_from_the_rows_before_it() -> Result<()> {
        const PROMPT: usize = 1024;
        const EVERY: usize = 512;
        const ROW: usize = 96;
        /// Rows a pass.
        const PASS: usize = 16;
        /// Rows read on from the state made again.
        const AFTER: usize = 8;
        let device = Device::new_cuda(0)?;
        let model = Qwen4ExpBatched::new(Qwen4ExpGpu::load(&uncensored_pack(&device)?, &device)?)?;
        let tok = tokenizers::Tokenizer::from_bytes(tokenizer_json()?.as_bytes())
            .map_err(|e| candle::Error::Msg(e.to_string()))?;
        let mut ids = tok
            .encode(FILES.concat(), false)
            .map_err(|e| candle::Error::Msg(e.to_string()))?
            .get_ids()
            .to_vec();
        ids.truncate(ids.len() / EVERY * EVERY);
        let rows: Vec<SharedRow> = (PROMPT / EVERY..ids.len() / EVERY)
            .map(|i| row(i * EVERY, ROW))
            .collect();
        println!("{} rows of {ROW} in {} tokens", rows.len(), ids.len());
        let mut session = model.create_batched_session(BatchedConfig::default())?;
        let state = |seq: usize| -> Result<(u64, Vec<ExportedLayerState>)> {
            model
                .export_recurrent(seq)?
                .ok_or_else(|| candle::Error::msg("no state to export"))
        };
        // The text as it is sealed, its index, and the state its first tokens leave.
        let whole = session.create_sequence()?;
        prefill(&model, &mut session, whole, &ids[..PROMPT])?;
        let prompt = state(whole)?;
        prefill(&model, &mut session, whole, &ids[PROMPT..])?;
        let page = model
            .seal_positional_range(whole, 0)?
            .ok_or_else(|| candle::Error::msg("no index to seal"))?;
        session.trim_empty_tail_chunks(whole)?;
        let record = |session: &BatchedInferenceSession, seq: usize| {
            let backings = session.backings().iter();
            backings
                .map(|b| b.record_turn(seq))
                .collect::<Result<Vec<_>>>()
        };
        let sealed = record(&session, whole)?;
        let slot = |session: &mut BatchedInferenceSession,
                    of: &[SealedSequence],
                    from: Option<&(u64, Vec<ExportedLayerState>)>|
         -> Result<usize> {
            let seq = session.create_sequence()?;
            session.inject_sealed_at_tail(seq, of)?;
            model.push_positional_state(seq, &page, &PieceKey::of(&page))?;
            session.seal_writer_boundary(seq)?;
            if let Some((hash, layers)) = from {
                model.restore_recurrent(seq, *hash, layers)?;
            }
            Ok(seq)
        };
        let read = |session: &BatchedInferenceSession, seq: usize, rows: &[SharedRow]| {
            let mut out: Vec<Vec<f32>> = Vec::new();
            for r in rows {
                let got = rows_of(&model, session, seq, r.token, r.len)?;
                match out.is_empty() {
                    true => out = got,
                    false => out.iter_mut().zip(got).for_each(|(o, g)| o.extend(g)),
                }
            }
            Ok::<_, candle::Error>(out)
        };
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;

        // The run, its state kept at the place.
        let run = slot(&mut session, &sealed, Some(&prompt))?;
        let place_at = rows.len() - AFTER;
        for pass in rows[..place_at].chunks(PASS) {
            place(&model, &mut session, run, pass, &ids)?;
        }
        let truth = state(run)?;
        place(&model, &mut session, run, &rows[place_at..], &ids)?;
        let end = state(run)?;
        let exact = read(&session, run, &rows[place_at..])?;
        session.trim_empty_tail_chunks(run)?;
        let laid = record(&session, run)?;
        let as_sealed = read(&session, whole, &rows[place_at..])?;
        println!(
            "rows as sealed: {:.4} from the run's",
            mean(&apart(&as_sealed, &exact))
        );

        for (name, start) in [
            ("nothing", None),
            ("prompt", Some(&prompt)),
            ("end", Some(&end)),
        ] {
            for n in [0usize, 96, 288, 768, 1536, 3072, 6144] {
                let again = n.div_ceil(ROW);
                let seq = slot(&mut session, &laid, start)?;
                for pass in rows[place_at - again..place_at].chunks(PASS) {
                    place(&model, &mut session, seq, pass, &ids)?;
                }
                let made = match (again, start) {
                    (0, None) => None,
                    _ => Some(state(seq)?),
                };
                place(&model, &mut session, seq, &rows[place_at..], &ids)?;
                let got = read(&session, seq, &rows[place_at..])?;
                let far = apart(&got, &exact);
                let first = apart(
                    &read(&session, seq, &rows[place_at..=place_at])?,
                    &read(&session, run, &rows[place_at..=place_at])?,
                );
                let of_state = made.map(|m| {
                    let far: Vec<f32> =
                        m.1.iter()
                            .zip(&truth.1)
                            .map(|(a, b)| state_apart(a, b))
                            .collect();
                    (mean(&far), worst(&far))
                });
                println!(
                    "from {name}, {n:5} tokens: rows {:.4} (worst layer {:.4}), the first \
                     {:.4}; state mean and worst layer {of_state:.4?}",
                    mean(&far),
                    worst(&far),
                    mean(&first)
                );
                session.free_sequence(seq)?;
                model.release_sequence(seq)?;
            }
        }
        Ok(())
    }
}
