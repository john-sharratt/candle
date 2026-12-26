//! Rows computed inside a sequence, on the released model
//! (`docs/knots_and_twigs.md` §3.4): against the same tokens prefilled where they
//! stand.

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::time::Instant;

    use candle::{DType, Device, Result, Tensor};
    use candle_nn::kv_cache::{SealedChunk, SealedSequence, CHUNK_SIZE};

    use super::super::tests_gate::tests::{tokenizer_json, uncensored_pack};
    use super::super::{Qwen4ExpBatched, Qwen4ExpGpu};
    use crate::models::batched_inference::{
        BatchedConfig, BatchedInferenceSession, ManagedBatchedModel,
    };
    use crate::models::piece_key::PieceKey;
    use crate::models::prefill_utils::SharedRow;
    use crate::models::wave_driver::WaveSweep;

    /// The layers a sweep runs: all, the draft head behind them.
    const LAYERS: usize = 40;
    /// Tokens left empty ahead of a pass's first row in its first chunk.
    const LEAD: usize = 20;
    const TEXT: &str = include_str!("wave/wave_sweep.rs");

    fn prefill(
        model: &Qwen4ExpBatched,
        session: &mut BatchedInferenceSession,
        seq: usize,
        ids: &[u32],
    ) -> Result<()> {
        let n = ManagedBatchedModel::num_layers(model);
        for part in ids.chunks(1024) {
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
        for (at, len, cuts) in [(1024, 256, 4), (n - 512, 512, 8)] {
            let whole = session.create_sequence()?;
            prefill(&model, &mut session, whole, &ids[..at])?;
            prefill(&model, &mut session, whole, &ids[at..at + len])?;
            let truth = rows_of(&model, &session, whole, at, len)?;

            // The same tokens ahead, then the stretch as it was sealed, its index with
            // it, its rows not yet written.
            let inside = session.create_sequence()?;
            prefill(&model, &mut session, inside, &ids[..at])?;
            let page = model
                .seal_positional_range(whole, at)?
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
            let step = len / cuts;
            let rows: Vec<SharedRow> = (0..cuts).map(|i| row(at + i * step, step)).collect();
            place(&model, &mut session, inside, &rows, &ids)?;
            let got = apart(&rows_of(&model, &session, inside, at, len)?, &truth);
            println!("{len} tokens at {at} in {cuts} places, from a prefill: {got:.5?}");
            assert!(worst(&got) < 0.05, "{got:?}");
        }

        // Rows spread through a sequence, each of its own length: written where they
        // stand, and nothing else.
        let deep = session.create_sequence()?;
        prefill(&model, &mut session, deep, &ids[..n])?;
        session.trim_empty_tail_chunks(deep)?;
        session.seal_writer_boundary(deep)?;
        let sealed = rows_of(&model, &session, deep, 0, n)?;
        let rows: Vec<SharedRow> = (1..13)
            .map(|i| {
                let at = i * n / 14 / CHUNK_SIZE * CHUNK_SIZE;
                row(at, CHUNK_SIZE * (1 + i % 3))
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
}
