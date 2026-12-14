//! Qwen4-35B-A3B batched-forward gates.
//!
//! Qwen4-35B is loaded **straight** from its published Q4_K_M GGUF — not from a
//! prepared engine artifact like Qwen3.8-Flash-Next. So these gates build a
//! `PackFamily::Routed` pack over the released checkpoint and its published
//! draft-head sidecar — the same build the daemon's preset requests: the merged
//! `ffn_*_exps` of all 41 blocks into the expert section, the sidecar's `blk.40`
//! folded in as the block past the trunk, the Q5_0 PLE table kept for the
//! gather path — and load it through the ordinary engine. Every weight is read
//! in the format the file stores it: the Q4_K token embedding through the
//! gather kernel's Q4_K arm, the Q4_K/Q6_K experts and projections through
//! their own KO twins.
//!
//! The checkpoint's DeltaNet and hyper-connection tensors are **fused** —
//! `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject` — and stored at mixed
//! formats within a group (`attn_qkv_gate` Q6_K beside a BF16
//! `ssm_beta_alpha`; `attn_q`/`attn_k` Q4_K beside a Q6_K `attn_v`), so the load
//! exercises the engine loader's fused-split path and its per-format stacking
//! (`engine::Qwen4ExpGpu::load`, `stacked_proj::same_format_runs`). A forward
//! that produces the right continuation is the end-to-end proof that both match
//! the oracle loader's (`loader::load_merged` / `loader::hc_weights`).
//!
//! `docs/qwen4_35b_a3b.md` is authoritative for this model.

#[cfg(test)]
pub(super) mod tests {
    use super::super::{Qwen4ExpBatched, Qwen4ExpGpu};

    use crate::models::batch_test::test_helpers::{gate_pack, hf_get};
    use crate::models::batched_inference::{BatchedConfig, ManagedBatchedModel};
    use crate::models::model_pack::{PackFamily, PackRequest, MTP_ROLE, OVERRIDE_ROLE};

    use candle::quantized::gguf_file::{Content, Value};
    use candle::quantized::Int8Mode;
    use candle::{DType, Device, IndexOp, Result, Tensor};
    use hf_hub::RepoType;

    /// The uncensored base — the trunk both presets share. `(repo, rev, file)`,
    /// pinned to the bytes the daemon preset names
    /// (`candle-conversation::models::qwen4`).
    const CHECKPOINT: (&str, &str, &str) = (
        "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
        "81a0b3d826fcfb27cdc3a04ee91df94218a451d7",
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
    );
    /// The release's draft head, published beside the trunk at the same commit.
    const DRAFT_HEAD: (&str, &str, &str) = (
        CHECKPOINT.0,
        CHECKPOINT.1,
        "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
    );
    /// StyleTune's conversion, read for its retrained LM head alone — the one
    /// tensor it differs from the base in (`candle-conversation::models::qwen4`).
    const STYLETUNE: (&str, &str, &str) = (
        "mradermacher/Qwen4-35B-A3B-StyleTune-GGUF",
        "a89643225e47a77d13295aa3eb3ef0e1728c0cc3",
        "Qwen4-35B-A3B-StyleTune.Q4_K_M.gguf",
    );
    /// Base and StyleTune share the released model's tokenizer.
    const TOKENIZER: (&str, &str) = (
        "Gryphe/Qwen4-35B-A3B-StyleTune",
        "3a8bbf9ab33349abb81b5717acd159d41557d23c",
    );
    /// The release's native tokenizer is tiktoken; this is its `tokenizers`
    /// form, which the daemon preset reads too.
    const TOKENIZER_FILE: &str = "tokenizer-compat/tokenizer.json";

    /// The measured greedy continuation of "The capital of France is":
    /// " Paris. The capital of Germany is Berlin. The capital of". Base and
    /// StyleTune both read it — a factual prompt's argmax is the trunk's, and the
    /// head alone does not move it.
    const EXPECTED: [u32; 12] = [
        11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
    ];

    /// The routed pack over the released checkpoint and its draft head, at the
    /// card's auto mode.
    pub(in super::super) fn uncensored_pack(device: &Device) -> Result<std::path::PathBuf> {
        uncensored_pack_at(device, Int8Mode::auto(device))
    }

    /// The routed pack at `mode` — its experts' KO twin is `Q4_KO` in
    /// Performance and `Q5_KO` in Precision.
    fn uncensored_pack_at(device: &Device, mode: Int8Mode) -> Result<std::path::PathBuf> {
        let request = PackRequest::of(PackFamily::Routed, CHECKPOINT, TOKENIZER, Some(mode))
            .with_tokenizer_file(TOKENIZER_FILE)
            .with_source(MTP_ROLE, DRAFT_HEAD);
        gate_pack(&request, device)
    }

    /// The StyleTune preset's pack: the base trunk and its draft head, with
    /// StyleTune's `output.weight` taken in its place — the request the daemon's
    /// preset makes.
    fn styletune_pack(device: &Device) -> Result<std::path::PathBuf> {
        let request = PackRequest::of(
            PackFamily::Routed,
            CHECKPOINT,
            TOKENIZER,
            Some(Int8Mode::auto(device)),
        )
        .with_tokenizer_file(TOKENIZER_FILE)
        .with_source(MTP_ROLE, DRAFT_HEAD)
        .with_source(&format!("{OVERRIDE_ROLE}output.weight"), STYLETUNE);
        gate_pack(&request, device)
    }

    fn tokenizer_path() -> Result<std::path::PathBuf> {
        hf_get(TOKENIZER.0, RepoType::Model, TOKENIZER.1, TOKENIZER_FILE)
    }

    fn tokenizer() -> Result<tokenizers::Tokenizer> {
        tokenizers::Tokenizer::from_file(tokenizer_path()?)
            .map_err(|e| candle::Error::Msg(format!("load tokenizer: {e}")))
    }

    pub(in super::super) fn tokenizer_json() -> Result<String> {
        let p = tokenizer_path()?;
        std::fs::read_to_string(&p).map_err(|e| candle::Error::Msg(format!("read {p:?}: {e}")))
    }

    /// **The tokenizer is the checkpoint's own vocabulary, id for id.**
    ///
    /// The release keeps its native tokenizer as tiktoken and publishes the
    /// `tokenizers` form beside it; the GGUF carries the token table the model
    /// was trained against (`tokenizer.ggml.tokens`). Every id the tokenizer can
    /// emit must name the same string there, or the model reads one token where
    /// the text said another — finite logits, wrong words, no error anywhere.
    /// The table may run past the tokenizer (the embedding is padded to a round
    /// size); those ids are never emitted.
    #[test]
    #[ignore = "reads the 36 GB checkpoint's header and the release's tokenizer, fetching \
                both on first run. Run with: cargo test --release --features cuda -p \
                candle-transformers --lib qwen4exp::tests_gate::tests::\
                the_tokenizer_is_the_checkpoints_vocabulary -- --ignored --nocapture"]
    fn the_tokenizer_is_the_checkpoints_vocabulary() -> Result<()> {
        let gguf = hf_get(CHECKPOINT.0, RepoType::Model, CHECKPOINT.1, CHECKPOINT.2)?;
        let content = Content::read(&mut std::fs::File::open(&gguf)?)?;
        let table: Vec<String> = match content.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Array(v)) => v
                .iter()
                .map(|t| t.to_string().cloned())
                .collect::<Result<_>>()?,
            other => candle::bail!("tokenizer.ggml.tokens is {other:?}"),
        };
        let vocab = tokenizer()?.get_vocab(true);
        let mut mismatched: Vec<(u32, String, String)> = vocab
            .iter()
            .filter_map(|(s, &id)| match table.get(id as usize) {
                Some(t) if t == s => None,
                Some(t) => Some((id, s.clone(), t.clone())),
                None => Some((id, s.clone(), "<past the table>".into())),
            })
            .collect();
        mismatched.sort();
        println!(
            "tokenizer: {} ids, checkpoint table: {} — {} past the tokenizer",
            vocab.len(),
            table.len(),
            table.len().saturating_sub(vocab.len())
        );
        assert!(
            mismatched.is_empty(),
            "{} id(s) differ, first: {:?}",
            mismatched.len(),
            &mismatched[..mismatched.len().min(5)]
        );
        Ok(())
    }

    /// **Bring-up gate: the released geometry parses, the fused checkpoint loads
    /// with its draft head, and a batched forward answers.**
    ///
    /// The config assertions pin the released 35B-A3B geometry — a silent
    /// architecture change fails here, not in a kernel. The forward then drives
    /// the full wave (embed → GDN/attention spans → 256-expert MoE → PLE → head)
    /// once in prefill and again per decode step, which is the only end-to-end
    /// check that the fused-tensor split in `Qwen4ExpGpu::load` assembled the
    /// right weights: a mis-ordered `attn_qkv_gate` or `ssm_beta_alpha` split, or
    /// an `hc_*_down_inject` read as separate, produces finite-but-wrong logits
    /// and a continuation that is not the answer.
    #[test]
    #[ignore = "builds the Qwen4-35B routed pack on first run and needs a GPU. Run with: \
                cargo test --release --features cuda -p candle-transformers --lib \
                qwen4exp::tests_gate::tests::test_qwen4_35b_config_and_forward \
                -- --ignored --nocapture --test-threads=1"]
    fn test_qwen4_35b_config_and_forward() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let t0 = std::time::Instant::now();
        let pack = uncensored_pack(&device)?;
        println!("✓ routed pack ready in {:.0}s", t0.elapsed().as_secs_f32());

        let t1 = std::time::Instant::now();
        let gpu = Qwen4ExpGpu::load(&pack, &device)?;
        // The released Qwen4-35B-A3B geometry (`docs/qwen4_35b_a3b.md`): 40
        // layers at 3:1, hidden 2048, 256 routed experts top-8, GQA 16:2, and
        // one NextN block past the trunk from the sidecar.
        assert_eq!(gpu.cfg.num_layers, 40, "trunk blocks");
        assert_eq!(gpu.cfg.num_mtp_layers, 1, "nextn_predict_layers");
        assert!(gpu.mtp.is_some(), "the draft head loaded");
        assert_eq!(gpu.cfg.hidden_size, 2048, "embedding_length");
        assert_eq!(gpu.cfg.moe.n_experts, 256, "expert_count");
        assert_eq!(gpu.cfg.moe.n_experts_used, 8, "expert_used_count");
        assert_eq!(gpu.cfg.num_attention_heads, 16, "head_count");
        assert_eq!(gpu.cfg.num_kv_heads, 2, "head_count_kv");
        // The released context (`docs/qwen4_35b_a3b.md`, Geometry), which the preset's
        // `max_seq_len` and npcd's slot sizing take as the model's native length.
        assert_eq!(gpu.cfg.max_position_embeddings, 1_048_576, "context_length");
        println!(
            "✓ engine loaded in {:.0}s (vocab {}, attn_head_dim {}, experts {:?})",
            t1.elapsed().as_secs_f32(),
            gpu.cfg.vocab_size,
            gpu.cfg.attn_head_dim,
            gpu.expert_format
        );
        let model = Qwen4ExpBatched::new(gpu)?;
        let Greedy { ids: gen, text, .. } = greedy_continuation(&model)?;
        // Greedy, deterministic: same checkpoint, same prompt, argmax at every
        // step, so the continuation is a fixed expected value and anything else is
        // a regression. A fused-split or dequant that assembled the wrong weight
        // gives a finite but wrong continuation, which this pins where a
        // finite-logits or a `contains("Paris")` check would not — the first token
        // survives most downstream corruption.
        assert_eq!(
            gen.as_slice(),
            EXPECTED.as_slice(),
            "greedy continuation drifted: {text:?}"
        );
        Ok(())
    }

    /// What [`greedy_continuation`] read: the twelve ids, their text, and the
    /// prefill's last-position logits row.
    struct Greedy {
        ids: Vec<u32>,
        text: String,
        prefill_logits: Vec<f32>,
    }

    /// Twelve greedy tokens after "The capital of France is", one prefill and
    /// eleven decode steps through the batched wave, every step's logits checked
    /// finite.
    fn greedy_continuation(model: &Qwen4ExpBatched) -> Result<Greedy> {
        let tok = tokenizer()?;
        let prompt = "The capital of France is";
        let ids: Vec<u32> = tok
            .encode(prompt, true)
            .map_err(|e| candle::Error::Msg(format!("encode: {e}")))?
            .get_ids()
            .to_vec();
        println!("prompt: {} tokens {ids:?}", ids.len());

        let mut session = model.create_batched_session(BatchedConfig::default())?;
        let seq = session.create_sequence()?;
        let n_layers = ManagedBatchedModel::num_layers(model);

        let prompt_t = Tensor::from_vec(ids.clone(), (1, ids.len()), &Device::Cpu)?;
        // The `WaveResult` holds the KV arena's forward-span guard
        // (`WaveResult::_forward`), so it must drop before the next `forward_wave`
        // or that call sees the span still open ("the Forward span already has a
        // live generation"). Each step is scoped to drop before the one after it,
        // the idiom `batch_test::reproducibility` documents.
        let (mut next, prefill_logits) = {
            let step = model.forward_wave(
                &mut session,
                &[],
                &[],
                &[seq],
                std::slice::from_ref(&prompt_t),
                &[],
                &[],
                0,
                n_layers,
                None,
            )?;
            session.advance_sequence(seq, ids.len())?;
            let logits = step.logits_owned()?;
            let m = logits[0].abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            assert!(
                m.is_finite(),
                "prefill produced non-finite logits (max|x| = {m:e})"
            );
            let row = logits[0].i(0)?;
            (
                row.argmax(0)?.to_scalar::<u32>()?,
                row.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            )
        };

        let mut gen = vec![next];
        for _ in 0..11 {
            let t = Tensor::from_vec(vec![next], (1, 1), &Device::Cpu)?;
            let step = model.forward_wave(
                &mut session,
                &[seq],
                std::slice::from_ref(&t),
                &[],
                &[],
                &[],
                &[],
                0,
                n_layers,
                None,
            )?;
            session.advance_sequence(seq, 1)?;
            let lg = step.logits_owned()?;
            let mm = lg[0].abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            assert!(mm.is_finite(), "decode produced non-finite logits");
            next = lg[0].i(0)?.argmax(0)?.to_scalar::<u32>()?;
            gen.push(next);
        }
        let text = tok
            .decode(&gen, false)
            .map_err(|e| candle::Error::Msg(format!("decode: {e}")))?;
        println!("generated ids: {gen:?}");
        println!("continuation: {text:?}");
        Ok(Greedy {
            ids: gen,
            text,
            prefill_logits,
        })
    }

    /// `‖a − b‖ / ‖b‖`.
    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "logit rows of different widths");
        let (mut d, mut n) = (0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            d += f64::from(x - y).powi(2);
            n += f64::from(y).powi(2);
        }
        (d / n).sqrt() as f32
    }

    /// **The StyleTune preset: the base trunk under StyleTune's head.**
    ///
    /// The pack the daemon's StyleTune preset requests — the base checkpoint and
    /// its draft head, with `output.weight` taken from StyleTune's conversion
    /// through the routed build's override role — built, loaded, and run greedily
    /// beside the base.
    ///
    /// The continuation alone cannot tell the two apart: on a factual prompt the
    /// trunk decides the argmax, and both read [`EXPECTED`] (measured 2026-12-12).
    /// So the gate also compares the prefill's logits row against the base's. The
    /// trunk is the same bytes, so a build that dropped the override reads the
    /// base's row exactly (`rel_l2` 0); a head that is StyleTune's moves the whole
    /// row while leaving its argmax (measured `rel_l2` 0.255 on the RTX 3090), and one that took a wrong tensor moves the
    /// argmax and fails the continuation.
    #[test]
    #[ignore = "builds the Qwen4-35B StyleTune pack on first run and needs a GPU. Run with: \
                cargo test --release --features cuda -p candle-transformers --lib \
                qwen4exp::tests_gate::tests::test_qwen4_35b_styletune_forward \
                -- --ignored --nocapture --test-threads=1"]
    fn test_qwen4_35b_styletune_forward() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let base = {
            let model =
                Qwen4ExpBatched::new(Qwen4ExpGpu::load(&uncensored_pack(&device)?, &device)?)?;
            greedy_continuation(&model)?
        };
        let style = {
            let gpu = Qwen4ExpGpu::load(&styletune_pack(&device)?, &device)?;
            assert!(gpu.mtp.is_some(), "the base's draft head loaded");
            greedy_continuation(&Qwen4ExpBatched::new(gpu)?)?
        };
        assert_eq!(
            base.ids.as_slice(),
            EXPECTED.as_slice(),
            "base: {:?}",
            base.text
        );
        assert_eq!(
            style.ids.as_slice(),
            EXPECTED.as_slice(),
            "styletune continuation drifted: {:?}",
            style.text
        );
        let moved = rel_l2(&style.prefill_logits, &base.prefill_logits);
        println!("prefill logits, styletune against base: rel_l2 {moved:.4}");
        assert!(
            moved > 0.01,
            "StyleTune's logits are the base's (rel_l2 {moved:e}): the head override did not land"
        );
        Ok(())
    }

    /// **The draft head drafts, and speculation is lossless through it.**
    ///
    /// The head is the sidecar's block folded in past the trunk; this is the
    /// gate that it loads as one, that the engine offers a budget for it, and
    /// that a StoryRewrite decoded through it at budgets 1–3 passes the same
    /// verdict plain decode does. Speculation accepts only the target's own
    /// greedy continuation, so a red point is a head or rewind defect, never a
    /// trade. Each point prints the harness's accepted-per-step figure: a head
    /// assembled from the wrong tensors still passes (the target decides every
    /// token) but accepts ~1 a step, which is what that line is read for.
    #[test]
    #[ignore = "builds the Qwen4-35B routed pack and decodes through its draft head; GPU. \
                Run with: cargo test --release --features cuda -p candle-transformers --lib \
                qwen4exp::tests_gate::tests::test_qwen4_35b_draft_head \
                -- --ignored --nocapture --test-threads=1"]
    fn test_qwen4_35b_draft_head() -> Result<()> {
        use crate::models::batch_test::utils::{TestConfig, TestMode, TestParams};
        use crate::models::batched_inference::InferenceMode;
        use crate::models::dialect::Dialect;

        let device = Device::new_cuda(0)?;
        let int8mode = Int8Mode::auto(&device);
        let pack = uncensored_pack(&device)?;
        let model = Qwen4ExpBatched::new(Qwen4ExpGpu::load(&pack, &device)?)?;
        assert!(
            model.draft_budget(1) > 0,
            "the engine offers no draft budget: the head did not load"
        );
        let tok = tokenizer_json()?;
        let mut rates = Vec::new();
        for budget in 0..=3 {
            let mut params = TestParams::new(256, &tok, Dialect::qwen35())
                .map_err(|e| candle::Error::Msg(format!("TestParams: {e}")))?
                .with_suppress_thinking(true)
                .with_int8mode(int8mode)
                .with_timeout_secs(3600)
                .with_speculative(budget);
            let mut results = params.run_loaded_collect(
                vec![TestConfig {
                    mode: InferenceMode::BF16,
                    use_batched: true,
                    num_contexts: 1,
                    num_repeats: 1,
                    test_mode: Some(TestMode::StoryRewrite),
                }],
                &model,
            )?;
            params.validate_and_print(&mut results)?;
            rates.push(results[0].generate_tokens_per_sec);
        }
        println!("decode t/s by budget 0..=3: {rates:.1?}");
        Ok(())
    }

    /// **The batched-forward ladder.** BF16 at rising batch widths, then the KV
    /// compression rungs C0/C5/C8/C10 — the gate that the per-block quantization
    /// thresholds hold for this model, run through the shared StoryRewrite
    /// harness (`quantized_qwen38_moe::batched_forward_configs`), at this
    /// model's own threshold row (`kv_row`), at the card's own mode.
    #[test]
    #[ignore = "builds the Qwen4-35B routed pack and runs the full quant ladder; GPU, long. \
                Run with: cargo test --release --features cuda -p candle-transformers --lib \
                qwen4exp::tests_gate::tests::test_qwen4_35b_batched_forwarding \
                -- --ignored --nocapture --test-threads=1"]
    fn test_qwen4_35b_batched_forwarding() -> Result<()> {
        let device = Device::new_cuda(0)?;
        ladder(&device, Int8Mode::auto(&device))
    }

    /// **The ladder at `Q4_KO` experts** — Performance, the 16 GB card's mode.
    /// The row is placed against this, the narrower twin's edge, so it holds at
    /// both; a card of any size runs this gate to check it.
    #[test]
    #[ignore = "builds the Qwen4-35B Performance pack and runs the full quant ladder; GPU, \
                long. Run with: cargo test --release --features cuda -p candle-transformers \
                --lib qwen4exp::tests_gate::tests::test_qwen4_35b_batched_forwarding_q4ko \
                -- --ignored --nocapture --test-threads=1"]
    fn test_qwen4_35b_batched_forwarding_q4ko() -> Result<()> {
        ladder(&Device::new_cuda(0)?, Int8Mode::Performance)
    }

    fn ladder(device: &Device, int8mode: Int8Mode) -> Result<()> {
        use crate::models::batch_test::utils::TestParams;
        use crate::models::dialect::Dialect;
        use crate::models::quantized_qwen38_moe::batched_forward_configs;

        println!("\n=== Qwen4-35B-A3B (qwen4exp) batched forwarding, {int8mode:?} ===\n");
        let device = device.clone();
        let pack = uncensored_pack_at(&device, int8mode)?;

        let params = TestParams::new(256, &tokenizer_json()?, Dialect::qwen35())
            .map_err(|e| candle::Error::Msg(format!("TestParams: {e}")))?
            // C10's threshold row is derived against 64 generated tokens.
            .with_top_rung_tokens(64)
            .with_suppress_thinking(true)
            .with_print_outputs(true)
            .with_int8mode(int8mode)
            .with_timeout_secs(3600)
            // The ladder's first row, BF16 ×1, runs cold: kernels load, the
            // graph library learns and the expert tier fills under it. Its
            // warm repeat closes the BF16 rows.
            .with_warmup(1);

        let configs = batched_forward_configs(&device);
        let load = || {
            let gpu = Qwen4ExpGpu::load(&pack, &device)?;
            assert_eq!(gpu.cfg.num_layers, 40);
            assert_eq!(gpu.cfg.moe.n_experts, 256);
            let m = Qwen4ExpBatched::new(gpu)?;
            println!("✓ Model loaded\n");
            Ok(m)
        };
        params.run(configs, load)
    }
}
