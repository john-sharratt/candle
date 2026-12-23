//! Qwen4-35B-A3B batched-forward gates.
//!
//! Qwen4-35B is loaded **straight** from its published Q8_0 GGUF — not from a
//! prepared engine artifact like Qwen3.8-Flash-Next. So these gates build a
//! `PackFamily::Routed` pack over the released checkpoint and its published
//! draft-head sidecar — the same build the daemon's preset requests: the merged
//! `ffn_*_exps` of all 41 blocks into the expert section, the sidecar's `blk.40`
//! folded in as the block past the trunk, the PLE table kept for the gather
//! path — and load it through the ordinary engine. Every dense weight is read
//! in the format the file stores it, the projections through their own KO
//! twins; the experts are at the width the card takes (`expert_twins`).
//!
//! The checkpoint's DeltaNet and hyper-connection tensors are **fused** —
//! `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject` — and stored at mixed
//! formats within a group (`attn_qkv_gate` Q8_0 beside a BF16
//! `ssm_beta_alpha`), so the load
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
    use crate::models::expert_twins::{qwen4_35b_expert_twins, ExpertTwins};
    use crate::models::model_pack::{PackFamily, PackRequest, MTP_ROLE, OVERRIDE_ROLE};
    use crate::models::quant_ladder::device_vram_gib;

    use candle::quantized::gguf_file::{Content, Value};
    use candle::quantized::{GgmlDType, Int8Mode};
    use candle::{Device, IndexOp, Result, Tensor};
    use hf_hub::RepoType;

    /// The uncensored base — the trunk both presets share. `(repo, rev, file)`,
    /// pinned to the bytes the daemon preset names
    /// (`candle-conversation::models::qwen4`).
    const CHECKPOINT: (&str, &str, &str) = (
        "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
        "81a0b3d826fcfb27cdc3a04ee91df94218a451d7",
        "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
    );
    /// The release's draft head, published beside the trunk at the same commit.
    const DRAFT_HEAD: (&str, &str, &str) = (
        CHECKPOINT.0,
        CHECKPOINT.1,
        "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
    );
    /// StyleTune's conversion, read for its retrained LM head alone — the one
    /// tensor it differs from the base in (`candle-conversation::models::qwen4`).
    const STYLETUNE: (&str, &str, &str) = (
        "mradermacher/Qwen4-35B-A3B-StyleTune-GGUF",
        "a89643225e47a77d13295aa3eb3ef0e1728c0cc3",
        "Qwen4-35B-A3B-StyleTune.Q8_0.gguf",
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
    /// " Paris. The capital of Spain is Madrid. The capital of", at 8-bit experts
    /// (RTX PRO 5000, 2026-12-23).
    const EXPECTED: [u32; 12] = [
        11751, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314,
    ];
    /// The same prompt under StyleTune's head: " a city known for its art,
    /// fashion, and culture." The head is retrained for prose and moves the first
    /// token; its Q8_0 stands 0.019 (relative L2) from its own Q6_K, the rounding
    /// between them, and 0.074 from the base's Q8_0 (2026-12-23).
    const EXPECTED_STYLETUNE: [u32; 12] = [
        264, 3177, 3750, 364, 1141, 1880, 11, 10829, 11, 321, 7431, 13,
    ];

    /// The routed pack over the released checkpoint and its draft head, at the
    /// card's auto mode and the expert width the daemon's preset takes on it.
    pub(in super::super) fn uncensored_pack(device: &Device) -> Result<std::path::PathBuf> {
        let twins = qwen4_35b_expert_twins(device_vram_gib(device)?);
        uncensored_pack_at(device, Int8Mode::auto(device), twins)
    }

    /// The routed pack at `mode`, its experts repacked to `twins`.
    fn uncensored_pack_at(
        device: &Device,
        mode: Int8Mode,
        twins: Option<ExpertTwins>,
    ) -> Result<std::path::PathBuf> {
        let request = PackRequest::of(PackFamily::Routed, CHECKPOINT, TOKENIZER, Some(mode))
            .with_tokenizer_file(TOKENIZER_FILE)
            .with_expert_twins(twins)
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
        .with_expert_twins(qwen4_35b_expert_twins(device_vram_gib(device)?))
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
    #[ignore = "reads the 59 GB checkpoint's header and the release's tokenizer, fetching \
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

    /// What [`greedy_continuation`] read: the twelve ids and their text.
    struct Greedy {
        ids: Vec<u32>,
        text: String,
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
        let mut next = {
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
            logits[0].i(0)?.argmax(0)?.to_scalar::<u32>()?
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
        Ok(Greedy { ids: gen, text })
    }

    /// Tensor `name` of the pack at `path`, in its stored bytes.
    fn stored(path: &std::path::Path, name: &str) -> Result<Vec<u8>> {
        let mut file = std::fs::File::open(path)?;
        let content = Content::read(&mut file)?;
        let tensor = content.tensor(&mut file, name, &Device::Cpu)?;
        Ok(tensor.data()?.into_owned())
    }

    /// **The pack the daemon loads, built ahead of its start.** A supervisor
    /// gives a new build ten minutes to serve, and a card's first start on these
    /// files would spend them repacking; run here first, the start finds the
    /// pack in the model cache. Its sources are released once it is built.
    #[test]
    #[ignore = "builds the Qwen4-35B StyleTune pack; needs a GPU. Run with: \
                cargo test --release --features cuda -p candle-transformers --lib \
                qwen4exp::tests_gate::tests::the_daemons_pack_is_built_ahead \
                -- --ignored --nocapture --test-threads=1"]
    fn the_daemons_pack_is_built_ahead() -> Result<()> {
        let t0 = std::time::Instant::now();
        let pack = styletune_pack(&Device::new_cuda(0)?)?;
        println!(
            "{} ready in {:.0}s",
            pack.display(),
            t0.elapsed().as_secs_f32()
        );
        assert!(!stored(&pack, "output.weight")?.is_empty());
        Ok(())
    }

    /// **The StyleTune preset: the base trunk under StyleTune's head.**
    ///
    /// The pack the daemon's StyleTune preset requests — the base checkpoint and
    /// its draft head, with `output.weight` taken from StyleTune's conversion
    /// through the routed build's override role — built, loaded, and run greedily.
    ///
    /// It reads [`EXPECTED_STYLETUNE`], and the two packs' stored tensors are
    /// compared: the heads differ, where a build that dropped the override would
    /// hold the base's, and a trunk tensor is the same bytes in both. One engine
    /// is loaded, since each holds the card whole.
    #[test]
    #[ignore = "builds the Qwen4-35B StyleTune pack on first run and needs a GPU. Run with: \
                cargo test --release --features cuda -p candle-transformers --lib \
                qwen4exp::tests_gate::tests::test_qwen4_35b_styletune_forward \
                -- --ignored --nocapture --test-threads=1"]
    fn test_qwen4_35b_styletune_forward() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (base, styled) = (uncensored_pack(&device)?, styletune_pack(&device)?);
        assert!(
            stored(&styled, "output.weight")? != stored(&base, "output.weight")?,
            "the pack holds the base's head: the override did not land"
        );
        assert!(
            stored(&styled, "token_embd.weight")? == stored(&base, "token_embd.weight")?,
            "the two packs' trunks differ"
        );
        let gpu = Qwen4ExpGpu::load(&styled, &device)?;
        assert!(gpu.mtp.is_some(), "the base's draft head loaded");
        let style = greedy_continuation(&Qwen4ExpBatched::new(gpu)?)?;
        assert_eq!(
            style.ids.as_slice(),
            EXPECTED_STYLETUNE.as_slice(),
            "styletune continuation drifted: {:?}",
            style.text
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
        let pack = uncensored_pack(&device)?;
        ladder(&device, Int8Mode::auto(&device), pack)
    }

    /// **The ladder at `Q4_KO` experts**, narrower than any card's preset takes.
    /// The row is placed against this width's edge, so it holds at every wider
    /// one; a card of any size runs this gate to check it.
    #[test]
    #[ignore = "builds the Qwen4-35B Performance pack and runs the full quant ladder; GPU, \
                long. Run with: cargo test --release --features cuda -p candle-transformers \
                --lib qwen4exp::tests_gate::tests::test_qwen4_35b_batched_forwarding_q4ko \
                -- --ignored --nocapture --test-threads=1"]
    fn test_qwen4_35b_batched_forwarding_q4ko() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let twins = ExpertTwins {
            gate: GgmlDType::Q4_KO,
            up: GgmlDType::Q4_KO,
            down: GgmlDType::Q6_KO,
        };
        let pack = uncensored_pack_at(&device, Int8Mode::Performance, Some(twins))?;
        ladder(&device, Int8Mode::Performance, pack)
    }

    fn ladder(device: &Device, int8mode: Int8Mode, pack: std::path::PathBuf) -> Result<()> {
        use crate::models::batch_test::utils::TestParams;
        use crate::models::dialect::Dialect;
        use crate::models::quantized_qwen38_moe::batched_forward_configs;

        println!("\n=== Qwen4-35B-A3B (qwen4exp) batched forwarding, {int8mode:?} ===\n");
        let device = device.clone();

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
