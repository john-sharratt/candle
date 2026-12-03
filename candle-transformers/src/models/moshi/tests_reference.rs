//! The port against PersonaPlex-7B's reference implementation, on a fixed block
//! of codes (`fixtures/forward_train.json`, written by
//! `fixtures/gen_forward_train.py` from NVIDIA's code and checkpoint).
//!
//! The reference scores the whole block at once (`forward_train`) from the
//! BF16 checkpoint in F32; the port steps it one frame at a time, on the CPU,
//! so every run checks the stepped path's caches, masks and delays as well as
//! the arithmetic. Two runs, each answering one question:
//!
//! - **Is the port the reference?** The checkpoint's own weights, in F32 under
//!   the pack's names: every argmax the reference's and the values within what
//!   two summation orders give.
//! - **Does the pack hold the rung?** The pack's Q8_0 weights, on the random
//!   block and on a real utterance with the reference's own reply
//!   (`fixtures/speech_dialogue.json`): on the streams the front end
//!   generates, every choice one the reference rates near its best — the rung
//!   rule of `docs/npcd_discord_voice.md` §6.1 ([`RUNG_LOGIT_GAP`]).

use std::collections::HashMap;
use std::sync::Arc;

use super::config::Config;
use super::delays::{delayed, model_inputs, predicted_at};
use super::model::Moshi;
use super::source::PERSONAPLEX;
use crate::models::hub_download::repo_file;
use crate::quantized_var_builder::VarBuilder;

use candle::quantized::{GgmlDType, Int8Mode, QTensor};
use candle::safetensors::MmapedSafetensors;
use candle::{DType, Device, IndexOp, Result, Tensor};
use hf_hub::{Repo, RepoType};
use serde::Deserialize;

const FIXTURE: &str = include_str!("fixtures/forward_train.json");
/// A real utterance as the person's stream and the reference's greedy reply
/// as the front end's (`gen_forward_train.py speech`).
const SPEECH_FIXTURE: &str = include_str!("fixtures/speech_dialogue.json");

#[derive(Deserialize)]
struct Summary {
    argmax: usize,
    max: f32,
    logsumexp: f32,
    probes: Vec<f32>,
    /// The reference's five likeliest tokens and their logits, best first.
    top: Vec<(usize, f32)>,
}

#[derive(Deserialize)]
struct Fixture {
    repo: String,
    revision: String,
    frames: usize,
    delays: Vec<usize>,
    codes: Vec<Vec<u32>>,
    text_probes: Vec<usize>,
    audio_probes: Vec<usize>,
    hidden_head: Vec<Vec<f32>>,
    text: Vec<Option<Summary>>,
    audio: Vec<Vec<Option<Summary>>>,
}

/// What a run found: the largest deviations and where, every position whose
/// argmax is not the reference's, and every one that breaks the rung rule.
#[derive(Default)]
struct Score {
    logit: (f32, String),
    hidden: (f32, String),
    argmax_misses: Vec<String>,
    /// The reference's probability of its own top choice, per position.
    reference_p_top: Vec<f32>,
    /// Positions of the streams the front end generates, and those of them
    /// where the port's choice is not one the reference rates near its own.
    generated: usize,
    rung_misses: Vec<String>,
    /// Positions of the generated streams the record cannot judge: the port
    /// chose past the reference's five, all of them near its best.
    flat: usize,
    positions: usize,
}

/// The rung rule: on the streams the front end generates, the port's choice
/// is one the reference gives at least a third of its top choice's
/// probability — a logit within `ln 3` of its best, among its five likeliest.
///
/// Not the reference's own argmax. On a trajectory of real speech the
/// reference's choice is often between two codes it rates nearly alike
/// (measured: every flip Q8_0 weights make on the front end's streams there
/// is at p ≤ 0.59, the runner-up close behind), and a rule on the argmax
/// alone fails a rung for a coin the reference itself barely tossed. Within a
/// factor of three of the best, the port says something the reference would
/// have said; outside its top five, it does not — unless even the fifth is
/// within the factor, when the record holds too few of the reference's near
/// choices to judge (measured: once on the random block, at a position whose
/// five likeliest span 0.29 of a logit; never on real speech).
const RUNG_LOGIT_GAP: f32 = 1.098_612_3;

/// The audio streams the front end generates: its own eight codebooks. The
/// eight after them are the person's, given at every step.
const GENERATED_AUDIO: usize = 8;

fn note(slot: &mut (f32, String), d: f32, what: impl FnOnce() -> String) {
    if d > slot.0 {
        *slot = (d, what());
    }
}

impl Score {
    /// Score one position; `generated` when it is of a stream the front end
    /// generates, which the rung rule holds.
    fn logits(
        &mut self,
        what: &str,
        logits: &Tensor,
        probes: &[usize],
        want: &Summary,
        generated: bool,
    ) -> Result<()> {
        let v = logits.to_vec1::<f32>()?;
        let argmax = v
            .iter()
            .enumerate()
            .fold(
                (0, f32::NEG_INFINITY),
                |b, (i, &x)| if x > b.1 { (i, x) } else { b },
            )
            .0;
        // How sure the reference was of its choice: a flip at a near-tie says
        // little about the weights, one at a confident choice says a lot.
        let p_top = (want.max - want.logsumexp).exp();
        self.reference_p_top.push(p_top);
        if argmax != want.argmax {
            self.argmax_misses.push(format!(
                "{what}: {argmax} against {}, the reference's top at p = {p_top:.3}",
                want.argmax
            ));
        }
        if generated {
            self.generated += 1;
            let near = want
                .top
                .iter()
                .any(|&(i, l)| i == argmax && want.max - l <= RUNG_LOGIT_GAP);
            // Where even the reference's fifth choice is near its best, its
            // near choices are more than the record holds, and a choice past
            // them cannot be judged from it.
            let flat = want
                .top
                .last()
                .is_some_and(|&(_, l)| want.max - l <= RUNG_LOGIT_GAP);
            if flat && !near {
                self.flat += 1;
            } else if !near {
                self.rung_misses.push(format!(
                    "{what}: {argmax}, not among the reference's near choices {:?}",
                    want.top
                ));
            }
        }
        let max = v[argmax];
        let lse = max + v.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
        let mut pairs = vec![
            ("logsumexp".to_string(), lse, want.logsumexp),
            ("max".into(), v[want.argmax], want.max),
        ];
        pairs.extend(
            probes
                .iter()
                .zip(&want.probes)
                .map(|(&i, &w)| (format!("logit {i}"), v[i], w)),
        );
        for (name, got, want) in pairs {
            note(&mut self.logit, (got - want).abs(), || {
                format!("{what}: {name} {got} against {want}")
            });
        }
        self.positions += 1;
        Ok(())
    }

    /// Print what was found.
    fn report(&self) {
        println!(
            "{} positions scored, argmax the reference's at {:.3} of them",
            self.positions,
            1.0 - self.argmax_misses.len() as f64 / self.positions.max(1) as f64
        );
        let mut p = self.reference_p_top.clone();
        p.sort_by(f32::total_cmp);
        if let (Some(lo), Some(hi)) = (p.first(), p.last()) {
            println!(
                "the reference's top choice: p from {lo:.3} to {hi:.3}, median {:.3}",
                p[p.len() / 2]
            );
        }
        println!(
            "largest logit deviation {:.5}: {}",
            self.logit.0, self.logit.1
        );
        println!(
            "largest hidden deviation {:.5}: {}",
            self.hidden.0, self.hidden.1
        );
        println!(
            "argmax differs at {}: {:#?}",
            self.argmax_misses.len(),
            self.argmax_misses
        );
        println!(
            "{} positions of the generated streams; the rung rule broken at {}, {} too flat to \
             judge",
            self.generated,
            self.rung_misses.len(),
            self.flat
        );
    }

    /// Every argmax the reference's, and the values within the bounds.
    fn assert_within(&self, logit_tol: f32, hidden_tol: f32) {
        self.report();
        assert!(self.argmax_misses.is_empty(), "{:#?}", self.argmax_misses);
        assert!(self.logit.0 < logit_tol, "{}", self.logit.1);
        assert!(self.hidden.0 < hidden_tol, "{}", self.hidden.1);
    }

    /// The rung rule held at every position of the generated streams.
    fn assert_rung_kept(&self) {
        self.report();
        assert!(self.generated > 0, "the block scores no generated stream");
        assert!(self.rung_misses.is_empty(), "{:#?}", self.rung_misses);
    }
}

/// Step the fixture's block through `model` and score every position the
/// reference scored.
fn score(model: &Moshi, fx: &Fixture) -> Result<Score> {
    let cfg = model.config();
    assert_eq!(
        fx.delays, cfg.delays,
        "the fixture's delays are the model's"
    );
    let dev = Device::Cpu;
    let mut starts = vec![cfg.text_start()];
    starts.extend(std::iter::repeat_n(cfg.audio_start(), cfg.audio_codebooks));
    let inputs = model_inputs(&fx.codes, &cfg.delays, &starts);
    let targets = delayed(&fx.codes, &cfg.delays, &starts);
    let frame_input = |t: usize| vec![inputs.iter().map(|row| Some(row[t])).collect::<Vec<_>>()];
    let mut s = Score::default();

    let mut cache = model.new_cache(1, &dev)?;
    let mut per_frame = Vec::with_capacity(fx.frames);
    for t in 0..fx.frames {
        let target = vec![targets.iter().map(|row| row[t]).collect::<Vec<_>>()];
        let logits = model.step_forced(&frame_input(t), &target, &mut cache)?;
        let head = logits
            .hidden
            .i((0, 0))?
            .narrow(0, 0, fx.hidden_head[t].len())?
            .to_vec1::<f32>()?;
        for (i, (&got, &want)) in head.iter().zip(&fx.hidden_head[t]).enumerate() {
            note(&mut s.hidden, (got - want).abs(), || {
                format!("frame {t}: hidden[{i}] = {got} against {want}")
            });
        }
        per_frame.push(logits);
    }

    for (t, want) in fx.text.iter().enumerate() {
        if let Some(want) = want {
            let logits = per_frame[t].text.i(0)?;
            s.logits(
                &format!("text, frame {t}"),
                &logits,
                &fx.text_probes,
                want,
                true,
            )?;
        }
    }
    for (k, frames) in fx.audio.iter().enumerate() {
        let delay = cfg.delays[1 + k];
        for (t, want) in frames.iter().enumerate() {
            match (want, predicted_at(t, delay, fx.frames)) {
                (Some(want), Some(at)) => {
                    let logits = per_frame[at].audio[k].i(0)?;
                    s.logits(
                        &format!("codebook {k}, frame {t}"),
                        &logits,
                        &fx.audio_probes,
                        want,
                        k < GENERATED_AUDIO,
                    )?;
                }
                (None, None) => {}
                (w, a) => panic!(
                    "codebook {k}, frame {t}: the reference scored {} and the delays say {a:?}",
                    w.is_some()
                ),
            }
        }
    }
    Ok(s)
}

/// The checkpoint's tensors in F32 under the pack's names: `lm.` before
/// each, the norms' `[1, 1, d]` as `[d]`, and each attention's stacked
/// projections split one a step as `in_projs.{s}` / `out_projs.{s}` — the
/// conversion moshi.cpp made, which this run checks as well.
fn checkpoint_as_packed(
    path: &std::path::Path,
    cfg: &Config,
) -> Result<HashMap<String, Arc<QTensor>>> {
    let st = unsafe { MmapedSafetensors::new(path)? };
    let mut out: HashMap<String, Arc<QTensor>> = HashMap::new();
    let mut put = |name: String, t: Tensor| -> Result<()> {
        out.insert(name, Arc::new(QTensor::quantize(&t, GgmlDType::F32)?));
        Ok(())
    };
    for (name, _) in st.tensors() {
        let t = st.load(&name, &Device::Cpu)?.to_dtype(DType::F32)?;
        let attn = name
            .strip_suffix(".self_attn.in_proj_weight")
            .map(|l| (l, "in_projs", 3))
            .or_else(|| {
                name.strip_suffix(".self_attn.out_proj.weight")
                    .map(|l| (l, "out_projs", 1))
            });
        if let Some((layer, set, parts)) = attn {
            let (steps, d) = if layer.starts_with("depformer.") {
                (cfg.depth_steps, cfg.depth.d_model)
            } else {
                (1, cfg.temporal.d_model)
            };
            for s in 0..steps {
                let rows = t.narrow(0, s * parts * d, parts * d)?.contiguous()?;
                put(format!("lm.{layer}.self_attn.{set}.{s}.weight"), rows)?;
            }
        } else if name.ends_with(".alpha") {
            put(format!("lm.{name}"), t.flatten_all()?)?;
        } else {
            put(format!("lm.{name}"), t)?;
        }
    }
    Ok(out)
}

/// The checkpoint, fetched at the fixture's pin, under the pack's names.
fn checkpoint(fx: &Fixture, cfg: &Config) -> Result<HashMap<String, Arc<QTensor>>> {
    let repo = Repo::with_revision(fx.repo.clone(), RepoType::Model, fx.revision.clone());
    checkpoint_as_packed(&repo_file(&repo, "model.safetensors")?, cfg)
}

/// **Every tensor of the pack is the checkpoint's, within Q8_0**: the same
/// names and shapes, and each dequantized to within a percent of the BF16
/// original in relative L2 — Q8_0's rounding is a few tenths of one — so a
/// tensor the conversion got wrong is named, not averaged into the logits.
#[test]
#[ignore = "loads the BF16 checkpoint and the CPU pack on the CPU (~45 GB of RAM). Run with \
            --ignored --nocapture --test-threads=1"]
fn every_packed_tensor_is_the_checkpoints() -> Result<()> {
    let fx: Fixture = serde_json::from_str(FIXTURE).map_err(candle::Error::wrap)?;
    let want = checkpoint(&fx, &Config::personaplex_7b())?;
    let pack = VarBuilder::from_gguf(PERSONAPLEX.pack(Int8Mode::Off)?, &Device::Cpu)?;
    let mut errs: Vec<(f64, String)> = Vec::with_capacity(want.len());
    for (name, w) in &want {
        let got = pack.get_no_shape(name)?;
        assert_eq!(got.shape(), w.shape(), "{name}");
        let (got, w) = (got.dequantize(&Device::Cpu)?, w.dequantize(&Device::Cpu)?);
        let diff = (&got - &w)?.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        let norm = w.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        errs.push(((diff / norm.max(1e-30)).sqrt(), name.clone()));
    }
    errs.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (e, name) in errs.iter().take(12) {
        println!("{e:.5} {name}");
    }
    let bad: Vec<_> = errs.iter().filter(|(e, _)| *e > 0.01).collect();
    assert!(bad.is_empty(), "{} tensors past 1%: {bad:?}", bad.len());
    Ok(())
}

/// **The port is the reference**: on the checkpoint's own weights, every
/// argmax the reference's, logits of order ten within a few thousandths and
/// the state of order one within a thousandth — two summation orders apart.
#[test]
#[ignore = "loads PersonaPlex-7B's BF16 checkpoint in F32 on the CPU (~40 GB of RAM, a few \
            minutes; the gated repo needs the HF token). Run with: cargo test --release \
            --features cuda -p candle-transformers --lib moshi::tests_reference -- --ignored \
            --nocapture --test-threads=1"]
fn the_port_on_the_checkpoints_weights_is_the_reference() -> Result<()> {
    let fx: Fixture = serde_json::from_str(FIXTURE).map_err(candle::Error::wrap)?;
    let cfg = Config::personaplex_7b();
    let vb = VarBuilder::from_tensors(checkpoint(&fx, &cfg)?, Device::Cpu);
    let model = Moshi::load(cfg, &vb, Int8Mode::Off, DType::F32)?;
    score(&model, &fx)?.assert_within(5e-3, 1e-3);
    Ok(())
}

/// **Q8_0's weight rounding alone**: the pack's weights dequantized to F32
/// and multiplied in F32, so the activations are never rounded — what the
/// weights cost, apart from what the matmul's int8 activations cost. Held to
/// the rung rule ([`RUNG_LOGIT_GAP`]).
#[test]
#[ignore = "loads the CPU pack, widened to F32, on the CPU (~35 GB of RAM). Run with \
            --ignored --nocapture --test-threads=1"]
fn the_q8_weights_in_f32_arithmetic() -> Result<()> {
    let fx: Fixture = serde_json::from_str(FIXTURE).map_err(candle::Error::wrap)?;
    let cfg = Config::personaplex_7b();
    let pack = VarBuilder::from_gguf(PERSONAPLEX.pack(Int8Mode::Off)?, &Device::Cpu)?;
    let mut widened = HashMap::new();
    for name in checkpoint_names(&cfg) {
        let t = pack.get_no_shape(&name)?.dequantize(&Device::Cpu)?;
        widened.insert(name, Arc::new(QTensor::quantize(&t, GgmlDType::F32)?));
    }
    let vb = VarBuilder::from_tensors(widened, Device::Cpu);
    let model = Moshi::load(cfg, &vb, Int8Mode::Off, DType::F32)?;
    score(&model, &fx)?.assert_rung_kept();
    Ok(())
}

/// Every tensor name the front end's load reads, in the pack's naming.
fn checkpoint_names(cfg: &Config) -> Vec<String> {
    let mut n = vec![
        "lm.text_emb.weight".to_string(),
        "lm.out_norm.alpha".into(),
        "lm.text_linear.weight".into(),
        "lm.depformer_text_emb.weight".into(),
    ];
    n.extend((0..cfg.audio_codebooks).map(|k| format!("lm.emb.{k}.weight")));
    for k in 0..cfg.depth_steps {
        n.push(format!("lm.depformer_in.{k}.weight"));
        n.push(format!("lm.linears.{k}.weight"));
    }
    n.extend((0..cfg.depth_steps - 1).map(|k| format!("lm.depformer_emb.{k}.weight")));
    for (stack, layers, steps) in [
        ("transformer", cfg.temporal.num_layers, 1),
        ("depformer", cfg.depth.num_layers, cfg.depth_steps),
    ] {
        for l in 0..layers {
            let p = format!("lm.{stack}.layers.{l}");
            n.push(format!("{p}.norm1.alpha"));
            n.push(format!("{p}.norm2.alpha"));
            for s in 0..steps {
                n.push(format!("{p}.self_attn.in_projs.{s}.weight"));
                n.push(format!("{p}.self_attn.out_projs.{s}.weight"));
                let g = if steps == 1 {
                    format!("{p}.gating")
                } else {
                    format!("{p}.gating.{s}")
                };
                n.push(format!("{g}.linear_in.weight"));
                n.push(format!("{g}.linear_out.weight"));
            }
        }
    }
    n
}

/// **The pack holds the rung on real speech**: a LibriSpeech utterance as the
/// person's stream and the reference's own greedy reply as the front end's —
/// a trajectory the model produced — scored on the pack's Q8_0 weights. The
/// rung rule holds at every position of the streams the front end generates,
/// and what was said and replied is printed.
#[test]
#[ignore = "builds PersonaPlex's CPU pack on first run (8.9 GB fetched) and runs it on the CPU \
            (~10 GB of RAM, a few minutes). Run with --ignored --nocapture --test-threads=1"]
fn the_q8_pack_keeps_the_references_choices_on_real_speech() -> Result<()> {
    #[derive(Deserialize)]
    struct Said {
        said: String,
    }
    let fx: Fixture = serde_json::from_str(SPEECH_FIXTURE).map_err(candle::Error::wrap)?;
    let said: Said = serde_json::from_str(SPEECH_FIXTURE).map_err(candle::Error::wrap)?;
    let tokenizer = tokenizers::Tokenizer::from_bytes(PERSONAPLEX.tokenizer.json()?.as_bytes())
        .map_err(candle::Error::msg)?;
    let cfg = Config::personaplex_7b();
    let replied: Vec<u32> = fx.codes[0]
        .iter()
        .copied()
        .filter(|&t| t != cfg.text_pad && t < cfg.text_start())
        .collect();
    println!("the person said: {}", said.said);
    println!(
        "the reference replied: {:?}",
        tokenizer
            .decode(&replied, true)
            .map_err(candle::Error::msg)?
    );
    let vb = VarBuilder::from_gguf(PERSONAPLEX.pack(Int8Mode::Off)?, &Device::Cpu)?;
    let model = Moshi::load(cfg, &vb, Int8Mode::Off, DType::F32)?;
    score(&model, &fx)?.assert_rung_kept();
    Ok(())
}

/// **The pack holds the rung on the random block** too: on its Q8_0 weights
/// and the CPU's int8 activations, the rung rule holds at every position of
/// the generated streams, where the reference is mostly undecided.
#[test]
#[ignore = "builds PersonaPlex's CPU pack on first run (8.9 GB fetched) and runs it on the CPU \
            (~10 GB of RAM, a minute). Run with: cargo test --release --features cuda \
            -p candle-transformers --lib moshi::tests_reference -- --ignored --nocapture \
            --test-threads=1"]
fn the_q8_pack_keeps_the_rung_on_the_random_block() -> Result<()> {
    let fx: Fixture = serde_json::from_str(FIXTURE).map_err(candle::Error::wrap)?;
    let vb = VarBuilder::from_gguf(PERSONAPLEX.pack(Int8Mode::Off)?, &Device::Cpu)?;
    let model = Moshi::load(Config::personaplex_7b(), &vb, Int8Mode::Off, DType::F32)?;
    score(&model, &fx)?.assert_rung_kept();
    Ok(())
}
