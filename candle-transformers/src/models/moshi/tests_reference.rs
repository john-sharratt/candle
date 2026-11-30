//! The port against PersonaPlex-7B's reference implementation, on a fixed block
//! of codes (`fixtures/forward_train.json`, written by
//! `fixtures/gen_forward_train.py` from NVIDIA's code).
//!
//! The reference scores the whole block at once (`forward_train`); the port
//! steps it one frame at a time, so the test checks the stepped path's caches,
//! masks and delays as well as the arithmetic. Both run in F32 on the CPU. They
//! sum in different orders, so values are compared within a small absolute
//! tolerance, and every argmax exactly.

use super::config::Config;
use super::delays::{delayed, model_inputs, predicted_at};
use super::model::Moshi;
use crate::models::batch_test::test_helpers::hf_get;

use candle::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::VarBuilder;
use hf_hub::RepoType;
use serde::Deserialize;

const FIXTURE: &str = include_str!("fixtures/forward_train.json");

/// Logits in F32 summed in another order: a few thousandths, measured on
/// values of order ten.
const LOGIT_TOL: f32 = 5e-3;
const HIDDEN_TOL: f32 = 1e-3;

#[derive(Deserialize)]
struct Summary {
    argmax: usize,
    max: f32,
    logsumexp: f32,
    probes: Vec<f32>,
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

fn check(what: &str, logits: &Tensor, probes: &[usize], want: &Summary) -> Result<()> {
    let v = logits.to_vec1::<f32>()?;
    let argmax = v
        .iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, &x)| if x > b.1 { (i, x) } else { b },
        )
        .0;
    assert_eq!(argmax, want.argmax, "{what}: argmax");
    let max = v[argmax];
    assert!(
        (max - want.max).abs() < LOGIT_TOL,
        "{what}: max {max} against {}",
        want.max
    );
    let lse = max + v.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
    assert!(
        (lse - want.logsumexp).abs() < LOGIT_TOL,
        "{what}: logsumexp {lse} against {}",
        want.logsumexp
    );
    for (&i, &w) in probes.iter().zip(&want.probes) {
        assert!(
            (v[i] - w).abs() < LOGIT_TOL,
            "{what}: logit {i} = {} against {w}",
            v[i]
        );
    }
    Ok(())
}

#[test]
#[ignore = "loads PersonaPlex-7B in F32 on the CPU (~32 GB of RAM, a few minutes). Run with: \
            cargo test --release --features hub -p candle-transformers --lib \
            moshi::tests_reference -- --ignored --nocapture"]
fn the_port_scores_the_block_as_the_reference_does() -> Result<()> {
    let fx: Fixture = serde_json::from_str(FIXTURE).map_err(candle::Error::wrap)?;
    let cfg = Config::personaplex_7b();
    assert_eq!(
        fx.delays, cfg.delays,
        "the fixture's delays are the model's"
    );

    let path = hf_get(&fx.repo, RepoType::Model, &fx.revision, "model.safetensors")?;
    let dev = Device::Cpu;
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &dev)? };
    let t0 = std::time::Instant::now();
    let model = Moshi::load(cfg.clone(), vb)?;
    println!("loaded in {:.0}s", t0.elapsed().as_secs_f32());

    let mut starts = vec![cfg.text_start()];
    starts.extend(std::iter::repeat_n(cfg.audio_start(), cfg.audio_codebooks));
    let inputs = model_inputs(&fx.codes, &cfg.delays, &starts);
    let targets = delayed(&fx.codes, &cfg.delays, &starts);

    // The temporal transformer alone first: a divergence there is named
    // before the depth transformer compounds it.
    let mut cache = model.new_cache();
    for t in 0..fx.frames {
        let input: Vec<Option<u32>> = inputs.iter().map(|row| Some(row[t])).collect();
        let hidden = model.temporal_step(&input, &mut cache)?;
        let head = hidden
            .i((0, 0))?
            .narrow(0, 0, fx.hidden_head[t].len())?
            .to_vec1::<f32>()?;
        for (i, (&got, &want)) in head.iter().zip(&fx.hidden_head[t]).enumerate() {
            assert!(
                (got - want).abs() < HIDDEN_TOL,
                "frame {t}: hidden[{i}] = {got} against {want}"
            );
        }
    }
    println!("temporal state matches over {} frames", fx.frames);

    let mut cache = model.new_cache();
    let mut per_frame = Vec::with_capacity(fx.frames);
    for t in 0..fx.frames {
        let input: Vec<Option<u32>> = inputs.iter().map(|row| Some(row[t])).collect();
        let target: Vec<u32> = targets.iter().map(|row| row[t]).collect();
        per_frame.push(model.step_forced(&input, &target, &mut cache)?);
    }

    let mut checked = 0;
    for (t, want) in fx.text.iter().enumerate() {
        if let Some(want) = want {
            check(
                &format!("text, frame {t}"),
                &per_frame[t].text,
                &fx.text_probes,
                want,
            )?;
            checked += 1;
        }
    }
    for (k, frames) in fx.audio.iter().enumerate() {
        let delay = cfg.delays[1 + k];
        for (t, want) in frames.iter().enumerate() {
            let at = predicted_at(t, delay, fx.frames);
            match (want, at) {
                (Some(want), Some(at)) => {
                    check(
                        &format!("codebook {k}, frame {t}"),
                        &per_frame[at].audio[k],
                        &fx.audio_probes,
                        want,
                    )?;
                    checked += 1;
                }
                (None, None) => {}
                (w, a) => panic!(
                    "codebook {k}, frame {t}: the reference scored {} and the delays say {a:?}",
                    w.is_some()
                ),
            }
        }
    }
    println!("{checked} positions match the reference");
    Ok(())
}
