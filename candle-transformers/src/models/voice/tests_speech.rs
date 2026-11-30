//! A call stepped on real speech, one 80 ms frame at a time as a call steps:
//! the LibriSpeech utterances of `mimi/fixtures/speech/`, each followed by
//! silence so its last words are heard, through the codec, the front end and
//! the transcriber from their CPU packs.

use std::time::Instant;

use candle::quantized::Int8Mode;
use candle::{DType, Device, Result};
use tokenizers::Tokenizer;

use super::call::{VoiceCall, FRAME_SAMPLES, SAMPLE_RATE};
use super::models::VoiceModels;
use crate::models::kyutai_stt::tests_speech::{normalize, word_error_rate};
use crate::models::kyutai_stt::KYUTAI_STT;
use crate::models::mimi::tests_speech::{fixture, pcm, SPEECH};
use crate::models::moshi::PERSONAPLEX;

/// Silence after each utterance, so its last words are written.
const TAIL_SECONDS: usize = 2;
/// A sampling seed, so a run's choices repeat.
const SEED: u64 = 0x5EED;

/// An utterance and its silence, in whole frames.
fn framed(speech: &[f32], frames: usize) -> Vec<Vec<f32>> {
    let mut x = speech.to_vec();
    x.resize(frames * FRAME_SAMPLES, 0.0);
    x.chunks(FRAME_SAMPLES).map(<[f32]>::to_vec).collect()
}

/// Frames an utterance of `samples` needs with its silence.
fn frames_for(samples: usize) -> usize {
    (samples + TAIL_SECONDS * SAMPLE_RATE).div_ceil(FRAME_SAMPLES)
}

fn tokenizers() -> Result<(Tokenizer, Tokenizer)> {
    let heard = Tokenizer::from_bytes(KYUTAI_STT.tokenizer.json()?.as_bytes())
        .map_err(candle::Error::msg)?;
    let said = Tokenizer::from_bytes(PERSONAPLEX.tokenizer.json()?.as_bytes())
        .map_err(candle::Error::msg)?;
    Ok((heard, said))
}

/// What one slot gave over a run.
#[derive(Default)]
struct Run {
    heard: Vec<u32>,
    said: Vec<u32>,
    audio_frames: usize,
    energy: f64,
}

/// Step `inputs[s]` through slot `s`, every slot in each step, and gather
/// each slot's run; also the mean step time.
fn run(call: &mut VoiceCall, inputs: &[Vec<Vec<f32>>], pad: u32) -> Result<(Vec<Run>, f64)> {
    let steps = inputs[0].len();
    let mut runs: Vec<Run> = (0..inputs.len()).map(|_| Run::default()).collect();
    let t0 = Instant::now();
    for t in 0..steps {
        let audio: Vec<Vec<f32>> = inputs.iter().map(|i| i[t].clone()).collect();
        for (r, frame) in runs.iter_mut().zip(call.step(&audio)?) {
            r.heard.extend(frame.heard);
            if frame.said != pad {
                r.said.push(frame.said);
            }
            if let Some(a) = frame.audio {
                assert_eq!(a.len(), FRAME_SAMPLES);
                assert!(
                    a.iter().all(|v| v.is_finite()),
                    "step {t}: audio not finite"
                );
                r.audio_frames += 1;
                r.energy += a.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
            }
        }
    }
    Ok((runs, t0.elapsed().as_secs_f64() / steps as f64))
}

/// Hold `run` to `text`: the transcript within the word error rate, the
/// front end's audio every step after the first.
fn check(
    name: &str,
    r: &Run,
    text: &str,
    steps: usize,
    tok: &(Tokenizer, Tokenizer),
) -> Result<()> {
    let heard = tok.0.decode(&r.heard, true).map_err(candle::Error::msg)?;
    let said = tok.1.decode(&r.said, true).map_err(candle::Error::msg)?;
    let wer = word_error_rate(&normalize(&heard), &normalize(text));
    println!("{name}: heard {heard:?} ({wer:.3} WER); the front end said {said:?}");
    println!(
        "{name}: {} audio frames, rms {:.4}",
        r.audio_frames,
        (r.energy / (r.audio_frames.max(1) * FRAME_SAMPLES) as f64).sqrt()
    );
    assert_eq!(
        r.audio_frames,
        steps - 1,
        "{name}: an audio frame every step after the first"
    );
    assert!(wer <= 0.25, "{name}: heard {heard:?} for {text:?}");
    Ok(())
}

fn load() -> Result<VoiceModels> {
    VoiceModels::load(Int8Mode::Off, DType::F32, &Device::Cpu)
}

/// **A call hears and answers**: one utterance streamed through one slot,
/// frame by frame — the transcriber's words those of the utterance, and the
/// front end's audio every step after the first.
#[test]
#[ignore = "loads the three CPU packs (~10 GB of RAM) and steps a 7B model on the CPU for a few \
            minutes. Run with --include-ignored --nocapture --test-threads=1"]
fn a_call_hears_real_speech_frame_by_frame() -> Result<()> {
    let fx = fixture();
    let tok = tokenizers()?;
    let mut call = VoiceCall::new(load()?, 1, SEED)?;
    let (u, (_, speech, _)) = (&fx.utterances[0], SPEECH[0]);
    let steps = frames_for(u.samples);
    let (runs, per_step) = run(&mut call, &[framed(&pcm(speech), steps)], 3)?;
    println!("{steps} steps, {:.0} ms a step on the CPU", per_step * 1e3);
    check(&u.id, &runs[0], &u.text, steps, &tok)
}

/// **Two calls step side by side and never meet**: two utterances in two
/// slots at once, each heard as itself; then one slot taken for a third call
/// while the other carries on in silence, and the third heard as itself.
#[test]
#[ignore = "loads the three CPU packs (~10 GB of RAM) and steps a 7B model on the CPU for a few \
            minutes. Run with --include-ignored --nocapture --test-threads=1"]
fn two_slots_are_two_calls() -> Result<()> {
    let fx = fixture();
    let tok = tokenizers()?;
    let mut call = VoiceCall::new(load()?, 2, SEED)?;
    let (a, b, c) = (&fx.utterances[0], &fx.utterances[1], &fx.utterances[2]);
    let steps = frames_for(a.samples.max(b.samples));
    let inputs = [
        framed(&pcm(SPEECH[0].1), steps),
        framed(&pcm(SPEECH[1].1), steps),
    ];
    let (runs, _) = run(&mut call, &inputs, 3)?;
    check(&a.id, &runs[0], &a.text, steps, &tok)?;
    check(&b.id, &runs[1], &b.text, steps, &tok)?;

    call.reset_slot(0)?;
    let steps = frames_for(c.samples);
    let inputs = [framed(&pcm(SPEECH[2].1), steps), framed(&[], steps)];
    let (runs, _) = run(&mut call, &inputs, 3)?;
    check(&c.id, &runs[0], &c.text, steps, &tok)?;
    let silence = tok
        .0
        .decode(&runs[1].heard, true)
        .map_err(candle::Error::msg)?;
    println!("the other slot, in silence, heard {silence:?}");
    assert!(
        normalize(&silence).is_empty(),
        "a slot fed silence heard {silence:?}"
    );
    Ok(())
}
