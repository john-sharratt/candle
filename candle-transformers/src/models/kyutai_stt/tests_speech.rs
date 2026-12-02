//! The transcriber on real speech: three LibriSpeech utterances
//! (`mimi/fixtures/speech/`), each followed by 1.5 s of silence so its last
//! words are written, encoded by the codec's pack at 32 codebooks and
//! transcribed from the transcriber's pack — held to LibriSpeech's own
//! transcripts by word error rate.

use candle::quantized::Int8Mode;
use candle::{DType, Device, Result, Tensor};
use tokenizers::Tokenizer;

use super::model::Stt;
use super::score::{normalize, word_error_rate};
use super::source::KYUTAI_STT;
use super::transcribe::END_OF_TURN_HEAD;
use crate::models::mimi::pack_names::load_pack;
use crate::models::mimi::source::MIMI;
use crate::models::mimi::tests_speech::{fixture, pcm, SPEECH};
use crate::models::model_pack::ModelPack;
use crate::quantized_var_builder::VarBuilder;

/// Silence after each utterance: the words run half a second behind.
const TAIL_SECONDS: f32 = 1.5;

/// **The pack is the transcriber whole**, and its vocabulary converts.
#[test]
#[ignore = "fetches the transcriber's pinned GGUF (2.0 GB) and builds its pack on first run. \
            Run with --include-ignored --test-threads=1"]
fn the_pack_holds_the_transcriber() -> Result<()> {
    let pack = ModelPack::open(&KYUTAI_STT.pack(Int8Mode::Off)?)?;
    assert!(pack.tokenizer_json()?.contains("\"Unigram\""));
    Ok(())
}

/// What makes an utterance's codes from its samples.
type Encode<'a> = dyn FnMut(&[f32]) -> Result<Vec<Vec<u32>>> + 'a;

/// The utterances heard: each one's transcript from the codes `codes` makes
/// of its samples, and the word error rate over all of them.
fn hear(codes: &mut Encode<'_>) -> Result<f64> {
    let dev = Device::Cpu;
    let fx = fixture();
    let stt_pack = KYUTAI_STT.pack(Int8Mode::Off)?;
    let tokenizer = Tokenizer::from_bytes(ModelPack::open(&stt_pack)?.tokenizer_json()?.as_bytes())
        .map_err(candle::Error::msg)?;
    let stt = Stt::load(
        &VarBuilder::from_gguf(&stt_pack, &dev)?,
        Int8Mode::Off,
        DType::F32,
    )?;
    let (mut words, mut errors) = (0usize, 0f64);
    for (u, (id, speech, _)) in fx.utterances.iter().zip(SPEECH) {
        let heard = stt.transcribe(&codes(&pcm(speech))?, &dev)?;
        let text = tokenizer
            .decode(&heard.pieces, true)
            .map_err(candle::Error::msg)?;
        let (got, want) = (normalize(&text), normalize(&u.text));
        let wer = word_error_rate(&got, &want);
        println!("{id}: {wer:.3} WER — heard {text:?}, said {:?}", u.text);
        words += want.len();
        errors += wer * want.len() as f64;
    }
    let wer = errors / words as f64;
    println!("overall WER {wer:.3} over {words} words");
    Ok(wer)
}

/// **The end of a turn is heard**: over an utterance and the 1.5 s of
/// silence after it, each extra head's first-class probability averaged over
/// the speech and over the last half second, when the speech has ended and
/// its words have been written. The head whose probability rises at the end
/// of every utterance is the end-of-turn signal a call's lines end on.
#[test]
#[ignore = "fetches the codec's and the transcriber's pinned GGUFs (2.3 GB) on first run, and \
            runs both on the CPU. Run with --include-ignored --nocapture --test-threads=1"]
fn the_end_of_a_turn_is_heard() -> Result<()> {
    let dev = Device::Cpu;
    let fx = fixture();
    let mut mimi = load_pack(&MIMI.pack(Int8Mode::Off)?, 32, &dev)?;
    let stt_pack = KYUTAI_STT.pack(Int8Mode::Off)?;
    let stt = Stt::load(
        &VarBuilder::from_gguf(&stt_pack, &dev)?,
        Int8Mode::Off,
        DType::F32,
    )?;
    let rate = fx.sample_rate as f32;
    for (u, (id, speech, _)) in fx.utterances.iter().zip(SPEECH) {
        let mut x = pcm(speech);
        x.extend(std::iter::repeat_n(0.0, (TAIL_SECONDS * rate) as usize));
        let n = x.len();
        mimi.reset_state();
        let codes = mimi
            .encode(&Tensor::from_vec(x, (1, 1, n), &dev)?)?
            .squeeze(0)?
            .to_vec2::<u32>()?;
        let heard = stt.transcribe(&codes, &dev)?;
        let speech_frames = u.samples / 1920;
        let tail = &heard.extra[heard.extra.len() - 6..];
        let during = &heard.extra[..speech_frames];
        let mean = |rows: &[Vec<f32>], h: usize| {
            rows.iter().map(|r| r[h]).sum::<f32>() / rows.len() as f32
        };
        let means: Vec<(f32, f32)> = (0..heard.extra[0].len())
            .map(|h| (mean(during, h), mean(tail, h)))
            .collect();
        println!("{id}: each head's (speech, end) means {means:.3?}");
        let (speech, end) = means[END_OF_TURN_HEAD];
        assert!(
            end > speech + 0.3,
            "{id}: the end-of-turn head reads {speech:.3} then {end:.3}"
        );
    }
    Ok(())
}

/// **The transcriber hears what was said**, end to end: each utterance and
/// 1.5 s of silence encoded by the codec's pack at 32 codebooks, and
/// transcribed — within the word error rate measured on these utterances.
#[test]
#[ignore = "fetches the codec's and the transcriber's pinned GGUFs (2.3 GB) on first run, and \
            runs both on the CPU. Run with --include-ignored --nocapture --test-threads=1"]
fn real_speech_is_transcribed() -> Result<()> {
    let dev = Device::Cpu;
    let mut mimi = load_pack(&MIMI.pack(Int8Mode::Off)?, 32, &dev)?;
    let rate = fixture().sample_rate as f32;
    let mut encode = |speech: &[f32]| -> Result<Vec<Vec<u32>>> {
        let mut x = speech.to_vec();
        x.extend(std::iter::repeat_n(0.0, (TAIL_SECONDS * rate) as usize));
        let n = x.len();
        mimi.reset_state();
        mimi.encode(&Tensor::from_vec(x, (1, 1, n), &dev)?)?
            .squeeze(0)?
            .to_vec2::<u32>()
    };
    let wer = hear(&mut encode)?;
    assert!(wer <= 0.15, "overall WER {wer:.3}");
    Ok(())
}
