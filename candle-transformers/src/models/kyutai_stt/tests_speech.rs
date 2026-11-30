//! The transcriber on real speech: three LibriSpeech utterances
//! (`mimi/fixtures/speech/`), each followed by 1.5 s of silence so its last
//! words are written, encoded by the codec's pack at 32 codebooks and
//! transcribed from the transcriber's pack — held to LibriSpeech's own
//! transcripts by word error rate.

use candle::quantized::Int8Mode;
use candle::{DType, Device, Result, Tensor};
use tokenizers::Tokenizer;

use super::model::Stt;
use super::source::KYUTAI_STT;
use crate::models::mimi::pack_names::load_pack;
use crate::models::mimi::source::MIMI;
use crate::models::mimi::tests_speech::{fixture, pcm, SPEECH};
use crate::models::model_pack::ModelPack;
use crate::quantized_var_builder::VarBuilder;

/// Silence after each utterance: the words run half a second behind.
const TAIL_SECONDS: f32 = 1.5;

/// LibriSpeech's form: upper case, letters and apostrophes, one space apart.
pub(crate) fn normalize(text: &str) -> Vec<String> {
    text.to_uppercase()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '\'' {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Word-level edit distance over the reference's length.
pub(crate) fn word_error_rate(got: &[String], want: &[String]) -> f64 {
    let mut row: Vec<usize> = (0..=got.len()).collect();
    for (i, w) in want.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, g) in got.iter().enumerate() {
            let here = row[j + 1];
            row[j + 1] = (prev + usize::from(w != g)).min(row[j] + 1).min(here + 1);
            prev = here;
        }
    }
    row[got.len()] as f64 / want.len().max(1) as f64
}

/// The edit distance counts a substitution, an insertion and a deletion one
/// word each.
#[test]
fn the_word_error_rate_counts_edits_per_reference_word() {
    let w = |s: &str| normalize(s);
    assert_eq!(word_error_rate(&w("a b c d"), &w("a b c d")), 0.0);
    assert_eq!(word_error_rate(&w("a x c d"), &w("a b c d")), 0.25);
    assert_eq!(word_error_rate(&w("a b c"), &w("a b c d")), 0.25);
    assert_eq!(word_error_rate(&w("a b c d e"), &w("a b c d")), 0.25);
    assert_eq!(
        normalize("Mister Quilter's, apostle."),
        ["MISTER", "QUILTER'S", "APOSTLE"]
    );
}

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
