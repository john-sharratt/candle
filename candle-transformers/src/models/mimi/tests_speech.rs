//! Mimi from its pinned pack against NVIDIA's codec on real speech: three
//! LibriSpeech utterances (`fixtures/speech/`), their reference codes and the
//! reference's decoding of them (`fixtures/speech.json`, written by
//! `fixtures/gen_speech.py`).
//!
//! The reference runs the F32 checkpoint; the pack stores the convolutions in
//! F16, as moshi.cpp converted them. So the codes are held to an agreement
//! rate — measured 1.000 on the first three codebooks and at least 0.989 on
//! the rest, each acoustic codebook chosen from the residual the ones before
//! it leave — and the decoding to a signal-to-noise ratio, measured 69–71 dB.

use serde::Deserialize;

use super::pack_names::load_pack;
use super::source::MIMI;
use crate::models::model_pack::ModelPack;

use candle::quantized::Int8Mode;
use candle::{Device, Result, Tensor};

const FIXTURE: &str = include_str!("fixtures/speech.json");

/// Each utterance's 24 kHz samples and the reference's decoding, by id.
pub(crate) const SPEECH: [(&str, &[u8], &[u8]); 3] = [
    (
        "1272-128104-0000",
        include_bytes!("fixtures/speech/1272-128104-0000.s16le"),
        include_bytes!("fixtures/speech/1272-128104-0000.decoded.s16le"),
    ),
    (
        "1272-135031-0004",
        include_bytes!("fixtures/speech/1272-135031-0004.s16le"),
        include_bytes!("fixtures/speech/1272-135031-0004.decoded.s16le"),
    ),
    (
        "1272-141231-0000",
        include_bytes!("fixtures/speech/1272-141231-0000.s16le"),
        include_bytes!("fixtures/speech/1272-141231-0000.decoded.s16le"),
    ),
];

#[derive(Deserialize)]
pub(crate) struct Utterance {
    pub id: String,
    pub text: String,
    pub samples: usize,
    pub decoded_samples: usize,
    /// `[codebook][frame]`, eight codebooks.
    pub codes: Vec<Vec<u32>>,
    /// The same at 32 codebooks, as the transcriber reads them.
    pub codes32: Vec<Vec<u32>>,
}

#[derive(Deserialize)]
pub(crate) struct Fixture {
    pub sample_rate: usize,
    pub utterances: Vec<Utterance>,
}

pub(crate) fn fixture() -> Fixture {
    serde_json::from_str(FIXTURE).expect("speech.json parses")
}

/// 16-bit little-endian samples as F32 in `[-1, 1)`, as the reference reads
/// them.
pub(crate) fn pcm(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect()
}

/// `want`'s energy over the energy of `got − want`, in decibels.
fn snr_db(got: &[f32], want: &[f32]) -> f64 {
    let (mut signal, mut noise) = (0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        signal += (w as f64).powi(2);
        noise += ((g - w) as f64).powi(2);
    }
    10.0 * (signal / noise.max(1e-30)).log10()
}

/// **The pack is the codec whole**: every one of its 254 tensors read under
/// a name the codec asks for, and the codec built from them.
#[test]
#[ignore = "fetches Mimi's pinned GGUF (347 MB) and builds its pack on first run. Run with \
            --include-ignored --test-threads=1"]
fn the_pack_reads_as_the_codec() -> Result<()> {
    let path = MIMI.pack(Int8Mode::Off)?;
    assert_eq!(ModelPack::open(&path)?.content.tensor_infos.len(), 254);
    load_pack(&path, 8, &Device::Cpu)?;
    Ok(())
}

/// Each codebook's agreement with the reference over every utterance, the
/// port encoding at `codebooks` against `want(u)`.
fn agreement(codebooks: usize, want: impl Fn(&Utterance) -> &Vec<Vec<u32>>) -> Result<Vec<f64>> {
    let fx = fixture();
    assert_eq!(fx.sample_rate, 24_000);
    let mut mimi = load_pack(&MIMI.pack(Int8Mode::Off)?, codebooks, &Device::Cpu)?;
    let mut per_codebook = vec![(0usize, 0usize); codebooks];
    for (u, (id, speech, _)) in fx.utterances.iter().zip(SPEECH) {
        assert_eq!(u.id, id);
        let x = pcm(speech);
        assert_eq!(x.len(), u.samples, "{id}");
        let n = x.len();
        mimi.reset_state();
        let codes = mimi.encode(&Tensor::from_vec(x, (1, 1, n), &Device::Cpu)?)?;
        let codes = codes.squeeze(0)?.to_vec2::<u32>()?;
        let want = want(u);
        assert_eq!(codes.len(), want.len(), "{id}: codebooks");
        for (k, (got, want)) in codes.iter().zip(want).enumerate() {
            assert_eq!(got.len(), want.len(), "{id}: frames in codebook {k}");
            per_codebook[k].0 += got.iter().zip(want).filter(|(g, w)| g == w).count();
            per_codebook[k].1 += want.len();
        }
    }
    Ok(per_codebook
        .iter()
        .map(|&(same, of)| same as f64 / of as f64)
        .collect())
}

/// **The codes are the reference's** on real speech: each utterance encoded
/// whole, frame for frame and codebook for codebook, at the front end's eight
/// codebooks.
#[test]
#[ignore = "fetches Mimi's pinned GGUF (347 MB) on first run; runs the codec on the CPU. Run \
            with --include-ignored --nocapture --test-threads=1"]
fn real_speech_encodes_to_the_references_codes() -> Result<()> {
    let rates = agreement(8, |u| &u.codes)?;
    println!("agreement per codebook: {rates:.3?}");
    assert!(rates[0] >= 0.99, "the semantic codebook: {:.3}", rates[0]);
    assert!(
        rates.iter().all(|&r| r >= 0.97),
        "every codebook: {rates:.3?}"
    );
    Ok(())
}

/// **And at the transcriber's 32**, each acoustic codebook chosen from the
/// residual of all before it, so a flip early carries to the later ones —
/// measured, and held to the mean agreement.
#[test]
#[ignore = "fetches Mimi's pinned GGUF (347 MB) on first run; runs the codec on the CPU. Run \
            with --include-ignored --nocapture --test-threads=1"]
fn real_speech_encodes_to_the_references_32_codebooks() -> Result<()> {
    let rates = agreement(32, |u| &u.codes32)?;
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    println!("agreement per codebook: {rates:.3?}, mean {mean:.3}");
    assert!(rates[..8].iter().all(|&r| r >= 0.97), "{rates:.3?}");
    assert!(mean >= 0.90, "mean {mean:.3}: {rates:.3?}");
    Ok(())
}

/// **Decoding the reference's codes gives its audio**: the port's decoder on
/// the reference's eight codebooks, against the reference's own decoding of
/// them — from a codec built at 32, as a call's is, which decodes the leading
/// eight alone.
#[test]
#[ignore = "fetches Mimi's pinned GGUF (347 MB) on first run; runs the codec on the CPU. Run \
            with --include-ignored --nocapture --test-threads=1"]
fn the_references_codes_decode_to_its_audio() -> Result<()> {
    let fx = fixture();
    let mut mimi = load_pack(&MIMI.pack(Int8Mode::Off)?, 32, &Device::Cpu)?;
    for (u, (id, _, decoded)) in fx.utterances.iter().zip(SPEECH) {
        let frames = u.codes[0].len();
        let flat: Vec<u32> = u.codes.iter().flatten().copied().collect();
        let codes = Tensor::from_vec(flat, (1, 8, frames), &Device::Cpu)?;
        mimi.reset_state();
        let got = mimi.decode(&codes)?.flatten_all()?.to_vec1::<f32>()?;
        let want = pcm(decoded);
        assert_eq!(got.len(), u.decoded_samples, "{id}");
        let snr = snr_db(&got, &want);
        println!("{id}: {snr:.1} dB against the reference's decoding");
        assert!(snr >= 60.0, "{id}: {snr:.1} dB");
    }
    Ok(())
}
