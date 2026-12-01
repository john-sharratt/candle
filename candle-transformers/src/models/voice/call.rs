//! The call slots and their 80 ms step.
//!
//! A slot is one call's state: the codec's streaming state (encode and
//! decode), the front end's streams and forcing state, its samplers, and the
//! transcriber's previous word piece and codes. The models' caches hold every
//! slot's attention, each at its own position; taking a slot for a new call
//! resets its caches' positions and its own state, and allocates nothing.
//!
//! The transcriber reads each frame's codes one step late, the pad codes
//! first, and its own previous piece, the start token first
//! (`kyutai_stt::transcribe`); the front end's frame `t − 1` is whole at step
//! `t` (`moshi::generate`), so its audio runs one frame behind its words.

use candle::{DType, Device, IndexOp, Result, StreamTensor, Tensor, D};

use super::models::VoiceModels;
use crate::generation::{LogitsProcessor, Sampling};
use crate::models::kyutai_stt::END_OF_TURN_HEAD;
use crate::models::mimi::Model as Mimi;
use crate::models::moshi::forcing::TextForcing;
use crate::models::moshi::generate::{CallStream, STREAM_CODEBOOKS};
use crate::models::moshi::model::MoshiCache;
use crate::models::moshi::transformer::TransformerCache;

/// The codec's rate.
pub const SAMPLE_RATE: usize = 24_000;
/// One step's audio: 80 ms.
pub const FRAME_SAMPLES: usize = 1920;

/// The transcriber's pad and word-end pieces.
const STT_PAD: u32 = 3;
const STT_WORD_END: u32 = 0;

/// The front end's sampling, PersonaPlex's own (`LMGen`'s defaults): text at
/// temperature 0.7 over its 25 likeliest, audio at 0.8 over its 250.
fn front_samplers(seed: u64) -> (LogitsProcessor, LogitsProcessor) {
    (
        LogitsProcessor::from_sampling(
            seed,
            Sampling::TopK {
                k: 25,
                temperature: 0.7,
            },
        ),
        LogitsProcessor::from_sampling(
            seed.wrapping_add(1),
            Sampling::TopK {
                k: 250,
                temperature: 0.8,
            },
        ),
    )
}

/// One slot's own state.
struct Slot {
    codec: Mimi,
    stream: CallStream,
    forcing: TextForcing,
    /// The transcriber's previous piece, and the codes it reads next.
    heard_before: u32,
    codes_before: Option<Vec<u32>>,
}

/// What one slot's step gave.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceFrame {
    /// The front end's audio for its frame made whole this step: 1920
    /// samples, or none at a call's first step.
    pub audio: Option<Vec<f32>>,
    /// The front end's text token this step; the pad when it said nothing.
    pub said: u32,
    /// The transcriber's word piece this step, when it wrote one.
    pub heard: Option<u32>,
    /// The transcriber's end-of-turn probability ([`END_OF_TURN_HEAD`]).
    pub end_of_turn: f32,
}

/// Every slot of a voice parasite, and the caches they share.
pub struct VoiceCall {
    models: VoiceModels,
    slots: Vec<Slot>,
    front_cache: MoshiCache,
    stt_cache: TransformerCache,
    text_samplers: Vec<LogitsProcessor>,
    audio_samplers: Vec<LogitsProcessor>,
}

impl VoiceCall {
    /// `slots` call slots over `models`, sampling from `seed`.
    pub fn new(models: VoiceModels, slots: usize, seed: u64) -> Result<Self> {
        let dev = models.device.clone();
        let front_cache = models.front.new_cache(slots, &dev)?;
        let stt_cache = models.stt.new_cache(slots, &dev)?;
        let mut text_samplers = Vec::with_capacity(slots);
        let mut audio_samplers = Vec::with_capacity(slots);
        let mut s = Vec::with_capacity(slots);
        for i in 0..slots {
            let (t, a) = front_samplers(seed.wrapping_add(2 * i as u64));
            text_samplers.push(t);
            audio_samplers.push(a);
            s.push(Self::fresh(&models)?);
        }
        Ok(Self {
            models,
            slots: s,
            front_cache,
            stt_cache,
            text_samplers,
            audio_samplers,
        })
    }

    fn fresh(models: &VoiceModels) -> Result<Slot> {
        let mut codec = models.mimi.clone();
        codec.reset_state();
        Ok(Slot {
            codec,
            stream: CallStream::new(models.front.config())?,
            forcing: TextForcing::new(
                models.front.config().text_pad,
                models.front.config().text_epad,
            ),
            heard_before: models.stt.config().text_start(),
            codes_before: None,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Take `slot` for a new call: its positions back to zero, its state
    /// fresh.
    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.front_cache.temporal.reset_slot(slot);
        self.stt_cache.reset_slot(slot);
        self.slots[slot] = Self::fresh(&self.models)?;
        Ok(())
    }

    /// The forcing state of `slot`: where Zen's words are queued.
    pub fn forcing(&mut self, slot: usize) -> &mut TextForcing {
        &mut self.slots[slot].forcing
    }

    /// Step every slot one frame: `audio[s]` is slot `s`'s 1920 samples of
    /// the person.
    pub fn step(&mut self, audio: &[Vec<f32>]) -> Result<Vec<VoiceFrame>> {
        if audio.len() != self.slots.len() {
            candle::bail!("{} slots, audio for {}", self.slots.len(), audio.len());
        }
        let dev = self.models.device.clone();
        let stt_cfg = self.models.stt.config().clone();

        // The codec: 32 codebooks of each slot's frame.
        let mut codes = Vec::with_capacity(self.slots.len());
        for (slot, pcm) in self.slots.iter_mut().zip(audio) {
            if pcm.len() != FRAME_SAMPLES {
                candle::bail!("a frame is {FRAME_SAMPLES} samples, got {}", pcm.len());
            }
            let x = Tensor::from_vec(pcm.clone(), (1, 1, FRAME_SAMPLES), &dev)?;
            let out = slot.codec.encode_step(&StreamTensor::from_tensor(x))?;
            let Some(out) = out.as_option() else {
                candle::bail!("the codec gave no codes for a whole frame");
            };
            codes.push(out.i((0, .., 0))?.to_vec1::<u32>()?);
        }

        // The front end: the leading eight codebooks as the person's.
        let person: Vec<Vec<u32>> = codes
            .iter()
            .map(|c| c[..STREAM_CODEBOOKS].to_vec())
            .collect();
        let mut streams: Vec<CallStream> = self.slots.iter().map(|s| s.stream.clone()).collect();
        let mut forcing: Vec<TextForcing> = self.slots.iter().map(|s| s.forcing.clone()).collect();
        let outs = self.models.front.step_generate(
            &mut streams,
            &person,
            &mut forcing,
            &mut self.text_samplers,
            &mut self.audio_samplers,
            &mut self.front_cache,
        )?;

        // The transcriber: last frame's 32 codebooks and its last piece.
        let frames: Vec<Vec<Option<u32>>> = self
            .slots
            .iter()
            .map(|s| {
                let mut f = vec![Some(s.heard_before)];
                match &s.codes_before {
                    Some(c) => f.extend(c.iter().map(|&k| Some(k))),
                    None => f.extend(std::iter::repeat_n(
                        Some(stt_cfg.audio_start()),
                        stt_cfg.audio_codebooks,
                    )),
                }
                f
            })
            .collect();
        let heard = self.models.stt.step(&frames, &mut self.stt_cache)?;
        let pieces = heard.text.argmax(D::Minus1)?.to_vec1::<u32>()?;
        let end_of_turn = heard.extra[END_OF_TURN_HEAD]
            .i((.., 0))?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;

        let mut result = Vec::with_capacity(self.slots.len());
        for (i, (((slot, out), stream), forcing)) in self
            .slots
            .iter_mut()
            .zip(outs)
            .zip(streams)
            .zip(forcing)
            .enumerate()
        {
            slot.stream = stream;
            slot.forcing = forcing;
            slot.heard_before = pieces[i];
            slot.codes_before = Some(codes[i].clone());
            let audio = match out.frame {
                Some(frame) => {
                    let c = Tensor::from_vec(frame, (1, STREAM_CODEBOOKS, 1), &dev)?;
                    let pcm = slot.codec.decode_step(&StreamTensor::from_tensor(c))?;
                    match pcm.as_option() {
                        Some(pcm) => Some(pcm.flatten_all()?.to_vec1::<f32>()?),
                        None => None,
                    }
                }
                None => None,
            };
            let piece = pieces[i];
            result.push(VoiceFrame {
                audio,
                said: out.text,
                heard: (piece != STT_PAD && piece != STT_WORD_END).then_some(piece),
                end_of_turn: end_of_turn[i],
            });
        }
        Ok(result)
    }
}

impl VoiceCall {
    /// The device the call steps on, for a caller building inputs.
    pub fn device(&self) -> &Device {
        &self.models.device
    }
}
