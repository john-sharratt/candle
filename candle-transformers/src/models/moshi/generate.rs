//! The front end generating, one frame a step, for each call slot.
//!
//! At step `t` the model reads the delayed column `t − 1` (the start tokens at
//! `t = 0`) and writes column `t` (`delays`): the text and its own codebooks it
//! chooses, the person's eight as heard. With PersonaPlex's delays — the text
//! and each stream's first codebook undelayed, the other seven one frame
//! behind — column `t` holds the first codebook of frame `t` and the other
//! seven of frame `t − 1`, so the front end's own frame `t − 1` is whole at
//! step `t`, and only then can it be decoded. [`CallStream`] keeps what a slot
//! needs across steps to arrange that: the column it reads next, the person's
//! previous frame, and its own undelayed codebooks of the frame in hand.

use candle::Result;

use super::config::Config;
use super::forcing::{choose_all, TextForcing};
use super::model::{Moshi, MoshiCache};
use crate::generation::LogitsProcessor;

/// Codebooks of each audio stream.
pub const STREAM_CODEBOOKS: usize = 8;

/// One call's streams across steps.
#[derive(Debug, Clone)]
pub struct CallStream {
    delays: Vec<usize>,
    starts: Vec<u32>,
    /// The column the model reads next.
    column: Vec<u32>,
    /// The person's codes of the previous frame, for their delayed codebooks.
    person_before: Option<Vec<u32>>,
    /// The front end's undelayed codes chosen at the previous step, waiting
    /// for the delayed ones that complete their frame.
    own_undelayed: Option<Vec<u32>>,
}

/// One step's outcome for a slot.
#[derive(Debug, Clone, PartialEq)]
pub struct StepOut {
    /// The text token chosen for this frame.
    pub text: u32,
    /// The front end's eight codes of the frame made whole at this step —
    /// the previous one — or `None` at the first step.
    pub frame: Option<Vec<u32>>,
}

impl CallStream {
    pub fn new(cfg: &Config) -> Result<Self> {
        let streams = cfg.streams();
        if streams != 1 + 2 * STREAM_CODEBOOKS {
            candle::bail!("a call reads text and two streams of {STREAM_CODEBOOKS} codebooks");
        }
        if cfg.delays[1..].iter().any(|&d| d > 1) || cfg.delays[0] != 0 {
            candle::bail!("a call steps undelayed text and audio at most one frame behind");
        }
        let mut starts = vec![cfg.text_start()];
        starts.extend(std::iter::repeat_n(cfg.audio_start(), cfg.audio_codebooks));
        Ok(Self {
            delays: cfg.delays.clone(),
            column: starts.clone(),
            starts,
            person_before: None,
            own_undelayed: None,
        })
    }

    /// The column the model reads at this step.
    pub fn input(&self) -> Vec<Option<u32>> {
        self.column.iter().map(|&t| Some(t)).collect()
    }

    /// Write this step's column from the chosen `text`, the front end's
    /// chosen `own` codes and the person's `person` codes of this frame, and
    /// say which of the front end's frames is whole.
    pub fn advance(&mut self, text: u32, own: &[u32], person: &[u32]) -> StepOut {
        let mut column = Vec::with_capacity(self.column.len());
        column.push(text);
        column.extend_from_slice(own);
        for (k, &code) in person.iter().enumerate() {
            let stream = 1 + STREAM_CODEBOOKS + k;
            column.push(if self.delays[stream] == 0 {
                code
            } else {
                self.person_before
                    .as_ref()
                    .map_or(self.starts[stream], |before| before[k])
            });
        }
        // The front end's frame `t − 1`: its undelayed codes from the last
        // step, its delayed ones from this.
        let frame = self.own_undelayed.as_ref().map(|undelayed| {
            (0..STREAM_CODEBOOKS)
                .map(|k| {
                    if self.delays[1 + k] == 0 {
                        undelayed[k]
                    } else {
                        own[k]
                    }
                })
                .collect()
        });
        self.own_undelayed = Some(own.to_vec());
        self.person_before = Some(person.to_vec());
        self.column = column;
        StepOut { text, frame }
    }
}

impl Moshi {
    /// Step every slot one frame: each reads its stream's column, chooses its
    /// text through its forcing state and `text_samplers[s]`, its eight codes
    /// with `audio_samplers[s]`, and takes the person's codes of this frame,
    /// `person[s]`.
    pub fn step_generate(
        &self,
        streams: &mut [CallStream],
        person: &[Vec<u32>],
        forcing: &mut [TextForcing],
        text_samplers: &mut [LogitsProcessor],
        audio_samplers: &mut [LogitsProcessor],
        cache: &mut MoshiCache,
    ) -> Result<Vec<StepOut>> {
        let inputs: Vec<Vec<Option<u32>>> = streams.iter().map(CallStream::input).collect();
        let (hidden, text_logits) = self.temporal_forward(&inputs, cache)?;
        let text = choose_all(forcing, text_samplers, &text_logits)?;
        let own = self.depth_generate(&hidden, &text, STREAM_CODEBOOKS, audio_samplers, cache)?;
        Ok(streams
            .iter_mut()
            .zip(text)
            .zip(own)
            .zip(person)
            .map(|(((stream, text), own), person)| stream.advance(text, &own, person))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The front end's frame is whole one step late**: with PersonaPlex's
    /// delays, column `t` holds codebook 0 of frame `t` and codebooks 1–7 of
    /// frame `t − 1`, and the person's delayed codebooks read their previous
    /// frame — asserted code for code over three steps.
    #[test]
    fn a_frame_is_whole_one_step_late() {
        let cfg = Config::personaplex_7b();
        let mut s = CallStream::new(&cfg).unwrap();
        let start = cfg.audio_start();
        let mut want = vec![cfg.text_start()];
        want.extend(std::iter::repeat_n(start, 16));
        assert_eq!(s.input(), want.iter().map(|&t| Some(t)).collect::<Vec<_>>());

        let own = |base: u32| (0..8).map(|k| base + k).collect::<Vec<u32>>();
        let person = |base: u32| (0..8).map(|k| base + k).collect::<Vec<u32>>();
        let out = s.advance(7, &own(100), &person(500));
        assert_eq!(
            out,
            StepOut {
                text: 7,
                frame: None
            }
        );
        // Column 0: text, own 100..107, the person's codebook 0 now and the
        // others at the start token.
        let mut col = vec![7];
        col.extend(own(100));
        col.push(500);
        col.extend(std::iter::repeat_n(start, 7));
        assert_eq!(s.input(), col.iter().map(|&t| Some(t)).collect::<Vec<_>>());

        let out = s.advance(8, &own(200), &person(600));
        // Frame 0: codebook 0 from step 0 (100), 1–7 from step 1 (201..207).
        assert_eq!(
            out.frame.unwrap(),
            vec![100, 201, 202, 203, 204, 205, 206, 207]
        );
        let mut col = vec![8];
        col.extend(own(200));
        col.push(600);
        col.extend(501..508);
        assert_eq!(s.input(), col.iter().map(|&t| Some(t)).collect::<Vec<_>>());
    }
}
