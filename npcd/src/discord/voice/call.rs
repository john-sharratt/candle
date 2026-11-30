//! One call on the parasite: the transport's packets in, the person's lines
//! out, and the character's words in, said in the front end's voice.
//!
//! The call holds one slot of the parasite's thread. Each packet goes to its
//! frame; each whole frame goes to the thread and its step comes back, and the
//! step's pieces feed the current line. A line that ends is the call's to hand
//! to the world (§7.1). The character's reply is queued for the front end in
//! its own vocabulary, and from then on its steps say it (§7.3); the call
//! keeps what the front end said and the audio it made.
//!
//! The call waits on each step: a transport sends a frame every 80 ms and the
//! step's frame is back well within it, and an emulated feed — a recording
//! sent as fast as it is heard — is paced by the steps themselves.

use std::sync::mpsc::Receiver;
use std::time::Duration;

use candle_conversation::guest::realtime::{VoiceFrame, VoiceHost, VoiceTokens};

use super::framer::{rms, Framer};
use super::line::{LineEnd, Lines};

/// How long a step may take before the call gives up on its thread.
const STEP_WAIT: Duration = Duration::from_secs(30);

/// What a packet brought.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallEvent {
    /// The person's line, as text, and why it ended.
    Line(String, LineEnd),
}

/// One call, holding `slot` of the parasite.
pub struct Call<'a> {
    host: &'a VoiceHost,
    tokens: &'a VoiceTokens,
    slot: usize,
    frames: Receiver<VoiceFrame>,
    framer: Framer,
    lines: Lines,
    said: Vec<u32>,
    audio: Vec<f32>,
}

impl<'a> Call<'a> {
    /// Take `slot` of `host` for a new call.
    pub fn start(host: &'a VoiceHost, tokens: &'a VoiceTokens, slot: usize) -> Self {
        Self {
            frames: host.wake(slot),
            host,
            tokens,
            slot,
            framer: Framer::default(),
            lines: Lines::default(),
            said: Vec::new(),
            audio: Vec::new(),
        }
    }

    /// Take one 20 ms packet of the person; the lines it ended.
    pub fn packet(&mut self, pcm: &[f32]) -> candle::Result<Vec<CallEvent>> {
        let Some(frame) = self.framer.push(pcm) else {
            return Ok(Vec::new());
        };
        let loud = rms(&frame);
        self.host.frame(self.slot, frame);
        let step = self
            .frames
            .recv_timeout(STEP_WAIT)
            .map_err(|e| candle::Error::Msg(format!("voice call: no step came back: {e}")))?;
        if let Some(a) = &step.audio {
            self.audio.extend_from_slice(a);
        }
        self.said.push(step.said);
        let heard = self.lines.hear(loud, &step);
        if let Some(listening) = heard.listening {
            self.host.listening(self.slot, listening);
        }
        Ok(match heard.line {
            Some(line) => vec![CallEvent::Line(self.tokens.heard(&line.pieces)?, line.end)],
            None => Vec::new(),
        })
    }

    /// Queue the character's `text` for the front end to say.
    pub fn say(&self, text: &str) -> candle::Result<()> {
        self.host.force(self.slot, self.tokens.to_front(text)?);
        Ok(())
    }

    /// What the front end has said, its pads left out.
    pub fn said(&self) -> candle::Result<String> {
        self.tokens.said(&self.said)
    }

    /// The front end's audio so far, 24 kHz.
    pub fn audio(&self) -> &[f32] {
        &self.audio
    }
}

impl Drop for Call<'_> {
    fn drop(&mut self) {
        self.host.sleep(self.slot);
    }
}
