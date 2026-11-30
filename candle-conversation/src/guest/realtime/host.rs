//! The voice parasite's thread: its call slots, the frames each is handed, and
//! the step that runs when every awake call has a frame
//! (`docs/npcd_discord_voice.md` §6.2).
//!
//! A call's transport hands the thread a frame of the person every 80 ms and
//! takes back the step's [`VoiceFrame`] for it. The thread steps whenever each
//! awake slot has a frame waiting — so the transport's clock is the step's
//! clock, and no clock of the thread's own drifts from it. With no slot awake
//! it parks on its channel: no step, no launch, and a duty of zero.
//!
//! **A slot is awake or dormant.** Waking takes the slot for a call: its
//! positions back to zero and its state fresh (`VoiceCall::reset_slot`).
//! While another slot is awake a dormant one is stepped on silence, which
//! changes nothing anyone reads: the next call to take it wakes it, and waking
//! resets it.
//!
//! Each step's time feeds the duty the scheduler's planner reads
//! ([`super::super::duty::publish_duty`], handed to [`VoiceHost::start`]): the
//! median step over the frame, while any call is awake, and zero while parked.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use candle_transformers::models::voice::{VoiceFrame, FRAME_SAMPLES};

use super::step::CallStep;
use super::window::StepTimes;

/// A frame's length.
pub const FRAME: Duration = Duration::from_millis(80);

/// What the thread is asked.
enum Command {
    /// Take `slot` for a call; its frames go back on `out`.
    Wake {
        slot: usize,
        out: Sender<VoiceFrame>,
    },
    /// The call in `slot` is over or asleep.
    Sleep {
        slot: usize,
    },
    /// One frame of the person in `slot`.
    Frame {
        slot: usize,
        pcm: Vec<f32>,
    },
    /// The person in `slot` started or stopped speaking.
    Listening {
        slot: usize,
        listening: bool,
    },
    /// Queue the character's words, each its pieces in the front end's
    /// vocabulary.
    Force {
        slot: usize,
        words: Vec<Vec<u32>>,
    },
    /// Drop what is queued; the pieces spoken are sent back.
    Unforce {
        slot: usize,
        spoken: Sender<usize>,
    },
    Stop,
}

/// One slot as the thread keeps it.
#[derive(Default)]
struct Slot {
    out: Option<Sender<VoiceFrame>>,
    frames: VecDeque<Vec<f32>>,
}

impl Slot {
    fn awake(&self) -> bool {
        self.out.is_some()
    }
}

/// The handle a call's transport holds.
pub struct VoiceHost {
    tx: Sender<Command>,
    thread: Option<JoinHandle<()>>,
    slots: usize,
}

impl VoiceHost {
    /// The thread over `call`, parked until a slot wakes, its duty published
    /// through `publish` — the engine's `publish_duty`.
    pub fn start(
        call: impl CallStep,
        publish: impl Fn(f64) + Send + 'static,
    ) -> std::io::Result<Self> {
        let slots = call.slots();
        let (tx, rx) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("voice-parasite".into())
            .spawn(move || run(call, rx, publish))?;
        Ok(Self {
            tx,
            thread: Some(thread),
            slots,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Take `slot` for a call: its frames come back on the receiver.
    pub fn wake(&self, slot: usize) -> Receiver<VoiceFrame> {
        let (out, frames) = mpsc::channel();
        let _ = self.tx.send(Command::Wake { slot, out });
        frames
    }

    pub fn sleep(&self, slot: usize) {
        let _ = self.tx.send(Command::Sleep { slot });
    }

    /// Hand `slot` one frame of the person, [`FRAME_SAMPLES`] long.
    pub fn frame(&self, slot: usize, pcm: Vec<f32>) {
        let _ = self.tx.send(Command::Frame { slot, pcm });
    }

    pub fn listening(&self, slot: usize, listening: bool) {
        let _ = self.tx.send(Command::Listening { slot, listening });
    }

    /// Queue `words` for `slot` to say, each its pieces in the front end's
    /// vocabulary.
    pub fn force(&self, slot: usize, words: Vec<Vec<u32>>) {
        let _ = self.tx.send(Command::Force { slot, words });
    }

    /// Drop what is queued for `slot`, and answer how much of it was spoken.
    pub fn unforce(&self, slot: usize) -> usize {
        let (spoken, answer) = mpsc::channel();
        if self.tx.send(Command::Unforce { slot, spoken }).is_err() {
            return 0;
        }
        answer.recv().unwrap_or(0)
    }
}

impl Drop for VoiceHost {
    fn drop(&mut self) {
        let _ = self.tx.send(Command::Stop);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The thread's loop.
fn run(mut call: impl CallStep, rx: Receiver<Command>, publish_duty: impl Fn(f64)) {
    let mut slots: Vec<Slot> = (0..call.slots()).map(|_| Slot::default()).collect();
    let mut times = StepTimes::default();
    loop {
        // Parked while no call is awake; otherwise take what is waiting.
        let first = if slots.iter().any(Slot::awake) {
            match rx.try_recv() {
                Ok(c) => Some(c),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => return,
            }
        } else {
            publish_duty(0.0);
            times.clear();
            match rx.recv() {
                Ok(c) => Some(c),
                Err(_) => return,
            }
        };
        if let Some(c) = first {
            if !apply(&mut call, &mut slots, c) {
                return;
            }
            // Everything else already waiting, before deciding to step.
            while let Ok(c) = rx.try_recv() {
                if !apply(&mut call, &mut slots, c) {
                    return;
                }
            }
        }
        let ready = slots.iter().any(Slot::awake)
            && slots.iter().all(|s| !s.awake() || !s.frames.is_empty());
        if !ready {
            // With no call awake the thread parks, its duty zero, at the top.
            if !slots.iter().any(Slot::awake) {
                continue;
            }
            // Wait for the next frame or command rather than spin.
            match rx.recv() {
                Ok(c) => {
                    if !apply(&mut call, &mut slots, c) {
                        return;
                    }
                }
                Err(_) => return,
            }
            continue;
        }
        let audio: Vec<Vec<f32>> = slots
            .iter_mut()
            .map(|s| {
                s.frames
                    .pop_front()
                    .filter(|_| s.awake())
                    .unwrap_or_else(|| vec![0.0; FRAME_SAMPLES])
            })
            .collect();
        let t0 = Instant::now();
        match call.step(&audio) {
            Ok(frames) => {
                times.record(t0.elapsed());
                publish_duty(times.duty(FRAME));
                for (s, f) in slots.iter_mut().zip(frames) {
                    if let Some(out) = &s.out {
                        if out.send(f).is_err() {
                            // The call's transport went away: it sleeps.
                            s.out = None;
                            s.frames.clear();
                        }
                    }
                }
            }
            Err(e) => {
                tracing::error!(
                    target: "candle_conversation::guest",
                    "voice parasite: a step failed, every call sleeps: {e}"
                );
                for s in slots.iter_mut() {
                    s.out = None;
                    s.frames.clear();
                }
            }
        }
    }
}

/// The slot a command names, when it is not one of the thread's.
fn foreign_slot(c: &Command, slots: usize) -> Option<usize> {
    let slot = match c {
        Command::Wake { slot, .. }
        | Command::Sleep { slot }
        | Command::Frame { slot, .. }
        | Command::Listening { slot, .. }
        | Command::Force { slot, .. }
        | Command::Unforce { slot, .. } => *slot,
        Command::Stop => return None,
    };
    (slot >= slots).then_some(slot)
}

/// Apply `c`; `false` to stop the thread. A command for a slot the thread
/// does not have is refused, never a panic that would end every call.
fn apply(call: &mut impl CallStep, slots: &mut [Slot], c: Command) -> bool {
    if let Some(slot) = foreign_slot(&c, slots.len()) {
        tracing::error!(
            target: "candle_conversation::guest",
            slot,
            slots = slots.len(),
            "voice parasite: a command named a slot it does not have"
        );
        return true;
    }
    match c {
        Command::Wake { slot, out } => {
            if let Err(e) = call.reset_slot(slot) {
                tracing::error!(
                    target: "candle_conversation::guest",
                    slot,
                    "voice parasite: a slot could not be taken: {e}"
                );
                return true;
            }
            slots[slot] = Slot {
                out: Some(out),
                frames: VecDeque::new(),
            };
        }
        Command::Sleep { slot } => slots[slot] = Slot::default(),
        Command::Frame { slot, pcm } => {
            if slots[slot].awake() {
                slots[slot].frames.push_back(pcm);
            }
        }
        Command::Listening { slot, listening } => call.forcing(slot).set_listening(listening),
        Command::Force { slot, words } => call.forcing(slot).push(words),
        Command::Unforce { slot, spoken } => {
            let _ = spoken.send(call.forcing(slot).clear());
        }
        Command::Stop => return false,
    }
    true
}
