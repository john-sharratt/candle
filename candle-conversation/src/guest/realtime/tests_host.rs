//! The parasite's thread over a fake call: lockstep with the transport,
//! parking, waking, and the forcing commands, with no model.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use candle::Result;
use candle_transformers::models::moshi::forcing::TextForcing;
use candle_transformers::models::voice::{VoiceFrame, FRAME_SAMPLES};

use super::host::VoiceHost;
use super::step::CallStep;

/// A call whose step says which frame it was handed: `said` is each slot's
/// first sample, as a token.
struct FakeCall {
    forcing: Vec<TextForcing>,
    steps: Arc<AtomicUsize>,
    resets: Arc<Mutex<Vec<usize>>>,
}

impl CallStep for FakeCall {
    fn slots(&self) -> usize {
        self.forcing.len()
    }

    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.resets.lock().unwrap().push(slot);
        self.forcing[slot] = TextForcing::new(3, 0);
        Ok(())
    }

    fn step(&mut self, audio: &[Vec<f32>]) -> Result<Vec<VoiceFrame>> {
        self.steps.fetch_add(1, Ordering::SeqCst);
        Ok(audio
            .iter()
            .zip(&self.forcing)
            .map(|(a, f)| VoiceFrame {
                audio: Some(vec![0.0; FRAME_SAMPLES]),
                said: a[0] as u32,
                heard: Some(f.queued() as u32),
                end_of_turn: 0.0,
            })
            .collect())
    }

    fn forcing(&mut self, slot: usize) -> &mut TextForcing {
        &mut self.forcing[slot]
    }
}

/// A host over a fake call: the host, its step count, the slots it reset,
/// and the last duty it published, as bits.
struct Fixture {
    host: VoiceHost,
    steps: Arc<AtomicUsize>,
    resets: Arc<Mutex<Vec<usize>>>,
    duty: Arc<AtomicU64>,
}

fn host(slots: usize) -> Fixture {
    let steps = Arc::new(AtomicUsize::new(0));
    let resets = Arc::new(Mutex::new(Vec::new()));
    let duty = Arc::new(AtomicU64::new(1f64.to_bits()));
    let call = FakeCall {
        forcing: (0..slots).map(|_| TextForcing::new(3, 0)).collect(),
        steps: steps.clone(),
        resets: resets.clone(),
    };
    let published = duty.clone();
    let host = VoiceHost::start(call, move |d: f64| {
        published.store(d.to_bits(), Ordering::SeqCst)
    })
    .unwrap();
    Fixture {
        host,
        steps,
        resets,
        duty,
    }
}

/// A frame whose first sample is `v`.
fn frame(v: f32) -> Vec<f32> {
    let mut f = vec![0.0; FRAME_SAMPLES];
    f[0] = v;
    f
}

const WAIT: Duration = Duration::from_secs(5);

/// **One step per frame, in order, for the slot that sent it**: a woken
/// slot is reset, and each frame it is handed comes back as one step's
/// frame, the frames in the order sent.
#[test]
fn each_frame_is_one_step_in_order() {
    let f = host(1);
    let out = f.host.wake(0);
    for v in [5.0, 6.0, 7.0] {
        f.host.frame(0, frame(v));
    }
    let said: Vec<u32> = (0..3)
        .map(|_| out.recv_timeout(WAIT).unwrap().said)
        .collect();
    assert_eq!(said, [5, 6, 7]);
    assert_eq!(f.steps.load(Ordering::SeqCst), 3);
    assert_eq!(*f.resets.lock().unwrap(), [0]);
}

/// **Two awake slots step together**: a step waits for a frame from each,
/// so one slot's frames never run ahead of the other's.
#[test]
fn awake_slots_step_in_lockstep() {
    let f = host(2);
    let (a, b) = (f.host.wake(0), f.host.wake(1));
    f.host.frame(0, frame(1.0));
    f.host.frame(0, frame(2.0));
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        f.steps.load(Ordering::SeqCst),
        0,
        "stepped before slot 1 had a frame"
    );
    f.host.frame(1, frame(9.0));
    assert_eq!(a.recv_timeout(WAIT).unwrap().said, 1);
    assert_eq!(b.recv_timeout(WAIT).unwrap().said, 9);
    assert_eq!(f.steps.load(Ordering::SeqCst), 1);
}

/// **A sleeping slot leaves the batch, and with none awake the thread
/// parks**: frames for a dormant slot are dropped and step nothing, a
/// dormant slot beside an awake one is stepped on silence, and the duty is
/// zero once parked.
#[test]
fn a_dormant_slot_steps_nothing_and_the_thread_parks() {
    let f = host(2);
    let a = f.host.wake(0);
    f.host.frame(1, frame(4.0));
    f.host.frame(0, frame(3.0));
    assert_eq!(a.recv_timeout(WAIT).unwrap().said, 3);
    assert_eq!(f.steps.load(Ordering::SeqCst), 1);
    f.host.sleep(0);
    f.host.frame(0, frame(8.0));
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        f.steps.load(Ordering::SeqCst),
        1,
        "a dormant call was stepped"
    );
    assert_eq!(f64::from_bits(f.duty.load(Ordering::SeqCst)), 0.0);
}

/// **A command for a slot the thread does not have is refused**: the thread
/// lives on, and the call in its own slot steps as before.
#[test]
fn a_foreign_slot_does_not_end_the_thread() {
    let f = host(1);
    let foreign = f.host.wake(5);
    f.host.frame(5, frame(1.0));
    f.host.force(5, vec![vec![10]]);
    f.host.sleep(5);
    assert!(
        foreign.recv_timeout(Duration::from_millis(100)).is_err(),
        "a foreign slot stepped"
    );
    assert_eq!(f.host.unforce(5), 0);
    let out = f.host.wake(0);
    f.host.frame(0, frame(4.0));
    assert_eq!(out.recv_timeout(WAIT).unwrap().said, 4);
    assert_eq!(*f.resets.lock().unwrap(), [0]);
}

/// **Forcing reaches the slot's state, and an unforce answers what was
/// spoken**: a word of two pieces queued shows as queued at the next step;
/// unforced, none were spoken and none stay queued.
#[test]
fn forcing_reaches_the_slots_state() {
    let f = host(1);
    let out = f.host.wake(0);
    f.host.force(0, vec![vec![10, 11]]);
    f.host.frame(0, frame(0.0));
    assert_eq!(out.recv_timeout(WAIT).unwrap().heard, Some(2));
    assert_eq!(f.host.unforce(0), 0);
    f.host.frame(0, frame(0.0));
    assert_eq!(out.recv_timeout(WAIT).unwrap().heard, Some(0));
}
