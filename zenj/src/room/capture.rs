//! The FLX4's output, captured (§4.4): WASAPI loopback of its render
//! device, which is what rekordbox plays the master through. Each callback's
//! frames are mixed to mono and handed on, without waiting, to every reader
//! — the room's analysis and each screen's scenes — through its own queue.
//!
//! The device can be another program's alone for a while, as it is to a ZenJ
//! begun again beside an open rekordbox, or be pulled out and put back, so
//! the capture is kept ([`keep`]): opened again until it opens, and again
//! whenever it breaks off.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamError};
use rtrb::Producer;

/// How long between tries at a device that did not open.
const AGAIN: Duration = Duration::from_secs(5);
/// How often an open capture is looked at.
const LOOK: Duration = Duration::from_millis(500);

/// The readers' queues, which outlive any one stream.
pub type Sinks = Arc<Mutex<Vec<Producer<f32>>>>;

/// The open capture: dropping it stops it.
pub struct Capture {
    _stream: Stream,
    /// The stream has said it failed: nothing more comes of it.
    broken: Arc<AtomicBool>,
    pub rate: u32,
    pub device: String,
}

/// The output devices' names, as Windows lists them.
pub fn outputs() -> Result<Vec<String>, String> {
    let host = cpal::default_host();
    let devices = host.output_devices().map_err(|e| e.to_string())?;
    Ok(devices.filter_map(|d| d.name().ok()).collect())
}

/// Every frame of `data`, `channels` wide, mixed to mono.
pub fn mono(data: &[f32], channels: usize) -> impl Iterator<Item = f32> + Clone + '_ {
    data.chunks_exact(channels.max(1))
        .map(move |f| f.iter().sum::<f32>() / channels.max(1) as f32)
}

fn hand_on(sinks: &mut [Producer<f32>], frames: impl Iterator<Item = f32> + Clone) {
    for s in sinks.iter_mut() {
        for x in frames.clone() {
            // A full queue is a reader behind: it loses the oldest-to-come,
            // never holds up the capture.
            if s.push(x).is_err() {
                break;
            }
        }
    }
}

/// The output device whose name contains `part`.
fn find(part: &str) -> Result<Device, String> {
    let host = cpal::default_host();
    let want = part.to_ascii_lowercase();
    host.output_devices()
        .map_err(|e| e.to_string())?
        .find(|d| {
            d.name()
                .is_ok_and(|n| n.to_ascii_lowercase().contains(&want))
        })
        .ok_or_else(|| {
            format!(
                "no output device named like `{part}` among {:?}",
                outputs().unwrap_or_default()
            )
        })
}

/// The rate the output device named like `part` plays at, which it says
/// whoever has it.
pub fn rate(part: &str) -> Result<u32, String> {
    let config = find(part)?.default_output_config();
    config.map(|c| c.sample_rate().0).map_err(|e| e.to_string())
}

/// Try `open` until it opens, then again whenever what it opened is over, as
/// `over` says it looks; `say` hears of each opening, and of why none opens
/// when that changes. Until `stop`.
fn retried<T>(
    mut open: impl FnMut() -> Result<T, String>,
    mut over: impl FnMut(&T) -> bool,
    mut say: impl FnMut(Result<&T, &str>),
    stop: &AtomicBool,
    (again, look): (Duration, Duration),
) {
    let mut why = String::new();
    while !stop.load(Ordering::Relaxed) {
        match open() {
            Ok(t) => {
                why.clear();
                say(Ok(&t));
                while !stop.load(Ordering::Relaxed) && !over(&t) {
                    thread::sleep(look);
                }
            }
            Err(e) => {
                if e != why {
                    say(Err(&e));
                    why = e;
                }
                thread::sleep(again);
            }
        }
    }
}

/// The device named like `part` captured into `sinks` until `stop`, on the
/// thread that calls this; `say` hears of it opening and not.
pub fn keep(
    part: &str,
    sinks: Vec<Producer<f32>>,
    say: impl FnMut(Result<&Capture, &str>),
    stop: &AtomicBool,
) {
    let sinks: Sinks = Arc::new(Mutex::new(sinks));
    retried(
        || open(part, sinks.clone()),
        |c| c.broken.load(Ordering::Relaxed),
        say,
        stop,
        (AGAIN, LOOK),
    );
}

/// Loopback of the output device whose name contains `part`, handing mono
/// samples to `sinks`.
pub fn open(part: &str, sinks: Sinks) -> Result<Capture, String> {
    let device = find(part)?;
    let name = device.name().unwrap_or_default();
    let config = device.default_output_config().map_err(|e| e.to_string())?;
    let channels = config.channels() as usize;
    let rate = config.sample_rate().0;
    let broken = Arc::new(AtomicBool::new(false));
    let broke = broken.clone();
    let err = move |e: StreamError| {
        tracing::warn!("capture: {e}");
        broke.store(true, Ordering::Relaxed);
    };
    // An input stream on an output device is WASAPI loopback.
    let stream = match config.sample_format() {
        SampleFormat::F32 => device.build_input_stream(
            &config.into(),
            move |data: &[f32], _| {
                let mut sinks = sinks.lock().unwrap_or_else(PoisonError::into_inner);
                hand_on(&mut sinks, mono(data, channels));
            },
            err,
            None,
        ),
        SampleFormat::I16 => device.build_input_stream(
            &config.into(),
            move |data: &[i16], _| {
                let f: Vec<f32> = data.iter().map(|x| *x as f32 / 32768.0).collect();
                let m: Vec<f32> = mono(&f, channels).collect();
                let mut sinks = sinks.lock().unwrap_or_else(PoisonError::into_inner);
                hand_on(&mut sinks, m.into_iter());
            },
            err,
            None,
        ),
        other => return Err(format!("{name} plays {other:?}, which this does not read")),
    }
    .map_err(|e| format!("{name}: {e}"))?;
    stream.play().map_err(|e| format!("{name}: {e}"))?;
    Ok(Capture {
        _stream: stream,
        broken,
        rate,
        device: name,
    })
}

#[cfg(test)]
mod tests {
    use rtrb::RingBuffer;

    use super::*;

    /// **A device another program has is tried until it opens**, the reason
    /// said once and not at every try, and one that breaks off is opened
    /// again.
    #[test]
    fn a_device_that_does_not_open_is_tried_again() {
        let stop = AtomicBool::new(false);
        let mut tries = ["in use", "in use", "gone", "", "in use", ""].into_iter();
        let mut said = Vec::new();
        retried(
            || match tries.next() {
                Some("") => Ok(()),
                Some(why) => Err(why.to_string()),
                None => {
                    stop.store(true, Ordering::Relaxed);
                    Err("gone".into())
                }
            },
            |()| true,
            |x| said.push(x.map_or_else(str::to_string, |()| "open".into())),
            &stop,
            (Duration::ZERO, Duration::ZERO),
        );
        assert_eq!(said, ["in use", "gone", "open", "in use", "open", "gone"]);
    }

    #[test]
    fn frames_mix_to_mono_and_reach_every_reader() {
        let m: Vec<f32> = mono(&[1.0, 0.0, 0.5, 0.5, -1.0, 1.0], 2).collect();
        assert_eq!(m, vec![0.5, 0.5, 0.0]);
        let (p1, mut c1) = RingBuffer::new(2);
        let (p2, c2) = RingBuffer::new(8);
        let mut sinks = vec![p1, p2];
        hand_on(&mut sinks, m.iter().copied());
        assert_eq!(
            (c1.pop(), c1.pop(), c1.pop().is_err()),
            (Ok(0.5), Ok(0.5), true),
            "full: the rest dropped"
        );
        assert_eq!(c2.slots(), 3, "all three for the roomier reader");
    }
}
