//! The set on the air: the master as MP3, for whoever listens on the page
//! (§14.1). [`Cast`] makes it while the house is the set's, on a thread and a
//! queue of its own beside the recorder's ([`super::tape`]), and [`Air`] hands
//! it to each listener as it is made. MP3 at [`KBPS`] is what every browser,
//! a phone's too, plays as it comes; the recording is what loses nothing.
//!
//! A listener starts with the last [`LEAD`] of it, so that their browser has
//! some in hand and a slow moment on the way is not heard. One too slow to
//! keep up loses what it missed and goes on from now.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::sleep;
use std::time::Duration;

use axum::body::Bytes;
use rtrb::Consumer;
use shine_rs::{Mp3Encoder, Mp3EncoderConfig, StereoMode};
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::broadcast::{channel, Receiver, Sender};

use super::capture::Frame;
use super::mix::sample;

/// How much of a second of it is, in thousands of bits.
const KBPS: u32 = 192;
/// The most listeners at once: twenty megabits a second leave the house.
pub const MOST: usize = 100;
/// What a new listener is given at once.
const LEAD: Duration = Duration::from_secs(4);
/// How often the queue is emptied.
const LOOK: Duration = Duration::from_millis(100);
/// Pieces a listener may fall behind by: some twenty seconds.
const BEHIND: usize = 200;

#[derive(Default)]
struct Now {
    /// None between sets.
    to: Option<Sender<Bytes>>,
    lead: VecDeque<Bytes>,
}

/// Where the live mix is heard.
#[derive(Default)]
pub struct Air {
    now: Mutex<Now>,
}

/// Why nobody more can listen.
#[derive(Debug, PartialEq, Eq)]
pub enum Off {
    /// No set is on.
    Quiet,
    Full,
}

/// One listener's live mix.
#[derive(Debug)]
pub struct Listening {
    lead: VecDeque<Bytes>,
    more: Receiver<Bytes>,
}

impl Listening {
    /// The next of it; none when the set is over.
    pub async fn next(&mut self) -> Option<Bytes> {
        if let Some(b) = self.lead.pop_front() {
            return Some(b);
        }
        loop {
            match self.more.recv().await {
                Ok(b) => return Some(b),
                Err(RecvError::Lagged(_)) => {}
                Err(RecvError::Closed) => return None,
            }
        }
    }
}

impl Air {
    fn now(&self) -> MutexGuard<'_, Now> {
        self.now.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether there is a set to listen to.
    pub fn on(&self) -> bool {
        self.now().to.is_some()
    }

    pub fn listen(&self) -> Result<Listening, Off> {
        let now = self.now();
        let to = now.to.as_ref().ok_or(Off::Quiet)?;
        if to.receiver_count() >= MOST {
            return Err(Off::Full);
        }
        Ok(Listening {
            lead: now.lead.clone(),
            more: to.subscribe(),
        })
    }

    fn begin(&self) {
        let to = Some(channel(BEHIND).0);
        let lead = VecDeque::new();
        *self.now() = Now { to, lead };
    }

    /// The listeners' mix ends.
    fn end(&self) {
        *self.now() = Now::default();
    }

    fn send(&self, piece: Bytes) {
        let most = (KBPS as usize * 1000 / 8) * LEAD.as_secs() as usize;
        let mut now = self.now();
        now.lead.push_back(piece.clone());
        let mut held: usize = now.lead.iter().map(Bytes::len).sum();
        while held > most {
            held -= now.lead.pop_front().map_or(held, |b| b.len());
        }
        if let Some(to) = &now.to {
            // Nobody listening is no failure.
            let _ = to.send(piece);
        }
    }
}

/// The master made into the live mix.
pub struct Cast {
    pub air: Arc<Air>,
    /// Whether the house is a set's.
    pub on: Arc<AtomicBool>,
    /// The rate the device was last heard at; 0 until it is.
    pub rate: Arc<AtomicU32>,
    pub heard: Consumer<Frame>,
}

struct Making {
    rate: u32,
    encoder: Mp3Encoder,
}

fn making(rate: u32) -> Result<Making, String> {
    let how = Mp3EncoderConfig::new()
        .sample_rate(rate)
        .bitrate(KBPS)
        .channels(2)
        .stereo_mode(StereoMode::Stereo);
    let encoder = Mp3Encoder::new(how).map_err(|e| e.to_string())?;
    Ok(Making { rate, encoder })
}

impl Cast {
    /// What is waiting made into MP3 and sent, while a set is on.
    fn look(&mut self, made: &mut Option<Making>) -> Result<(), String> {
        let rate = self.rate.load(Ordering::Relaxed);
        let on = self.on.load(Ordering::SeqCst);
        if made
            .take_if(|m| !on || (rate != 0 && rate != m.rate))
            .is_some()
        {
            self.air.end();
        }
        let mut pcm = Vec::with_capacity(self.heard.slots() * 2);
        while let Ok([left, right]) = self.heard.pop() {
            pcm.extend([sample(left) as i16, sample(right) as i16]);
        }
        if !on || rate == 0 || pcm.is_empty() {
            return Ok(());
        }
        if made.is_none() {
            *made = Some(making(rate)?);
            self.air.begin();
        }
        let Some(m) = made else { return Ok(()) };
        let pieces = m
            .encoder
            .encode_interleaved(&pcm)
            .map_err(|e| e.to_string())?;
        if !pieces.is_empty() {
            self.air.send(pieces.concat().into());
        }
        Ok(())
    }

    /// Until `stop`. Music it cannot make into MP3 is a mix nobody hears live,
    /// and a line in the log.
    pub fn run(mut self, stop: &AtomicBool) {
        let (mut made, mut told) = (None, false);
        while !stop.load(Ordering::Relaxed) {
            if let Err(e) = self.look(&mut made) {
                made = None;
                self.air.end();
                if !told {
                    tracing::warn!("the mix is not heard live: {e}");
                }
                told = true;
            }
            sleep(LOOK);
        }
        self.air.end();
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use rtrb::{Producer, RingBuffer};
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::DecoderOptions;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::probe::Hint;
    use symphonia::default::{get_codecs, get_probe};

    use super::*;

    const RATE: usize = 48_000;
    const TENTH: usize = RATE / 10;

    fn cast() -> (Cast, Producer<Frame>) {
        let (tx, heard) = RingBuffer::new(RATE);
        let cast = Cast {
            air: Arc::default(),
            on: Arc::new(AtomicBool::new(true)),
            rate: Arc::new(AtomicU32::new(RATE as u32)),
            heard,
        };
        (cast, tx)
    }

    /// The `t`th tenth of a second of a tone, twice as high on the right.
    fn tone(t: usize) -> impl Iterator<Item = Frame> {
        let at = |i: usize, hz: f32| (i as f32 * hz * std::f32::consts::TAU / RATE as f32).sin();
        let from = t * TENTH;
        (from..from + TENTH).map(move |i| [at(i % RATE, 440.0) * 0.5, at(i % RATE, 880.0) * 0.5])
    }

    /// The frames in an MP3, and how often a second each side of it goes up
    /// through nothing.
    fn heard_in(mp3: Vec<u8>) -> (usize, [f32; 2]) {
        let from = MediaSourceStream::new(Box::new(Cursor::new(mp3)), Default::default());
        let mut hint = Hint::new();
        hint.with_extension("mp3");
        let mut format = get_probe()
            .format(&hint, from, &FormatOptions::default(), &Default::default())
            .unwrap()
            .format;
        let params = &format.default_track().unwrap().codec_params;
        assert_eq!(params.sample_rate, Some(RATE as u32));
        let mut decoder = get_codecs()
            .make(params, &DecoderOptions::default())
            .unwrap();
        let mut got: Vec<f32> = Vec::new();
        while let Ok(p) = format.next_packet() {
            // The first pieces of a mix joined midway may lean on ones before.
            let Ok(d) = decoder.decode(&p) else { continue };
            let mut b = SampleBuffer::<f32>::new(d.capacity() as u64, *d.spec());
            b.copy_interleaved_ref(d);
            got.extend(b.samples());
        }
        let n = got.len() / 2;
        let ups = |side: usize| {
            let x: Vec<f32> = got.iter().skip(side).step_by(2).copied().collect();
            let up = x.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
            up as f32 * RATE as f32 / n as f32
        };
        (n, [ups(0), ups(1)])
    }

    /// **What plays is what a listener hears**, left on the left and at its
    /// own speed, from the last seconds on, until the set is over.
    #[tokio::test]
    async fn a_listener_hears_the_set_until_it_ends() {
        let (mut cast, mut tx) = cast();
        let (air, on, mut made) = (cast.air.clone(), cast.on.clone(), None);
        assert_eq!(air.listen().unwrap_err(), Off::Quiet);
        let mut plays = |t: usize| {
            tone(t).for_each(|f| tx.push(f).unwrap());
            cast.look(&mut made).unwrap();
        };
        (0..100).for_each(&mut plays);
        assert!(air.on());
        let mut hears = air.listen().unwrap();
        (100..130).for_each(&mut plays);
        on.store(false, Ordering::SeqCst);
        plays(130);
        assert!(!air.on());
        let mut mp3 = Vec::new();
        while let Some(b) = hears.next().await {
            mp3.extend(b);
        }
        assert_eq!(&mp3[..2], &[0xff, 0xfb]);
        let (n, hz) = heard_in(mp3);
        let s = n as f32 / RATE as f32;
        // Four in hand, and three more.
        assert!((6.8..=7.1).contains(&s), "{s} s");
        assert!(
            (hz[0] - 440.0).abs() < 5.0 && (hz[1] - 880.0).abs() < 5.0,
            "{hz:?}"
        );
    }

    /// **Only so many listen at once**, and one who goes makes room.
    #[test]
    fn a_full_house_turns_the_next_away() {
        let air = Air::default();
        air.begin();
        let mut all: Vec<Listening> = (0..MOST).map(|_| air.listen().unwrap()).collect();
        assert_eq!(air.listen().unwrap_err(), Off::Full);
        all.pop();
        assert!(air.listen().is_ok());
    }

    /// **The encoder holds for a whole night**: thirteen hours of what is
    /// hardest on it, full-scale noise and hard edges with silence between.
    #[test]
    #[ignore = "thirteen hours of music"]
    fn the_encoder_holds_for_a_night() {
        let mut m = making(RATE as u32).unwrap();
        let (mut x, mut bytes) = (0x9e37_79b9_u32, 0);
        for s in 0..13 * 3600 {
            let pcm: Vec<i16> = (0..RATE * 2)
                .map(|i| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    match s % 4 {
                        0 => x as i16,
                        1 => [i16::MIN, i16::MAX][i / 200 % 2],
                        2 => 0,
                        _ => (x as i16) / 64,
                    }
                })
                .collect();
            bytes += m.encoder.encode_interleaved(&pcm).unwrap().concat().len();
        }
        let want = 13 * 3600 * 24_000;
        assert!(bytes.abs_diff(want) < 24_000, "{bytes} for {want}");
    }
}
