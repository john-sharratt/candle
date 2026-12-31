//! The set recorded, from its start to its end: the master as the FLX4 plays
//! it, left and right, in one file of its own ([`Mix`]). It runs while the
//! house is the set's, on a thread and a queue of its own, so a slow disk
//! holds up nothing. A `zenj` begun again in the middle of a set goes on in a
//! second file, as does a device that comes back at another rate.

use std::fs::create_dir_all;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::sleep;
use std::time::{Duration, Instant};

use chrono::{DateTime, Local};
use rtrb::Consumer;

use super::capture::Frame;
use super::mix::Mix;
use crate::events::{Events, Kind};
use crate::ntp;

/// How often the queue is emptied.
const LOOK: Duration = Duration::from_millis(50);
/// How often what is recorded is made safe on the disk.
const KEEP: Duration = Duration::from_secs(20);
/// How long a disk that failed is left before a new file is tried.
const AGAIN: Duration = Duration::from_secs(5);
/// How long a set may be recorded with nothing heard before somebody is told.
const SILENT: u64 = 300;
/// Frames the recorder may fall behind by: twenty seconds.
pub const QUEUE: usize = 48_000 * 20;

pub struct Tape {
    pub dir: PathBuf,
    /// Whether the house is a set's.
    pub on: Arc<AtomicBool>,
    /// The rate the device was last heard at; 0 until it is.
    pub rate: Arc<AtomicU32>,
    pub events: Arc<Events>,
    pub heard: Consumer<Frame>,
}

/// `s` seconds as hours and minutes.
fn long(s: u64) -> String {
    format!("{} h {:02} min", s / 3600, s / 60 % 60)
}

fn name(at: DateTime<Local>) -> String {
    format!("mix {}.flac", at.format("%Y-%m-%d %H-%M-%S"))
}

impl Tape {
    fn begin(&self, rate: u32) -> io::Result<Mix> {
        create_dir_all(&self.dir)?;
        let mix = Mix::new(&self.dir.join(name(ntp::now())), rate)?;
        let line = format!("the set is being recorded: {}", mix.file.display());
        self.events.push(Kind::Moment, line);
        Ok(mix)
    }

    fn end(&self, mix: Mix) -> io::Result<()> {
        let (file, len, mb) = (
            mix.file.clone(),
            long(mix.seconds()),
            mix.bytes() / 1_000_000,
        );
        mix.finish()?;
        let line = format!("the set is recorded: {len}, {mb} MB, {}", file.display());
        self.events.push(Kind::Moment, line);
        Ok(())
    }

    /// What is waiting taken onto `mix`, a new one when a set is on and there
    /// is none; `mix` ended when the set is over or the rate another.
    fn look(&mut self, mix: &mut Option<Mix>) -> io::Result<()> {
        let rate = self.rate.load(Ordering::Relaxed);
        let on = self.on.load(Ordering::SeqCst);
        if let Some(m) = mix.take_if(|m| !on || (rate != 0 && rate != m.rate)) {
            self.end(m)?;
        }
        if mix.is_none() && on && rate != 0 {
            *mix = Some(self.begin(rate)?);
        }
        while let Ok(frame) = self.heard.pop() {
            if let Some(m) = mix {
                m.push(frame)?;
            }
        }
        Ok(())
    }

    /// Until `stop`, and then what is open is ended.
    pub fn run(mut self, stop: &AtomicBool) {
        let mut mix: Option<Mix> = None;
        let (mut kept, mut told) = (Instant::now(), false);
        while !stop.load(Ordering::Relaxed) {
            let mut went = self.look(&mut mix);
            if kept.elapsed() >= KEEP {
                kept = Instant::now();
                if let (Ok(()), Some(m)) = (&went, &mut mix) {
                    went = m.keep();
                }
            }
            let mute = mix
                .as_ref()
                .is_some_and(|m| m.silent() && m.seconds() >= SILENT);
            if mute && !told {
                let line =
                    "the recording of the set has nothing on it yet: no sound comes from the FLX4";
                self.events.push(Kind::Fault, line.to_string());
            }
            told = mute;
            if let Err(e) = went {
                // What is on the disk of it stays and plays.
                mix = None;
                let line = format!("the recording of the set broke off and is begun again: {e}");
                self.events.push(Kind::Fault, line);
                sleep(AGAIN);
            }
            sleep(LOOK);
        }
        if let Some(Err(e)) = mix.map(|m| self.end(m)) {
            tracing::warn!("the recording of the set was not ended: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use claxon::FlacReader;
    use rtrb::RingBuffer;

    use super::*;

    /// **A set is recorded from its start to its end**: what is heard before
    /// and after it is not, and it is one file, whatever pauses are in it.
    #[test]
    fn a_set_is_recorded_from_its_start_to_its_end() {
        let dir = tempfile::tempdir().unwrap();
        let mixes = dir.path().join("mixes");
        let (mut tx, heard) = RingBuffer::new(1 << 15);
        let (on, rate) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU32::new(48_000)),
        );
        let mut tape = Tape {
            dir: mixes.clone(),
            on: on.clone(),
            rate: rate.clone(),
            events: Arc::new(Events::default()),
            heard,
        };
        let mut mix = None;
        let mut play = |x: f32, n: usize| (0..n).for_each(|_| tx.push([x, -x]).unwrap());
        play(0.9, 4096);
        tape.look(&mut mix).unwrap();
        assert!(mix.is_none());
        on.store(true, Ordering::SeqCst);
        play(0.25, 4096);
        tape.look(&mut mix).unwrap();
        // Paused a while.
        tape.look(&mut mix).unwrap();
        play(0.5, 4096);
        tape.look(&mut mix).unwrap();
        on.store(false, Ordering::SeqCst);
        tape.look(&mut mix).unwrap();
        assert!(mix.is_none());
        let files: Vec<PathBuf> = fs::read_dir(mixes)
            .unwrap()
            .map(|f| f.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1);
        let mut r = FlacReader::open(&files[0]).unwrap();
        let got: Vec<i32> = r.samples().map(Result::unwrap).collect();
        assert_eq!(got.len(), 2 * 2 * 4096);
        assert_eq!(
            (got[0], got[1], got[8192], got[8193]),
            (8192, -8192, 16384, -16384)
        );
    }

    #[test]
    fn it_is_named_by_when_it_began_and_says_how_long_it_is() {
        use chrono::TimeZone;
        let at = Local.with_ymd_and_hms(2026, 12, 31, 14, 0, 5).unwrap();
        assert_eq!(name(at), "mix 2026-12-31 14-00-05.flac");
        assert_eq!(long(46_920), "13 h 02 min");
    }
}
