//! This computer's lights found, and shown what the house's show while a
//! person's own setting is put by: each device is asked how it is lit as it is
//! taken hold of, and lit so again when it is let go. Each is kept on a thread
//! of its own, so a slow one holds up no other.
//!
//! [`serve`] is the whole of the lights' process ([`super::keeper`]): a line of
//! JSON for each change, the lights to show or `null` to let go, until the
//! input ends.

use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use arc_swap::ArcSwapOption;
use hidapi::HidApi;

use super::glow::Glow;
use super::{desk, mystic, mystic_ports, openrgb, Device};

/// How often what is to be shown is looked at: over four times a sixteenth at
/// 128 BPM. A device slower than this shows the newest each time.
pub const EVERY: Duration = Duration::from_millis(20);
/// How often lights are looked for while there are none.
const LOOK_AGAIN: Duration = Duration::from_secs(30);
/// A look this late is the machine having slept, over which its lights forget
/// what they were told.
const SLEPT: Duration = Duration::from_secs(10);
/// How many changes a device's speed is judged by.
const TIMED: u32 = 50;

/// What is to be shown; none while the lights are the computer's own.
type Latest = Arc<ArcSwapOption<Glow>>;

/// All the lights there are. Where OpenRGB runs it has them all, and two that
/// drive one device would fight over it.
pub fn find() -> Vec<Box<dyn Device>> {
    let theirs = openrgb::find(openrgb::here());
    if !theirs.is_empty() {
        return theirs;
    }
    let api = match HidApi::new() {
        Ok(api) => api,
        Err(e) => {
            tracing::warn!("rgb: the USB devices cannot be read: {e}");
            return Vec::new();
        }
    };
    let all = [
        mystic::find(&api),
        mystic_ports::find(&api),
        desk::find(&api),
    ];
    all.into_iter().flatten().collect()
}

/// `device` kept to the `latest` until it is gone or `stop` is set, and then
/// as it was.
fn keep(mut device: Box<dyn Device>, latest: &Latest, stop: &AtomicBool) {
    let name = device.name();
    let mut last = Glow::default();
    let (mut times, mut took) = (0, Duration::ZERO);
    while !stop.load(Ordering::SeqCst) {
        if let Some(now) = latest.load_full().filter(|now| **now != last) {
            let began = Instant::now();
            if let Err(e) = device.show(&now) {
                tracing::warn!("rgb: {name} is gone: {e}");
                return;
            }
            last = Glow::clone(&now);
            (times, took) = (times + 1, took + began.elapsed());
            if times == TIMED {
                let ms = took.as_secs_f64() * 1e3 / f64::from(TIMED);
                tracing::info!("rgb: {name} takes {ms:.1} ms a change");
            }
        }
        thread::sleep(EVERY);
    }
    match device.restore() {
        Ok(()) => tracing::info!("rgb: {name} is as it was"),
        Err(e) => tracing::warn!("rgb: {name} could not be put back: {e}"),
    }
}

/// The lights found, each being kept; let go when dropped.
struct Kept {
    stop: Arc<AtomicBool>,
    each: Vec<JoinHandle<()>>,
    since: Instant,
}

impl Kept {
    fn begin(devices: Vec<Box<dyn Device>>, latest: &Latest) -> Kept {
        let stop = Arc::new(AtomicBool::new(false));
        let each = devices.into_iter().map(|d| {
            tracing::info!("rgb: {} joins the house's lights", d.name());
            let (latest, stop) = (latest.clone(), stop.clone());
            thread::spawn(move || keep(d, &latest, &stop))
        });
        Kept {
            each: each.collect(),
            stop: stop.clone(),
            since: Instant::now(),
        }
    }

    /// Whether they are to be looked for again: none is left.
    fn over(&mut self) -> bool {
        self.each.retain(|t| !t.is_finished());
        self.each.is_empty() && self.since.elapsed() > LOOK_AGAIN
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        for t in self.each.drain(..) {
            let _ = t.join();
        }
    }
}

/// Show what `input` says on the lights `find` finds until it ends, and leave
/// them as they were.
pub fn serve(input: impl BufRead + Send + 'static, find: impl Fn() -> Vec<Box<dyn Device>>) {
    let latest = Latest::default();
    let says = latest.clone();
    let reading = thread::spawn(move || {
        for line in input.lines().map_while(Result::ok) {
            match serde_json::from_str::<Option<Glow>>(&line) {
                Ok(now) => says.store(now.map(Arc::new)),
                Err(e) => tracing::warn!("rgb: what is to be shown does not read: {e}"),
            }
        }
    });
    let mut kept: Option<Kept> = None;
    let mut none_said = false;
    let mut looked = Instant::now();
    while !reading.is_finished() {
        let slept = looked.elapsed() > SLEPT;
        looked = Instant::now();
        let wanted = latest.load().is_some();
        if !wanted || slept || kept.as_mut().is_some_and(Kept::over) {
            kept = None;
        }
        if wanted && kept.is_none() {
            let found = find();
            if found.is_empty() && !none_said {
                tracing::info!("rgb: this computer has no lights ZenJ can drive");
                none_said = true;
            }
            kept = Some(Kept::begin(found, &latest));
            looked = Instant::now();
        }
        thread::sleep(EVERY);
    }
}

#[cfg(test)]
mod tests {
    use std::io::{pipe, BufReader, Write};
    use std::sync::mpsc::{channel, Sender};

    use super::*;

    /// What a device was told; none is to be as it was.
    struct Told(Sender<Option<Glow>>);

    impl Device for Told {
        fn name(&self) -> String {
            "told".into()
        }

        fn show(&mut self, glow: &Glow) -> Result<(), String> {
            self.0.send(Some(glow.clone())).map_err(|e| e.to_string())
        }

        fn restore(&mut self) -> Result<(), String> {
            self.0.send(None).map_err(|e| e.to_string())
        }
    }

    fn one(colour: [u8; 3]) -> Glow {
        Glow {
            calm: false,
            lights: vec![colour],
            header: None,
        }
    }

    /// **A device is told each change once, and is as it was whenever the
    /// lights are let go and when the process feeding it is gone**, however it
    /// went: its end of the pipe closes.
    #[test]
    fn a_device_is_put_back_when_let_go() {
        let (tx, rx) = channel();
        let (reads, mut says) = pipe().unwrap();
        let serving = thread::spawn(move || {
            serve(BufReader::new(reads), || vec![Box::new(Told(tx.clone()))]);
        });
        let next = || rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut say = |g: Option<Glow>| {
            writeln!(says, "{}", serde_json::to_string(&g).unwrap()).unwrap();
        };
        let (red, blue) = (one([255, 0, 0]), one([0, 0, 255]));
        say(Some(red.clone()));
        assert_eq!(next(), Some(red.clone()));
        say(Some(red.clone()));
        say(Some(blue.clone()));
        assert_eq!(next(), Some(blue));
        say(None);
        assert_eq!(next(), None);
        say(Some(red.clone()));
        assert_eq!(next(), Some(red));
        drop(says);
        assert_eq!(next(), None);
        serving.join().unwrap();
        assert!(rx.try_recv().is_err());
    }
}
