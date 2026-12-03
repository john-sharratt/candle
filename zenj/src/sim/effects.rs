//! The brain's effects on the simulated rekordbox (§2), each taking the
//! time it takes on a real night: *NYE Next* stocked as Spotify's API and
//! rekordbox's refresh of a streamed playlist take, the load scenario run
//! by its own eyes and hands as the screen's hands take through the
//! browser's goals. Each is done when the virtual clock reaches it, so the
//! brain has nothing sooner than it would live.

use std::mem::take;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::rekordbox::Rekordbox;
use super::scenario::{SimEyes, SimHands};
use crate::brain::effects::{Effects, Prepared, Stocked};
use crate::music::Profile;
use crate::next::{Source, NAME};
use crate::rekordbox::scenario::goal::Song;
use crate::rekordbox::scenario::load::ready_to_load;
use crate::rekordbox::scenario::runner::run;

/// *NYE Next* replaced and shown in rekordbox's browser.
pub const STOCK_MS: u64 = 2_500;
/// The browser made ready for a load: a dialog closed, the source, the
/// playlist opened, the row selected.
pub const PREPARE_MS: u64 = 6_000;

type Job = Box<dyn FnOnce() + Send>;

/// The brain's effects, on the simulated rekordbox, in virtual time.
pub struct SimEffects {
    pub rekordbox: Arc<Mutex<Rekordbox>>,
    /// The virtual clock: milliseconds since the night began.
    pub clock: Arc<AtomicU64>,
    due: Mutex<Vec<(u64, Job)>>,
}

impl SimEffects {
    pub fn new(rekordbox: Arc<Mutex<Rekordbox>>, clock: Arc<AtomicU64>) -> SimEffects {
        SimEffects {
            rekordbox,
            clock,
            due: Mutex::new(Vec::new()),
        }
    }

    fn after(&self, ms: u64, job: Job) {
        let at = self.clock.load(Ordering::Relaxed) + ms;
        self.due
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((at, job));
    }

    /// Every effect the virtual clock has reached, done, in the order they
    /// were asked.
    pub fn run_due(&self) {
        let now = self.clock.load(Ordering::Relaxed);
        let ready: Vec<Job> = {
            let mut due = self.due.lock().unwrap_or_else(|e| e.into_inner());
            let (ready, waiting) = take(&mut *due).into_iter().partition(|(at, _)| *at <= now);
            *due = waiting;
            ready.into_iter().map(|(_, j)| j).collect()
        };
        for job in ready {
            job();
        }
    }
}

impl Effects for SimEffects {
    fn stock(&self, track: Profile, done: Stocked) {
        let rb = self.rekordbox.clone();
        self.after(
            STOCK_MS,
            Box::new(move || {
                rb.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .playlists
                    .insert(NAME.into(), vec![track.id]);
                done(Vec::new());
            }),
        );
    }

    fn prepare(&self, song: Song, done: Prepared) {
        let rb = self.rekordbox.clone();
        self.after(
            PREPARE_MS,
            Box::new(move || {
                let eyes = SimEyes(rb.clone());
                let mut hands = SimHands(rb);
                done(run(
                    &ready_to_load(Source::Spotify, &song),
                    &eyes,
                    &mut [&mut hands],
                    &|_| {},
                ));
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    /// **Stocking takes its time**: *NYE Next* holds the track, and the
    /// brain hears it is done, only once the virtual clock reaches it.
    #[test]
    fn an_effect_is_done_when_the_clock_reaches_it() {
        let rb = Arc::new(Mutex::new(Rekordbox::new([club("a", 120.0, "8A", 0.5)])));
        let clock = Arc::new(AtomicU64::new(1_000));
        let fx = SimEffects::new(rb.clone(), clock.clone());
        let heard = Arc::new(Mutex::new(false));
        let h = heard.clone();
        fx.stock(
            club("a", 120.0, "8A", 0.5),
            Box::new(move |_| *h.lock().unwrap() = true),
        );
        clock.store(1_000 + STOCK_MS - 1, Ordering::Relaxed);
        fx.run_due();
        assert!(!*heard.lock().unwrap());
        assert!(!rb.lock().unwrap().playlists.contains_key(NAME));
        clock.store(1_000 + STOCK_MS, Ordering::Relaxed);
        fx.run_due();
        assert!(*heard.lock().unwrap());
        assert_eq!(rb.lock().unwrap().playlists[NAME].len(), 1);
    }
}
