//! A night run against the simulated rekordbox in virtual time
//! (`docs/zenj_simulation.md` §4): the conductor and the brain built as for a
//! real night, their seams the simulation's, stepped on a fixed step from
//! the night's start to its end; what happened — every track heard, every
//! overlap of two, every silence, every fault — recorded as the night's
//! [`Outcome`].

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use chrono::{DateTime, Local, TimeDelta};
use rtrb::RingBuffer;

use super::effects::SimEffects;
use super::rekordbox::{Rekordbox, DECKS};
use super::sink::SimSink;
use crate::brain::budget::Budget;
use crate::brain::curve::Curve;
use crate::brain::night::Night;
use crate::brain::run::{Brain, Loop};
use crate::conductor::{Command, Conductor, Doing, State as ConductorState};
use crate::deck::Known;
use crate::events::{Events, Kind};
use crate::hands::{Combos, Hands, Holder};
use crate::library::Library;
use crate::live::Live;
use crate::midi::Map;
use crate::mixer::Mixer;
use crate::music::{Profile, TrackId};
use crate::rekordbox::collection::Collection;

/// How often the brain looks, as on a real night.
pub const BRAIN_EVERY: Duration = Duration::from_millis(500);
/// The step a night is run on.
pub const STEP: Duration = Duration::from_millis(5);

/// What a night is run from.
pub struct Setup {
    pub library: Vec<Profile>,
    /// Each person's share of the night.
    pub people: BTreeMap<String, f32>,
    pub request_share: f32,
    pub curve: Curve,
    pub midnight: DateTime<Local>,
    pub start: DateTime<Local>,
    pub end: DateTime<Local>,
    /// The virtual controller's map, as rekordbox's mapping of it is made.
    pub map: Map,
    /// Where rekordbox's collection would be read from: a simulated night
    /// has none, so an empty folder.
    pub collection: PathBuf,
}

/// A track heard: from when, on which deck, and the energy the curve asked
/// for then.
#[derive(Debug, Clone, PartialEq)]
pub struct Played {
    pub at: DateTime<Local>,
    pub deck: u8,
    pub track: TrackId,
    pub energy: f32,
    pub target: f32,
}

/// Two decks heard together: when it began, how long it lasted, and the
/// worst their tempos and beats stood apart through it.
#[derive(Debug, Clone, PartialEq)]
pub struct Overlap {
    pub at: DateTime<Local>,
    pub ms: f64,
    pub bpm_gap: f32,
    /// The beats' phase apart, `0..=0.5` of a beat.
    pub phase_gap: f64,
}

/// What a night did.
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub played: Vec<Played>,
    pub overlaps: Vec<Overlap>,
    /// Time nothing was heard, and the longest stretch of it.
    pub silent_ms: f64,
    pub longest_silence_ms: f64,
    pub faults: Vec<String>,
    /// Controls the simulated rekordbox took and does not act on.
    pub ignored: BTreeMap<String, u32>,
    pub automix: bool,
}

fn locked(rb: &Mutex<Rekordbox>) -> MutexGuard<'_, Rekordbox> {
    rb.lock().unwrap_or_else(|e| e.into_inner())
}

/// How far apart two beats' phases are, as a share of a beat, `0..=0.5`.
fn phase_apart(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(1.0);
    d.min(1.0 - d)
}

/// The night `setup` describes, run.
pub fn run(setup: Setup) -> Outcome {
    let rb = Arc::new(Mutex::new(Rekordbox::new(setup.library.clone())));
    let library = Library::new(setup.library.clone());
    let known = Arc::new(Known::new(
        library.clone(),
        Arc::new(Collection::new(&setup.collection, &setup.collection)),
    ));
    let night = Night::new(
        library,
        setup.curve.clone(),
        Budget::new(setup.people.clone(), setup.request_share),
        setup.midnight,
    );
    let events = Arc::new(Events::new());
    let snapshot = Arc::new(ArcSwap::from_pointee(locked(&rb).snapshot()));
    let browser = Arc::new(ArcSwap::from_pointee(None));
    let state = Arc::new(ArcSwap::from_pointee(ConductorState::default()));
    let (commands, received) = mpsc::channel();
    let (_touch, touches) = RingBuffer::new(64);
    let mut conductor = Conductor {
        map: setup.map.clone(),
        out: Some(Box::new(SimSink {
            rekordbox: rb.clone(),
            map: setup.map.clone(),
        })),
        touches,
        commands: received,
        snapshot: snapshot.clone(),
        browser: browser.clone(),
        state: state.clone(),
        events: events.clone(),
        hands: Hands::new(Combos::default()),
        lead_beats: 0.0,
        mixer: Arc::new(ArcSwap::from_pointee(Mixer::default())),
    };
    conductor.start();
    let mut brain = Brain {
        night,
        snapshot: snapshot.clone(),
        conductor: state,
        commands: commands.clone(),
        events: events.clone(),
        live: Arc::new(ArcSwap::from_pointee(Live::default())),
        zen: None,
        effects: Arc::new(SimEffects(rb.clone())),
        browser: browser.clone(),
        stocked: Arc::new(Mutex::new(None)),
        prepared: Arc::new(Mutex::new(None)),
        preparing: Arc::new(AtomicBool::new(false)),
        landing: Arc::new(AtomicU32::new(0.5f32.to_bits())),
        rekordbox: Arc::new(AtomicBool::new(true)),
        known,
    };

    // The night opened as a person opens it: the track nearest the curve's
    // first energy playing on deck 1, its fader up, the decks handed to ZenJ.
    let target = setup.curve.target(setup.start);
    let first = setup
        .library
        .iter()
        .min_by(|a, b| {
            (a.energy - target)
                .abs()
                .total_cmp(&(b.energy - target).abs())
                .then_with(|| a.id.cmp(&b.id))
        })
        .map(|p| p.id.clone());
    {
        let mut r = locked(&rb);
        if let Some(t) = &first {
            r.load(1, t);
        }
        r.master = Some(1);
        r.decks[0].fader = 1.0;
        r.decks[0].playing = true;
    }
    let _ = commands.send(Command::Hand(Holder::Zenj));

    let mut out = Outcome::default();
    let (mut doing, mut thinking) = (Doing::default(), Loop::default());
    let base = Instant::now();
    let step_ms = STEP.as_secs_f64() * 1000.0;
    let mut elapsed = Duration::ZERO;
    let mut since_brain = BRAIN_EVERY;
    let mut silence = 0.0;
    let mut heard_before = [false; DECKS];
    let mut overlap: Option<Overlap> = None;
    let mut cursor = 0;
    loop {
        let now = setup.start + TimeDelta::from_std(elapsed).unwrap_or_default();
        if now >= setup.end {
            break;
        }
        let at = base + elapsed;
        {
            let mut r = locked(&rb);
            r.advance(step_ms);
            snapshot.store(Arc::new(r.snapshot()));
            browser.store(Arc::new(r.browser()));

            // What is heard.
            let heard: Vec<usize> = (0..DECKS).filter(|&i| r.heard(i as u8 + 1)).collect();
            for &i in &heard {
                if !heard_before[i] {
                    if let Some(t) = r.decks[i].track.clone() {
                        let energy = r.library.get(&t).map_or(0.0, |p| p.energy);
                        out.played.push(Played {
                            at: now,
                            deck: i as u8 + 1,
                            track: t,
                            energy,
                            target: setup.curve.target(now),
                        });
                    }
                }
            }
            heard_before = [false; DECKS];
            heard.iter().for_each(|&i| heard_before[i] = true);
            match heard.len() {
                0 => {
                    out.silent_ms += step_ms;
                    silence += step_ms;
                    out.longest_silence_ms = out.longest_silence_ms.max(silence);
                }
                _ => silence = 0.0,
            }
            if let [a, b, ..] = heard[..] {
                let (da, db) = (&r.decks[a], &r.decks[b]);
                let o = overlap.get_or_insert(Overlap {
                    at: now,
                    ms: 0.0,
                    bpm_gap: 0.0,
                    phase_gap: 0.0,
                });
                o.ms += step_ms;
                o.bpm_gap = o.bpm_gap.max((da.bpm - db.bpm).abs());
                o.phase_gap = o.phase_gap.max(phase_apart(da.beat(), db.beat()));
            } else if let Some(o) = overlap.take() {
                out.overlaps.push(o);
            }
        }
        conductor.tick(&mut doing, at);
        since_brain += STEP;
        if since_brain >= BRAIN_EVERY {
            since_brain = Duration::ZERO;
            brain.tick(&mut thinking, now, at);
            for e in events.since(cursor, usize::MAX) {
                cursor = e.id;
                if e.kind == Kind::Fault {
                    out.faults
                        .push(format!("{} {}", now.format("%H:%M:%S"), e.text));
                }
            }
        }
        elapsed += STEP;
    }
    let r = locked(&rb);
    out.ignored = r.ignored.clone();
    out.automix = r.automix;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_apart_wrap_round_the_beat() {
        assert!((phase_apart(3.1, 7.9) - 0.2).abs() < 1e-9);
        assert!((phase_apart(2.25, 2.75) - 0.5).abs() < 1e-9);
        assert_eq!(phase_apart(4.0, 9.0), 0.0);
    }
}
