//! A night run against the simulated rekordbox in virtual time
//! (`docs/zenj_simulation.md` §4): the conductor and the brain built as for a
//! real night, their seams the simulation's, stepped on a fixed step from
//! the night's start to its stop. The brain is given only what it has live —
//! the clock, the decks as the reader publishes them every 20 ms, the
//! browser, the library — and its effects take their real time. The judge
//! listens on the master throughout; what it found, with every fault ZenJ
//! said, is the night's [`Verdict`]. What the tools ask of the brain is
//! asked at its time, as a tool asks it, and answered in the night's log.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use chrono::{DateTime, Local, TimeDelta};
use rtrb::RingBuffer;
use tokio::sync::oneshot;
use tokio::sync::oneshot::error::TryRecvError;

use super::effects::{Choose, SimEffects, SimZen, ZenCall};
use super::judge::failure::Verdict;
use super::judge::moment::Moment;
use super::judge::phase::Party;
use super::judge::Judge;
use super::mishap::{Befalls, Mishap};
use super::rekordbox::Rekordbox;
use super::sink::{Moved, SimSink};
use crate::ascent::ranking::PLAYLIST;
use crate::ascent::Ranking;
use crate::brain::ambience::{tagged, Ambience};
use crate::brain::budget::Budget;
use crate::brain::curve::Curve;
use crate::brain::mixing::Sheets;
use crate::brain::night::Night;
use crate::brain::run::{Ask, Brain, Loop};
use crate::brain::serving::Service;
use crate::conductor::{Command, Conductor, Doing, State as ConductorState};
use crate::control::{Control, Knob};
use crate::deck::Known;
use crate::events::{Events, Kind};
use crate::hands::{Combos, Hands, Holder};
use crate::library::Library;
use crate::live::Live;
use crate::midi::{Map, Reading, Touch};
use crate::mixer::Mixer;
use crate::music::{Profile, TrackId};
use crate::next::Source;
use crate::rekordbox::collection::Collection;
use crate::rekordbox::spotify_log::Refusals;

/// How often the brain looks, as on a real night.
pub const BRAIN_EVERY: Duration = Duration::from_millis(500);
/// How often the readers publish the decks and the browser, as on a real
/// night.
pub const READ_EVERY: Duration = Duration::from_millis(20);
/// The step a night is run on.
pub const STEP: Duration = Duration::from_millis(5);
/// How long after the last touch lent decks go back.
pub const COOLDOWN: Duration = Duration::from_secs(60);

/// What a night is run from.
pub struct Setup {
    pub library: Vec<Profile>,
    /// Each person's share of the night.
    pub people: BTreeMap<String, f32>,
    pub request_share: f32,
    pub curve: Curve,
    pub midnight: DateTime<Local>,
    /// The night's shape, its end the set's.
    pub party: Party,
    /// The music before the doors, and how loud.
    pub ambience: Ambience,
    pub start: DateTime<Local>,
    /// When the run stops: after the end, so the end is judged.
    pub stop: DateTime<Local>,
    /// The virtual controller's map, as rekordbox's mapping of it is made.
    pub map: Map,
    /// Where rekordbox's collection would be read from: a simulated night
    /// has none, so an empty folder.
    pub collection: PathBuf,
    /// What goes wrong, and when.
    pub mishaps: Vec<Befalls>,
    /// The streamed playlists rekordbox's browser shows, by name: the
    /// tracks each lists, in order. The ranking's own is there with every
    /// ranked track of the library, unless it is given here.
    pub playlists: BTreeMap<String, Vec<TrackId>>,
    /// What the tools ask of the brain, and when.
    pub asks: Vec<Asked>,
    /// What a person does on the FLX4, and when.
    pub touches: Vec<Touched>,
    /// The ranking the party walks from the doors, when the night has one.
    pub ranking: Option<Arc<Ranking>>,
    /// Zen, asked live for each pick; without it the shortlist's best is
    /// taken, as when Zen is late.
    pub zen: Option<SimZen>,
    /// The guide and the words a mix is asked with; with none no mix is.
    pub sheets: Arc<Sheets>,
    /// How a mix is chosen when Zen is not there to; without it the mix the
    /// methods choose stands.
    pub mixes: Option<Choose>,
}

/// An ask of the brain at a time of the night, made as a tool makes it: its
/// answer is written in the night's log.
pub struct Asked {
    pub at: DateTime<Local>,
    pub ask: Box<dyn FnOnce(oneshot::Sender<String>) -> Ask>,
}

/// A person's hand on the FLX4 at a time of the night: rekordbox acts on it,
/// and ZenJ observes it.
#[derive(Debug, Clone, Copy)]
pub struct Touched {
    pub at: DateTime<Local>,
    pub control: Control,
    pub reading: Reading,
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

/// What a night did.
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub played: Vec<Played>,
    pub verdict: Verdict,
    /// ZenJ's own account of the night, every event with its time: what a
    /// failure is read beside.
    pub log: Vec<(DateTime<Local>, String)>,
    /// Controls the simulated rekordbox took and does not act on.
    pub ignored: BTreeMap<String, u32>,
    /// Every pick Zen was asked, with its answer and how long it took.
    pub zen: Vec<ZenCall>,
    /// The fault still standing at its end, as ZenJ is asked for it.
    pub fault: Option<String>,
    /// Every control ZenJ moved or pressed, and when.
    pub moved: Vec<(DateTime<Local>, Control)>,
}

fn locked(rb: &Mutex<Rekordbox>) -> MutexGuard<'_, Rekordbox> {
    rb.lock().unwrap_or_else(|e| e.into_inner())
}

/// The night `setup` describes, run.
pub fn run(setup: Setup) -> Outcome {
    let rb = Arc::new(Mutex::new(Rekordbox::new(setup.library.clone())));
    if let Some(r) = &setup.ranking {
        let mut ranked: Vec<(u32, TrackId)> = setup
            .library
            .iter()
            .filter_map(|p| Some((r.rank_of(p)?, p.id.clone())))
            .collect();
        ranked.sort();
        let rows = ranked.into_iter().map(|(_, id)| id).collect();
        locked(&rb).playlists.insert(PLAYLIST.into(), rows);
    }
    locked(&rb).playlists.extend(setup.playlists);
    let library = Library::new(setup.library.clone());
    // What a person brings is named by rekordbox's library, not the night's.
    let brought = setup.mishaps.iter().filter_map(|b| match &b.what {
        Mishap::Dragged(_, p) => Some((**p).clone()),
        _ => None,
    });
    let named = setup.library.iter().cloned().chain(brought).collect();
    let known = Arc::new(Known::new(
        Library::new(named),
        Arc::new(Collection::new(&setup.collection, &setup.collection)),
    ));
    let mut night = Night::new(
        library,
        setup.curve.clone(),
        Budget::new(setup.people.clone(), setup.request_share),
        setup.midnight,
        setup.party.end,
        setup.ambience.clone(),
    );
    night.walk(setup.ranking.clone());
    let events = Arc::new(Events::new());
    let snapshot = Arc::new(ArcSwap::from_pointee(locked(&rb).snapshot()));
    let browser = Arc::new(ArcSwap::from_pointee(None));
    let state = Arc::new(ArcSwap::from_pointee(ConductorState::default()));
    let (commands, received) = mpsc::channel();
    let (mut touch, touches) = RingBuffer::new(64);
    let clock = Arc::new(AtomicU64::new(0));
    let moved = Moved::default();
    let mut conductor = Conductor {
        map: setup.map.clone(),
        out: Some(Box::new(SimSink {
            rekordbox: rb.clone(),
            map: setup.map.clone(),
            clock: clock.clone(),
            moved: moved.clone(),
        })),
        touches,
        commands: received,
        snapshot: snapshot.clone(),
        browser: browser.clone(),
        refusals: Refusals::Said(locked(&rb).refused.clone()),
        state: state.clone(),
        events: events.clone(),
        hands: Hands::new(Combos::default()),
        cooldown: COOLDOWN,
        lead_beats: 0.0,
        mixer: Arc::new(ArcSwap::from_pointee(Mixer::default())),
    };
    conductor.start();
    let has = state.clone();
    let effects = Arc::new(SimEffects::new(
        rb.clone(),
        clock.clone(),
        Arc::new(move || has.load().holder == Holder::Human),
        setup.zen,
        setup.mixes,
    ));
    let mut brain = Brain {
        night,
        snapshot: snapshot.clone(),
        mixer: conductor.mixer.clone(),
        conductor: state.clone(),
        commands: commands.clone(),
        events: events.clone(),
        live: Arc::new(ArcSwap::from_pointee(Live::default())),
        effects: effects.clone(),
        sheets: setup.sheets.clone(),
        studying: Arc::new(Mutex::new(None)),
        browser: browser.clone(),
        stocked: Arc::new(Mutex::new(None)),
        unlisted: Arc::default(),
        unready: Arc::default(),
        absent: Arc::default(),
        prepared: Arc::new(Mutex::new(None)),
        preparing: Arc::new(AtomicBool::new(false)),
        landing: Arc::new(AtomicU32::new(0.5f32.to_bits())),
        rekordbox: Arc::new(AtomicBool::new(true)),
        known,
        service: Service::of(Source::Spotify),
        through: Arc::new(Mutex::new(None)),
        mixing: None,
        afresh: false,
        skipping: None,
    };

    // The night opened as a person opens it: the track nearest the curve's
    // first energy, of the music the hour asks for, playing on deck 1, its
    // fader where the hour wants it, the decks handed to ZenJ.
    let target = setup.curve.target(setup.start);
    let tags = setup.ambience.tags_at(setup.start);
    let level = setup.ambience.level_at(setup.start);
    let first = setup
        .library
        .iter()
        .filter(|p| tagged(p, tags))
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
        r.decks[0].fader = level;
        r.decks[0].playing = true;
    }
    let base = Instant::now();
    let _ = touch.push(Touch {
        control: Control::Knob(Knob::Fader(1)),
        reading: Reading::At(level),
        at: base,
    });
    let _ = commands.send(Command::Hand(Holder::Zenj));

    let mut judge = Judge::new(
        setup.party,
        setup.midnight,
        setup.ambience.clone(),
        setup.ranking.clone(),
    );
    let mut mishaps = setup.mishaps.clone();
    mishaps.sort_by_key(|m| m.at);
    let mut mishaps = mishaps.into_iter().peekable();
    let mut by_hand = setup.touches;
    by_hand.sort_by_key(|t| t.at);
    let mut by_hand = by_hand.into_iter().peekable();
    let mut asks = setup.asks;
    asks.sort_by_key(|a| a.at);
    let mut asks = asks.into_iter().peekable();
    let mut answers: Vec<oneshot::Receiver<String>> = Vec::new();
    let mut played = Vec::new();
    let mut log = Vec::new();
    let (mut doing, mut thinking) = (Doing::default(), Loop::default());
    let step_ms = STEP.as_secs_f64() * 1000.0;
    let mut elapsed = Duration::ZERO;
    let mut since_brain = BRAIN_EVERY;
    let mut since_read = READ_EVERY;
    let mut cursor = 0;
    let mut now = setup.start;
    while now < setup.stop {
        let at = base + elapsed;
        clock.store(elapsed.as_millis() as u64, Ordering::Relaxed);
        effects.run_due();
        {
            let mut r = locked(&rb);
            while let Some(m) = mishaps.next_if(|m| m.at <= now) {
                m.what.befall(&mut r);
            }
            while let Some(t) = by_hand.next_if(|t| t.at <= now) {
                let (control, reading) = (t.control, t.reading);
                r.apply(control, reading);
                let _ = touch.push(Touch {
                    control,
                    reading,
                    at,
                });
            }
            r.advance(step_ms);
            since_read += STEP;
            if since_read >= READ_EVERY {
                since_read = Duration::ZERO;
                snapshot.store(Arc::new(r.snapshot()));
                browser.store(Arc::new(r.browser()));
            }
            let mut m = Moment::of(&r, now, judge.phase(now), step_ms, setup.curve.target(now));
            judge.see(&mut m);
            for &n in &m.entered {
                let d = m.deck(n);
                if let (Some(t), Some(p)) = (d.track.clone(), m.profile(d)) {
                    played.push(Played {
                        at: now,
                        deck: n,
                        track: t,
                        energy: p.energy,
                        target: m.target,
                    });
                }
            }
            judge.automix(now, r.automix);
        }
        conductor.tick(&mut doing, at);
        since_brain += STEP;
        if since_brain >= BRAIN_EVERY {
            since_brain = Duration::ZERO;
            while let Some(a) = asks.next_if(|a| a.at <= now) {
                let (tx, rx) = oneshot::channel();
                brain.handle((a.ask)(tx), now);
                answers.push(rx);
            }
            answers.retain_mut(|rx| match rx.try_recv() {
                Ok(said) => {
                    log.push((now, format!("answered: {said}")));
                    false
                }
                Err(TryRecvError::Empty) => true,
                Err(TryRecvError::Closed) => false,
            });
            brain.tick(&mut thinking, now, at);
            for e in events.since(cursor, usize::MAX) {
                cursor = e.id;
                log.push((now, format!("{:?}: {}", e.kind, e.text)));
                if e.kind == Kind::Fault {
                    judge.fault(now, &e.text);
                }
            }
        }
        elapsed += STEP;
        now = setup.start + TimeDelta::from_std(elapsed).unwrap_or_default();
    }
    let r = locked(&rb);
    let m = Moment::of(&r, now, judge.phase(now), step_ms, setup.curve.target(now));
    let moved = moved.lock().unwrap_or_else(|e| e.into_inner());
    Outcome {
        moved: moved
            .iter()
            .map(|&(ms, c)| (setup.start + TimeDelta::milliseconds(ms as i64), c))
            .collect(),
        played,
        verdict: judge.finish(&m),
        log,
        ignored: r.ignored.clone(),
        zen: effects.calls(),
        fault: state.load().fault.clone(),
    }
}
