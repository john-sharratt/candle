//! The house's show, live on the agent that owns the lights
//! (`docs/house_lights.md` §2, §6.9): the world's [`Show`] — its timeline,
//! version and before-reading — drawn on the room ([`super::conductor`]) by a
//! thread of its own, sending each bulb only its changes.
//!
//! **The stage keeps nothing the world does not.** Each call hands it the
//! whole show, and it plays the newest version it has been handed, refusing an
//! older one: an owner that comes back after another took over cannot play over
//! it. The first show it is handed reads every bulb unless the world already
//! holds the reading, and answers with it for the world to keep; a stage taking
//! over a show is handed the reading and never reads the show's own colours as
//! the room's. A reading is kept by light, so a show whose lights change keeps
//! each light's own. Every [`TICK`] the thread draws the instant and sends each
//! light only a change, so no bulb is asked more often than the room's bulbs
//! keep up with; a keyed moment is sent at once and again, and a light that
//! has come to rest is told again a little after ([`SETTLED`]), so a change
//! lost on the way is not a bulb left as the show had it; and one at rest is
//! asked every [`WATCH`] what it shows, and told again when that is another
//! thing and nobody set it so by hand. A bulb that does not answer is asked
//! every [`SEEK`], and once it is taken for off at the wall it is told what to
//! show with every question, so it is right as soon as it hears anything
//! after its switch is turned on. When the timeline
//! runs out every bulb that said what it showed is put back from the world's
//! reading. A stage handed back ([`Stage::hand_back`]) stops sending at once
//! and puts nothing back: the show goes on from the next owner.
//!
//! **One thread plays a stage's show.** Each show begun is a generation of
//! its own; a thread whose generation is no longer the stage's stops without
//! sending, so a show begun just after one was handed back is never drawn
//! twice. A thread putting the room back keeps the show until it has, and a
//! newer timeline handed it meanwhile plays on from the same thread.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::take;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::proto::wiz::{Pilot, Reading, SigningKey, PORT};
use crate::scope::{in_house, LocalNet};

use super::conductor::{Conductor, Drawings};
use super::light::Light;
use super::player::{restore, Played, Wire, AGAIN};
use super::rgb::fitted;
use super::timeline::Timeline;

/// How often the room is drawn and sent: a light is changed at most this
/// often — under the 17 a second the room's bulbs were measured at.
pub const TICK: Duration = Duration::from_millis(60);

/// How long after its last change a light at rest is told it again. Then it
/// is watched ([`WATCH`]).
pub const SETTLED: [Duration; 2] = [Duration::from_millis(500), Duration::from_secs(2)];

/// How often a light at rest is asked what it shows, from as long after its
/// last change.
pub const WATCH: Duration = Duration::from_secs(1);

/// How often a bulb that left the last question unanswered is asked again,
/// and one that is gone told again: how long after it is back on the network
/// it shows what it should.
pub const SEEK: Duration = Duration::from_millis(400);

/// How many questions running a bulb leaves unanswered before it is taken for
/// gone: off at the wall, so whatever it shows when it is back is not a
/// person's choice.
const GONE: u32 = 3;

/// What a light was last told, and whether it shows it.
#[derive(Debug, Clone, Copy)]
struct Told {
    pilot: Pilot,
    at: Instant,
    /// How many times it was told again since.
    again: usize,
    asked: Option<Instant>,
    /// The questions left unanswered since its last answer.
    unanswered: u32,
    /// Whether it has said it shows this, and has not been gone since.
    shown: bool,
    /// Whether it was set by hand since it showed this.
    by_hand: bool,
}

/// How far a white moves, in kelvin, before a light under a cue that yields
/// to hands is told: one told all the time is never at rest, and only a light
/// at rest is asked what it shows, which is how a hand on it is known.
const SLIGHT: u16 = 50;

/// Whether `a` and `b` are one white but for a slight difference in
/// temperature.
fn alike(a: Pilot, b: Pilot) -> bool {
    match (a, b) {
        (
            Pilot::White {
                kelvin: ka,
                dimming: da,
            },
            Pilot::White {
                kelvin: kb,
                dimming: db,
            },
        ) => da == db && ka.abs_diff(kb) < SLIGHT,
        _ => a == b,
    }
}

impl Told {
    fn new(pilot: Pilot, at: Instant) -> Told {
        Told {
            pilot,
            at,
            again: 0,
            asked: None,
            unanswered: 0,
            shown: false,
            by_hand: false,
        }
    }

    /// Whether it is to be asked what it shows at `now`, counting it asked.
    fn ask(&mut self, now: Instant) -> bool {
        let every = if self.unanswered > 0 { SEEK } else { WATCH };
        if now.duration_since(self.asked.unwrap_or(self.at)) < every {
            return false;
        }
        self.asked = Some(now);
        self.unanswered += 1;
        if self.gone() {
            self.shown = false;
            self.by_hand = false;
        }
        true
    }

    /// Whether its bulb has stopped answering.
    fn gone(&self) -> bool {
        self.unanswered > GONE
    }

    /// Whether a bulb that says it shows `r` is to be told again. One that
    /// showed what it was told and now shows another thing was set by hand,
    /// and is left as it was set until the show changes it; unless it has
    /// taken no change since it was powered, and shows its own power-on look.
    fn astray(&mut self, r: &Reading) -> bool {
        if self.asked.is_none() {
            // An answer to a question from before its last change.
            return false;
        }
        self.unanswered = 0;
        if r.fresh {
            self.shown = false;
        }
        if self.pilot.shows(r) {
            self.shown = true;
        }
        self.by_hand = self.shown && !self.pilot.shows(r);
        !self.shown
    }

    /// Whether `p` is no change to it: what it was told, or — under a cue
    /// that yields to hands — as good as that, or a light set by hand.
    fn stays(&self, p: Pilot, yields: bool) -> bool {
        self.pilot == p || (yields && (self.by_hand || alike(self.pilot, p)))
    }

    /// Whether it is to be told again at `now`, counting it told. One set by
    /// hand is not.
    fn due(&mut self, now: Instant) -> bool {
        if self.by_hand {
            return false;
        }
        let due = SETTLED
            .get(self.again)
            .is_some_and(|after| now.duration_since(self.at) >= *after);
        self.again += usize::from(due);
        due
    }
}

/// A light of the show and where its bulb is on the network: an address, or
/// an address and port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Placed {
    #[serde(flatten)]
    pub light: Light,
    pub address: String,
    /// Its bulb's own white LEDs are not used: it is told every white as red,
    /// green and blue.
    #[serde(default)]
    pub rgb_only: bool,
}

/// What each light's bulb showed before a show, by the light's name; a light
/// whose bulb did not say is not in it.
pub type Before = BTreeMap<String, Pilot>;

/// A show as the world keeps it, handed whole to the agent that owns the
/// lights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Show {
    /// The world whose lights these are.
    pub world: String,
    /// One above the version before it: an owner refuses an older one.
    pub version: u64,
    pub lights: Vec<Placed>,
    pub timeline: Timeline,
    /// The room before the show began; `None` until it has been read.
    #[serde(default)]
    pub before: Option<Before>,
}

/// The key a show's changes are signed with, as a call hands it over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Key {
    /// The house's: a key, or none for bulbs that take a change unsigned.
    Given(Option<SigningKey>),
    /// Not sent: the one the stage already holds.
    Kept,
}

/// What a stage made of a show it was handed.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Taken {
    /// The line a caller reads: what plays and what follows.
    pub line: String,
    /// The room as this call read it before the show began, for the world to
    /// keep; only when this call read it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<Before>,
    /// The stage plays no show and was handed no key: hand it the house's.
    #[serde(default)]
    pub needs_key: bool,
    /// The timeline had run out: the room is put back and nothing plays.
    #[serde(default)]
    pub ended: bool,
    /// The lights found showing another thing than they were told, and told
    /// again, since the last call.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub mended: BTreeSet<String>,
    /// The lights whose bulbs have stopped answering.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub gone: BTreeSet<String>,
}

/// The time on the stage's clock: Unix milliseconds, the clock a DJ feed's
/// instants are on.
pub fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1_000.0)
}

/// `heard`, each bulb's answer in `names`' order, as a reading by light.
fn keyed(names: &[String], heard: Vec<Option<Pilot>>) -> Before {
    names
        .iter()
        .zip(heard)
        .filter_map(|(n, p)| Some((n.clone(), p?)))
        .collect()
}

/// `reading` in `names`' order: what each light goes back to, as its bulb is
/// told it.
fn in_order(reading: &Before, names: &[String], rgb_only: &[bool]) -> Vec<Option<Pilot>> {
    names
        .iter()
        .zip(rgb_only)
        .map(|(n, rgb)| reading.get(n).map(|p| fitted(*p, *rgb)))
        .collect()
}

struct Live {
    generation: u64,
    world: String,
    version: u64,
    names: Vec<String>,
    bulbs: Vec<SocketAddrV4>,
    /// Which of the bulbs are told every white as red, green and blue.
    rgb_only: Vec<bool>,
    timeline: Timeline,
    conductor: Conductor,
    drawings: Drawings,
    before: Before,
    key: Option<SigningKey>,
    mended: BTreeSet<String>,
    gone: BTreeSet<String>,
}

/// A stage: at most one show at a time, live while its timeline lasts.
#[derive(Default)]
pub struct Stage {
    live: Arc<Mutex<Option<Live>>>,
    generations: AtomicU64,
}

fn lock(m: &Mutex<Option<Live>>) -> MutexGuard<'_, Option<Live>> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The machine's stage, which the owner's calls go to.
pub fn stage() -> &'static Stage {
    static STAGE: OnceLock<Stage> = OnceLock::new();
    STAGE.get_or_init(Stage::default)
}

/// Each light's bulb, refused when one is at no address or off the house
/// network.
pub fn addresses(placed: &[Placed], nets: &[LocalNet]) -> Result<Vec<SocketAddrV4>, String> {
    placed
        .iter()
        .map(|p| {
            let at = p
                .address
                .parse::<SocketAddrV4>()
                .or_else(|_| {
                    p.address
                        .parse::<Ipv4Addr>()
                        .map(|ip| SocketAddrV4::new(ip, PORT))
                })
                .map_err(|_| format!("{} is at no address: `{}`", p.light.name, p.address))?;
            if !in_house(nets, *at.ip()) {
                return Err(format!(
                    "{} at {} is not on the house network",
                    p.light.name,
                    at.ip()
                ));
            }
            Ok(at)
        })
        .collect()
}

fn seconds(ms: f64) -> String {
    format!("{:.0} s", (ms / 1_000.0).max(0.0))
}

/// What `timeline` plays at `now` and what follows, in a line.
pub fn said(timeline: &Timeline, now: f64) -> String {
    let playing = timeline.playing(now).unwrap_or("nothing yet");
    let queued: Vec<String> = timeline
        .queued(now)
        .into_iter()
        .map(|(name, at)| format!("{name} in {}", seconds(at - now)))
        .collect();
    match queued.is_empty() {
        true => format!("Playing {playing}; nothing queued."),
        false => format!("Playing {playing}; then {}.", queued.join(", ")),
    }
}

impl Stage {
    /// Play `show`, signing with `key`, on the house's network `nets`:
    /// begun when nothing plays, the playing show replaced by it when it is
    /// as new or newer. `ended` is told how a show this call began came out,
    /// once its thread stops. Refused — nothing taken — when anything in it is
    /// wrong, when it is older than the one playing, or when another world's
    /// show plays here.
    pub fn take(
        &self,
        show: Show,
        key: Key,
        nets: &[LocalNet],
        ended: impl FnOnce(Result<Played, String>) + Send + 'static,
    ) -> Result<Taken, String> {
        if show.lights.is_empty() {
            return Err("the show has no lights to play on".into());
        }
        let bulbs = addresses(&show.lights, nets)?;
        self.take_on(show, key, bulbs, ended)
    }

    /// [`Self::take`] on `bulbs` already found, one for each of the show's
    /// lights. The bulbs are read and put back with the stage unlocked, so a
    /// hand-back never waits on the network.
    pub fn take_on(
        &self,
        show: Show,
        key: Key,
        bulbs: Vec<SocketAddrV4>,
        ended: impl FnOnce(Result<Played, String>) + Send + 'static,
    ) -> Result<Taken, String> {
        let lights: Vec<Light> = show.lights.iter().map(|p| p.light.clone()).collect();
        let names: Vec<String> = lights.iter().map(|l| l.name.clone()).collect();
        let rgb_only: Vec<bool> = show.lights.iter().map(|p| p.rgb_only).collect();
        let now = now_ms();
        let key = {
            let mut live = lock(&self.live);
            if let Some(l) = live.as_mut() {
                return Self::update(l, show, key, bulbs, &lights, now);
            }
            match key {
                Key::Given(k) => k,
                Key::Kept => {
                    return Ok(Taken {
                        line: "No show plays here and no key came with it: send the house's key."
                            .into(),
                        needs_key: true,
                        ..Taken::default()
                    })
                }
            }
        };
        let mut drawings = Drawings::default();
        let conductor = Conductor::draw(&show.timeline, &lights, &mut drawings)?;
        let mut wire = Wire::open(key).map_err(|e| e.to_string())?;
        if show.timeline.done(now) {
            // Over before it reached this stage: the room is put back from
            // the world's reading, and nothing begins.
            let restored = show.before.as_ref().map_or(0, |b| {
                restore(&mut wire, &bulbs, &in_order(b, &names, &rgb_only))
            });
            return Ok(Taken {
                line: format!("The show has ended: {restored} lights are as they were before it."),
                ended: true,
                ..Taken::default()
            });
        }
        let (before, read) = match &show.before {
            Some(b) => (b.clone(), None),
            None => {
                let heard = wire.before(&bulbs).map_err(|e| e.to_string())?;
                let b = keyed(&names, heard);
                (b.clone(), Some(b))
            }
        };
        let mut live = lock(&self.live);
        if live.is_some() {
            // Another call began a show while the bulbs were read: this one
            // joins it.
            drop(live);
            let joined = Show {
                before: Some(before),
                ..show
            };
            let taken = self.take_on(joined, Key::Given(key), bulbs, ended)?;
            return Ok(Taken {
                before: read,
                ..taken
            });
        }
        let generation = self.generations.fetch_add(1, Ordering::SeqCst) + 1;
        let line = said(&show.timeline, now);
        *live = Some(Live {
            generation,
            world: show.world,
            version: show.version,
            names,
            bulbs,
            rgb_only,
            timeline: show.timeline,
            conductor,
            drawings,
            before,
            key,
            mended: BTreeSet::new(),
            gone: BTreeSet::new(),
        });
        drop(live);
        let playing = Arc::clone(&self.live);
        let spawned = thread::Builder::new()
            .name("light-show".into())
            .spawn(move || ended(run(&playing, wire, generation)));
        if let Err(e) = spawned {
            *lock(&self.live) = None;
            return Err(format!("the show could not be begun: {e}"));
        }
        Ok(Taken {
            line,
            before: read,
            ..Taken::default()
        })
    }

    /// The playing show `l` replaced by `show`, when it is the same world's
    /// and no older.
    fn update(
        l: &mut Live,
        show: Show,
        key: Key,
        bulbs: Vec<SocketAddrV4>,
        lights: &[Light],
        now: f64,
    ) -> Result<Taken, String> {
        if l.world != show.world {
            return Err(format!(
                "the lights of {} are played here: {}'s cannot be",
                l.world, show.world
            ));
        }
        if show.version < l.version {
            return Err(format!(
                "version {} is older than the {} playing",
                show.version, l.version
            ));
        }
        l.conductor = Conductor::draw(&show.timeline, lights, &mut l.drawings)?;
        l.version = show.version;
        l.names = lights.iter().map(|x| x.name.clone()).collect();
        l.rgb_only = show.lights.iter().map(|p| p.rgb_only).collect();
        l.bulbs = bulbs;
        l.timeline = show.timeline;
        if let Some(b) = show.before {
            l.before = b;
        }
        if let Key::Given(k) = key {
            l.key = k;
        }
        Ok(Taken {
            line: said(&l.timeline, now),
            mended: take(&mut l.mended),
            gone: l.gone.clone(),
            ..Taken::default()
        })
    }

    /// Stop playing at once, putting nothing back — the lights are another
    /// owner's from now on. The world whose show it was, if one played.
    pub fn hand_back(&self) -> Option<String> {
        lock(&self.live).take().map(|l| l.world)
    }

    /// The world whose show plays here, if one does.
    pub fn playing(&self) -> Option<String> {
        lock(&self.live).as_ref().map(|l| l.world.clone())
    }
}

/// Keep `l`'s lights at rest as `last` told them: each asked what it shows
/// when it is time to, each `heard` showing another thing told again, and
/// each whose bulb is gone told with every question.
fn watch(
    wire: &mut Wire,
    l: &mut Live,
    last: &mut [Option<Told>],
    heard: &[(SocketAddrV4, Reading)],
) {
    let now = Instant::now();
    for ((told, at), name) in last.iter_mut().zip(&l.bulbs).zip(&l.names) {
        let Some(told) = told else {
            continue;
        };
        for (_, r) in heard.iter().filter(|(from, _)| from == at) {
            // One back from the wall was told as it came, and may show it
            // already.
            let back = told.gone();
            if told.astray(r) {
                wire.send(*at, told.pilot);
                l.mended.insert(name.clone());
            } else if back {
                l.mended.insert(name.clone());
            }
        }
        if told.ask(now) {
            if told.gone() {
                wire.send(*at, told.pilot);
            }
            wire.ask(*at);
        }
        match told.gone() {
            true => l.gone.insert(name.clone()),
            false => l.gone.remove(name),
        };
    }
}

/// Draw and send generation `generation`'s show until its timeline runs out,
/// then put the room back; or until it is handed back or replaced by a show
/// of another generation, putting nothing back.
fn run(live: &Mutex<Option<Live>>, mut wire: Wire, generation: u64) -> Result<Played, String> {
    wire.listen().map_err(|e| e.to_string())?;
    let mut last: Vec<Option<Told>> = Vec::new();
    let mut placed: (Vec<String>, Vec<SocketAddrV4>) = Default::default();
    let mut last_key = None;
    // What the bulbs were last sent under: one that refused a change signed
    // with another key still shows what it did before it.
    let mut signed = lock(live).as_ref().and_then(|l| l.key);
    let mut frames = 0;
    loop {
        let t = now_ms();
        let heard = wire.heard();
        let (frame, yields, done, bulbs, rgb_only, before, key) = {
            let mut guard = lock(live);
            let Some(l) = guard.as_mut().filter(|l| l.generation == generation) else {
                return Ok(Played {
                    frames,
                    sent: wire.sent,
                    restored: 0,
                });
            };
            wire.set_key(l.key);
            // Other lights, another order of them or a bulb at another
            // address are told afresh.
            if placed.0 != l.names || placed.1 != l.bulbs {
                placed = (l.names.clone(), l.bulbs.clone());
                last = vec![None; l.bulbs.len()];
            }
            watch(&mut wire, l, &mut last, &heard);
            (
                l.conductor.frame(t),
                l.timeline.yields(t),
                l.timeline.done(t),
                l.bulbs.clone(),
                l.rgb_only.clone(),
                in_order(&l.before, &l.names, &l.rgb_only),
                l.key,
            )
        };
        if key != signed {
            signed = key;
            last.iter_mut().for_each(|p| *p = None);
        }

        if let Some(f) = frame {
            frames += 1;
            let keyed = f.key.is_some() && f.key != last_key;
            last_key = f.key;
            let mut sent = Vec::new();
            for (i, cell) in f.cells.iter().enumerate() {
                let (Some(to), Some(p)) = (bulbs.get(i), cell.pilot().or(before[i])) else {
                    continue;
                };
                let p = fitted(p, rgb_only[i]);
                let now = Instant::now();
                match &mut last[i] {
                    Some(told) if told.stays(p, yields) && !keyed => {
                        if told.due(now) {
                            wire.send(*to, told.pilot);
                        }
                    }
                    told => {
                        wire.send(*to, p);
                        *told = Some(Told::new(p, now));
                        sent.push((*to, p));
                    }
                }
            }
            if keyed {
                thread::sleep(AGAIN);
                for (to, p) in sent {
                    wire.send(to, p);
                }
            }
        }
        if done {
            let restored = restore(&mut wire, &bulbs, &before);
            let mut guard = lock(live);
            match guard.as_ref() {
                Some(l) if l.generation == generation && l.timeline.done(now_ms()) => {
                    *guard = None;
                    return Ok(Played {
                        frames,
                        sent: wire.sent,
                        restored,
                    });
                }
                // A newer timeline came while the room was put back: it
                // plays on, every light sent afresh.
                Some(l) if l.generation == generation => {
                    last.iter_mut().for_each(|p| *p = None);
                    last_key = None;
                }
                _ => {
                    return Ok(Played {
                        frames,
                        sent: wire.sent,
                        restored,
                    })
                }
            }
        }
        thread::sleep(TICK);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;
    use crate::proto::wiz_sim::{Behaviour, SimBulb};
    use crate::show::arrange::Planned;
    use crate::show::conductor::When;
    use crate::show::light::tests::square;
    use crate::show::transition::Transition;

    const KEY: &str = "00112233445566778899aabbccddeeff";

    const WARM: Pilot = Pilot::White {
        kelvin: 2700,
        dimming: 80,
    };

    fn house() -> Vec<LocalNet> {
        vec![LocalNet {
            own: Ipv4Addr::new(192, 168, 77, 1),
            mask: Ipv4Addr::new(255, 255, 255, 0),
        }]
    }

    fn ask(name: &str, score: &str, when: When, repeat: bool, t: Transition) -> Planned {
        Planned {
            name: name.into(),
            score: score.into(),
            when,
            repeat,
            transition: t,
        }
    }

    fn show(version: u64, placed: Vec<Placed>, timeline: Timeline) -> Show {
        Show {
            world: "moon".into(),
            version,
            lights: placed,
            timeline,
            before: None,
        }
    }

    fn none(_: Result<Played, String>) {}

    /// **A light at rest is told again twice, then left be**; one that
    /// changes is told twice again after that.
    #[test]
    fn a_light_at_rest_is_told_again() {
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        let mut told = Told::new(WARM, start);
        let when: Vec<u64> = (0..100)
            .map(|k| k * 100)
            .filter(|t| told.due(ms(*t)))
            .collect();
        assert_eq!(when, [500, 2_000]);
    }

    /// **A light at rest is asked what it shows, and told again when it is
    /// astray** — until it has shown it; what it shows after that was set by
    /// hand, unless its bulb was gone in between.
    #[test]
    fn a_light_astray_is_told_again() {
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        let reading = |kelvin| Reading {
            on: true,
            kelvin: Some(kelvin),
            dimming: Some(80),
            ..Reading::default()
        };
        let mut told = Told::new(WARM, start);
        assert!(!told.astray(&reading(5000)), "nobody has asked it yet");
        assert!(!told.ask(ms(900)));
        assert!(told.ask(ms(1_000)));
        assert!(told.astray(&reading(5000)), "never showed it");
        assert!(!told.astray(&reading(2700)));
        assert!(!told.astray(&reading(5000)), "set by hand");
        assert!(!told.ask(ms(1_900)), "it answered: asked at leisure");
        for n in [2_000, 2_400, 2_800] {
            assert!(!told.ask(ms(n - 100)));
            assert!(told.ask(ms(n)));
            assert!(!told.gone());
        }
        assert!(told.ask(ms(3_200)));
        assert!(told.gone());
        assert!(told.astray(&reading(5000)), "back from the wall");
        assert!(!told.gone());
    }

    /// **A bulb that loses its power and comes back as it likes is put
    /// right**, and what was put right is said once.
    #[test]
    fn a_bulb_back_from_the_wall_is_put_right() {
        let (sims, placed, key) = bulbs(1, 0);
        let name = placed[0].light.name.clone();
        let mut t = Timeline::default();
        let look = ask(
            "look",
            "tempo 60\n4 beats: white 5000 @0.5",
            When::Now,
            true,
            Transition::Cut,
        );
        t.ask(now_ms(), &look, &lights(&placed)).unwrap();
        let s = Stage::default();
        let mut first = show(1, placed.clone(), t);
        first.before = Some(Before::from([(name.clone(), WARM)]));
        s.take_on(first.clone(), Key::Given(Some(key)), at(&placed), none)
            .unwrap();
        sims[0].await_kelvin(5000);
        let call = || {
            s.take_on(first.clone(), Key::Kept, at(&placed), none)
                .unwrap()
        };
        let until = |what: &str, ok: &dyn Fn(&Taken) -> bool| {
            let end = Instant::now() + Duration::from_secs(40);
            while !ok(&call()) {
                assert!(Instant::now() < end, "{what}");
                thread::sleep(Duration::from_millis(100));
            }
        };
        // Set to another white while it answers nothing, as a bulb is that
        // comes back from the wall.
        let mut hand = Wire::open(Some(key)).unwrap();
        hand.send(at(&placed)[0], WARM);
        sims[0].await_kelvin(2700);
        sims[0].set_silent(true);
        until("gone", &|t| t.gone.contains(&name));
        assert_eq!(sims[0].light().kelvin, Some(2700));
        sims[0].set_silent(false);
        let back = Instant::now();
        sims[0].await_kelvin(5000);
        assert!(back.elapsed() < SEEK * 2, "right as soon as it is back");
        until("mended", &|t| t.mended.contains(&name));
        assert_eq!(call().gone, BTreeSet::new());
        s.hand_back();
    }

    /// **A switch flicked off and on is put right too**: a bulb never missed,
    /// but powered afresh, shows no choice of anybody's.
    #[test]
    fn a_bulb_flicked_off_and_on_is_put_right() {
        let (sims, placed, key) = bulbs(1, 0);
        let mut t = Timeline::default();
        let look = ask(
            "look",
            "tempo 60\n4 beats: white 5000 @0.5",
            When::Now,
            true,
            Transition::Cut,
        );
        t.ask(now_ms(), &look, &lights(&placed)).unwrap();
        let s = Stage::default();
        let mut first = show(1, placed.clone(), t);
        first.before = Some(Before::from([(placed[0].light.name.clone(), WARM)]));
        s.take_on(first, Key::Given(Some(key)), at(&placed), none)
            .unwrap();
        thread::sleep(SETTLED[1] + WATCH * 2);
        assert_eq!(sims[0].light().kelvin, Some(5000));
        sims[0].restart();
        assert_eq!(sims[0].light().kelvin, Some(2700));
        sims[0].await_kelvin(5000);
        s.hand_back();
    }

    /// **A bulb deaf when the show comes to rest still ends as the look has
    /// it**, being told again; and one set by hand later stays as set.
    #[test]
    fn a_change_lost_on_the_way_is_sent_again() {
        let (sims, placed, key) = bulbs(1, 0);
        let mut t = Timeline::default();
        let look = ask(
            "look",
            "tempo 60\n4 beats: white 5000 @0.5",
            When::Now,
            true,
            Transition::Cut,
        );
        t.ask(now_ms(), &look, &lights(&placed)).unwrap();
        let s = Stage::default();
        let reading = Before::from([(placed[0].light.name.clone(), WARM)]);
        let mut first = show(1, placed.clone(), t);
        first.before = Some(reading);
        sims[0].set_silent(true);
        s.take_on(first, Key::Given(Some(key)), at(&placed), none)
            .unwrap();
        thread::sleep(Duration::from_millis(200));
        sims[0].set_silent(false);
        wait_for("the look told again", || {
            sims[0].light().kelvin == Some(5000)
        });
        thread::sleep(WATCH + SETTLED[1]);
        let mut hand = Wire::open(Some(key)).unwrap();
        hand.send(at(&placed)[0], WARM);
        sims[0].await_kelvin(2700);
        thread::sleep(WATCH + SETTLED[1]);
        assert_eq!(sims[0].light().kelvin, Some(2700), "left as set by hand");
        s.hand_back();
    }

    /// **A light set by hand is no cue's to change while the cue yields**, and
    /// the next one's that does not; one not touched is changed when its
    /// brightness moves, or its white by what an eye sees.
    #[test]
    fn a_light_set_by_hand_stays_while_the_cue_yields() {
        let start = Instant::now();
        let white = |kelvin, dimming| Pilot::White { kelvin, dimming };
        let reading = |dimming| Reading {
            on: true,
            kelvin: Some(2700),
            dimming: Some(dimming),
            ..Reading::default()
        };
        let mut told = Told::new(WARM, start);
        assert!(told.stays(WARM, false) && told.stays(white(2740, 80), true));
        assert!(!told.stays(white(2740, 80), false));
        assert!(!told.stays(white(2750, 80), true) && !told.stays(white(2700, 81), true));
        assert!(told.ask(start + WATCH));
        assert!(!told.astray(&reading(80)));
        assert!(!told.stays(white(2700, 81), true), "nobody touched it");
        assert!(!told.astray(&reading(30)));
        assert!(told.stays(white(2700, 81), true), "set by hand");
        assert!(!told.stays(white(2700, 81), false), "the next cue's");
        assert!(!told.due(start + SETTLED[1]), "not told over the hand");
        for n in 0..=GONE {
            told.ask(start + WATCH * (n + 2));
        }
        assert!(told.gone() && !told.stays(white(2700, 81), true));
    }

    /// **A look coming in leaves a bulb set by hand alone and goes on with
    /// its neighbour**; the look that follows has them both.
    #[test]
    fn a_look_coming_in_leaves_a_hand_be() {
        let (sims, placed, key) = bulbs(2, 0);
        let ls = lights(&placed);
        let mut t = Timeline::default();
        let look = |name: &str, level: f64, fade: Transition| {
            let score = format!("tempo 60\n4 beats: white 2700 @{level}");
            ask(name, &score, When::Now, true, fade)
        };
        let from = now_ms();
        t.ask(from, &look("from", 0.2, Transition::Cut), &ls)
            .unwrap();
        t.ask(
            from + 1.0,
            &look("coming", 0.26, Transition::Fade(24.0)),
            &ls,
        )
        .unwrap();
        t.yield_to_hands(from + 1.0);
        let s = Stage::default();
        let mut first = show(1, placed.clone(), t.clone());
        first.before = Some(Before::new());
        s.take_on(first, Key::Given(Some(key)), at(&placed), none)
            .unwrap();
        // At rest between two steps of its fade, and heard to be.
        thread::sleep(Duration::from_millis(5_000));
        let mut hand = Wire::open(Some(key)).unwrap();
        hand.send(at(&placed)[0], Pilot::Off);
        wait_for("off by hand", || !sims[0].light().on);
        thread::sleep(Duration::from_secs(9));
        assert!(!sims[0].light().on, "left off");
        assert!(sims[1].light().dimming > 22, "its neighbour goes on");
        t.ask(now_ms(), &look("whole", 0.6, Transition::Cut), &ls)
            .unwrap();
        s.take_on(show(2, placed.clone(), t), Key::Kept, at(&placed), none)
            .unwrap();
        wait_for("the look on both", || {
            sims.iter().all(|b| b.light().on && b.light().dimming == 60)
        });
        s.hand_back();
    }

    /// **A reading is kept by light**, and given back in whatever order the
    /// lights stand.
    #[test]
    fn a_reading_is_kept_by_light() {
        let names = |ns: &[&str]| ns.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        let r = keyed(
            &names(&["a", "b", "c"]),
            vec![Some(WARM), None, Some(Pilot::Off)],
        );
        assert_eq!(r.len(), 2, "the bulb that did not say is not in it");
        assert_eq!(
            in_order(&r, &names(&["c", "d", "a"]), &[false; 3]),
            [Some(Pilot::Off), None, Some(WARM)]
        );
    }

    /// **A show is refused before anything plays when anything in it is
    /// wrong**: a light off the house network or at no address, no lights.
    #[test]
    fn a_wrong_show_is_refused_before_it_plays() {
        let s = Stage::default();
        let one = |address: &str| {
            vec![Placed {
                light: square()[0].clone(),
                address: address.into(),
                rgb_only: false,
            }]
        };
        let given = Key::Given(None);
        assert_eq!(
            s.take(
                show(1, one("10.9.9.9"), Timeline::default()),
                given,
                &house(),
                none
            ),
            Err("wiz_000001 at 10.9.9.9 is not on the house network".into())
        );
        assert_eq!(
            s.take(
                show(1, one("the hall"), Timeline::default()),
                given,
                &house(),
                none
            ),
            Err("wiz_000001 is at no address: `the hall`".into())
        );
        assert_eq!(
            s.take(show(1, vec![], Timeline::default()), given, &house(), none),
            Err("the show has no lights to play on".into())
        );
        assert_eq!(s.playing(), None);
    }

    /// **A stage playing nothing asks for the key** when a call brings none.
    #[test]
    fn a_new_owner_asks_for_the_key() {
        let s = Stage::default();
        let placed = vec![Placed {
            light: square()[0].clone(),
            address: "192.168.77.250".into(),
            rgb_only: false,
        }];
        let taken = s
            .take(
                show(1, placed, Timeline::default()),
                Key::Kept,
                &house(),
                none,
            )
            .unwrap();
        assert!(taken.needs_key);
        assert_eq!(s.playing(), None);
    }

    /// The harness: `n` simulated bulbs on the loopback, signed and late as
    /// the real ones are, the first `off` switched off at the wall, each warm
    /// white before the show; and the lights placed at them.
    fn bulbs(n: usize, off: usize) -> (Vec<SimBulb>, Vec<Placed>, SigningKey) {
        let key = SigningKey::parse(KEY).unwrap();
        let sims: Vec<SimBulb> = (0..n)
            .map(|i| {
                SimBulb::start(Behaviour {
                    key: Some(key),
                    reply: Duration::from_millis(15),
                    apply: Duration::from_millis(25),
                    ..Behaviour::new(&format!("a8bb5000{i:04}"))
                })
                .unwrap()
            })
            .collect();
        for b in &sims {
            b.begin_white(2700, 80);
        }
        for b in sims.iter().take(off) {
            b.set_silent(true);
        }
        let placed = sims
            .iter()
            .enumerate()
            .map(|(i, b)| Placed {
                light: Light {
                    name: format!("wiz_{i:06}"),
                    angle: i as f64 * 360.0 / n as f64,
                    depth: i as f64 / n as f64,
                    run: if i % 2 == 0 { "a".into() } else { "b".into() },
                    at: [0.0, 0.0],
                },
                address: b.addr().to_string(),
                rgb_only: false,
            })
            .collect();
        (sims, placed, key)
    }

    fn lights(placed: &[Placed]) -> Vec<Light> {
        placed.iter().map(|p| p.light.clone()).collect()
    }

    /// Where each light's simulated bulb is.
    fn at(placed: &[Placed]) -> Vec<SocketAddrV4> {
        placed.iter().map(|p| p.address.parse().unwrap()).collect()
    }

    fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
        let until = Instant::now() + Duration::from_secs(5);
        while !ok() {
            assert!(Instant::now() < until, "never: {what}");
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn red(now: f64, ls: &[Light], repeat: bool) -> Timeline {
        let mut t = Timeline::default();
        t.ask(
            now,
            &ask(
                "red",
                "tempo 200\n1 bar: wash #ff0000",
                When::Now,
                repeat,
                Transition::Cut,
            ),
            ls,
        )
        .unwrap();
        t
    }

    /// **A bulb whose white LEDs are not used is never told a white**: the
    /// look's is its temperature's colour, at rest it is not told again, and
    /// the room is put back in colour too; its neighbour shows the white.
    #[test]
    fn a_bulb_with_no_white_is_told_colours() {
        let (sims, mut placed, key) = bulbs(2, 0);
        placed[0].rgb_only = true;
        let ls = lights(&placed);
        let stage = Stage::default();
        let (tx, rx) = mpsc::channel();
        let mut t = Timeline::default();
        let look = "tempo 60\n2 bars: white 4000 @0.5";
        t.ask(
            now_ms(),
            &ask("look", look, When::Now, false, Transition::Cut),
            &ls,
        )
        .unwrap();
        stage
            .take_on(
                show(1, placed.clone(), t),
                Key::Given(Some(key)),
                at(&placed),
                move |c| tx.send(c).unwrap(),
            )
            .unwrap();
        wait_for("the look on both", || {
            sims[0].light().rgb == Some((255, 206, 166)) && sims[1].light().kelvin == Some(4000)
        });
        assert_eq!(sims[0].light().kelvin, None);
        thread::sleep(WATCH * 3);
        let mended = lock(&stage.live).as_ref().map(|l| l.mended.clone());
        assert_eq!(mended, Some(BTreeSet::new()));
        rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        wait_for("the room as it was", || {
            sims[0].light().rgb == Some((255, 167, 87)) && sims[1].light().kelvin == Some(2700)
        });
        assert_eq!(sims[0].light().dimming, 80);
    }

    /// **Against simulated bulbs: a show plays, a newer version interrupts it
    /// with its transition, an older one is refused, and a stop puts the room
    /// back** — the bulb switched off at the wall left alone, every change
    /// signed, and the reading answered for the world to keep.
    #[test]
    fn a_live_show_plays_takes_newer_versions_and_puts_the_room_back() {
        let (sims, placed, key) = bulbs(4, 1);
        let ls = lights(&placed);
        let stage = Stage::default();
        let (tx, rx) = mpsc::channel();
        let mut t = red(now_ms(), &ls, true);
        let taken = stage
            .take_on(
                show(10, placed.clone(), t.clone()),
                Key::Given(Some(key)),
                at(&placed),
                move |c| tx.send(c).unwrap(),
            )
            .unwrap();
        assert_eq!(taken.line, "Playing red; nothing queued.");
        let read = taken.before.expect("the room read for the world");
        assert_eq!(
            read.get("wiz_000000"),
            None,
            "the bulb that was off said nothing"
        );
        assert_eq!(read.get("wiz_000001"), Some(&WARM));
        wait_for("red on every lit bulb", || {
            sims[1..].iter().all(|b| b.light().rgb == Some((255, 0, 0)))
        });
        t.ask(
            now_ms(),
            &ask(
                "blue",
                "tempo 200\n1 bar: wash #0000ff",
                When::Interrupt,
                true,
                Transition::Fade(2.0),
            ),
            &ls,
        )
        .unwrap();
        stage
            .take_on(
                show(11, placed.clone(), t.clone()),
                Key::Kept,
                at(&placed),
                none,
            )
            .unwrap();
        assert_eq!(
            stage.take_on(
                show(10, placed.clone(), t.clone()),
                Key::Kept,
                at(&placed),
                none
            ),
            Err("version 10 is older than the 11 playing".into())
        );
        wait_for("blue once the fade has run", || {
            sims[2].light().rgb == Some((0, 0, 255))
        });
        let faded = sims[2]
            .shown()
            .iter()
            .any(|s| s.light.rgb.is_some_and(|(r, _, b)| r > 0 && b > 0));
        assert!(faded, "a colour between red and blue on the way");
        t.stop(now_ms(), Transition::Cut);
        let bulbs = at(&placed);
        stage
            .take_on(show(12, placed, t), Key::Kept, bulbs, none)
            .unwrap();
        let came = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(came.restored, 3, "the three bulbs that answered");
        for b in &sims[1..] {
            wait_for("back to warm white", || {
                let now = b.light();
                (now.kelvin, now.dimming) == (Some(2700), 80)
            });
            assert!(b.refused().is_empty(), "every change signed");
        }
        assert!(
            sims[0].shown().iter().all(|s| s.light.rgb.is_none()),
            "the bulb that was off showed nothing of it"
        );
        assert_eq!(stage.playing(), None);
    }

    /// **A show begun without the key takes it while it plays**: the bulbs
    /// refuse it until the key comes, and are red as soon as it has.
    #[test]
    fn a_show_playing_takes_the_key_it_lacked() {
        let (sims, placed, key) = bulbs(1, 0);
        let ls = lights(&placed);
        let stage = Stage::default();
        let t = red(now_ms(), &ls, true);
        let first = show(1, placed.clone(), t.clone());
        stage
            .take_on(first, Key::Given(None), at(&placed), none)
            .unwrap();
        wait_for("a change refused", || !sims[0].refused().is_empty());
        assert_eq!(sims[0].light().kelvin, Some(2700));
        let keyed = show(1, placed.clone(), t);
        stage
            .take_on(keyed, Key::Given(Some(key)), at(&placed), none)
            .unwrap();
        wait_for("red once the key has come", || {
            sims[0].light().rgb == Some((255, 0, 0))
        });
        stage.hand_back();
    }

    /// **A show handed over goes on where it was on the next owner**: the
    /// first stops at once and puts nothing back, the second is handed the
    /// world's reading — never reading the show's own colours as the room's —
    /// and it is the second that puts the room back at the end.
    #[test]
    fn a_show_handed_over_goes_on_and_the_room_comes_back_from_the_worlds_reading() {
        let (sims, placed, key) = bulbs(3, 0);
        let ls = lights(&placed);
        let (first, second) = (Stage::default(), Stage::default());
        let mut t = red(now_ms(), &ls, true);
        let taken = first
            .take_on(
                show(1, placed.clone(), t.clone()),
                Key::Given(Some(key)),
                at(&placed),
                none,
            )
            .unwrap();
        let reading = taken.before.unwrap();
        wait_for("red", || {
            sims.iter().all(|b| b.light().rgb == Some((255, 0, 0)))
        });
        assert_eq!(first.hand_back(), Some("moon".into()));
        assert_eq!(first.playing(), None);
        thread::sleep(Duration::from_millis(300));
        assert!(
            sims.iter().all(|b| b.light().rgb == Some((255, 0, 0))),
            "handed back: the room is left as the show had it"
        );
        let (tx, rx) = mpsc::channel();
        let handed = Show {
            before: Some(reading),
            ..show(2, placed.clone(), t.clone())
        };
        let took = second
            .take_on(handed, Key::Given(Some(key)), at(&placed), move |c| {
                tx.send(c).unwrap()
            })
            .unwrap();
        assert_eq!(took.before, None, "handed the reading, it reads nothing");
        t.stop(now_ms() + 300.0, Transition::Cut);
        let bulbs = at(&placed);
        second
            .take_on(show(3, placed, t), Key::Kept, bulbs, none)
            .unwrap();
        let came = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(came.restored, 3);
        for b in &sims {
            wait_for("warm white again", || b.light().kelvin == Some(2700));
        }
    }

    /// **A show begun just after one was handed back is drawn by one thread**:
    /// the old one, its generation gone, stops without sending.
    #[test]
    fn a_stage_handed_back_and_begun_again_plays_once() {
        let (sims, placed, key) = bulbs(1, 0);
        let ls = lights(&placed);
        let stage = Stage::default();
        let (tx, rx) = mpsc::channel();
        let first = tx.clone();
        stage
            .take_on(
                show(1, placed.clone(), red(now_ms(), &ls, true)),
                Key::Given(Some(key)),
                at(&placed),
                move |c| first.send(("first", c)).unwrap(),
            )
            .unwrap();
        wait_for("red", || sims[0].light().rgb == Some((255, 0, 0)));
        stage.hand_back();
        let mut blue = Timeline::default();
        blue.ask(
            now_ms(),
            &ask(
                "blue",
                "tempo 200\n1 bar: wash #0000ff",
                When::Now,
                true,
                Transition::Cut,
            ),
            &ls,
        )
        .unwrap();
        stage
            .take_on(
                Show {
                    before: Some(Before::from([("wiz_000000".to_string(), WARM)])),
                    ..show(2, placed.clone(), blue)
                },
                Key::Given(Some(key)),
                at(&placed),
                move |c| tx.send(("second", c)).unwrap(),
            )
            .unwrap();
        let (which, came) = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(which, "first", "the old thread stops");
        assert_eq!(came.unwrap().restored, 0, "and puts nothing back");
        wait_for("blue", || sims[0].light().rgb == Some((0, 0, 255)));
        let sent_before = sims[0].counts().0;
        thread::sleep(Duration::from_millis(600));
        assert!(
            sims[0].counts().0 - sent_before <= 2,
            "a steady look is sent once, not by two threads"
        );
        stage.hand_back();
    }

    /// **A show that ended before it reached a stage is put back from the
    /// world's reading at once**, and nothing begins.
    #[test]
    fn a_show_already_over_puts_the_room_back() {
        let (sims, placed, key) = bulbs(2, 0);
        let ls = lights(&placed);
        let red_pilot = Pilot::Colour {
            r: 255,
            g: 0,
            b: 0,
            dimming: 100,
        };
        let socket = std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        for b in &sims {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs();
            socket
                .send_to(red_pilot.signed(&key, ts).as_bytes(), b.addr())
                .unwrap();
        }
        wait_for("left red by an owner that died", || {
            sims.iter().all(|b| b.light().rgb == Some((255, 0, 0)))
        });
        let over = Show {
            before: Some(Before::from([
                ("wiz_000000".to_string(), WARM),
                ("wiz_000001".to_string(), WARM),
            ])),
            ..show(5, placed.clone(), red(now_ms() - 10_000.0, &ls, false))
        };
        let stage = Stage::default();
        let taken = stage
            .take_on(over, Key::Given(Some(key)), at(&placed), none)
            .unwrap();
        assert!(taken.ended);
        assert_eq!(stage.playing(), None);
        for b in &sims {
            wait_for("warm white", || b.light().kelvin == Some(2700));
        }
    }

    /// **One stage plays one world's lights.**
    #[test]
    fn one_world_at_a_time() {
        let (_sims, placed, key) = bulbs(1, 0);
        let ls = lights(&placed);
        let t = red(now_ms(), &ls, true);
        let stage = Stage::default();
        stage
            .take_on(
                show(1, placed.clone(), t.clone()),
                Key::Given(Some(key)),
                at(&placed),
                none,
            )
            .unwrap();
        let bulbs = at(&placed);
        let other = Show {
            world: "vault".into(),
            ..show(9, placed, t)
        };
        assert_eq!(
            stage.take_on(other, Key::Kept, bulbs, none),
            Err("the lights of moon are played here: vault's cannot be".into())
        );
        stage.hand_back();
    }
}
