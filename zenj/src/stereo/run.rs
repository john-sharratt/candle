//! The stereo found on the network by its model — the UPnP description it
//! serves, found by SSDP, so a new address from the router is followed — and
//! held for the decks ([`super::hold`]) for as long as an admin has it switched
//! on ([`crate::party`]), checked every [`EVERY`], and looked at every
//! [`GLANCE`] while a set plays, so that one that goes off by itself is
//! switched back on ([`super::wake`]). Switched off, nothing turns it on. While a set for the
//! whole house is on ([`crate::party`]) it is the set's until that is
//! stopped: put back on the decks' input too, and let go by nothing else.
//! Each move is made and the stereo read again after it. What it last said
//! is published for `zenj_now`.

use std::net::Ipv4Addr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use chrono::{DateTime, Local};
use effector_bridge::profile::receiver::{input_code, input_name, Level, Receiver, Status};
use effector_bridge::proto::ssdp::{devices, Description};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tokio::time::{interval, MissedTickBehavior};

use super::hold::{Before, Check, Hold, Move};
use super::plan::{LevelCfg, Plan};
use super::wake::{Look, Watch};
use crate::clock;
use crate::conductor::Command;
use crate::control::Button;
use crate::hands::Holder;
use crate::live::Live;

/// How often a held stereo is checked.
pub const EVERY: Duration = Duration::from_secs(60);
/// How often the stereo is looked at while a set plays.
pub const GLANCE: Duration = Duration::from_secs(1);
/// How long the search listens for answers.
const SEARCH: Duration = Duration::from_millis(2500);
/// How long a device is given to serve its description.
const DESCRIBE: Duration = Duration::from_secs(3);

/// The stereo, as the config writes it.
#[derive(Debug, Clone, Deserialize)]
pub struct StereoCfg {
    /// Its model as its UPnP description names it, `VSX-935`.
    pub model: String,
    /// The input the FLX4 is cabled to, `cd`.
    pub input: String,
    /// The level the decks start it on, the display's decibels: −30.
    pub start_db: f32,
    /// The night's turns, which the plan heads for from the start.
    pub volume: Vec<LevelCfg>,
}

impl StereoCfg {
    /// The decks' input: its code and as a status shows it, `23` and `CD`.
    pub fn input(&self) -> Result<(String, String), String> {
        let shown = input_name(&self.input)
            .ok_or_else(|| format!("the stereo has no input `{}`", self.input))?;
        let code = input_code(&shown).ok_or_else(|| format!("`{shown}` has no code"))?;
        Ok((code, shown))
    }

    /// The plan the decks make taking the stereo now.
    pub fn plan(&self) -> Result<Plan, String> {
        let now = Local::now();
        Plan::tonight(now, &self.volume)?.anchored(now, self.start_db)
    }

    /// The plan of a set for the house at `now` from `db`: through the night's
    /// turns, or, for a rehearsal, held there, since the hour the turns are
    /// written for is not the hour it is.
    pub fn aloud(&self, now: DateTime<Local>, db: f32, rehearsal: bool) -> Result<Plan, String> {
        match rehearsal {
            true => Plan::level_at(now, db),
            false => Plan::tonight(now, &self.volume)?.anchored(now, db),
        }
    }
}

/// What the house asks of the stereo, on the decks' behalf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ask {
    /// Someone connected to the decks.
    Take,
    /// They let go.
    Release,
}

impl Ask {
    /// `take` or `release`, as the bus names them.
    pub fn parse(act: &str) -> Option<Ask> {
        match act.trim() {
            "take" => Some(Ask::Take),
            "release" => Some(Ask::Release),
            _ => None,
        }
    }
}

/// The stereo as last read, for the page.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sound {
    pub on: bool,
    /// The display's decibels.
    pub db: Option<f32>,
    pub input: Option<String>,
}

impl Sound {
    fn of(s: &Status) -> Sound {
        Sound {
            on: s.on == Some(true),
            db: s.volume.map(Level::db),
            input: s.input.clone(),
        }
    }
}

/// The step a person's `db` sets a stereo that stands at `s`, no louder than
/// `loudest`. A stereo in standby is left there: a volume asked for from
/// anywhere never wakes it.
pub fn asked_level(db: f32, loudest: f32, s: &Status) -> Result<Level, String> {
    if s.on != Some(true) {
        return Err("The stereo is in standby: its volume is left as it is.".into());
    }
    if !db.is_finite() {
        return Err("That is no volume.".into());
    }
    Ok(Level::of_db(db.min(loudest)))
}

/// Where the device whose model is `model` is, among `found`.
pub fn named(found: &[(Ipv4Addr, Description)], model: &str) -> Option<Ipv4Addr> {
    found
        .iter()
        .find(|(_, d)| d.model.eq_ignore_ascii_case(model))
        .map(|(at, _)| *at)
}

/// Every UPnP device on the house's network, described.
async fn search() -> Result<Vec<(Ipv4Addr, Description)>, String> {
    devices(SEARCH, DESCRIBE).await.map_err(|e| e.to_string())
}

/// Whether a set is under way: ZenJ has the decks, and music plays.
pub fn in_a_set(live: &Live) -> bool {
    live.live && live.holder == Holder::Zenj
}

/// The decks whose button to press to stop every deck that plays.
pub fn playing_decks(live: &Live) -> Vec<u8> {
    live.decks
        .iter()
        .filter(|d| d.playing)
        .map(|d| d.number)
        .collect()
}

struct Held {
    /// Where the stereo answered last; found again when it stops answering.
    at: Option<Ipv4Addr>,
    hold: Option<Hold>,
}

/// The house's stereo, as the decks hold it.
pub struct Stereo {
    cfg: StereoCfg,
    /// The decks' input's code.
    code: String,
    /// The decks' input as a status shows it.
    shown: String,
    live: Arc<ArcSwap<Live>>,
    commands: Sender<Command>,
    said: Arc<ArcSwap<Option<String>>>,
    /// Whether a set for the whole house is on.
    party: Arc<AtomicBool>,
    /// Whether it is switched on for the decks.
    aloud: Arc<AtomicBool>,
    /// As last read; none while it does not answer.
    sound: ArcSwap<Option<Sound>>,
    held: Mutex<Held>,
}

impl Stereo {
    pub fn new(
        cfg: StereoCfg,
        live: Arc<ArcSwap<Live>>,
        commands: Sender<Command>,
        said: Arc<ArcSwap<Option<String>>>,
        party: Arc<AtomicBool>,
        aloud: Arc<AtomicBool>,
    ) -> Result<Stereo, String> {
        let (code, shown) = cfg.input()?;
        cfg.plan()?;
        Ok(Stereo {
            cfg,
            code,
            shown,
            live,
            commands,
            said,
            party,
            aloud,
            sound: ArcSwap::from_pointee(None),
            held: Mutex::new(Held {
                at: None,
                hold: None,
            }),
        })
    }

    /// Answer `ask`: the stereo's line after it, or why it could not be.
    /// Switched off, it is nobody's to take; on, nobody's to let go. A
    /// rehearsal is not for the room, so while one is under way it is never
    /// taken.
    pub async fn ask(&self, ask: Ask) -> Result<String, String> {
        match ask {
            Ask::Take if clock::rehearsal().is_some() => {
                Err("ZenJ is rehearsing: the stereo is left as it is".into())
            }
            Ask::Take if !self.switched_on() => {
                Err("The stereo is off until it is switched on on ZenJ's page.".into())
            }
            Ask::Take => {
                let mut held = self.held.lock().await;
                self.take(&mut held, |_| self.cfg.plan()).await
            }
            Ask::Release if self.switched_on() => {
                Ok("The stereo stays on until it is switched off on ZenJ's page.".into())
            }
            Ask::Release => self.let_go(None).await,
        }
    }

    fn party(&self) -> bool {
        self.party.load(Ordering::SeqCst)
    }

    fn switched_on(&self) -> bool {
        self.aloud.load(Ordering::SeqCst)
    }

    /// How it stood before the decks took it; none while they do not hold it.
    pub async fn before(&self) -> Option<Before> {
        let held = self.held.lock().await;
        held.hold.as_ref().map(|h| h.before().clone())
    }

    /// Take the stereo for a set for the house, a rehearsal or the night
    /// ([`StereoCfg::aloud`]). One the decks hold already keeps the volume it
    /// has, and follows this set's plan from there; so does one a `zenj`
    /// before this one held, which stood as `was` before that.
    pub async fn aloud(&self, rehearsal: bool, was: Option<Before>) -> Result<String, String> {
        let mut held = self.held.lock().await;
        if held.hold.is_some() {
            let r = self.receiver(&mut held).await?;
            let s = self.read(&r, &mut held).await?;
            if let Some(hold) = held.hold.as_mut().filter(|h| h.stands(&s)) {
                let db = s.volume.map_or(self.cfg.start_db, Level::db);
                hold.follow(self.cfg.aloud(Local::now(), db, rehearsal)?, &s);
                return Ok(self.line(&s, held.hold.as_ref()));
            }
            // Put in standby or turned to another source since the last
            // check: that hold is over.
            held.hold = None;
        }
        let going_on = was.is_some();
        let plan = |s: &Status| {
            let ours = |i: &str| i.eq_ignore_ascii_case(&self.shown);
            let on = s.on == Some(true) && s.input.as_deref().is_some_and(ours);
            let left = s.volume.filter(|_| going_on && on).map(Level::db);
            self.cfg
                .aloud(Local::now(), left.unwrap_or(self.cfg.start_db), rehearsal)
        };
        let taken = self.take(&mut held, plan).await;
        held.hold = held.hold.take().map(|h| h.since_before(was));
        taken
    }

    /// The stereo as last read.
    pub fn sound(&self) -> Option<Sound> {
        (**self.sound.load()).clone()
    }

    /// The loudest the night's plan goes, in the display's decibels: the most
    /// anyone on the page may ask for.
    pub fn loudest(&self) -> f32 {
        let points = self.cfg.volume.iter().map(|p| p.db);
        points.fold(self.cfg.start_db, f32::max)
    }

    /// Set the volume to `db`, or to [`Self::loudest`] when it asks for more
    /// ([`asked_level`]); the stereo as it stands after. While the decks hold
    /// it their plan goes on from this level, as it does from a hand's.
    pub async fn set_volume(&self, db: f32) -> Result<Sound, String> {
        let mut held = self.held.lock().await;
        let r = self.receiver(&mut held).await?;
        let s = self.read(&r, &mut held).await?;
        let level = asked_level(db, self.loudest(), &s)?;
        self.make(&r, &Move::Volume(level)).await?;
        Ok(Sound::of(&self.read(&r, &mut held).await?))
    }

    /// Until the process ends: a look every [`GLANCE`] while a set plays, and
    /// every [`EVERY`] a held stereo checked and a free one said.
    pub async fn run(self: Arc<Self>) {
        let mut tick = interval(GLANCE);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut watch = Watch::default();
        let mut checked: Option<Instant> = None;
        loop {
            tick.tick().await;
            let set = self.switched_on() && (self.party() || in_a_set(&self.live.load()));
            let glanced = self.glance(&mut watch, set).await;
            let due = checked.is_none_or(|t| t.elapsed() >= EVERY);
            let line = match glanced {
                Ok(Some(line)) => line,
                _ if due => {
                    checked = Some(Instant::now());
                    self.check().await.unwrap_or_else(|why| why)
                }
                _ => continue,
            };
            self.said.store(Arc::new(Some(line)));
        }
    }

    /// One look at the stereo, a set under way or not: switched back on if it
    /// has gone off in the middle of one, and the line that says so.
    async fn glance(&self, watch: &mut Watch, set: bool) -> Result<Option<String>, String> {
        if !set {
            watch.look(false, &Status::default(), Instant::now());
            return Ok(None);
        }
        let mut held = self.held.lock().await;
        if !self.switched_on() {
            // Switched off while this look waited its turn.
            return Ok(None);
        }
        let r = self.receiver(&mut held).await?;
        let s = self.read(&r, &mut held).await?;
        let ours = held.hold.as_ref().filter(|_| self.party());
        let mend = ours.map(|h| h.mend(&s, &self.code));
        if mend.is_some() {
            watch.expect();
        }
        match watch.look(true, &s, Instant::now()) {
            Look::Leave => match mend.filter(|m| !m.is_empty()) {
                Some(moves) => {
                    let s = self.moves(&r, &mut held, s, &moves).await?;
                    let line = self.line(&s, held.hold.as_ref());
                    Ok(Some(format!(
                        "{line} Its input had been changed in the middle of the set and was put back."
                    )))
                }
                None => Ok(None),
            },
            Look::GivenUp => Ok(Some(
                "The stereo has gone off three times in ten minutes and is left off: it may be \
                 too hot."
                    .into(),
            )),
            Look::Wake(volume) => {
                tracing::warn!("the stereo went off in the middle of a set");
                let mut s = self.moves(&r, &mut held, s, &[Move::PowerOn]).await?;
                if let Some(was) = volume.filter(|was| s.volume.is_none_or(|v| v.0 > was.0)) {
                    s = self.moves(&r, &mut held, s, &[Move::Volume(was)]).await?;
                }
                let line = self.line(&s, held.hold.as_ref());
                Ok(Some(format!(
                    "{line} It had gone off in the middle of the set and was switched back on."
                )))
            }
        }
    }

    /// The stereo, found if it is not known.
    async fn receiver(&self, held: &mut Held) -> Result<Receiver, String> {
        let model = &self.cfg.model;
        let address = match held.at {
            Some(a) => a,
            None => match search().await.map(|found| named(&found, model)) {
                Ok(Some(a)) => *held.at.insert(a),
                Ok(None) => return Err(format!("No {model} answers on the network.")),
                Err(e) => {
                    return Err(format!(
                        "The network could not be asked for the {model}: {e}"
                    ))
                }
            },
        };
        Ok(Receiver::found(address))
    }

    /// The stereo's status; its address forgotten when it does not answer,
    /// so the next look finds it again.
    async fn read(&self, r: &Receiver, held: &mut Held) -> Result<Status, String> {
        let read = r.status().await.map_err(|e| e.to_string());
        if read.is_err() {
            held.at = None;
        }
        self.sound
            .store(Arc::new(read.as_ref().ok().map(Sound::of)));
        read.map_err(|e| format!("The {} did not answer: {e}", self.cfg.model))
    }

    /// Make `m`: on the stereo, or on the decks.
    async fn make(&self, r: &Receiver, m: &Move) -> Result<(), String> {
        let made = match m {
            Move::PowerOn => r.power_on().await,
            Move::PowerOff => r.power_off().await,
            Move::Input(code) => r.set_input(code).await,
            Move::Volume(level) => r.set_volume(*level).await,
            Move::StopDecks => {
                for deck in playing_decks(&self.live.load()) {
                    self.commands
                        .send(Command::Press(Button::Play(deck)))
                        .map_err(|_| "the conductor is gone".to_string())?;
                }
                return Ok(());
            }
        };
        made.map(drop)
            .map_err(|e| format!("the stereo did not take {m:?}: {e}"))
    }

    /// Make `moves` in order, reading the stereo after each; the last read,
    /// and the hold told of each move when there is one.
    async fn moves(
        &self,
        r: &Receiver,
        held: &mut Held,
        mut s: Status,
        moves: &[Move],
    ) -> Result<Status, String> {
        for m in moves {
            self.make(r, m).await?;
            tracing::info!("the stereo: {m:?}");
            if let Move::StopDecks = m {
                continue;
            }
            s = self.read(r, held).await?;
            if let Some(h) = held.hold.as_mut() {
                h.done(m, &s);
            }
        }
        Ok(s)
    }

    /// The stereo said, with the hold or its absence.
    fn line(&self, s: &Status, hold: Option<&Hold>) -> String {
        let held = match hold {
            Some(h) => h.line(Local::now()),
            None => "The decks do not hold it.".to_string(),
        };
        format!("{} {held}", s.line("stereo"))
    }

    /// Take the stereo on the plan `plan` makes from what it says; one held
    /// already is said as it stands.
    async fn take(
        &self,
        held: &mut Held,
        plan: impl FnOnce(&Status) -> Result<Plan, String>,
    ) -> Result<String, String> {
        let r = self.receiver(held).await?;
        let s = self.read(&r, held).await?;
        if held.hold.is_some() {
            return Ok(self.line(&s, held.hold.as_ref()));
        }
        let plan = plan(&s)?;
        let (hold, moves) = Hold::take(
            Local::now(),
            &s,
            plan,
            self.code.clone(),
            self.shown.clone(),
        );
        held.hold = Some(hold);
        let s = self.moves(&r, held, s, &moves).await?;
        let line = self.line(&s, held.hold.as_ref());
        self.said.store(Arc::new(Some(line.clone())));
        Ok(line)
    }

    /// Let the stereo go, back as it stood before the decks took it: as their
    /// hold remembers, or as `was` when none stands.
    pub async fn let_go(&self, was: Option<Before>) -> Result<String, String> {
        let mut held = self.held.lock().await;
        let r = self.receiver(&mut held).await?;
        let s = self.read(&r, &mut held).await?;
        let hold = held.hold.take();
        let Some(before) = hold.map(|h| h.before().clone()).or(was) else {
            return Ok(self.line(&s, None));
        };
        let moves = before.back(&s);
        let s = self.moves(&r, &mut held, s, &moves).await?;
        let line = format!("{} It is back as it was.", s.line("stereo"));
        self.said.store(Arc::new(Some(line.clone())));
        Ok(line)
    }

    /// Put in standby, its input and its volume as they stood before the
    /// decks took it: as their hold remembers, or as `was`.
    pub async fn off(&self, was: Option<Before>) -> Result<String, String> {
        let mut held = self.held.lock().await;
        let r = self.receiver(&mut held).await?;
        let s = self.read(&r, &mut held).await?;
        let hold = held.hold.take().map(|h| h.before().clone());
        let before = hold.or(was).unwrap_or_else(|| Before::of(&s));
        let moves = before.in_standby().back(&s);
        let s = self.moves(&r, &mut held, s, &moves).await?;
        let line = self.line(&s, None);
        self.said.store(Arc::new(Some(line.clone())));
        Ok(line)
    }

    async fn check(&self) -> Result<String, String> {
        let mut held = self.held.lock().await;
        let r = self.receiver(&mut held).await?;
        let s = self.read(&r, &mut held).await?;
        let playing = self.live.load().live;
        let party = self.party();
        let Some(hold) = held.hold.as_mut() else {
            return Ok(self.line(&s, None));
        };
        if party && !hold.stands(&s) {
            // The next look puts it right.
            return Ok(self.line(&s, held.hold.as_ref()));
        }
        match hold.check(Local::now(), &s, playing) {
            Check::Keep(moves) => {
                let s = self.moves(&r, &mut held, s, &moves).await?;
                Ok(self.line(&s, held.hold.as_ref()))
            }
            Check::Ended(moves, why) => {
                held.hold = None;
                self.aloud.store(false, Ordering::SeqCst);
                tracing::info!("the decks let go of the stereo: {why}");
                let s = self.moves(&r, &mut held, s, &moves).await?;
                Ok(format!(
                    "{} The decks let go of it: {why}.",
                    s.line("stereo")
                ))
            }
        }
    }
}

/// What `zenj stereo` prints: every UPnP device on the network, the one
/// `cfg` names read, and the plan the decks would make taking it now.
/// Nothing is moved.
pub async fn say(cfg: &StereoCfg) -> Result<String, String> {
    let plan = cfg.plan()?;
    let found = search().await?;
    let mut out: Vec<String> = found
        .iter()
        .map(|(at, d)| format!("{} {} \"{}\" at {at}", d.maker, d.model, d.friendly))
        .collect();
    let Some(at) = named(&found, &cfg.model) else {
        out.push(format!("no {} answers", cfg.model));
        return Ok(out.join("\n"));
    };
    let s = Receiver::found(at)
        .status()
        .await
        .map_err(|e| e.to_string())?;
    out.push(s.line("stereo"));
    out.push(format!(
        "Taken by the decks now, {}.",
        plan.line(Local::now())
    ));
    Ok(out.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::DeckView;
    use crate::stereo::plan::tests::{at, house};

    /// **The stereo is the device its model names**, matched case-blind,
    /// whatever it calls itself — the VSX-935 calls itself "Living Room
    /// speaker" (2026-12-03).
    #[test]
    fn the_stereo_is_the_device_its_model_names() {
        let device = |maker: &str, model: &str, friendly: &str| Description {
            maker: maker.into(),
            model: model.into(),
            friendly: friendly.into(),
            ..Description::default()
        };
        let found = [
            (
                Ipv4Addr::new(192, 168, 1, 180),
                device("Sonos, Inc.", "Sonos Era 100", "Kitchen"),
            ),
            (
                Ipv4Addr::new(192, 168, 1, 122),
                device("Pioneer", "VSX-935", "Living Room speaker"),
            ),
        ];
        assert_eq!(
            named(&found, "vsx-935"),
            Some(Ipv4Addr::new(192, 168, 1, 122))
        );
        assert_eq!(named(&found, "VSX-LX305"), None);
    }

    /// **A set for the house starts at the decks' own start**; the night
    /// climbs to its turns from there and a rehearsal stays.
    #[test]
    fn a_set_for_the_house_starts_at_the_start() {
        let cfg = StereoCfg {
            model: "VSX-935".into(),
            input: "cd".into(),
            start_db: -30.0,
            volume: house(),
        };
        let (doors, midnight) = (at(31, 20, 0), at(1, 0, 0));
        let starts = |rehearsal| {
            let p = cfg.aloud(doors, cfg.start_db, rehearsal).unwrap();
            (p.level(doors).db(), p.level(midnight).db())
        };
        assert_eq!(starts(false), (-30.0, -20.0));
        assert_eq!(starts(true), (-30.0, -30.0));
    }

    /// **Stopping the decks presses play on each deck that plays**, and only
    /// those: the button toggles.
    #[test]
    fn only_the_decks_that_play_are_pressed() {
        let deck = |number: u8, playing: bool| DeckView {
            number,
            playing,
            ..DeckView::default()
        };
        let live = Live {
            decks: vec![deck(1, true), deck(2, false), deck(3, true)],
            ..Live::default()
        };
        assert_eq!(playing_decks(&live), vec![1, 3]);
    }

    /// **A set is ZenJ playing**: not a person at the decks, nor silence.
    #[test]
    fn a_set_is_zenj_playing() {
        let live = |holder, live| Live {
            holder,
            live,
            ..Live::default()
        };
        assert!(in_a_set(&live(Holder::Zenj, true)));
        assert!(!in_a_set(&live(Holder::Human, true)));
        assert!(!in_a_set(&live(Holder::Zenj, false)));
    }

    /// **A volume asked for never wakes the stereo and never passes the
    /// plan's loudest.**
    #[test]
    fn a_volume_asked_for_is_held_to_the_plan() {
        let on = Status {
            on: Some(true),
            ..Status::default()
        };
        assert_eq!(asked_level(-30.0, -20.0, &on), Ok(Level(104)));
        assert_eq!(asked_level(5.0, -20.0, &on), Ok(Level(124)));
        assert_eq!(asked_level(-200.0, -20.0, &on), Ok(Level(0)));
        assert!(asked_level(f32::NAN, -20.0, &on).is_err());
        let standby = Status {
            on: Some(false),
            ..Status::default()
        };
        assert!(asked_level(-60.0, -20.0, &standby).is_err());
        assert!(asked_level(-60.0, -20.0, &Status::default()).is_err());
    }

    #[test]
    fn the_bus_names_take_and_release() {
        assert_eq!(Ask::parse("take"), Some(Ask::Take));
        assert_eq!(Ask::parse(" release "), Some(Ask::Release));
        assert_eq!(Ask::parse("open"), None);
    }

    /// **The decks' input is CD, by its code 23.**
    #[test]
    fn the_decks_input_is_read_from_the_config() {
        let cfg = StereoCfg {
            model: "VSX-935".into(),
            input: "cd".into(),
            start_db: -30.0,
            volume: house(),
        };
        assert_eq!(cfg.input(), Ok(("23".into(), "CD".into())));
        let bad = StereoCfg {
            input: "gramophone".into(),
            ..cfg
        };
        assert_eq!(
            bad.input(),
            Err("the stereo has no input `gramophone`".into())
        );
    }
}
