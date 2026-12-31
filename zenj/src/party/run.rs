//! The set, started, paused and stopped for the whole house, and kept right
//! while it is on.
//!
//! - **Started**: the stereo on, on the decks' input at the night's level, when
//!   an admin has switched it on for the set, and otherwise left alone; the
//!   television on, on the second machine's input; the lights following the
//!   music; the second machine's screens told to draw; rekordbox opened; and
//!   ZenJ handed the decks once it sees them. How the stereo and the
//!   television stood is kept first.
//! - **Paused**, by asking or by a person's play button: the decks stop, the
//!   lights are the house's own for as long as it lasts, and everything else
//!   stays ready.
//! - **Stopped**: the decks stop, the lights are the house's own again, the
//!   stereo and the television go back as they stood, the second machine's
//!   screens close, unless the television went back to them, and rekordbox
//!   closes.
//! - **Kept right**: every [`LOOK`], what is not as the set needs it is put
//!   back so.
//!
//! What fails is said in the night's events and holds up nothing else: a
//! television that does not wake is no reason for no music.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant as Clock};

use arc_swap::ArcSwap;
use chrono::{DateTime, Local};
use effector_bridge::profile::webos::Standing;
use effector_bridge::show::floor::Lights;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{sleep, Instant};

use super::kept::{Kept, Phase};
use super::shown::{Flip, Shown};
use super::tv::Tv;
use crate::brain::run::Ask;
use crate::clock;
use crate::conductor::Command;
use crate::deck::Snapshot;
use crate::events::{Events, Kind};
use crate::hands::Holder;
use crate::lights::house::House;
use crate::live::Live;
use crate::next::Source;
use crate::ntp;
use crate::rekordbox::control::{Act, Rekordbox};
use crate::stereo::run::Stereo;

/// How often the house is looked at while a set is on.
const LOOK: Duration = Duration::from_secs(2);
/// How often a stereo that could not be taken is tried again.
const STEREO_AGAIN: Duration = Duration::from_secs(15);
/// How long rekordbox is given to be seen with its decks.
const OPENS: Duration = Duration::from_secs(180);
/// How long the decks are given to stop.
const STOPS: Duration = Duration::from_secs(10);
/// How long the television is given to come on before somebody is told.
const TV_COMES: Duration = Duration::from_secs(60);
/// How long the lights and the television are given to go back.
const GOES_BACK: Duration = Duration::from_secs(40);

/// How a set is begun.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct How {
    pub source: Option<Source>,
    /// The time of the night a rehearsal begins at; with none it is the night,
    /// or, before that has begun, a rehearsal from the hour it is
    /// ([`clock::early`]).
    pub rehearse: Option<String>,
}

pub struct Party {
    pub live: Arc<ArcSwap<Live>>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub stereo: Option<Arc<Stereo>>,
    pub house: Arc<House>,
    pub tv: Arc<Tv>,
    pub rekordbox: Arc<Rekordbox>,
    pub asks: mpsc::Sender<Ask>,
    pub commands: Sender<Command>,
    pub events: Arc<Events>,
    /// The television's input the second machine is on, `hdmi2`; none leaves
    /// the television alone.
    pub input: Option<String>,
    /// When the night starts and ends.
    pub hours: (DateTime<Local>, DateTime<Local>),
    /// Where the set is kept.
    pub file: PathBuf,
    /// Whether the house is the set's: what the stereo goes by.
    pub on: Arc<AtomicBool>,
    /// Whether an admin has switched the stereo on: until one does, a set
    /// plays with it off.
    pub aloud: Arc<AtomicBool>,
    /// Whether the second machine's screens are to be up.
    pub screens: Arc<AtomicBool>,
    /// What the television shows.
    pub shown: Arc<Shown>,
    pub kept: Mutex<Kept>,
    /// Counted up by each start and stop, so one overtaken gives way.
    pub turn: AtomicU64,
}

impl Party {
    fn kept(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change(&self, change: impl FnOnce(&mut Kept)) {
        let mut k = self.kept();
        let was = k.clone();
        change(&mut k);
        if *k == was {
            return;
        }
        if let Err(e) = k.save(&self.file) {
            let line = format!("the set is not kept on disk: {}: {e}", self.file.display());
            self.events.push(Kind::Fault, line);
        }
    }

    fn fault(&self, line: impl Into<String>) {
        self.events.push(Kind::Fault, line.into());
    }

    fn ask_lights(&self, want: Lights) -> Result<(), String> {
        self.house.ask(want, Clock::now())
    }

    fn lights(&self) -> Option<Lights> {
        self.house.stands(Clock::now())
    }

    pub fn phase(&self) -> Phase {
        self.kept().phase
    }

    /// Whether ZenJ's decks are stopped and wait to go on.
    pub fn paused(&self) -> bool {
        let live = self.live.load();
        self.phase() == Phase::On && live.lent && !live.live
    }

    /// Start the set as `how` says; it goes on beside the answer.
    pub fn start(self: &Arc<Self>, mut how: How) -> Result<String, String> {
        match self.phase() {
            Phase::Stopping => return Err("The house is still being put back.".into()),
            Phase::Starting => return Err("The set is starting already.".into()),
            Phase::On if self.live.load().holder != Holder::Human || self.live.load().lent => {
                return Err("The set is on already.".into())
            }
            _ => {}
        }
        let (starts, ends) = self.hours;
        how.rehearse = how
            .rehearse
            .or_else(|| clock::early(ntp::now(), starts, ends));
        let turn = self.turn.fetch_add(1, Ordering::SeqCst) + 1;
        self.change(|k| {
            k.phase = Phase::Starting;
            k.rehearsal = how.rehearse.is_some();
            k.closed = false;
        });
        self.house.forget_wish();
        self.take_the_house();
        let party = self.clone();
        tokio::spawn(async move { party.begin(turn, how).await });
        let stereo = match self.aloud() {
            true => "the stereo, ",
            false => "",
        };
        let off = match self.aloud() {
            true => "",
            false => " The stereo stays off until it is switched on.",
        };
        Ok(format!(
            "Starting: {stereo}the TV, the lights and rekordbox are being made ready. \
            The first song plays in a minute or two.{off}"
        ))
    }

    pub fn aloud(&self) -> bool {
        self.aloud.load(Ordering::SeqCst)
    }

    /// The stereo switched on for the decks, or off, a set on or not. A set's
    /// end switches it off.
    pub async fn switch_stereo(&self, on: bool) -> Result<String, String> {
        let stereo = self.stereo.as_ref().ok_or("ZenJ knows no stereo.")?;
        let phase = self.phase();
        if phase == Phase::Stopping {
            return Err("The house is still being put back.".into());
        }
        self.aloud.store(on, Ordering::SeqCst);
        self.change(|k| k.aloud = on);
        if on {
            let taken = self.take_stereo().await;
            // A set on asks it again; with none, nobody would.
            if taken.is_err() && !phase.has_the_house() {
                self.aloud.store(false, Ordering::SeqCst);
                self.change(|k| k.aloud = false);
            }
            return taken.map(|()| "The stereo is on.".into());
        }
        let was = self.kept().stereo.clone();
        stereo.off(was).await?;
        self.change(|k| k.stereo = None);
        Ok("The stereo is off.".into())
    }

    /// The television switched to the scenes, or to the game behind them, a
    /// set on or not, until the hours next change it.
    pub fn show(&self, scenes: bool) {
        let at = clock::now();
        let flip = Some(Flip { scenes, at });
        self.shown.flip(flip);
        self.change(|k| k.flip = flip);
    }

    /// The decks stopped where they are, ZenJ waiting.
    pub fn pause(&self) -> Result<String, String> {
        let live = self.live.load();
        if live.holder == Holder::Human && !live.lent {
            return Err("ZenJ does not have the decks.".into());
        }
        if !live.live {
            return Err("Nothing is playing.".into());
        }
        self.command(Command::Pause)?;
        // One not listening is asked again at the next look.
        let _ = self.ask_lights(Lights::House);
        Ok("Paused. The lights go back to the time of day; everything else stays ready.".into())
    }

    /// The song that was paused goes on, and ZenJ with it.
    pub fn resume(&self) -> Result<String, String> {
        let live = self.live.load();
        if !live.lent || live.live {
            return Err("The set is not paused.".into());
        }
        self.command(Command::Resume)?;
        let _ = self.ask_lights(Lights::On);
        Ok("On again.".into())
    }

    fn command(&self, c: Command) -> Result<(), String> {
        self.commands
            .send(c)
            .map_err(|_| "ZenJ's conductor is not running.".to_string())
    }

    /// Stop the music, and put the house back when a set had it; that goes on
    /// beside the answer.
    pub async fn stop(self: &Arc<Self>) -> Result<String, String> {
        let had = self.phase() != Phase::Off;
        let turn = self.turn.fetch_add(1, Ordering::SeqCst) + 1;
        if had {
            self.change(|k| k.phase = Phase::Stopping);
        }
        let stopped = self
            .brain(|reply| Ask::Stop { reply })
            .await
            .and_then(|r| r);
        if !had {
            return stopped;
        }
        let party = self.clone();
        tokio::spawn(async move { party.put_back(turn).await });
        let line = stopped.unwrap_or_else(|why| why);
        Ok(format!(
            "{line} The lights, the TV and the stereo are going back as they were."
        ))
    }

    async fn brain<T>(&self, make: impl FnOnce(oneshot::Sender<T>) -> Ask) -> Result<T, String> {
        let (tx, rx) = oneshot::channel();
        let sent = self.asks.send(make(tx)).await;
        sent.map_err(|_| "ZenJ's brain is not running.".to_string())?;
        rx.await
            .map_err(|_| "ZenJ's brain did not answer.".to_string())
    }

    /// Whether `turn` is still the newest start or stop.
    fn mine(&self, turn: u64) -> bool {
        self.turn.load(Ordering::SeqCst) == turn
    }

    /// The followers draw, and the television is asked after.
    fn take_the_house(&self) {
        self.on.store(true, Ordering::SeqCst);
        self.screens.store(true, Ordering::SeqCst);
        self.tv.watch(self.input.is_some());
    }

    async fn begin(&self, turn: u64, how: How) {
        self.sound().await;
        if let Err(why) = self.ask_lights(Lights::On) {
            self.fault(why);
        }
        if let Err(why) = self.hand_over(turn, how).await {
            if self.mine(turn) {
                self.fault(format!("the set did not start: {why}"));
            }
        }
        if self.mine(turn) {
            self.change(|k| k.phase = Phase::On);
        }
    }

    /// The stereo taken for the set when it is switched on.
    async fn sound(&self) {
        if !self.aloud() {
            return;
        }
        if let Err(why) = self.take_stereo().await {
            self.fault(format!("the stereo is not on: {why}"));
        }
    }

    /// The stereo taken, and how it stood kept. With no set on it stays at the
    /// level it begins at.
    async fn take_stereo(&self) -> Result<(), String> {
        let stereo = self.stereo.as_ref().ok_or("ZenJ knows no stereo.")?;
        let (level, was) = {
            let k = self.kept();
            (k.rehearsal || !k.phase.has_the_house(), k.stereo.clone())
        };
        let taken = stereo.aloud(level, was).await;
        if let Some(before) = stereo.before().await {
            self.change(|k| k.stereo = Some(before));
        }
        taken.map(|line| tracing::info!("party: {line}"))
    }

    /// rekordbox opened, and ZenJ handed the decks once it sees them.
    async fn hand_over(&self, turn: u64, how: How) -> Result<(), String> {
        if !self.live.load().rekordbox {
            self.rekordbox.act(Act::Open).await?;
        }
        let since = Instant::now();
        while !self.live.load().rekordbox || self.snapshot.load().blind.is_some() {
            if !self.mine(turn) {
                return Ok(());
            }
            if since.elapsed() > OPENS {
                return Err("rekordbox is open but its decks are not seen".into());
            }
            sleep(Duration::from_millis(500)).await;
        }
        if let Some(source) = how.source {
            self.brain(|reply| Ask::Serve { source, reply }).await??;
        }
        if let Some(from) = how.rehearse {
            self.brain(|reply| Ask::Rehearse { from, reply }).await??;
        }
        if self.mine(turn) {
            let holder = Holder::Zenj;
            self.brain(|reply| Ask::Hands { holder, reply }).await?;
        }
        Ok(())
    }

    async fn put_back(&self, turn: u64) {
        let since = Instant::now();
        while self.live.load().live && since.elapsed() < STOPS {
            sleep(Duration::from_millis(200)).await;
        }
        if self.live.load().live {
            self.fault("a deck still plays: press play on it to stop it");
        }
        self.on.store(false, Ordering::SeqCst);
        self.house.forget_wish();
        let was = self.kept().clone();
        let shows = |s: &Standing| s.on && s.showing == self.input;
        let closed = !was.tv.as_ref().is_some_and(shows);
        let tv = was.tv.filter(|_| self.input.is_some());
        let goes_back = tv.is_some();
        match tv {
            Some(before) => self.tv.want(before),
            None => self.tv.watch(false),
        }
        let sounded = self.aloud.swap(false, Ordering::SeqCst) || was.stereo.is_some();
        if let Some(stereo) = self.stereo.as_ref().filter(|_| sounded) {
            if let Err(why) = stereo.let_go(was.stereo).await {
                self.fault(format!("the stereo was not put back: {why}"));
            }
        }
        // Told again until the house says they are: one that is not listening
        // this moment is in the next.
        let since = Instant::now();
        let home = |p: &Party| p.lights() == Some(Lights::House);
        while self.mine(turn) && since.elapsed() < GOES_BACK && !home(self) {
            let _ = self.ask_lights(Lights::House);
            sleep(LOOK * 2).await;
        }
        if !home(self) {
            self.fault("the lights did not say they are the house's own again");
        }
        while goes_back && !self.tv.done() && since.elapsed() < GOES_BACK {
            sleep(LOOK).await;
        }
        if goes_back && !self.tv.done() {
            self.fault("the TV did not go back as it was");
        }
        self.tv.watch(false);
        if let Err(why) = self.rekordbox.act(Act::Close { force: false }).await {
            self.fault(format!("rekordbox stays open: {why}"));
        }
        if self.mine(turn) {
            self.screens.store(!closed, Ordering::SeqCst);
            self.shown.flip(None);
            let over = Kept {
                closed,
                ..Kept::default()
            };
            self.change(|k| *k = over);
            self.events
                .push(Kind::Moment, "the set is over and the house is as it was");
        }
    }

    /// The set a `zenj` before this one had on, gone on with; one it was
    /// putting away, put away.
    async fn take_up(self: &Arc<Self>) {
        let Kept {
            phase,
            rehearsal,
            ours,
            ..
        } = self.kept().clone();
        let turn = self.turn.load(Ordering::SeqCst);
        match phase {
            Phase::Off => {}
            Phase::Stopping => {
                self.tv.watch(self.input.is_some());
                self.put_back(turn).await
            }
            Phase::Starting | Phase::On => {
                self.take_the_house();
                self.sound().await;
                if rehearsal {
                    // Its clock went with the process: the decks are a
                    // person's until one says.
                    self.fault("ZenJ began again in a rehearsal: start it again to go on");
                } else if ours || phase == Phase::Starting {
                    if let Err(why) = self.hand_over(turn, How::default()).await {
                        self.fault(format!("the set did not go on: {why}"));
                    }
                }
                if self.mine(turn) {
                    self.change(|k| k.phase = Phase::On);
                }
            }
        }
    }

    /// Until the process ends: a set left on gone on with, and one that is on
    /// kept right.
    pub async fn keep(self: Arc<Self>) {
        self.take_up().await;
        let mut stereo_tried = Instant::now();
        let mut tv_right: Option<Instant> = Some(Instant::now());
        loop {
            sleep(LOOK).await;
            // Put in standby by hand, with no set on, it is switched off.
            self.change(|k| k.aloud = self.aloud());
            if !self.phase().has_the_house() {
                tv_right = Some(Instant::now());
                continue;
            }
            self.keep_tv();
            self.keep_lights();
            if self.phase() == Phase::On {
                let live = self.live.load();
                let ours = (live.holder == Holder::Zenj || live.lent) && !self.paused();
                self.change(|k| k.ours = ours);
            }
            if self.input.is_none() || self.tv.done() {
                tv_right = Some(Instant::now());
            } else if tv_right.is_some_and(|t| t.elapsed() >= TV_COMES) {
                tv_right = None;
                self.fault("the TV is not on ZenJ's screen: switch it on with its remote");
            }
            if let Some(stereo) = &self.stereo {
                let due = self.aloud() && stereo_tried.elapsed() >= STEREO_AGAIN;
                if due && stereo.before().await.is_none() {
                    stereo_tried = Instant::now();
                    self.sound().await;
                }
            }
        }
    }

    /// The television's stand before the set kept as soon as it is said, and
    /// from then on wanted on the second machine's input.
    fn keep_tv(&self) {
        let (Some(input), Some(stands)) = (&self.input, self.tv.stands()) else {
            return;
        };
        self.change(|k| {
            k.tv.get_or_insert(stands);
        });
        self.tv.want(Standing {
            on: true,
            showing: Some(input.clone()),
        });
    }

    /// The lights asked again to follow the music when they no longer do, and
    /// to be the house's own through a pause; left alone when somebody
    /// switched them off.
    fn keep_lights(&self) {
        let want = match self.paused() {
            true => Lights::House,
            false => Lights::On,
        };
        let ours = self.house.wished().is_none_or(|w| w == Lights::On);
        if ours && self.lights().is_some_and(|s| s != want) {
            let _ = self.ask_lights(want);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::fixture;

    fn tv_says(p: &Party, app: &str) {
        p.tv.hear(Some(Standing {
            on: true,
            showing: Some(app.into()),
        }));
    }

    /// **What the television showed before the set is kept once**, however it
    /// is changed after, and it is wanted on the set's input.
    #[tokio::test]
    async fn the_television_before_the_set_is_kept() {
        let (p, _asks, _commands) = fixture::party();
        p.take_the_house();
        p.keep_tv();
        assert_eq!(p.kept().tv, None, "it has not said");
        tv_says(&p, "netflix");
        p.keep_tv();
        assert_eq!(p.kept().tv, None, "said once");
        tv_says(&p, "netflix");
        p.keep_tv();
        tv_says(&p, "hdmi2");
        p.keep_tv();
        assert!(p.tv.done());
        assert_eq!(p.kept().tv.clone().unwrap().showing.unwrap(), "netflix");
        assert_eq!(Kept::load(&p.file).tv, p.kept().tv);
    }

    /// **Lights that stop following are asked again**, are the house's own
    /// through a pause, and are left dark when a person switched them off.
    #[tokio::test]
    async fn the_lights_are_kept_following() {
        let (p, _asks, _commands) = fixture::party();
        let short = Duration::from_millis(10);
        let now = Clock::now();
        p.house.hear(Lights::House, None, None, now);
        p.keep_lights();
        assert_eq!(p.house.wait(short).await, Some(Lights::On));
        p.house.hear(Lights::On, None, None, now);
        p.keep_lights();
        assert_eq!(p.house.wait(short).await, None);
        p.change(|k| k.phase = Phase::On);
        p.live.store(Arc::new(Live {
            lent: true,
            ..Live::default()
        }));
        p.keep_lights();
        assert_eq!(p.house.wait(short).await, Some(Lights::House));
        p.live.store(Arc::default());
        p.house.wish(Lights::Off, now).unwrap();
        assert_eq!(p.house.wait(short).await, Some(Lights::Off));
        p.house.hear(Lights::Off, None, None, now);
        p.keep_lights();
        assert_eq!(p.house.wait(short).await, None);
    }

    /// **A set starts once, hands the decks over when they are seen, and
    /// stops with the house put back.**
    #[tokio::test]
    async fn a_set_starts_and_stops() {
        let (p, mut asks, _commands) = fixture::party();
        p.live.store(Arc::new(Live {
            rekordbox: true,
            ..Live::default()
        }));
        p.snapshot.store(Arc::new(Snapshot {
            decks: Vec::new(),
            master: None,
            blind: None,
        }));
        let how = How {
            source: Some(Source::Tidal),
            rehearse: Some("20:00".into()),
        };
        assert!(p.start(how.clone()).is_ok());
        assert!(p.on.load(Ordering::SeqCst));
        assert!(p.start(how).is_err(), "one at a time");
        match asks.recv().await.unwrap() {
            Ask::Serve { source, reply } => {
                assert_eq!(source, Source::Tidal);
                reply.send(Ok(String::new())).unwrap();
            }
            _ => panic!(),
        }
        match asks.recv().await.unwrap() {
            Ask::Rehearse { from, reply } => {
                assert_eq!(from, "20:00", "the clock before the decks");
                reply.send(Ok(String::new())).unwrap();
            }
            _ => panic!(),
        }
        match asks.recv().await.unwrap() {
            Ask::Hands { holder, reply } => {
                assert_eq!(holder, Holder::Zenj);
                reply.send(String::new()).unwrap();
            }
            _ => panic!(),
        }
        while p.phase() != Phase::On {
            sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(Kept::load(&p.file).phase, Phase::On);
        p.live.store(Arc::default());
        p.house.hear(Lights::House, None, None, Clock::now());
        let brain = tokio::spawn(async move {
            match asks.recv().await.unwrap() {
                Ask::Stop { reply } => reply.send(Ok("Stopped.".into())).unwrap(),
                _ => panic!(),
            }
        });
        assert!(p.stop().await.unwrap().starts_with("Stopped. "));
        brain.await.unwrap();
        while p.phase() != Phase::Off {
            sleep(Duration::from_millis(10)).await;
        }
        assert!(!p.on.load(Ordering::SeqCst));
        assert!(!p.screens.load(Ordering::SeqCst));
        let over = Kept {
            closed: true,
            ..Kept::default()
        };
        assert_eq!(Kept::load(&p.file), over);
    }

    /// **A set plays with the stereo off until it is switched on**, and one
    /// that cannot be switched on is not left waiting to be.
    #[tokio::test]
    async fn the_stereo_is_off_until_it_is_switched_on() {
        let (p, _asks, _commands) = fixture::party();
        assert!(!p.aloud());
        let said = p.start(How::default()).unwrap();
        assert!(said.starts_with("Starting: the TV, the lights"), "{said}");
        assert!(said.ends_with("The stereo stays off until it is switched on."));
        assert_eq!(
            p.switch_stereo(true).await,
            Err("ZenJ knows no stereo.".into())
        );
        assert!(!p.aloud() && !p.kept().aloud);
    }

    /// **The television is switched with no set on, and that is kept.**
    #[tokio::test]
    async fn the_television_is_switched_by_hand() {
        let (p, _asks, _commands) = fixture::party();
        assert!(!p.shown.scenes(clock::now()));
        p.show(true);
        assert!(p.shown.scenes(clock::now()));
        assert!(Kept::load(&p.file).flip.unwrap().scenes);
        p.show(false);
        assert!(!p.shown.scenes(clock::now()));
    }

    /// **Only what plays is paused, and only what is paused goes on.**
    #[tokio::test]
    async fn a_pause_is_of_what_plays() {
        let (p, _asks, commands) = fixture::party();
        let live = |holder, lent, live| {
            p.live.store(Arc::new(Live {
                holder,
                lent,
                live,
                ..Live::default()
            }))
        };
        live(Holder::Human, false, true);
        assert!(p.pause().is_err());
        live(Holder::Zenj, false, true);
        assert!(p.resume().is_err());
        assert!(p.pause().is_ok());
        live(Holder::Human, true, false);
        assert!(p.pause().is_err());
        assert!(p.resume().is_ok());
        let sent: Vec<Command> = commands.try_iter().collect();
        assert!(matches!(sent[..], [Command::Pause, Command::Resume]));
    }
}
