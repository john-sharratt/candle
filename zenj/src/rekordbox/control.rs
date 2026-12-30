//! Opening and closing rekordbox when asked (`docs/house_modes.md` §3): by
//! Zen's tool here (`zenj_rekordbox`), and by the house's mode switch over the
//! gateway's bus (`crate::bus`). Both come to [`Rekordbox::act`]: one open or
//! close at a time, a playing one never closed unless a person says so, and
//! each outcome on the night's record.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use tokio::sync::Mutex;
use tokio::task::spawn_blocking;
use tokio::time::{interval, MissedTickBehavior};

use super::installed::newest;
use super::mapping::Mapping;
use super::process::{close, finish, open, refuse_close, running};
use super::settings::{beside, put, WANTED};
use crate::events::{Events, Kind};
use crate::hands::Holder;
use crate::live::Live;

/// What is asked of rekordbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Open,
    /// Close it; `force` closes it with a deck playing.
    Close {
        force: bool,
    },
}

impl Act {
    /// `open` or `close`, as the tool and the bus name them.
    pub fn parse(act: &str, force: bool) -> Option<Act> {
        match act.trim() {
            "open" => Some(Act::Open),
            "close" => Some(Act::Close { force }),
            _ => None,
        }
    }
}

/// How often it is looked whether rekordbox still runs.
pub const KEEP_EVERY: Duration = Duration::from_secs(2);
/// How long it has to be gone before it is opened again.
pub const GONE_FOR: Duration = Duration::from_secs(3);
/// How long after a try another is made, while it is still gone.
pub const OPEN_AGAIN: Duration = Duration::from_secs(30);

/// How long rekordbox has been gone, and when it was last opened for it.
#[derive(Debug, Default)]
struct Gone {
    since: Option<Instant>,
    tried: Option<Instant>,
}

impl Gone {
    /// Whether to open it at `now`: gone for [`GONE_FOR`] while it is
    /// `wanted`, and not tried for [`OPEN_AGAIN`].
    fn due(&mut self, runs: bool, wanted: bool, now: Instant) -> bool {
        if runs {
            *self = Gone::default();
            return false;
        }
        let since = *self.since.get_or_insert(now);
        let due = wanted
            && now.duration_since(since) >= GONE_FOR
            && self
                .tried
                .is_none_or(|t| now.duration_since(t) >= OPEN_AGAIN);
        if due {
            self.tried = Some(now);
        }
        due
    }
}

/// rekordbox, as the house asks for it.
pub struct Rekordbox {
    /// Where its releases are installed: the newest is started to open it.
    pub programs: PathBuf,
    /// Its process's executable name, looked for to know it runs.
    pub exe: String,
    pub live: Arc<ArcSwap<Live>>,
    pub events: Arc<Events>,
    /// Whether it runs — the deck reader's, set here the moment an open or a
    /// close is done, so the lights let go of the bulbs before the house's
    /// own table sets them.
    pub running: Arc<AtomicBool>,
    /// The ZenJ port's mapping, put in before rekordbox is opened.
    pub mapping: Option<Mapping>,
    /// Whether somebody asked for it closed: it stays so.
    closed: AtomicBool,
    /// One open or close at a time.
    one: Mutex<()>,
}

impl Rekordbox {
    pub fn new(
        programs: PathBuf,
        exe: impl Into<String>,
        live: Arc<ArcSwap<Live>>,
        events: Arc<Events>,
        running: Arc<AtomicBool>,
        mapping: Option<Mapping>,
    ) -> Rekordbox {
        Rekordbox {
            programs,
            exe: exe.into(),
            live,
            events,
            running,
            mapping,
            closed: AtomicBool::new(false),
            one: Mutex::new(()),
        }
    }

    /// Whether rekordbox is opened again when it goes: while ZenJ mixes, or a
    /// person does on decks lent them, unless somebody asked for it closed.
    fn wanted(&self) -> bool {
        let l = self.live.load();
        (l.holder == Holder::Zenj || l.lent) && !self.closed.load(Ordering::Relaxed)
    }

    /// Through the night, rekordbox gone without anybody asking is opened
    /// again (`docs/zenj.md` §7.2), looked at every [`KEEP_EVERY`].
    pub async fn keep_open(&self) {
        let mut gone = Gone::default();
        let mut look = interval(KEEP_EVERY);
        look.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            look.tick().await;
            let runs = running(&self.exe);
            if runs && gone.since.is_some() {
                self.closed.store(false, Ordering::Relaxed);
            }
            if gone.due(runs, self.wanted(), Instant::now()) {
                self.events.push(
                    Kind::Fault,
                    "rekordbox is gone in the middle of the night: opening it again",
                );
                // What came of it is an event of its own, and one that did
                // not open is tried again.
                let _ = self.act(Act::Open).await;
            }
        }
    }

    /// Do `act`; the line saying what came of it, or why it did not happen.
    pub async fn act(&self, act: Act) -> Result<String, String> {
        let _one = self.one.lock().await;
        if let Act::Close { force } = act {
            if let Some(why) = refuse_close(self.live.load().live, force) {
                return Err(why);
            }
        }
        self.closed.store(act != Act::Open, Ordering::Relaxed);
        let (programs, exe, mapping) = (
            self.programs.clone(),
            self.exe.clone(),
            self.mapping.clone(),
        );
        let events = self.events.clone();
        let done = spawn_blocking(move || match act {
            Act::Open => {
                finish(&exe)?;
                // rekordbox reads its mappings as it starts: the ZenJ port's
                // is put in while it is still closed.
                if let Some(m) = mapping.filter(|_| !running(&exe)) {
                    put_in(&m, &events);
                }
                open(&newest(&programs, &exe)?, &exe)
            }
            Act::Close { .. } => close(&exe),
        })
        .await
        .map_err(|e| format!("rekordbox could not be reached: {e}"))?;
        match &done {
            Ok(line) => {
                self.running.store(act == Act::Open, Ordering::Relaxed);
                self.events.push(Kind::Rekordbox, line.clone())
            }
            Err(why) => self.events.push(Kind::Fault, why.clone()),
        };
        done
    }
}

/// Put `mapping` in, saying so on the record when it changed or failed.
pub fn put_in(mapping: &Mapping, events: &Events) {
    match mapping.install() {
        Ok(true) => {
            events.push(
                Kind::Rekordbox,
                format!(
                    "the {} port's mapping was put in {}",
                    mapping.port,
                    mapping.target().display()
                ),
            );
        }
        Ok(false) => {}
        Err(e) => {
            events.push(
                Kind::Fault,
                format!("the {} port's mapping was not put in: {e}", mapping.port),
            );
        }
    }
    // Its preferences too, while it is closed: it writes them as it closes.
    let file = beside(&mapping.folder);
    match put(&file, &WANTED) {
        Ok(changed) if !changed.is_empty() => {
            events.push(
                Kind::Rekordbox,
                format!("rekordbox's preferences set: {}", changed.join(", ")),
            );
        }
        Ok(_) => {}
        Err(e) => {
            events.push(
                Kind::Fault,
                format!("rekordbox's preferences were not set: {e}"),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn rekordbox(playing: bool) -> Rekordbox {
        let live = Live {
            live: playing,
            ..Live::default()
        };
        Rekordbox::new(
            Path::new("Z:/no/such/releases").into(),
            "zenj-no-such-process.exe",
            Arc::new(ArcSwap::from_pointee(live)),
            Arc::new(Events::new()),
            Arc::new(AtomicBool::new(true)),
            None,
        )
    }

    #[test]
    fn acts_are_named_open_and_close() {
        assert_eq!(Act::parse("open", true), Some(Act::Open));
        assert_eq!(Act::parse(" close", true), Some(Act::Close { force: true }));
        assert_eq!(Act::parse("restart", false), None);
    }

    /// **A playing rekordbox is not closed unless forced**, and what is
    /// refused touches no process and records nothing.
    #[tokio::test]
    async fn a_playing_rekordbox_is_not_closed_unless_forced() {
        let r = rekordbox(true);
        let refused = r.act(Act::Close { force: false }).await.unwrap_err();
        assert!(refused.starts_with("a deck is playing"), "{refused}");
        assert!(r.events.since(0, 10).is_empty());
        assert!(r.running.load(Ordering::Relaxed));
        assert_eq!(
            r.act(Act::Close { force: true }).await,
            Ok("rekordbox is already closed".into())
        );
        assert_eq!(r.events.since(0, 10)[0].kind, Kind::Rekordbox);
        assert!(
            !r.running.load(Ordering::Relaxed),
            "closed, the lights let go at once"
        );
    }

    /// **A rekordbox gone while it is wanted is opened again**: after three
    /// seconds, then every thirty until it runs; one nobody wants is left.
    #[test]
    fn a_rekordbox_gone_is_opened_again() {
        let t0 = Instant::now();
        let at = |s| t0 + Duration::from_secs(s);
        let mut g = Gone::default();
        let due: Vec<u64> = (0..70).filter(|&s| g.due(false, true, at(s))).collect();
        assert_eq!(due, [3, 33, 63]);
        assert!(!g.due(true, true, at(70)));
        assert!(!g.due(false, true, at(71)), "gone afresh");
        assert!(!g.due(false, false, at(80)), "nobody wants it");
        assert!(g.due(false, true, at(81)));
    }

    /// **It is wanted by ZenJ and by a person the decks are lent to**, not by
    /// one who asked for them, nor once somebody asked for it closed.
    #[test]
    fn it_is_wanted_through_a_loan() {
        let r = rekordbox(false);
        let night = |holder, lent| {
            r.live.store(Arc::new(Live {
                holder,
                lent,
                ..Live::default()
            }))
        };
        night(Holder::Zenj, false);
        assert!(r.wanted());
        night(Holder::Human, true);
        assert!(r.wanted());
        r.closed.store(true, Ordering::Relaxed);
        assert!(!r.wanted());
        r.closed.store(false, Ordering::Relaxed);
        night(Holder::Human, false);
        assert!(!r.wanted());
    }

    /// **One somebody asked closed stays closed**, until it is asked open.
    #[tokio::test]
    async fn a_rekordbox_asked_closed_stays_closed() {
        let r = rekordbox(false);
        r.act(Act::Close { force: false }).await.unwrap();
        assert!(r.closed.load(Ordering::Relaxed));
        assert!(r.act(Act::Open).await.is_err());
        assert!(!r.closed.load(Ordering::Relaxed));
    }

    /// **An open that cannot start rekordbox is a fault on the record.**
    #[tokio::test]
    async fn an_open_that_fails_is_a_fault() {
        let r = rekordbox(false);
        assert!(r.act(Act::Open).await.is_err());
        assert_eq!(r.events.since(0, 10)[0].kind, Kind::Fault);
    }
}
