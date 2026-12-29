//! The brain's effects on the simulated rekordbox (§2), each taking the
//! time it takes on a real night: Zen's pick as long as Zen took to answer
//! it, *NYE Next* stocked as Spotify's API and rekordbox's refresh of a
//! streamed playlist take, the load scenario run by its own eyes and hands
//! as the screen's hands take through the browser's goals. Each is done when
//! the virtual clock reaches it, so the brain has nothing sooner than it
//! would live.
//!
//! Zen is the real one when the night is given it ([`SimZen`]): each pick
//! is asked through the gateway as on the night, the virtual clock held
//! while Zen answers, and the answer reaches the brain when the virtual
//! clock has moved on by as long as it took. A night without Zen is told at
//! once that it is not asked, and the shortlist's best is taken, as when
//! Zen is late.

use std::mem::take;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;
use tokio::runtime::{Builder, Runtime};

use super::rekordbox::Rekordbox;
use super::scenario::{SimEyes, SimHands};
use crate::ascent::Question;
use crate::brain::effects::{
    surveyed, Answered, Done, Effects, Listed, Prepared, Serving, Stocked,
};
use crate::brain::job;
use crate::brain::mixing::turn::{Depth, Question as Mixing};
use crate::brain::studying::Studied;
use crate::deck::browser::Row;
use crate::deck::tree::same_name;
use crate::music::Profile;
use crate::next::{Source, NAME};
use crate::rekordbox::mirror::Again;
use crate::rekordbox::scenario::goal::Song;
use crate::rekordbox::scenario::load::ready_to_load;
use crate::rekordbox::scenario::midi_hands::{Surveyed, ABSENT};
use crate::rekordbox::scenario::runner::run;
use crate::rekordbox::scenario::target::{pick, Target, Wanted};
use crate::rekordbox::screen::drive::yielding::{free, Theirs};
use crate::screens::asking::Question as Scenes;
use crate::zen::Zen;

/// The real Zen, asked from a simulated night on a runtime of its own.
pub struct SimZen {
    pub zen: Zen,
    runtime: Runtime,
}

impl SimZen {
    pub fn new(zen: Zen) -> Result<SimZen, String> {
        let runtime = Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| e.to_string())?;
        Ok(SimZen { zen, runtime })
    }

    /// Zen's scenes for the song `q`, waited for.
    pub fn scenes(&self, q: &Scenes, within: Duration) -> Result<String, String> {
        self.runtime.block_on(self.zen.scenes(q, within))
    }

    /// Zen's choice for the mix `q`, waited for.
    pub fn mix(&self, q: &Mixing, depth: Depth, within: Duration) -> Result<String, String> {
        self.runtime.block_on(self.zen.mix(q, depth, within))
    }
}

/// Which of so many mixes a night without Zen takes, from one.
pub type Choose = fn(usize, Depth) -> usize;

/// One pick Zen was asked in a simulated night.
#[derive(Debug, Clone)]
pub struct ZenCall {
    /// When it was asked, in virtual milliseconds since the night began.
    pub at_ms: u64,
    /// How long Zen took to answer, on the wall clock.
    pub took_ms: u64,
    pub question: Question,
    pub answer: Result<String, String>,
}

/// How long a night without Zen waits to hear that it has none: as long as
/// Zen, there, takes to choose.
pub const ANSWER_MS: u64 = 10_000;
/// How long it takes to think a mix through.
pub const THOUGHT_MS: u64 = 40_000;
/// *NYE Next* replaced and shown in rekordbox's browser.
pub const STOCK_MS: u64 = 2_500;
/// The browser made ready for a load: a dialog closed, the source, the
/// playlist opened, the row selected.
pub const PREPARE_MS: u64 = 6_000;
/// A song loaded by where it is: its playlist opened and fetched, its row
/// selected, the deck showing it (BlackWorld, 2026-12-03: 3–5 s).
pub const LOAD_MS: u64 = 4_000;
/// Each playlist of a survey opened and fetched.
pub const SURVEY_MS_EACH: u64 = 3_000;

type Job = Box<dyn FnOnce() + Send>;

/// The brain's effects, on the simulated rekordbox, in virtual time.
pub struct SimEffects {
    pub rekordbox: Arc<Mutex<Rekordbox>>,
    /// The virtual clock: milliseconds since the night began.
    pub clock: Arc<AtomicU64>,
    /// Whether a person has the decks: the browser is left to them.
    theirs: Theirs,
    zen: Option<SimZen>,
    mixes: Option<Choose>,
    calls: Mutex<Vec<ZenCall>>,
    due: Mutex<Vec<(u64, Job)>>,
}

impl SimEffects {
    pub fn new(
        rekordbox: Arc<Mutex<Rekordbox>>,
        clock: Arc<AtomicU64>,
        theirs: Theirs,
        zen: Option<SimZen>,
        mixes: Option<Choose>,
    ) -> SimEffects {
        SimEffects {
            rekordbox,
            clock,
            theirs,
            zen,
            mixes,
            calls: Mutex::new(Vec::new()),
            due: Mutex::new(Vec::new()),
        }
    }

    /// Every pick Zen was asked, in order.
    pub fn calls(&self) -> Vec<ZenCall> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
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

/// `source`'s `playlist` opened in `rb`'s browser, by the name `rb` keeps
/// it under: that name, and the rows it shows.
fn open(rb: &mut Rekordbox, source: Source, playlist: &str) -> Result<(String, Vec<Row>), String> {
    let name = rb
        .playlists
        .keys()
        .find(|k| same_name(k, playlist))
        .cloned()
        .ok_or_else(|| format!("\"{playlist}\" in {}", source.name()))?;
    rb.open = Some(name.clone());
    Ok((name, rb.browser().map(|b| b.rows).unwrap_or_default()))
}

/// `target`'s song loaded to `deck` of `rb`: its playlist open, its row
/// picked and selected, loaded. The row loaded, said.
fn load_target(rb: &mut Rekordbox, target: &Target, deck: u8) -> Result<String, String> {
    let (name, rows) = open(rb, target.source, &target.playlist)?;
    let ids = rb.playlists[&name].clone();
    let row = pick(&rows, &target.song).map_err(|e| format!("{target}: {e}"))?;
    let at = rows.iter().position(|r| ptr::eq(r, row)).unwrap_or(0);
    let said = format!("{target} to deck {deck}: {} — {}", row.artist, row.title);
    rb.selected = Some(at);
    match rb.load(deck, &ids[at]) {
        true => Ok(said),
        false => Err(format!(
            "deck {deck} did not take row {at} of {}",
            target.playlist
        )),
    }
}

/// The row selected in `rb`'s open playlist loaded to `deck`, said.
fn load_showing(rb: &mut Rekordbox, deck: u8) -> Result<String, String> {
    let row = rb
        .browser()
        .and_then(|b| b.selected_row().cloned())
        .ok_or("no row is selected")?;
    let track = rb.selected_track().ok_or("no row is selected")?;
    match rb.load(deck, &track) {
        true => Ok(format!(
            "{} to deck {deck}: {} — {}",
            Wanted::Selected,
            row.artist,
            row.title
        )),
        false => Err(format!("deck {deck} did not take the row selected")),
    }
}

impl Effects for SimEffects {
    /// The real Zen asked, the virtual clock held until it answers; the
    /// answer reaches the brain once the virtual clock has moved on by as
    /// long as it took.
    fn ask(&self, question: Question, within: Duration, done: Answered) {
        let Some(z) = &self.zen else {
            let none = || Err("Zen is not asked in this simulated night".into());
            return self.after(ANSWER_MS, Box::new(move || done(none())));
        };
        let at_ms = self.clock.load(Ordering::Relaxed);
        let t = Instant::now();
        let answer = z.runtime.block_on(z.zen.pick(&question, within));
        let took_ms = t.elapsed().as_millis() as u64;
        self.calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(ZenCall {
                at_ms,
                took_ms,
                question,
                answer: answer.clone(),
            });
        self.after(took_ms, Box::new(move || done(answer)));
    }

    /// The real Zen asked, or the way the night was set to choose; the clock as
    /// for [`Self::ask`].
    fn mix(&self, question: Mixing, depth: Depth, within: Duration, done: Answered) {
        let Some(z) = &self.zen else {
            let answer = match self.mixes {
                Some(choose) => Ok(json!({"mix": choose(question.offers, depth)}).to_string()),
                None => Err("Zen is not asked in this simulated night".into()),
            };
            return self.after(
                match depth {
                    Depth::Quick => ANSWER_MS,
                    Depth::Thought => THOUGHT_MS,
                },
                Box::new(move || done(answer)),
            );
        };
        let t = Instant::now();
        let answer = z.mix(&question, depth, within);
        self.after(
            t.elapsed().as_millis() as u64,
            Box::new(move || done(answer)),
        );
    }

    fn stock(&self, track: Profile, done: Stocked) {
        let rb = self.rekordbox.clone();
        self.after(
            STOCK_MS,
            Box::new(move || {
                let mut rb = rb.lock().unwrap_or_else(|e| e.into_inner());
                if rb.unlist_next {
                    rb.unlist_next = false;
                    rb.unlisted = Some(track.id.clone());
                }
                let rows = match rb.unlisted.as_ref() == Some(&track.id) {
                    true => Vec::new(),
                    false => vec![track.id],
                };
                rb.playlists.insert(NAME.into(), rows);
                done(Vec::new());
            }),
        );
    }

    fn prepare(&self, playlist: &'static str, song: Song, _: Option<String>, done: Prepared) {
        let (rb, theirs) = (self.rekordbox.clone(), self.theirs.clone());
        self.after(
            PREPARE_MS,
            Box::new(move || {
                if let Err(taken) = free(&theirs) {
                    return done(Err(taken));
                }
                {
                    let mut rb = rb.lock().unwrap_or_else(|e| e.into_inner());
                    if take(&mut rb.lack_next) {
                        rb.lacked = Some(song.title.clone());
                    }
                    if rb.lacked.as_ref() == Some(&song.title) {
                        return done(Err(format!("refused: {ABSENT}")));
                    }
                }
                let eyes = SimEyes(rb.clone());
                let mut hands = SimHands(rb);
                done(run(
                    &ready_to_load(Source::Spotify, playlist, &song),
                    &eyes,
                    &mut [&mut hands],
                    &|_| {},
                ));
            }),
        );
    }

    /// The target's playlist opened, its row picked and loaded, as the keys
    /// take: the playlist's name as the simulated rekordbox keeps it, the
    /// source aside; or the row selected loaded as it is.
    fn load(&self, wanted: Wanted, deck: u8, done: Done) {
        let rb = self.rekordbox.clone();
        self.after(
            LOAD_MS,
            Box::new(move || {
                let mut rb = rb.lock().unwrap_or_else(|e| e.into_inner());
                done(match &wanted {
                    Wanted::At(target) => load_target(&mut rb, target, deck),
                    Wanted::Selected => load_showing(&mut rb, deck),
                });
            }),
        );
    }

    /// The simulated rekordbox's playlists, each read as it holds them.
    fn survey(&self, source: Source, done: Done) {
        let rb = self.rekordbox.clone();
        let ms =
            SURVEY_MS_EACH * rb.lock().unwrap_or_else(|e| e.into_inner()).playlists.len() as u64;
        self.after(
            ms,
            Box::new(move || {
                let rb = rb.lock().unwrap_or_else(|e| e.into_inner());
                let read: Surveyed = rb
                    .playlists
                    .iter()
                    .map(|(n, ids)| (n.clone(), Ok(ids.len())))
                    .collect();
                done(Ok(surveyed(source, &read)));
            }),
        );
    }

    /// The simulated rekordbox's songs are analysed as they come.
    fn study(&self, _what: Studied, _first: Vec<Song>, done: Done) {
        done(Ok("done: 0 of 0 songs studied".into()));
    }

    /// The simulated service holds every song already.
    fn mirror(
        &self,
        _job: job::Job,
        _playlist: String,
        _again: Vec<Again>,
        _kb: PathBuf,
        done: Done,
    ) {
        done(Ok("done: 0 of 0 songs are there".into()));
    }

    /// The simulated night has one service.
    fn serve(&self, source: Source, done: Serving) {
        done(Err(format!("{} is not simulated", source.name())));
    }

    /// The playlist opened and its rows read, as long as a load's fetch.
    fn rows(&self, source: Source, playlist: String, done: Listed) {
        let rb = self.rekordbox.clone();
        self.after(
            LOAD_MS,
            Box::new(move || {
                let mut rb = rb.lock().unwrap_or_else(|e| e.into_inner());
                done(open(&mut rb, source, &playlist).map(|(_, rows)| rows));
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;
    use crate::rekordbox::scenario::target::parse;
    use crate::zen::DEADLINE;

    /// **A target is loaded from its playlist, named as rekordbox keeps
    /// it**, its row picked; a playlist not there is said.
    #[test]
    fn a_target_is_loaded_from_its_playlist() {
        let a = club("a", 120.0, "8A", 0.5);
        let mut rb = Rekordbox::new([a.clone()]);
        rb.playlists.insert("NYE 2027".into(), vec![a.id.clone()]);
        let said = load_target(&mut rb, &parse("spotify/nye 2027/#0").unwrap(), 2).unwrap();
        assert!(
            said.starts_with("Spotify/nye 2027/#0 to deck 2: "),
            "{said}"
        );
        assert_eq!(rb.decks[1].track.as_ref(), Some(&a.id));
        assert_eq!(rb.selected, Some(0));
        assert_eq!(
            load_target(&mut rb, &parse("spotify/Nowhere/#0").unwrap(), 1),
            Err("\"Nowhere\" in Spotify".into())
        );
        assert_eq!(rb.decks[0].track, None);
        let said = load_showing(&mut rb, 1).unwrap();
        assert!(said.starts_with("the row selected to deck 1: "), "{said}");
        assert_eq!(rb.decks[0].track.as_ref(), Some(&a.id));
    }

    /// **A playlist's rows are read as its browser shows them**, by the
    /// name rekordbox keeps, its order kept.
    #[test]
    fn a_playlists_rows_are_read() {
        let (a, b) = (club("a", 120.0, "8A", 0.5), club("b", 122.0, "9A", 0.6));
        let mut rb = Rekordbox::new([a.clone(), b.clone()]);
        rb.playlists
            .insert("NYE 2027".into(), vec![b.id.clone(), a.id.clone()]);
        let (name, rows) = open(&mut rb, Source::Spotify, "nye 2027").unwrap();
        assert_eq!(name, "NYE 2027");
        let titles: Vec<&str> = rows.iter().map(|r| r.title.as_str()).collect();
        assert_eq!(titles, [b.title.as_str(), a.title.as_str()]);
    }

    /// **A night without Zen is told that Zen is not asked** in the time Zen
    /// would have taken, and keeps no call.
    #[test]
    fn a_night_without_zen_is_told_so() {
        let rb = Arc::new(Mutex::new(Rekordbox::new([club("a", 120.0, "8A", 0.5)])));
        let clock = Arc::new(AtomicU64::new(0));
        let fx = SimEffects::new(rb, clock.clone(), Arc::new(|| false), None, None);
        let said = Arc::new(Mutex::new(None));
        let s = said.clone();
        let q = Question {
            user: "U".into(),
            knowledge_base: Vec::new(),
            offers: 1,
        };
        fx.ask(q, DEADLINE, Box::new(move |a| *s.lock().unwrap() = Some(a)));
        fx.run_due();
        assert_eq!(*said.lock().unwrap(), None);
        clock.store(ANSWER_MS, Ordering::Relaxed);
        fx.run_due();
        assert_eq!(
            *said.lock().unwrap(),
            Some(Err("Zen is not asked in this simulated night".into()))
        );
        assert!(fx.calls().is_empty());
    }

    /// **Stocking takes its time**: *NYE Next* holds the track, and the
    /// brain hears it is done, only once the virtual clock reaches it.
    #[test]
    fn an_effect_is_done_when_the_clock_reaches_it() {
        let rb = Arc::new(Mutex::new(Rekordbox::new([club("a", 120.0, "8A", 0.5)])));
        let clock = Arc::new(AtomicU64::new(1_000));
        let fx = SimEffects::new(rb.clone(), clock.clone(), Arc::new(|| false), None, None);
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
