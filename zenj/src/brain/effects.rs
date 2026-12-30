//! What the brain has done beside its loop (§2): Zen asked for the next
//! track (`ascent`), *NYE Next* stocked with it through the services, the
//! browser made ready to load it (`rekordbox::scenario::load`), a song
//! loaded by where it is (`scenario::target`), a playlist's rows read for a
//! set played through (`brain::play_through`), and a source's playlists all
//! read into the inventory (`scenario::inventory`). Each says when it is
//! done through the callback it is given. The world's effects run on the
//! runtime — Zen and the services awaited, the scenario on the blocking
//! pool — while a simulated night's run in its virtual time (`sim`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use arc_swap::ArcSwap;

use super::job::Job;
use super::mirroring::MirrorDesk;
use super::mixing::turn::{Depth, Question as Mixing};
use super::studying::{Desk, Studied};
use super::unbroken::unbroken;
use crate::ascent::Question;
use crate::conductor::Command;
use crate::deck::browser::{Browser, Row, Vtables};
use crate::deck::offsets::DeckChains;
use crate::library::stand_ins::stand_in;
use crate::library::streams::found;
use crate::library::Library;
use crate::music::Profile;
use crate::next::{Next, Source};
use crate::rekordbox::hands_lock::{take, WAIT};
use crate::rekordbox::mirror::{self, mirror, Again, Mirror, Placed};
use crate::rekordbox::scenario::clearing::Clearing;
use crate::rekordbox::scenario::eyes::Memory;
use crate::rekordbox::scenario::goal::Song;
use crate::rekordbox::scenario::inventory::Inventory;
use crate::rekordbox::scenario::live_keys::{Kept, LiveKeys, Press};
use crate::rekordbox::scenario::load::ready_to_load;
use crate::rekordbox::scenario::midi_hands::{MidiHands, Surveyed};
use crate::rekordbox::scenario::runner::run;
use crate::rekordbox::scenario::screen_hands::ScreenHands;
use crate::rekordbox::scenario::search::show_found;
use crate::rekordbox::scenario::target::Wanted;
use crate::rekordbox::screen::drive::ui::Screen;
use crate::rekordbox::screen::drive::yielding::{free, Theirs, Yielding};
use crate::rekordbox::screen::drive::{Drive, Icons};
use crate::rekordbox::spotify_log::Refusals;
use crate::rekordbox::study::{study, Streams, FILE};
use crate::zen::Zen;

/// When Zen has answered a pick: its answer, or why there is none.
pub type Answered = Box<dyn FnOnce(Result<String, String>) + Send>;
/// When *NYE Next* is stocked: each service's fault, none when all took it.
pub type Stocked = Box<dyn FnOnce(Vec<String>) + Send>;
/// When the browser is ready to load, or why it is not.
pub type Prepared = Box<dyn FnOnce(Result<(), String>) + Send>;
/// When a load or a survey is done: what came of it in one line, or why
/// it failed.
pub type Done = Box<dyn FnOnce(Result<String, String>) + Send>;
/// When a playlist is read: its rows, or why they were not.
pub type Listed = Box<dyn FnOnce(Result<Vec<Row>, String>) + Send>;

/// The fewest songs ready to play that a service is played from with: some
/// hours of a night.
const FEWEST: usize = 40;

/// ZenJ's library as a service has its songs, to play from it.
pub struct Served {
    pub source: Source,
    pub library: Library,
    /// How many of its songs can be played.
    pub playable: usize,
}
/// When a service is ready to be played from, or why it is not.
pub type Serving = Box<dyn FnOnce(Result<Served, String>) + Send>;

/// The brain's effects on the world.
pub trait Effects: Send + Sync {
    /// Zen asked `question`; `done` with its answer, or why there is none
    /// `within` its time.
    fn ask(&self, question: Question, within: Duration, done: Answered);
    /// Zen asked how a pair is mixed, thinking as far as `depth`, on a
    /// conversation of its own; `done` with
    /// its answer, or why there is none `within` its time.
    fn mix(&self, question: Mixing, depth: Depth, within: Duration, done: Answered);
    /// *NYE Next* holding `track` alone; `done` once the services answered —
    /// never, when no service keeps it.
    fn stock(&self, track: Profile, done: Stocked);
    /// rekordbox's browser made ready to load `song` from `playlist`, or, on
    /// TIDAL, its stand-in there, the stream `tidal`, by search: one with none
    /// is refused at once. `done` with how it went.
    fn prepare(&self, playlist: &'static str, song: Song, tidal: Option<String>, done: Prepared);
    /// The song `wanted` loaded to `deck` through the browser; `done` with
    /// the row loaded.
    fn load(&self, wanted: Wanted, deck: u8, done: Done);
    /// Every playlist of `source` read into the inventory; `done` with how
    /// many were read.
    fn survey(&self, source: Source, done: Done);
    /// The songs of `what`'s playlist that rekordbox has not analysed loaded
    /// one at a time until it has, those of `first` before the others
    /// (`rekordbox::study`); `done` with what came of it, hours later.
    fn study(&self, what: Studied, first: Vec<Song>, done: Done);
    /// Spotify's `playlist` mirrored on `job`'s source, song by song
    /// (`rekordbox::mirror`), the lengths of its songs those the knowledge
    /// base at `kb` has, and those of `again` matched afresh; `done` with what
    /// came of it, hours later.
    fn mirror(&self, job: Job, playlist: String, again: Vec<Again>, kb: PathBuf, done: Done);
    /// ZenJ's library as `source` has it (`library::stand_ins`), and the
    /// next tracks loaded from there; `done` with it.
    fn serve(&self, source: Source, done: Serving);
    /// `source`'s `playlist` opened and read; `done` with its rows.
    fn rows(&self, source: Source, playlist: String, done: Listed);
}

/// The world's effects: the services, and rekordbox worked by its browse
/// keys — pressed through the conductor, which holds the virtual
/// controller's port — and by its screen for what the keys cannot reach,
/// each judged by its memory.
pub struct World {
    /// Zen, through the gateway; none when its key could not be read.
    pub zen: Option<Arc<Zen>>,
    pub next: Arc<Next>,
    /// rekordbox's process, whose screen the scenario works.
    pub exe: String,
    /// The service rekordbox's browser takes its songs from.
    pub source: Arc<ArcSwap<Source>>,
    /// rekordbox's browser as its memory shows it.
    pub browser: Arc<ArcSwap<Option<Browser>>>,
    /// The browser's classes in rekordbox's executable, which the keys are
    /// steered by; none when the executable names them not.
    pub keys: Option<Vtables>,
    /// The conductor, which presses the keys.
    pub commands: Sender<Command>,
    /// What the browser holds, as the keys have read it.
    pub inventory: Arc<Mutex<Inventory>>,
    /// Where the inventory is kept.
    pub inventory_path: PathBuf,
    /// The state folder rekordbox's hands are locked in (`hands_lock`).
    pub hands: PathBuf,
    /// Each deck's chains, from deck 1, for the browse keys' looks: whether
    /// a track loaded is analysed, and where each deck plays.
    pub chains: Vec<DeckChains>,
    /// The tracks Spotify refused, as rekordbox logs them.
    pub refusals: Refusals,
    /// Where the keys last found rekordbox's objects.
    pub found: Kept,
    /// Where ZenJ's library is kept, and whose it is.
    pub library: PathBuf,
    pub people: Vec<String>,
    /// rekordbox's `share` folder, where its analysis files are.
    pub share: PathBuf,
    /// Whether a person has the decks: the night's own work in rekordbox
    /// stops where it stands then.
    pub theirs: Theirs,
    /// Where the browser's sources were found.
    pub icons: Icons,
}

impl World {
    /// The browse keys, steered by rekordbox's memory, its dialogs cleared
    /// before each, and none pressed while the decks are `theirs`.
    #[allow(clippy::too_many_arguments)]
    fn midi(
        vt: Option<Vtables>,
        chains: Vec<DeckChains>,
        commands: Sender<Command>,
        inventory: Arc<Mutex<Inventory>>,
        clearing: Arc<Mutex<Clearing>>,
        refusals: Refusals,
        found: Kept,
        theirs: Theirs,
    ) -> Result<MidiHands<LiveKeys>, String> {
        let press: Press = Box::new(move |b| {
            free(&theirs)?;
            clearing.lock().unwrap_or_else(|p| p.into_inner()).clear();
            commands
                .send(Command::Press(b))
                .map_err(|_| "the conductor has stopped".to_string())
        });
        let vt = vt.ok_or("rekordbox's executable names no browser classes")?;
        Ok(MidiHands::new(
            LiveKeys::open(vt, chains, press, refusals, found)?,
            inventory,
        ))
    }

    /// rekordbox's screen for the night's own work, left alone once a person
    /// has the decks.
    fn screen(&self) -> Drive<Yielding<Screen>> {
        let ui = Yielding {
            ui: Screen::new(self.exe.clone()),
            theirs: self.theirs.clone(),
        };
        Drive::knowing(ui, self.icons.clone())
    }

    /// `work`, named `who`, done with the browse keys on the blocking pool
    /// while it holds rekordbox's hands, the inventory kept after it.
    fn with_keys<T: 'static>(
        &self,
        who: &'static str,
        done: Box<dyn FnOnce(Result<T, String>) + Send>,
        work: impl FnOnce(&mut MidiHands<LiveKeys>) -> Result<T, String> + Send + 'static,
    ) {
        let worker = self.worker();
        tokio::task::spawn_blocking(move || done(worker.run(who, work)));
    }

    /// The stand-in streamed as `tidal`, as it was mirrored: a search of the
    /// service finds it, whether or not the service lists its playlists.
    fn stand_in(&self, tidal: Option<&str>) -> Option<Placed> {
        let mirror = Mirror::load(&self.hands.join(mirror::FILE));
        let mirror = mirror.map_err(|e| tracing::warn!("{e}")).ok()?;
        mirror.streamed(tidal?).cloned()
    }

    fn worker(&self) -> Worker {
        Worker {
            keys: self.keys.clone(),
            commands: self.commands.clone(),
            inventory: self.inventory.clone(),
            inventory_path: self.inventory_path.clone(),
            hands: self.hands.clone(),
            chains: self.chains.clone(),
            exe: self.exe.clone(),
            refusals: self.refusals.clone(),
            found: self.found.clone(),
        }
    }
}

/// The browse keys taken up for a piece of work, on whatever thread does it:
/// the world's own, to hand to one.
pub struct Worker {
    keys: Option<Vtables>,
    commands: Sender<Command>,
    inventory: Arc<Mutex<Inventory>>,
    inventory_path: PathBuf,
    hands: PathBuf,
    chains: Vec<DeckChains>,
    pub exe: String,
    refusals: Refusals,
    found: Kept,
}

impl Worker {
    /// `work`, named `who`, done with the browse keys while it holds
    /// rekordbox's hands, the inventory kept after it. It blocks.
    pub fn run<T>(
        &self,
        who: &str,
        work: impl FnOnce(&mut MidiHands<LiveKeys>) -> Result<T, String>,
    ) -> Result<T, String> {
        let work = |_held| {
            let clearing = Arc::new(Mutex::new(Clearing::of(&self.exe)));
            World::midi(
                self.keys.clone(),
                self.chains.clone(),
                self.commands.clone(),
                self.inventory.clone(),
                clearing.clone(),
                self.refusals.clone(),
                self.found.clone(),
                // Asked for by a person, whoever has the decks.
                Arc::new(|| false),
            )
            .and_then(|mut h| work(&mut h))
            .map_err(|e| {
                clearing
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .explain(e)
            })
        };
        let worked = unbroken(|| take(&self.hands, who, WAIT).and_then(work));
        keep(&self.inventory, &self.inventory_path);
        worked
    }
}

/// `inventory` kept at `path`; a fault said.
fn keep(inventory: &Mutex<Inventory>, path: &Path) {
    let kept = inventory
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .save(path);
    if let Err(e) = kept {
        tracing::warn!("the inventory is not kept: {e}");
    }
}

impl Effects for World {
    fn ask(&self, question: Question, within: Duration, done: Answered) {
        let Some(zen) = self.zen.clone() else {
            return done(Err("Zen is not reachable".into()));
        };
        tokio::spawn(async move {
            done(zen.pick(&question, within).await);
        });
    }

    fn mix(&self, question: Mixing, depth: Depth, within: Duration, done: Answered) {
        let Some(zen) = self.zen.clone() else {
            return done(Err("Zen is not reachable".into()));
        };
        tokio::spawn(async move {
            done(zen.mix(&question, depth, within).await);
        });
    }

    fn stock(&self, track: Profile, done: Stocked) {
        if !self.next.kept() {
            return;
        }
        let next = self.next.clone();
        tokio::spawn(async move {
            done(next.stock(&track).await);
        });
    }

    fn prepare(&self, playlist: &'static str, song: Song, tidal: Option<String>, done: Prepared) {
        let (exe, source) = (self.exe.clone(), **self.source.load());
        let mut screen = self.screen();
        if source == Source::Tidal {
            // Its playlists are not looked through for one: that takes minutes
            // of the browser's, and the next that could be loaded waits.
            let Some(p) = self.stand_in(tidal.as_deref()) else {
                return done(Err(format!("{} has no stand-in on TIDAL", song.title)));
            };
            return self.with_keys("the night's browser", done, move |h| {
                screen
                    .started()
                    .and_then(|()| {
                        screen.past_dialogs(|s| show_found(h, s, source, &p.words, &p.cut.path))
                    })
                    .map_err(|f| f.to_string())
            });
        }
        let eyes = Memory {
            browser: self.browser.clone(),
        };
        let (vt, commands) = (self.keys.clone(), self.commands.clone());
        let (inventory, path) = (self.inventory.clone(), self.inventory_path.clone());
        let (hands, chains) = (self.hands.clone(), self.chains.clone());
        let (refusals, found) = (self.refusals.clone(), self.found.clone());
        let theirs = self.theirs.clone();
        tokio::task::spawn_blocking(move || {
            done(unbroken(|| {
                let _held = take(&hands, "the night's browser", WAIT)?;
                let mut screen = ScreenHands { drive: screen };
                screen.drive.started().map_err(|f| f.to_string())?;
                let wait = |ms| thread::sleep(Duration::from_millis(ms));
                let goals = ready_to_load(source, playlist, &song);
                let clearing = Arc::new(Mutex::new(Clearing::of(&exe)));
                let kept = inventory.clone();
                let midi = World::midi(
                    vt, chains, commands, kept, clearing, refusals, found, theirs,
                );
                let ran = match midi {
                    Ok(mut midi) => run(&goals, &eyes, &mut [&mut midi, &mut screen], &wait),
                    Err(e) => {
                        tracing::warn!("the browse keys cannot be steered ({e}): the screen alone");
                        run(&goals, &eyes, &mut [&mut screen], &wait)
                    }
                };
                keep(&inventory, &path);
                ran
            }));
        });
    }

    fn load(&self, wanted: Wanted, deck: u8, done: Done) {
        self.with_keys("a load", done, move |h| {
            let (title, artist) = match &wanted {
                Wanted::At(target) => h.load_target(target, deck).map(|r| (r.title, r.artist)),
                Wanted::Selected => h.load_showing(deck),
            }
            .map_err(|f| f.to_string())?;
            Ok(format!("{wanted} to deck {deck}: {artist} — {title}"))
        });
    }

    fn survey(&self, source: Source, done: Done) {
        self.with_keys("a survey", done, move |h| {
            let read = h.survey(source).map_err(|f| f.to_string())?;
            Ok(surveyed(source, &read))
        });
    }

    fn study(&self, what: Studied, first: Vec<Song>, done: Done) {
        let mut desk = Desk {
            what,
            worker: self.worker(),
            share: self.share.clone(),
            streams: self.hands.join(FILE),
            files: HashMap::new(),
        };
        // Hours long, so a thread of its own and none of the pool's.
        thread::spawn(move || {
            let kept = Streams::load(&desk.streams);
            done(kept.and_then(|s| study(&mut desk, &first, s)));
        });
    }

    fn mirror(&self, job: Job, playlist: String, again: Vec<Again>, kb: PathBuf, done: Done) {
        let mut desk = MirrorDesk {
            deck: 1,
            job,
            playlist,
            worker: self.worker(),
            kb,
            kept: self.hands.join(mirror::FILE),
        };
        thread::spawn(move || {
            let kept = Mirror::load(&desk.kept);
            done(kept.and_then(|m| mirror(&mut desk, m, &again)));
        });
    }

    fn serve(&self, source: Source, done: Serving) {
        let (path, kept) = (self.library.clone(), self.hands.join(mirror::FILE));
        let (share, people) = (self.share.clone(), self.people.clone());
        let from = self.source.clone();
        tokio::task::spawn_blocking(move || {
            let served = served(source, &path, &kept, &share, &people);
            if served.is_ok() {
                from.store(Arc::new(source));
            }
            done(served);
        });
    }

    fn rows(&self, source: Source, playlist: String, done: Listed) {
        self.with_keys("a playlist read", done, move |h| {
            h.open(source, &playlist).map_err(|f| f.to_string())
        });
    }
}

/// The library kept at `path` as `source` has its songs: Spotify's as it is
/// kept, another's as its songs were mirrored there (`kept`).
fn served(
    source: Source,
    path: &Path,
    kept: &Path,
    share: &Path,
    people: &[String],
) -> Result<Served, String> {
    let mut library = Library::load(path)?;
    let mirror = Mirror::load(kept)?;
    // A library matched to TIDAL by a sync is TIDAL's already.
    if source == Source::Tidal && !mirror.0.is_empty() {
        let done = stand_in(&mut library, &mirror, &found(share), share, people);
        for f in done.failed {
            tracing::warn!("a stand-in is not played: {f}");
        }
    }
    let playable = library.tracks.iter().filter(|t| t.anlz.is_some()).count();
    match playable < FEWEST {
        true => Err(format!(
            "{} has {playable} of the songs ready to play, fewer than {FEWEST}",
            source.name()
        )),
        false => Ok(Served {
            source,
            library,
            playable,
        }),
    }
}

/// A survey of `source` said in one line: the playlists read, and those
/// not, each with why.
pub fn surveyed(source: Source, read: &Surveyed) -> String {
    let rows: usize = read.iter().filter_map(|(_, r)| r.as_ref().ok()).sum();
    let ok = read.iter().filter(|(_, r)| r.is_ok()).count();
    let missed: Vec<String> = read
        .iter()
        .filter_map(|(n, r)| Some(format!("{n} ({})", r.as_ref().err()?)))
        .collect();
    let mut line = format!(
        "{}: {ok} of {} playlists read, {rows} rows",
        source.name(),
        read.len()
    );
    if !missed.is_empty() {
        line += &format!("; not read: {}", missed.join("; "));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::versions::{Cut, Why};
    use crate::music::track::fixture::club;
    use crate::rekordbox::mirror::Placed;

    /// **A service is played from with enough songs, and not with fewer**:
    /// Spotify's library as it is kept, TIDAL's by its songs' stand-ins.
    #[test]
    fn a_service_is_played_from_with_enough_songs() {
        let dir = tempfile::tempdir().unwrap();
        let (path, kept) = (dir.path().join("library.json"), dir.path().join("m.json"));
        let song = |n: usize| {
            let mut p = club(&format!("t{n}"), 120.0, "8A", 0.5);
            p.spotify_id = Some(format!("s{n}"));
            p.anlz = Some(format!("/PIONEER/USBANLZ/{n}/ANLZ0000.DAT"));
            p
        };
        let keep = |n: usize| Library::new((0..n).map(song).collect()).save(&path);
        let ask = |source| served(source, &path, &kept, dir.path(), &[]).map(|s| s.playable);
        keep(FEWEST).unwrap();
        assert_eq!(ask(Source::Spotify), Ok(FEWEST));
        assert_eq!(ask(Source::Tidal), Ok(FEWEST), "matched by a sync");
        let cut = Cut {
            title: "T".into(),
            artist: "A".into(),
            path: "tidal:tracks:1".into(),
            length_ms: 1000,
            bpm: None,
        };
        let placed = Placed {
            ours: cut.clone(),
            cut,
            why: Why::Same,
            same: None,
            words: String::new(),
        };
        let mirror = Mirror([("spotify:track:s0".to_string(), placed)].into());
        mirror.save(&kept).unwrap();
        let none = "TIDAL has 0 of the songs ready to play, fewer than 40";
        assert_eq!(ask(Source::Tidal), Err(none.into()), "not analysed there");
        keep(FEWEST - 1).unwrap();
        assert!(ask(Source::Spotify).is_err());
    }
}
