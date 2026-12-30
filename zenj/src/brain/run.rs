//! The brain's loop (§2): per track, and per second when the room asks. It
//! sees what the reader sees, chooses the next track — the shortlist put to
//! Zen, or the shortlist's best when Zen is late — keeps *NYE Next* stocked
//! with it for a person, and in Assist and ZenJ has the conductor load it,
//! from the ranking's playlist when it is ranked, and, in ZenJ, arms the
//! transition. While a playlist is played through
//! (`brain::play_through`), its rows are loaded and mixed in their order in
//! place of the choosing. It never touches MIDI: everything it does to the
//! decks is a command to the conductor.

use std::borrow::Cow;
use std::collections::HashSet;
use std::mem::take;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use chrono::{DateTime, Local, TimeDelta};
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};

use super::choose::{choice, question};
use super::credits;
use super::effects::{Done, Effects};
use super::hour;
use super::job::Job;
use super::mixing::Sheets;
use super::night::{Booked, Booking, Night, Request, Seen};
use super::outage::{Miss, Outage};
use super::planning::Planning;
use super::play_through::{Deck, PlayThrough, Step, View};
use super::serving::{Reply, Service};
use super::set::Skipping;
use super::shortlist::Scored;
use super::steer::{steer, Steer};
use super::studying::{Of, Studied};
use super::transition::{plan, Pair};
use super::votes::Votes;
use crate::ascent::ranking::PLAYLIST as RANKED;
use crate::ascent::Priority;
use crate::clock;
use crate::conductor::loader::Meant;
use crate::conductor::{Command, Quant, State as ConductorState};
use crate::control::Button;
use crate::deck::browser::Browser;
use crate::deck::{Deck as OnDeck, Known, Snapshot};
use crate::events::{Events, Kind};
use crate::hands::Holder;
use crate::live::{DeckView, Live, LoopView, NextView};
use crate::mixer::Mixer;
use crate::music::{Grid, Profile, TrackId};
use crate::next::{Source, NAME as NEXT};
use crate::plan::{Move, Plan};
use crate::rekordbox::mirror::Again;
use crate::rekordbox::scenario::goal::Song;
use crate::rekordbox::scenario::midi_hands::ABSENT;
use crate::rekordbox::scenario::target::Wanted;
use crate::rekordbox::screen::drive::yielding::TAKEN;
use crate::zen::patience;

/// How often the brain looks.
pub const PERIOD: Duration = Duration::from_millis(500);
/// How long after a screen preparation fails it is tried again.
pub const PREPARE_AGAIN: Duration = Duration::from_secs(30);
/// How long a next has to reach its deck once the watchdog says it is late,
/// before it is given up for another (§7.3): a load through the browser
/// takes seconds, and 32 bars at 128 BPM are a minute.
pub const LATE_GRACE: Duration = Duration::from_secs(15);
/// How far in a stopped deck still waits at its track's start.
const AT_START_MS: f64 = 1_000.0;
/// How near its end a deck that stopped has played its track out.
pub const RAN_OUT: TimeDelta = TimeDelta::seconds(1);
/// How long nothing has to play, with the decks ZenJ's, for a track to have
/// been stopped before its end.
pub const STOPPED: Duration = Duration::from_secs(3);
/// How long a next started cold has to be seen playing before it is started
/// again.
pub const START_AGAIN: Duration = Duration::from_secs(5);
/// How long the leg to midnight runs as timed before it is timed again.
pub const RETIME: Duration = Duration::from_secs(45);
/// The beats before its handover from which it is left as timed.
pub const RETIME_LEAD: f64 = 96.0;
/// How long past midnight its drop is still told of.
const RUNG: TimeDelta = TimeDelta::seconds(5);

/// `m`'s value, a poisoned lock's as it was left.
pub(super) fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// How many songs a search on the page is answered with.
const HITS: usize = 12;

/// A song the page may ask for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Hit {
    pub id: String,
    pub title: String,
    pub artist: String,
    /// Whether it has played tonight.
    pub played: bool,
}

/// What the tools, the phones and the conversation ask of the brain. Each
/// that answers says what came of it in one line.
pub enum Ask {
    Request {
        query: String,
        by: String,
        note: String,
        urgency: f32,
        now: bool,
        reply: oneshot::Sender<String>,
    },
    /// The songs `query` may mean as it is typed on the page, best first.
    Suggest {
        query: String,
        reply: oneshot::Sender<Vec<Hit>>,
    },
    /// The votes on songs as they stand now.
    Votes {
        votes: Votes,
        reply: oneshot::Sender<()>,
    },
    /// The request for `track` let go. Whether one was waiting.
    Withdraw {
        track: TrackId,
        reply: oneshot::Sender<bool>,
    },
    /// Give the decks to `holder`.
    Hands {
        holder: Holder,
        reply: oneshot::Sender<String>,
    },
    /// Lend the decks to a person, as a touch on them does; a rehearsal goes
    /// on. Why not, when a person has them.
    Lend {
        reply: oneshot::Sender<Result<String, String>>,
    },
    /// The night rehearsed from its `from` o'clock: its clock set there,
    /// nothing played yet.
    Rehearse {
        from: String,
        reply: oneshot::Sender<Result<String, String>>,
    },
    /// Make a track the next, past the shortlist.
    Pin {
        query: String,
        reply: oneshot::Sender<String>,
    },
    Book {
        at: DateTime<Local>,
        what: BookWhat,
        reply: oneshot::Sender<String>,
    },
    Sample {
        slot: u8,
        when: Quant,
    },
    Said {
        who: String,
        text: String,
    },
    Midnight {
        query: String,
        reply: oneshot::Sender<String>,
    },
    Energy {
        by: f32,
        minutes: i64,
        reply: oneshot::Sender<String>,
    },
    /// Mix the track waiting on the other deck into the one on air: ZenJ
    /// takes the decks and plans the transition from both tracks as
    /// rekordbox knows them.
    Mix {
        reply: oneshot::Sender<String>,
    },
    /// The next mixed in from the soonest phrase it can be, while ZenJ has
    /// the decks: in how long, or why not.
    Skip {
        reply: Reply,
    },
    /// The next let go of for tonight and another chosen: the one let go, or
    /// why it stands.
    Another {
        reply: oneshot::Sender<Result<Hit, String>>,
    },
    /// The set begun again, a rehearsal from the time it began at.
    Again {
        reply: oneshot::Sender<String>,
    },
    /// The music stopped and the decks a person's.
    Stop {
        reply: Reply,
    },
    /// The song `wanted` loaded to `deck` through the browser, whoever has
    /// the decks: answered once it is on the deck, or why not.
    Load {
        wanted: Wanted,
        deck: u8,
        reply: oneshot::Sender<String>,
    },
    /// The decks played from `source` from the next track on: answered once
    /// ZenJ has its songs as that service has them, or why not.
    Serve {
        source: Source,
        reply: Reply,
    },
    /// Every playlist of `source` read into the inventory: answered as it
    /// starts, its outcome an event.
    Survey {
        source: Source,
        reply: oneshot::Sender<String>,
    },
    /// The songs `of` a playlist of `source`, or named, that rekordbox has
    /// not analysed loaded one by one until it has (`rekordbox::study`):
    /// answered as it starts, each song and its end an event.
    Study {
        source: Source,
        of: Of,
        reply: oneshot::Sender<String>,
    },
    /// Spotify's `playlist` made again on `source` through rekordbox's own
    /// search (`rekordbox::mirror`): answered as it starts, each song and
    /// its end an event. The songs of `again`, by their streams' ids, are
    /// matched afresh, whatever they were mirrored as.
    Mirror {
        source: Source,
        playlist: String,
        again: Vec<Again>,
        reply: oneshot::Sender<String>,
    },
    /// The study or the mirroring stopped, after the song it is on.
    StudyStop {
        reply: oneshot::Sender<String>,
    },
    /// `source`'s `playlist` played through from row `from`, strictly as
    /// listed, in place of the night's choosing: answered once its rows are
    /// read, ZenJ given the decks.
    Playlist {
        source: Source,
        playlist: String,
        from: usize,
        reply: oneshot::Sender<String>,
    },
    /// The playlist played through let go: the night chooses again.
    PlaylistStop {
        reply: oneshot::Sender<String>,
    },
}

/// A booking as asked, before its track is found.
pub enum BookWhat {
    Track(String),
    Dedication(String),
    Sample(u8),
}

/// Everything the brain's loop holds.
pub struct Brain {
    pub night: Night,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    /// The mixer as it stands, by which the deck on air is the one heard.
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub conductor: Arc<ArcSwap<ConductorState>>,
    pub commands: Sender<Command>,
    pub events: Arc<Events>,
    pub live: Arc<ArcSwap<Live>>,
    /// Zen asked, *NYE Next* stocked and the browser made ready: the
    /// world's, or a simulated night's (`effects`).
    pub effects: Arc<dyn Effects>,
    /// What Zen plans a mix by (`brain::planning`).
    pub sheets: Arc<Sheets>,
    /// The study or the mirroring under way, when one is: set to stop it.
    pub studying: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    /// rekordbox's browser as its memory shows it (`deck::browser`).
    pub browser: Arc<ArcSwap<Option<Browser>>>,
    /// The track *NYE Next* was last stocked with, once the services answered.
    pub stocked: Arc<Mutex<Option<TrackId>>>,
    /// The ranked tracks the browser could not be made ready for from the
    /// ranking's playlist: *NYE Next* is stocked with them.
    pub unlisted: Arc<Mutex<HashSet<TrackId>>>,
    /// The tracks it could not be made ready for from *NYE Next* either: once
    /// late, one is given up without waiting.
    pub unready: Arc<Mutex<HashSet<TrackId>>>,
    /// The tracks the service does not have: its search came back without them
    /// from *NYE Next* too. One is given up at once, late or not.
    pub absent: Arc<Mutex<HashSet<TrackId>>>,
    /// The track the screen last made the browser ready for, until a load
    /// is sent for it.
    pub prepared: Arc<Mutex<Option<TrackId>>>,
    /// Whether the browser is being made ready now.
    pub preparing: Arc<AtomicBool>,
    /// The room's landing, `0..=1`, as `f32` bits (`room::Room::landing`).
    pub landing: Arc<AtomicU32>,
    /// Whether rekordbox runs, as the deck reader last found it.
    pub rekordbox: Arc<AtomicBool>,
    /// Every track the decks can name: ZenJ's library, then rekordbox's.
    pub known: Arc<Known>,
    /// The service the decks play from.
    pub service: Service,
    /// The playlist being played through, when one is.
    pub through: Arc<Mutex<Option<PlayThrough>>>,
    /// The next of a mix a person asked for, its plan armed, until the next
    /// look.
    pub mixing: Option<TrackId>,
    /// Whether a person had the next, or the whole set, chosen afresh, until
    /// the next look.
    pub afresh: bool,
    /// The skip waiting for the next to be on its deck, when one is.
    pub skipping: Option<Skipping>,
}

/// The browser taken, `busy` set, for work asked of it — loading `deck` of
/// `snap`, when given: none, or why not. A deck that plays is never loaded;
/// the browser is one cursor, so one thing works it at a time — the next
/// track made ready, a load asked for, a survey.
fn browse(busy: &AtomicBool, load: Option<(&Snapshot, u8)>) -> Option<String> {
    if let Some((snap, deck)) = load {
        if snap.deck(deck).is_some_and(|d| d.playing) {
            return Some(format!(
                "deck {deck} is playing: a deck that plays is never loaded"
            ));
        }
    }
    busy.swap(true, Ordering::SeqCst)
        .then(|| "the browser is busy: ask again in a moment".to_string())
}

/// When work asked of the browser, `what`, is done: the browser given back
/// (`busy` cleared), what came of it an event, and the answer to `reply`.
fn browsed(
    busy: &Arc<AtomicBool>,
    events: &Arc<Events>,
    what: String,
    reply: Option<oneshot::Sender<String>>,
) -> Done {
    let (busy, events) = (busy.clone(), events.clone());
    Box::new(move |done| {
        let said = match done {
            Ok(line) => {
                events.push(Kind::Rekordbox, line.clone());
                line
            }
            Err(e) => {
                let line = format!("{what}: failed: {e}");
                events.push(Kind::Fault, line.clone());
                line
            }
        };
        busy.store(false, Ordering::SeqCst);
        if let Some(r) = reply {
            let _ = r.send(said);
        }
    })
}

/// A choice in flight, and what it was asked from.
struct Asking {
    list: Vec<Scored>,
    answer: oneshot::Receiver<Result<String, String>>,
}

fn line(p: &Profile) -> String {
    format!("{} — {}", p.artist_line(), p.title)
}

impl Brain {
    /// The library track `query` names (`Library::find`). While the decks play
    /// from TIDAL, one with no analysed stand-in there cannot be loaded, and
    /// is none.
    fn find(&self, query: &str) -> Option<TrackId> {
        let t = self.night.library.find(query)?;
        let there = self.service.source != Source::Tidal || t.anlz.is_some();
        there.then(|| t.id.clone())
    }

    pub(super) fn title(&self, id: &TrackId) -> String {
        self.known
            .profile(id)
            .map_or_else(|| id.to_string(), |p| line(&p))
    }

    /// `ask` answered, at `now`.
    pub fn handle(&mut self, ask: Ask, now: DateTime<Local>) {
        match ask {
            Ask::Request {
                query,
                by,
                note,
                urgency,
                now: right_now,
                reply,
            } => {
                let said = match self.find(&query) {
                    Some(track) => {
                        let title = self.title(&track);
                        self.night.request(Request {
                            track: track.clone(),
                            by: by.clone(),
                            note,
                            urgency: urgency.clamp(0.0, 1.0),
                            now: right_now,
                        });
                        let place = if right_now {
                            "next, at the coming phrase"
                        } else {
                            "placed where it fits, usually within two tracks"
                        };
                        let text = format!("{by}'s request: {title} — {place}");
                        self.events.push_at(now, Kind::Request, text.clone());
                        text
                    }
                    None => {
                        let closest: Vec<String> = self
                            .night
                            .library
                            .search(&query)
                            .iter()
                            .take(3)
                            .map(|t| line(t))
                            .collect();
                        let text = if closest.is_empty() {
                            format!("{by} asked for `{query}`: not in tonight's library")
                        } else {
                            format!(
                                "{by} asked for `{query}`: not in tonight's library — closest: {}",
                                closest.join("; ")
                            )
                        };
                        self.events.push_at(now, Kind::Request, text.clone());
                        text
                    }
                };
                let _ = reply.send(said);
            }
            Ask::Suggest { query, reply } => {
                let hits = self.night.library.suggest(&query, HITS);
                let hits = hits.into_iter().map(|t| Hit {
                    id: t.id.to_string(),
                    title: t.title.clone(),
                    artist: t.artist_line(),
                    played: self.night.has_played(&t.id),
                });
                let _ = reply.send(hits.collect());
            }
            Ask::Votes { votes, reply } => {
                self.night.votes = votes;
                let _ = reply.send(());
            }
            Ask::Withdraw { track, reply } => {
                let _ = reply.send(self.night.withdraw(&track));
            }
            Ask::Hands { holder, reply } => {
                let _ = self.commands.send(Command::Hand(holder));
                self.events.push_at(
                    now,
                    Kind::Hands,
                    format!("the decks to {} asked for", holder.name()),
                );
                let mut said = format!("the decks are now {}'s", holder.name());
                // A person at the decks is no rehearsal.
                if holder == Holder::Human && self.rehearsed() {
                    said.push_str("; the rehearsal is over");
                }
                let _ = reply.send(said);
            }
            Ask::Lend { reply } => {
                let said = match self.conductor.load().holder {
                    Holder::Human => Err("the decks are a person's already".to_string()),
                    had => {
                        let _ = self.commands.send(Command::Lend);
                        Ok(format!(
                            "the decks are lent to a person: {} has them back once nobody has touched them for a while",
                            had.name()
                        ))
                    }
                };
                let _ = reply.send(said);
            }
            Ask::Rehearse { from, reply } => {
                let (starts, ends) = (self.night.curve.points()[0].0, self.night.end);
                let said = clock::moment(&from, starts, ends).map(|at| {
                    clock::rehearse(at);
                    self.start_over();
                    let line = format!(
                        "rehearsing the night from {}: nothing has played yet",
                        at.format("%H:%M")
                    );
                    self.events.push_at(at, Kind::Moment, line.clone());
                    line
                });
                let _ = reply.send(said);
            }
            Ask::Serve { source, reply } => self.serve(source, Some(reply)),
            Ask::Pin { query, reply } => {
                let said = match self.find(&query) {
                    Some(t) => {
                        let title = self.title(&t);
                        self.night.choose(t, "asked for next".into());
                        self.events
                            .push_at(now, Kind::Next, format!("next: {title} (pinned)"));
                        format!("next: {title}")
                    }
                    None => format!("`{query}` is not in tonight's library"),
                };
                let _ = reply.send(said);
            }
            Ask::Book { at, what, reply } => {
                let booked = match what {
                    BookWhat::Track(q) => self.find(&q).map(Booked::Track).ok_or(q),
                    BookWhat::Dedication(text) => Ok(Booked::Dedication(text)),
                    BookWhat::Sample(slot) => Ok(Booked::Sample(slot)),
                };
                let said = match booked {
                    Ok(what) => {
                        self.night.bookings.push(Booking {
                            at,
                            what,
                            done: false,
                        });
                        format!("booked for {}", at.format("%H:%M"))
                    }
                    Err(q) => format!("`{q}` is not in tonight's library"),
                };
                let _ = reply.send(said);
            }
            Ask::Sample { slot, when } => {
                let _ = self.commands.send(Command::Sample { slot, when });
            }
            Ask::Said { who, text } => {
                self.night.heard(&who, &text);
                self.events
                    .push_at(now, Kind::Said, format!("{who}: {text}"));
            }
            Ask::Midnight { query, reply } => {
                let said = match self.find(&query) {
                    Some(t) => {
                        let title = self.title(&t);
                        self.night.midnight_track = Some(t);
                        format!("the midnight track is {title}; its drop lands on 00:00:00")
                    }
                    None => format!("`{query}` is not in tonight's library"),
                };
                let _ = reply.send(said);
            }
            Ask::Energy { by, minutes, reply } => {
                self.night.curve = self
                    .night
                    .curve
                    .nudged(now, TimeDelta::minutes(minutes), by);
                let _ = reply.send(format!(
                    "energy {} by {:.2} for {minutes} minutes: target now {:.2}",
                    if by >= 0.0 { "up" } else { "down" },
                    by.abs(),
                    self.night.curve.target(now)
                ));
            }
            Ask::Mix { reply } => {
                let said = match self.mix_now(|p, _| plan(p)) {
                    Ok((line, plan)) => {
                        self.mixed(line.clone(), plan, now);
                        line
                    }
                    Err(why) => why,
                };
                let _ = reply.send(said);
            }
            Ask::Skip { reply } => {
                let _ = reply.send(self.skip(now));
            }
            Ask::Another { reply } => {
                let _ = reply.send(self.another(now));
            }
            Ask::Again { reply } => {
                let _ = reply.send(self.begin_set());
            }
            Ask::Stop { reply } => {
                let _ = reply.send(self.stop_set());
            }
            Ask::Load {
                wanted,
                deck,
                reply,
            } => {
                let snap = self.snapshot.load();
                match browse(&self.preparing, Some((&snap, deck))) {
                    Some(no) => {
                        let _ = reply.send(no);
                    }
                    None => {
                        let what = format!("{wanted} to deck {deck}");
                        let done = browsed(&self.preparing, &self.events, what, Some(reply));
                        self.effects.load(wanted, deck, done);
                    }
                }
            }
            Ask::Survey { source, reply } => match browse(&self.preparing, None) {
                Some(busy) => {
                    let _ = reply.send(busy);
                }
                None => {
                    let what = format!("{}'s playlists surveyed", source.name());
                    let _ = reply.send(format!(
                        "surveying {}'s playlists: each is opened and read, a few seconds each; zenj_events says when it is done",
                        source.name()
                    ));
                    let done = browsed(&self.preparing, &self.events, what, None);
                    self.effects.survey(source, done);
                }
            },
            Ask::Study { source, of, reply } => {
                let _ = reply.send(self.study(source, of));
            }
            Ask::Mirror {
                source,
                playlist,
                again,
                reply,
            } => {
                let _ = reply.send(self.mirror(source, playlist, again));
            }
            Ask::StudyStop { reply } => {
                let said = match &*locked(&self.studying) {
                    Some(stop) => {
                        stop.store(true, Ordering::SeqCst);
                        "it stops after the song it is on"
                    }
                    None => "no playlist is being studied or mirrored",
                };
                let _ = reply.send(said.to_string());
            }
            Ask::Playlist {
                source,
                playlist,
                from,
                reply,
            } => match browse(&self.preparing, None) {
                Some(busy) => {
                    let _ = reply.send(busy);
                }
                None => {
                    let (busy, events) = (self.preparing.clone(), self.events.clone());
                    let (through, commands) = (self.through.clone(), self.commands.clone());
                    let name = format!("{}/{playlist}", source.name());
                    self.effects.rows(
                        source,
                        playlist.clone(),
                        Box::new(move |read| {
                            let said = match read {
                                Ok(rows) if from < rows.len() => {
                                    let set = PlayThrough::new(source, playlist, rows, from);
                                    let line = format!(
                                        "{name} played through as listed, from {}; the decks are ZenJ's",
                                        set.named(from)
                                    );
                                    *locked(&through) = Some(set);
                                    let _ = commands.send(Command::Hand(Holder::Zenj));
                                    events.push(Kind::Moment, line.clone());
                                    line
                                }
                                Ok(rows) => format!("{name} has {} rows: no row {from}", rows.len()),
                                Err(e) => {
                                    let line = format!("{name} could not be read: {e}");
                                    events.push(Kind::Fault, line.clone());
                                    line
                                }
                            };
                            busy.store(false, Ordering::SeqCst);
                            let _ = reply.send(said);
                        }),
                    );
                }
            },
            Ask::PlaylistStop { reply } => {
                let said = match locked(&self.through).take() {
                    Some(set) => {
                        let line = format!(
                            "{}/{} let go: the night chooses the next again",
                            set.source.name(),
                            set.playlist
                        );
                        self.events.push_at(now, Kind::Moment, line.clone());
                        line
                    }
                    None => "no playlist is being played through".to_string(),
                };
                let _ = reply.send(said);
            }
        }
    }

    /// One look at the playlist being played through, when one is: the one
    /// thing its [`Step`] says done, the row that came on air said. Whether
    /// one is — while it is, it is what loads and mixes, not the night.
    fn play_through(&self, snap: &Snapshot, cond: &ConductorState, now: DateTime<Local>) -> bool {
        let read = |n: u8| {
            snap.deck(n)
                .map(|d| Deck {
                    loaded: d.loaded,
                    playing: d.playing,
                })
                .unwrap_or_default()
        };
        let view = View {
            decks: [read(1), read(2)],
            on_air: snap.on_air().map(|d| d.number),
            ours: cond.holder == Holder::Zenj && snap.blind.is_none(),
            armed: cond.armed.is_some(),
        };
        let (step, target, named) = {
            let mut guard = locked(&self.through);
            let Some(set) = guard.as_mut() else {
                return false;
            };
            let before = set.playing().map(|(n, _)| n);
            let step = set.step(&view);
            if let Some((n, _)) = set.playing().filter(|(n, _)| Some(*n) != before) {
                self.events
                    .push_at(now, Kind::Track, format!("on air: {}", set.named(n)));
            }
            let row = match step {
                Step::Load { row, .. } | Step::Play { row, .. } | Step::Mix { row } => Some(row),
                Step::Wait | Step::Last { .. } | Step::Done => None,
            };
            if let Step::Load { deck, row } = step {
                if browse(&self.preparing, Some((snap, deck))).is_some() {
                    return true;
                }
                set.loading(deck, row);
            }
            (step, row.map(|r| set.target(r)), row.map(|r| set.named(r)))
        };
        let named = named.unwrap_or_default();
        match step {
            Step::Wait => {}
            Step::Load { deck, row } => {
                let Some(target) = target else { return true };
                let what = format!("{target} to deck {deck}");
                let done = browsed(&self.preparing, &self.events, what, None);
                let (through, events) = (self.through.clone(), self.events.clone());
                self.effects.load(
                    Wanted::At(target),
                    deck,
                    Box::new(move |r| {
                        let ok = r.is_ok();
                        done(r);
                        let passed = locked(&through)
                            .as_mut()
                            .and_then(|set| set.loaded(deck, row, ok));
                        if passed.is_some() {
                            events.push(
                                Kind::Fault,
                                format!("{named} passed over: it would not load"),
                            );
                        }
                    }),
                );
            }
            Step::Play { deck, .. } => {
                let _ = self.commands.send(Command::Press(Button::Play(deck)));
                self.events.push_at(
                    now,
                    Kind::Transition,
                    format!("nothing on air: deck {deck} started, {named}"),
                );
            }
            Step::Mix { .. } => {
                let (kind, line) = match self.mix_now(|p, _| plan(p)) {
                    Ok((line, _)) => (Kind::Transition, line),
                    Err(why) => (
                        Kind::Fault,
                        format!("{named} cannot be mixed in ({why}): it starts when the track on air ends"),
                    ),
                };
                self.events.push_at(now, kind, line);
            }
            Step::Last { deck } => {
                if let Some(t) = snap.deck(deck).and_then(|d| d.track.clone()) {
                    let _ = self.commands.send(Command::Last(t));
                }
                self.events.push_at(
                    now,
                    Kind::Moment,
                    "the playlist's last row is on air: the set ends with it".to_string(),
                );
            }
            Step::Done => {
                self.events.push_at(
                    now,
                    Kind::Moment,
                    "the playlist is played through: the decks stay quiet until it is let go"
                        .to_string(),
                );
            }
        }
        true
    }

    /// `job`'s work begun when none is under way; what `begin` answers, given
    /// the job and what to do with its outcome, which is an event of `name`'s.
    fn begin(
        &self,
        source: Source,
        name: String,
        begin: impl FnOnce(Job, Done) -> String,
    ) -> String {
        let mut under_way = locked(&self.studying);
        if under_way.is_some() {
            return "a study or a mirroring is under way already".into();
        }
        let stop = Arc::new(AtomicBool::new(false));
        *under_way = Some(stop.clone());
        drop(under_way);
        let (under_way, events) = (self.studying.clone(), self.events.clone());
        let done: Done = Box::new(move |came| {
            *locked(&under_way) = None;
            match came {
                Ok(line) => events.push(Kind::Rekordbox, format!("{name}: {line}")),
                Err(e) => events.push(Kind::Fault, format!("{name}: {e}")),
            };
        });
        let job = Job {
            source,
            snapshot: self.snapshot.clone(),
            events: self.events.clone(),
            stop,
        };
        begin(job, done)
    }

    /// Spotify's `playlist` begun to be mirrored on `source`; what is
    /// answered.
    fn mirror(&self, source: Source, playlist: String, again: Vec<Again>) -> String {
        let Some(ranking) = &self.night.ranking else {
            return "no ranking is loaded: the songs' lengths are not known".into();
        };
        let kb = PathBuf::from(&ranking.kb);
        let name = format!("{playlist} on {}", source.name());
        self.begin(source, name.clone(), |job, done| {
            self.effects.mirror(job, playlist, again, kb, done);
            format!(
                "mirroring {name}: each song is searched for and added, about half a minute \
                 each; zenj_events says how it goes"
            )
        })
    }

    /// The songs `of` `source` begun to be studied, the ranking's songs of
    /// high priority before the others; what is answered. One at a time.
    fn study(&self, source: Source, of: Of) -> String {
        let first = self
            .night
            .ranking
            .iter()
            .flat_map(|r| r.tracks())
            .filter(|t| t.priority == Priority::High)
            .filter_map(|t| {
                let (artists, title) = t.song.split_once(" – ")?;
                Some(Song {
                    title: title.into(),
                    artists: artists.split(", ").map(str::to_string).collect(),
                })
            })
            .collect();
        let name = match &of {
            Of::Playlist(playlist) => format!("{}/{playlist}", source.name()),
            Of::Songs(songs) => format!("{} songs of {}", songs.len(), source.name()),
        };
        self.begin(source, name.clone(), |job, done| {
            self.effects.study(Studied { of, job }, first, done);
            format!(
                "studying {name}: each song rekordbox has not analysed is loaded to deck 2 in \
                 turn, about a minute each; zenj_events says how it goes"
            )
        })
    }

    /// Mix the track waiting on the other deck into the one on air: the plan
    /// `how` makes for the pair as rekordbox knows them, armed, and the decks
    /// ZenJ's. What it is in one line, and the plan.
    pub(super) fn mix_now(
        &self,
        how: impl Fn(&Pair<'_>, &OnDeck) -> Plan,
    ) -> Result<(String, Plan), String> {
        let read = self.snapshot.load_full();
        let snap = self.mixer.load().led(&read);
        if let Some(why) = &snap.blind {
            return Err(format!("the decks cannot be read: {why}"));
        }
        let air = snap.on_air().ok_or("nothing is on air to mix from")?;
        let next = snap
            .decks
            .iter()
            .find(|d| d.number != air.number && d.track.is_some() && d.bpm > 0.0 && !d.playing)
            .ok_or("no track waits on another deck: load the next one first")?;
        let beat = air.beat.ok_or("the track on air has no beat grid")?;
        let profile = |id: &Option<TrackId>| {
            let id = id.as_ref()?;
            let p = self.known.profile(id)?;
            Some(self.night.voiced(p))
        };
        let from = profile(&air.track).ok_or("the track on air is not known")?;
        let from = self.night.keyed(from);
        let to = profile(&next.track).ok_or("the waiting track is not known")?;
        let pair = Pair {
            from: &from,
            from_deck: air.number,
            to: &to,
            to_deck: next.number,
            now: beat,
            night: self.night.curve.target(clock::now()),
            level: self.night.ambience.level_at(clock::now()),
            early: true,
            entered: 0,
            urban: false,
        };
        let p = how(&pair, next);
        let line = format!(
            "{} → {}: {} from beat {:.0} to {:.0}, in {:.0} s — {}",
            from.title,
            to.title,
            p.style.name(),
            p.start,
            p.end,
            (p.start - beat).max(0.0) * 60.0 / air.bpm.max(1.0) as f64,
            p.why
        );
        let _ = self.commands.send(Command::Hand(Holder::Zenj));
        let _ = self.commands.send(Command::Tracks(vec![
            (air.number, from.grid, from.duration_ms),
            (next.number, to.grid, to.duration_ms),
        ]));
        let _ = self.commands.send(Command::Arm(p.clone()));
        Ok((line, p))
    }

    /// `plan`, a mix a person asked for, armed: its track is the next, and no
    /// choice is awaited.
    pub(super) fn mixed(&mut self, line: String, plan: Plan, now: DateTime<Local>) {
        self.events.push_at(now, Kind::Transition, line);
        self.night.armed(&plan, now);
        self.night
            .choose(plan.to.clone(), "asked to be mixed now".into());
        self.mixing = Some(plan.to);
    }

    /// Start asking Zen to choose from `list`, for the playing track to be
    /// left at `when`, or say why it is not asked.
    fn ask_zen(
        &self,
        list: Vec<Scored>,
        when: DateTime<Local>,
        now: DateTime<Local>,
    ) -> Result<Asking, String> {
        let q = question(&self.night, &list, now)?;
        let (tx, rx) = oneshot::channel();
        self.effects.ask(
            q,
            patience((when - now).to_std().unwrap_or_default()),
            Box::new(move |answer| {
                let _ = tx.send(answer);
            }),
        );
        Ok(Asking { list, answer: rx })
    }

    /// Settle a choice from Zen's `answer` to `list`: the track it names,
    /// or the shortlist's best when it names none.
    fn settle(&mut self, list: &[Scored], answer: Result<String, String>, now: DateTime<Local>) {
        let Some(top) = list.first() else { return };
        let picked = answer.as_ref().ok().and_then(|text| choice(text, list));
        let (track, why, screen) = match picked {
            Some(c) => (c.id, c.why, c.screen),
            None => {
                let why = match answer {
                    Err(e) => format!("the best fit ({e})"),
                    Ok(text) => format!("the best fit (Zen named no track: {text})"),
                };
                (top.id.clone(), why, String::new())
            }
        };
        let title = self.title(&track);
        // A line for another hour, that names the wrong people or version, or
        // that thanks nobody for a request, is left out.
        let screen = Some(screen)
            .filter(|s| hour::fits(s, &title, now, self.night.midnight))
            .filter(|s| !self.gives_away(s, &track, &title))
            .filter(|s| !self.miscredits(s, &track, &title))
            .filter(|s| !credits::says_asked(s) || self.night.requested(&track))
            .unwrap_or_default();
        let line = match screen.is_empty() {
            true => format!("next: {title} — {why}"),
            false => format!("next: {title} — {why} — “{screen}”"),
        };
        // With no line the room is told the song, not why ZenJ took it.
        let screen = match screen.is_empty() {
            true => title,
            false => screen,
        };
        self.events.push_at(now, Kind::Next, line);
        self.night.choose_said(track, why, screen);
    }

    /// Whether `line`, said for `track`, names an artist who is not on it, or
    /// another version than the one loaded, `title` (`credits`).
    fn miscredits(&self, line: &str, track: &TrackId, title: &str) -> bool {
        self.night.ranking.as_ref().is_some_and(|r| {
            let p = self.known.profile(track);
            let ranked = p.and_then(|p| r.get(r.rank_of(&p)?));
            let song = ranked.map_or("", |t| t.song.as_str());
            credits::wrong(line, title, song, r)
        })
    }

    /// Whether `line`, said for `track`, names the midnight track before its
    /// turn (`hour`).
    fn gives_away(&self, line: &str, track: &TrackId, title: &str) -> bool {
        let kept = self.night.midnight_track.as_ref().filter(|m| *m != track);
        let kept = kept.filter(|m| !self.night.played.iter().any(|(p, _)| p == *m));
        kept.and_then(|m| self.night.library.get(m))
            .is_some_and(|m| hour::gives_away(line, title, &m.title, &m.artists))
    }

    /// What the loader is sent for `track` now, if anything (`steer`).
    fn steer(&self, track: &TrackId) -> Steer {
        let stocked = locked(&self.stocked).as_ref() == Some(track);
        let prepared = locked(&self.prepared).as_ref() == Some(track);
        steer(self.listed(track) || stocked, prepared)
    }

    /// Whether `track` is loaded from the ranking's playlist: it is ranked,
    /// and has not been found missing there.
    fn listed(&self, track: &TrackId) -> bool {
        let ranked = || {
            let p = self.known.profile(track)?;
            self.night.ranking.as_ref()?.rank_of(&p)
        };
        !locked(&self.unlisted).contains(track) && ranked().is_some()
    }

    /// rekordbox's browser made ready to load `track`, unless that is under
    /// way: the load scenario's goals (`rekordbox::scenario::load`) — no
    /// dialog, the source, the playlist it is on open and holding it, its row
    /// selected — reached by the hands and judged by rekordbox's memory. A
    /// fault is said, and the next look tries again after [`PREPARE_AGAIN`]
    /// — a ranked track from *NYE Next*, at once it is stocked.
    fn prepare(&self, track: &TrackId) {
        if self.preparing.swap(true, Ordering::SeqCst) {
            return;
        }
        let Some(p) = self.known.profile(track) else {
            self.preparing.store(false, Ordering::SeqCst);
            return;
        };
        let (prepared, preparing, events) = (
            self.prepared.clone(),
            self.preparing.clone(),
            self.events.clone(),
        );
        let absent = (!self.listed(track)).then(|| self.absent.clone());
        let (playlist, missed) = match self.listed(track) {
            true => (RANKED, self.unlisted.clone()),
            false => (NEXT, self.unready.clone()),
        };
        let (track, title, tidal) = (track.clone(), p.title.clone(), p.tidal_id);
        let song = Song {
            title: p.title,
            artists: p.artists,
        };
        self.effects.prepare(
            playlist,
            song,
            tidal,
            Box::new(move |done| {
                match done {
                    Ok(()) => {
                        *locked(&prepared) = Some(track);
                        events.push(
                            Kind::Transition,
                            format!("{title} ready to load from {playlist}"),
                        );
                    }
                    // Left where a person's touch found it: no fault of the
                    // song's.
                    Err(f) if f.contains(TAKEN) => {}
                    Err(f) => {
                        if let Some(a) = absent.filter(|_| f.contains(ABSENT)) {
                            locked(&a).insert(track.clone());
                        }
                        locked(&missed).insert(track);
                        events.push(
                            Kind::Fault,
                            format!("{title} is not ready to load from {playlist}: {f}"),
                        );
                    }
                }
                preparing.store(false, Ordering::SeqCst);
            }),
        );
    }

    /// Put `track` alone on *NYE Next*, for the loader to find at its top;
    /// once the services have answered, it is the track stocked.
    fn stock(&self, track: &TrackId) {
        let Some(profile) = self.known.profile(track) else {
            return;
        };
        let (events, stocked) = (self.events.clone(), self.stocked.clone());
        let track = track.clone();
        self.effects.stock(
            profile,
            Box::new(move |faults| {
                for e in faults {
                    events.push(Kind::Fault, format!("{NEXT} could not be stocked: {e}"));
                }
                *locked(&stocked) = Some(track);
            }),
        );
    }

    fn publish(
        &self,
        s: &Snapshot,
        c: &ConductorState,
        now: DateTime<Local>,
        banner: &Option<String>,
    ) {
        let decks = s
            .decks
            .iter()
            .map(|d| {
                // Whatever is loaded, ZenJ's track or rekordbox's; what
                // rekordbox's player shows of it when no library names it.
                let t = d.track.as_ref().and_then(|t| self.known.profile(t));
                let song = d.song.as_ref();
                DeckView {
                    number: d.number,
                    loaded: d.loaded,
                    title: t
                        .as_ref()
                        .map(|t| t.title.clone())
                        .or_else(|| song.map(|s| s.title.clone()))
                        .unwrap_or_default(),
                    artist: t
                        .as_ref()
                        .map(|t| t.artist_line())
                        .or_else(|| song.map(|s| s.artist.clone()))
                        .unwrap_or_default(),
                    artwork: song.map(|s| s.artwork.clone()).unwrap_or_default(),
                    bpm: d.bpm,
                    beat: d.beat,
                    bars_left: t
                        .as_ref()
                        .zip(d.beat)
                        .map(|(t, b)| (t.beats() as f64 - b).max(0.0) / 4.0),
                    position_ms: d.position_ms,
                    length_ms: t.as_ref().map(|t| t.duration_ms),
                    loop_on: d.lamps.loop_active,
                    looping: d.looping.map(|l| LoopView {
                        length_ms: l.length_ms,
                        beats: t.as_ref().map(|t| l.length_ms / t.grid.ms_per_beat()),
                        for_ms: l.for_ms,
                    }),
                    playing: d.playing,
                    on_air: s.on_air().is_some_and(|o| o.number == d.number),
                }
            })
            .collect();
        let through = locked(&self.through);
        let next = match through.as_ref() {
            Some(set) => set.next().map(|(n, r)| NextView {
                title: r.title.clone(),
                artist: r.artist.clone(),
                why: format!("row {n} of {} as listed", set.playlist),
                requested_by: None,
                style: c.armed.clone(),
            }),
            None => self.night.next.as_ref().map(|n| {
                let t = self.known.profile(&n.track);
                NextView {
                    title: t.as_ref().map(|t| t.title.clone()).unwrap_or_default(),
                    artist: t.as_ref().map(|t| t.artist_line()).unwrap_or_default(),
                    why: n.why.clone(),
                    requested_by: n.requested_by.clone(),
                    style: c.armed.clone(),
                }
            }),
        };
        drop(through);
        let requests = self
            .night
            .requests
            .iter()
            .map(|r| format!("{}: {}", r.by, self.title(&r.track)))
            .collect();
        self.live.store(Arc::new(Live {
            holder: c.holder,
            back_in_s: c.back_in_s,
            lent: c.lent,
            decks,
            next,
            mix: c.mix.clone(),
            requests,
            late: c.late.clone(),
            fault: c.fault.clone(),
            blind: s.blind.clone(),
            target_energy: self.night.curve.target(now),
            landing: f32::from_bits(self.landing.load(Ordering::Relaxed)),
            to_midnight_s: (self.night.midnight - now).num_seconds(),
            banner: banner.clone(),
            live: s.decks.iter().any(|d| d.playing),
            rekordbox: self.rekordbox.load(Ordering::Relaxed),
            browser: (**self.browser.load()).clone(),
        }));
    }

    /// Run until the asks' sender is gone, a look every [`PERIOD`] on the
    /// night's clock ([`clock`]) and at each ask.
    pub async fn run(mut self, mut asks: mpsc::Receiver<Ask>) {
        let mut l = Loop::default();
        let mut tick = tokio::time::interval(PERIOD);
        loop {
            tokio::select! {
                ask = asks.recv() => match ask {
                    Some(a) => self.handle(a, clock::now()),
                    None => return,
                },
                _ = tick.tick() => {}
            }
            self.tick(&mut l, clock::now(), Instant::now());
        }
    }

    /// One look at `now` (`at` on the monotonic clock): what came on air,
    /// the next chosen, booked moments due, the next stocked, made ready,
    /// loaded and armed, and the view published.
    pub fn tick(&mut self, l: &mut Loop, now: DateTime<Local>, at: Instant) {
        self.take_up(l);
        if take(&mut self.afresh) {
            l.begin_again();
            l.armed_for = None;
            l.last = None;
        }
        let Loop {
            asking,
            stocked,
            armed_for,
            landing,
            rung,
            banner,
            sent,
            prepared_at,
            last,
            late_for,
            started,
            quiet,
            outage,
            opened,
            holder,
            found,
            level,
            planning,
        } = l;
        {
            let hour = self.night.ambience.level_at(now);
            if level.replace(hour) != Some(hour) {
                let _ = self.commands.send(Command::Level(hour));
            }
            let cond = self.conductor.load_full();
            // On air is what the room hears, but in a plan, which names its
            // decks.
            let read = self.snapshot.load_full();
            let snap = match cond.armed {
                Some(_) => Cow::Borrowed(&*read),
                None => self.mixer.load().led(&read),
            };

            if let Some(Seen::OnAir { deck, track }) = self.night.see(&snap, now) {
                self.events.push_at(
                    now,
                    Kind::Track,
                    format!("on air, deck {deck}: {}", self.title(&track)),
                );
                let tracks: Vec<(u8, Grid, u64)> = snap
                    .decks
                    .iter()
                    .filter_map(|d| {
                        let t = self.known.profile(d.track.as_ref()?)?;
                        Some((d.number, t.grid, t.duration_ms))
                    })
                    .collect();
                let _ = self.commands.send(Command::Tracks(tracks));
                *armed_for = None;
                if self.night.playing().is_none() {
                    if let Some(p) = self.known.profile(&track) {
                        self.night.host(p);
                    }
                }
            }

            // ZenJ has the decks from a person: whatever it had armed, loaded
            // or made ready went when they took them, and a song they cued is
            // the next.
            if cond.holder == Holder::Zenj && *holder != Holder::Zenj {
                *armed_for = None;
                *sent = false;
                *prepared_at = None;
                *late_for = None;
                *locked(&self.prepared) = None;
                if let Some(d) = snap.on_air().filter(|d| d.track.is_none()) {
                    self.night.stranger(d.number, d.song.as_ref());
                    let line = format!(
                        "on air, deck {}: {}, which no library knows: the next is started as it ends",
                        d.number,
                        self.night.on_air.as_ref().map_or("", |(_, t)| t.0.as_str())
                    );
                    self.events.push_at(now, Kind::Track, line);
                }
                let air = self.night.on_air.as_ref().map(|(d, _)| *d);
                // With nothing on air yet, one left at its start opens the
                // night.
                let left = match air {
                    Some(d) => snap.deck(idle_deck(Some(d))),
                    None => snap
                        .decks
                        .iter()
                        .find(|d| d.loaded && d.position_ms < AT_START_MS),
                };
                let cued = left
                    .filter(|d| !d.playing)
                    .and_then(|d| d.track.clone().map(|t| (d.number, t)))
                    .filter(|c| !cond.loaded.contains(c));
                let put = cued.as_ref().is_some_and(|c| !found.contains(c));
                if let Some((_, t)) = &cued {
                    if self.night.track(t).is_none() {
                        if let Some(p) = self.known.profile(t) {
                            self.night.host(p);
                        }
                    }
                }
                if let Some((_, track)) = cued.filter(|(_, t)| self.night.adopt(t, put)) {
                    *asking = None;
                    let line = format!("next: {} — cued by hand", self.title(&track));
                    self.events.push_at(now, Kind::Next, line);
                }
            }
            if cond.holder == Holder::Human && *holder != Holder::Human {
                *found = snap
                    .decks
                    .iter()
                    .filter_map(|d| Some((d.number, d.track.clone()?)))
                    .collect();
            }
            *holder = cond.holder;

            if let Some(m) = self.night.choose_midnight(now) {
                self.events.push_at(
                    now,
                    Kind::Moment,
                    format!(
                        "the midnight track is {}, chosen at the lock; its drop lands on 00:00:00",
                        self.title(&m)
                    ),
                );
            }

            for b in self.night.due(now) {
                match b {
                    Booked::Sample(slot) => {
                        let _ = self.commands.send(Command::Sample {
                            slot,
                            when: Quant::Bar,
                        });
                    }
                    Booked::Dedication(text) => {
                        self.events.push_at(now, Kind::Moment, text.clone());
                        *banner = Some(text);
                    }
                    Booked::Track(_) => {}
                }
            }

            // A playlist played through loads and mixes in the night's place;
            // a next the night chose before it, or was choosing, is dropped,
            // so that after it the night chooses afresh.
            if self.play_through(&snap, &cond, now) {
                self.night.next = None;
                *asking = None;
                self.publish(&snap, &cond, now, banner);
                return;
            }

            // A mix a person asked for is armed already, its next the
            // waiting track: no choice is awaited.
            if let Some(track) = self.mixing.take() {
                *asking = None;
                *planning = None;
                *armed_for = Some(track);
            }

            // The next: forced, or chosen.
            let ends = self.night.ends_at(&snap, now);
            let leaves = self.night.leaves_at(&snap, now);
            if let Some((track, why)) = self.night.forced(now, leaves, ends) {
                if self.night.next.as_ref().map(|n| &n.track) != Some(&track) {
                    self.events.push_at(
                        now,
                        Kind::Next,
                        format!("next: {} — {why}", self.title(&track)),
                    );
                    self.night.choose(track, why);
                    *asking = None;
                }
            }
            if let Some(a) = asking.as_mut() {
                if let Ok(answer) = a.answer.try_recv() {
                    let list = take(&mut a.list);
                    *asking = None;
                    // A person who named the next while Zen was choosing has
                    // it their way.
                    if self.night.next.is_none() {
                        self.settle(&list, answer, now);
                    }
                }
            }
            // A next whose load failed, after the loader's tries, is given up
            // for another, unless Spotify gives none (§7.2, `outage`).
            if cond.loading.is_some() {
                outage.loading();
            }
            if let Some(next) = self.night.next.clone() {
                let ours = matches!(cond.holder, Holder::Assist | Holder::Zenj);
                let failed = ours && cond.failed.as_ref() == Some(&next.track);
                let miss = match failed && cond.withheld {
                    true => outage.miss(at),
                    false => failed.then_some(Miss::Another),
                };
                if let Some(Miss::Again(wait)) = miss {
                    self.events.push_at(
                        now,
                        Kind::Fault,
                        format!(
                            "{} gives no songs: {} asked for again in {} s",
                            self.service.source.name(),
                            self.title(&next.track),
                            wait.as_secs()
                        ),
                    );
                    *sent = false;
                    *prepared_at = None;
                    // The other service may have it, and what follows it.
                    let other = self.service.other();
                    self.serve(other, None);
                }
                if miss == Some(Miss::Another) && self.night.refuse(&next.track) {
                    self.events.push_at(
                        now,
                        Kind::Fault,
                        format!(
                            "{} would not load: another instead",
                            self.title(&next.track)
                        ),
                    );
                    *late_for = None;
                    *sent = false;
                    *prepared_at = None;
                }
            }
            // With nothing on air there is no tempo to meet: a track waiting at
            // its start is put at its own, before anybody starts it.
            let silent = cond.holder == Holder::Zenj
                && snap.blind.is_none()
                && !snap.decks.iter().any(|d| d.playing);
            if !silent {
                opened.clear();
            }
            for d in snap.decks.iter().filter(|_| silent) {
                let Some(track) = d.track.clone().filter(|_| d.position_ms < AT_START_MS) else {
                    continue;
                };
                if opened.contains(&(d.number, track.clone())) {
                    continue;
                }
                if let Some(p) = self.known.profile(&track) {
                    let (deck, bpm) = (d.number, p.grid.bpm);
                    let _ = self.commands.send(Command::Open { deck, bpm });
                }
                opened.retain(|(n, _)| *n != d.number);
                opened.push((d.number, track));
            }
            // rekordbox out of sight may be another when it is seen again: its
            // browser is nobody's then, and what could not be found in it is
            // looked for afresh.
            if snap.blind.is_some() {
                *locked(&self.prepared) = None;
                *prepared_at = None;
                locked(&self.unlisted).clear();
                locked(&self.unready).clear();
                locked(&self.absent).clear();
            }
            // Nothing to leave alone: no track has been on air, or the deck
            // it was on holds none, rekordbox having been opened again.
            let bare = silent
                && self
                    .night
                    .on_air
                    .as_ref()
                    .is_none_or(|(d, _)| snap.deck(*d).is_none_or(|d| !d.loaded));
            // One nothing is known of plays on to its end, which its stopping
            // is: a person who stopped it would have the decks.
            let strange = self.night.strange();
            // Late (§7.3): a next not on its deck within [`LATE_GRACE`] of
            // the watchdog saying so is given up for one that can be, chosen
            // at once; a choice still with Zen is taken from the shortlist.
            // The track played to its end with nothing mixed in is later still,
            // as are bare decks and a track stopped before its end, whoever
            // stopped it: the next is started cold as soon as it is on its
            // deck.
            if !silent {
                *quiet = None;
            }
            let stopped = silent && at.duration_since(*quiet.get_or_insert(at)) >= STOPPED;
            let ran_out = silent
                && last.is_none()
                && now < self.night.end
                && (bare || strange || stopped || ends.is_some_and(|e| e <= now + RAN_OUT));
            let late = ran_out
                || cond.holder == Holder::Zenj
                    && cond.late.is_some()
                    && snap.blind.is_none()
                    && snap.on_air().is_some_and(|d| d.playing);
            if !late {
                *late_for = None;
            }
            if late {
                if let (Some(a), None) = (asking.as_mut(), &self.night.next) {
                    let list = take(&mut a.list);
                    *asking = None;
                    self.settle(&list, Err("no time to ask: the next is late".into()), now);
                }
            }
            // One the service does not have is given up as that is known, with
            // the time left to choose another well.
            let absent = |t: &TrackId| locked(&self.absent).contains(t);
            let next = self.night.next.as_ref().map(|n| n.track.clone());
            if let Some(track) =
                next.filter(|t| !self.preparing.load(Ordering::SeqCst) && absent(t))
            {
                self.night.refuse(&track);
                let title = self.title(&track);
                self.events.push_at(
                    now,
                    Kind::Fault,
                    format!("{title} is not on the service: another instead"),
                );
                *late_for = None;
                *sent = false;
                *prepared_at = None;
            }
            if late && cond.loading.is_none() {
                if let Some(next) = self.night.next.clone() {
                    let on_air = self.night.on_air.as_ref().map(|(d, _)| *d);
                    let idle = deck_for(on_air, &snap, &next.track);
                    let loaded = holds(&cond, &snap, idle, &next.track);
                    let waited = match late_for {
                        Some((t, since)) if *t == next.track => at.duration_since(*since),
                        _ => {
                            *late_for = Some((next.track.clone(), at));
                            Duration::ZERO
                        }
                    };
                    if loaded {
                        let pressed = started.as_ref().is_some_and(|(t, since)| {
                            *t == next.track && at.duration_since(*since) < START_AGAIN
                        });
                        if ran_out && !pressed {
                            *started = Some((next.track.clone(), at));
                            // Opening the night is no fault.
                            let kind = match on_air {
                                Some(_) => Kind::Fault,
                                None => Kind::Next,
                            };
                            self.events.push_at(
                                now,
                                kind,
                                format!(
                                    "nothing on air: {} started on deck {idle}",
                                    self.title(&next.track)
                                ),
                            );
                            let _ = self.commands.send(Command::Start(idle));
                            *armed_for = Some(next.track.clone());
                        } else if !ran_out && cond.armed.is_none() {
                            *armed_for = None;
                        }
                    } else if (waited >= LATE_GRACE
                        || locked(&self.unready).contains(&next.track))
                        // Another would be refused as this one is.
                        && !outage.on()
                        // The browser is one cursor: while it is made ready for
                        // this next, another would only wait behind it.
                        && !self.preparing.load(Ordering::SeqCst)
                        // Ready for it, its load is this look's to send.
                        && locked(&self.prepared).as_ref() != Some(&next.track)
                        && self.night.refuse(&next.track)
                    {
                        self.events.push_at(
                            now,
                            Kind::Fault,
                            format!(
                                "{} is not on its deck in time: another instead",
                                self.title(&next.track)
                            ),
                        );
                        *late_for = None;
                        *sent = false;
                        // The browser is made ready for the new next at once,
                        // not when a retry for the old one would be due.
                        *prepared_at = None;
                    }
                }
            }
            // The next is chosen for when the playing track may be left. One
            // that lasts to the set's end is the last: nothing follows it,
            // and it rings out.
            let when = leaves.unwrap_or(now);
            let closes = ends.unwrap_or(now) >= self.night.end;
            if self.night.next.is_none()
                && asking.is_none()
                && (self.night.playing().is_some() || bare || strange)
                && !closes
            {
                let landing = f32::from_bits(self.landing.load(Ordering::Relaxed));
                let list = self.night.shortlist(when, ends.unwrap_or(when), landing);
                if !list.is_empty() && late {
                    self.settle(&list, Err("no time to ask: the next is late".into()), now);
                } else if !list.is_empty() {
                    *asking = match self.ask_zen(list.clone(), when, now) {
                        Ok(a) => Some(a),
                        Err(why) => {
                            self.settle(&list, Err(why), now);
                            None
                        }
                    };
                }
            }
            if closes && self.night.next.is_none() && asking.is_none() {
                if let Some((_, track)) = self.night.on_air.clone() {
                    if last.as_ref() != Some(&track) {
                        self.events.push_at(
                            now,
                            Kind::Moment,
                            format!("the set ends with {}", self.title(&track)),
                        );
                        let _ = self.commands.send(Command::Last(track.clone()));
                        *last = Some(track);
                    }
                }
            }
            // The screens say Zen's line for the room, else why.
            if let Some(n) = &self.night.next {
                let said = match n.screen.is_empty() {
                    true => &n.why,
                    false => &n.screen,
                };
                *banner = Some(said.clone())
                    .filter(|w| !w.is_empty())
                    .or(banner.take());
            }

            // Midnight: how near the drop came to it.
            let rings = self.night.midnight;
            if now >= rings && !*rung && now - rings < RUNG {
                if let Some(late) = self.night.drop_late(&snap, now) {
                    let line = match late < 0.0 {
                        true => format!("the drop landed {:.2} s before midnight", -late),
                        false => format!("the drop landed {late:.2} s after midnight"),
                    };
                    self.events.push_at(now, Kind::Moment, line);
                }
            }
            *rung = now >= rings;

            // Stocked, loaded, armed.
            if let Some(next) = self.night.next.clone() {
                // *NYE Next* is a person's place to find the next, and ours for
                // what the ranking's playlist does not hold.
                // One on its deck already is to be found by nobody.
                let ours = matches!(cond.holder, Holder::Assist | Holder::Zenj);
                let on_air = self.night.on_air.as_ref().map(|(d, _)| *d);
                let idle = deck_for(on_air, &snap, &next.track);
                let loaded = holds(&cond, &snap, idle, &next.track);
                let needed = !loaded && (!ours || !self.listed(&next.track));
                if needed && stocked.as_ref() != Some(&next.track) {
                    self.stock(&next.track);
                    *stocked = Some(next.track.clone());
                    *prepared_at = None;
                }
                if loaded && outage.over() {
                    self.events.push_at(
                        now,
                        Kind::Next,
                        format!("{} gives songs again", self.service.source.name()),
                    );
                }
                // A deck still fading out of a blend a person left is loaded
                // once it has stopped.
                // Nothing is made ready or loaded in a rekordbox out of sight.
                let free = snap.deck(idle).is_some_and(|d| !d.playing);
                if ours && free && !loaded && cond.loading.is_none() && !*sent && !outage.waits(at)
                {
                    match self.steer(&next.track) {
                        Steer::Wait => {}
                        Steer::Load => {
                            *locked(&self.prepared) = None;
                            if let Some(p) = self.known.profile(&next.track) {
                                let _ = self.commands.send(Command::Load {
                                    deck: idle,
                                    track: next.track.clone(),
                                    meant: Meant {
                                        title: p.title,
                                        artists: p.artists,
                                    },
                                });
                                *sent = true;
                                // Its grace is for the load now, the browser
                                // having taken its own time.
                                if let Some((_, since)) = late_for {
                                    *since = at;
                                }
                            }
                        }
                        Steer::Prepare => {
                            let due = prepared_at
                                .is_none_or(|t: Instant| at.duration_since(t) >= PREPARE_AGAIN);
                            if due && !self.preparing.load(Ordering::SeqCst) {
                                *prepared_at = Some(at);
                                self.prepare(&next.track);
                            }
                        }
                    }
                } else if cond.loading.is_some() || loaded || !ours {
                    *sent = false;
                }
                let air = on_air.and_then(|d| snap.deck(d));
                let read = air.and_then(|d| d.beat.map(|b| (b, d.bpm)));
                if let Some((beat, bpm)) = read.filter(|_| cond.holder == Holder::Zenj && loaded) {
                    let first = cond.armed.is_none() && armed_for.as_ref() != Some(&next.track);
                    let again = cond.armed.is_some()
                        && landing
                            .as_ref()
                            .is_some_and(|l| l.again(&next.track, beat, at));
                    let plan = match first || again {
                        true => {
                            let sound = |id: &TrackId| self.sound(id);
                            self.night.plan_next(idle, beat, bpm, now, sound)
                        }
                        false => self.mix_planned(planning, armed_for.as_ref(), beat, now),
                    };
                    if let Some(p) = plan {
                        let line = match again {
                            true => {
                                let to = p.steps.iter().find_map(|s| match s.act {
                                    Move::Ride { deck, bpm, .. } if deck == p.from_deck => {
                                        Some(bpm)
                                    }
                                    _ => None,
                                });
                                let to = to.unwrap_or(bpm);
                                let s = p.start;
                                format!("midnight timed again: {bpm:.2} → {to:.2} BPM, the handover at beat {s:.0}")
                            }
                            false => {
                                format!("{} at beat {:.0}: {}", p.style.name(), p.start, p.why)
                            }
                        };
                        self.events.push_at(now, Kind::Transition, line);
                        self.night.armed(&p, now);
                        *landing = self.night.lands(&next.track, now).then(|| Landing {
                            track: next.track.clone(),
                            start: p.start,
                            timed: at,
                        });
                        if first {
                            *planning = self.plan_mix(&p, idle, beat, bpm, now);
                        }
                        let _ = self.commands.send(Command::Arm(p));
                        *armed_for = Some(next.track.clone());
                    }
                }
            }
            self.publish(&snap, &cond, now, banner);
        }
        self.skip_on(now);
    }
}

/// The deck the next is loaded to: the one not on air.
fn idle_deck(on_air: Option<u8>) -> u8 {
    match on_air {
        Some(1) => 2,
        _ => 1,
    }
}

/// The deck `track` is to play from: the one not on air; with none on air yet,
/// the one that holds it, else the first that is empty.
fn deck_for(on_air: Option<u8>, s: &Snapshot, track: &TrackId) -> u8 {
    if on_air.is_some() {
        return idle_deck(on_air);
    }
    let two = || s.decks.iter().take(2);
    two()
        .find(|d| d.track.as_ref() == Some(track))
        .or_else(|| two().find(|d| !d.loaded))
        .map_or(1, |d| d.number)
}

/// Whether `deck` holds `track` ready to play: loaded there by the
/// conductor, or by a person, its tempo shown — a deck names a song Spotify
/// did not give it too, without one.
pub(super) fn holds(c: &ConductorState, s: &Snapshot, deck: u8, track: &TrackId) -> bool {
    c.loaded.iter().any(|(d, t)| *d == deck && t == track)
        || s.deck(deck)
            .is_some_and(|d| d.track.as_ref() == Some(track) && d.bpm > 0.0)
}

/// The leg to midnight, as it was last timed.
///
/// It is timed again as it comes: a tempo or a beat read a little off when
/// it was planned adds up over the minutes to the drop.
#[derive(Debug)]
struct Landing {
    track: TrackId,
    /// The playing track's beat the handover starts on.
    start: f64,
    /// When it was timed.
    timed: Instant,
}

impl Landing {
    /// Whether the leg to `track` is due to be timed again at `at`, the
    /// playing track on `beat`: the ride of the last timing over, and time
    /// for another before the midnight track is sought to its entry.
    fn again(&self, track: &TrackId, beat: f64, at: Instant) -> bool {
        *track == self.track
            && at.duration_since(self.timed) >= RETIME
            && beat < self.start - RETIME_LEAD
    }
}

/// What the brain carries between looks: Zen's answer awaited, the track
/// *NYE Next* was last stocked with, the next armed, the leg to midnight, the banner, whether a
/// load was sent, when the browser was last made ready, and the set's last
/// track once it is on air.
#[derive(Default)]
pub struct Loop {
    asking: Option<Asking>,
    stocked: Option<TrackId>,
    armed_for: Option<TrackId>,
    landing: Option<Landing>,
    /// Whether midnight has come.
    rung: bool,
    banner: Option<String>,
    /// A load sent, until the conductor says it is loading.
    sent: bool,
    prepared_at: Option<Instant>,
    /// The track the conductor was told is the set's last.
    last: Option<TrackId>,
    /// The next the watchdog found late, and since when (§7.3).
    late_for: Option<(TrackId, Instant)>,
    /// The next started with nothing on air, and when.
    started: Option<(TrackId, Instant)>,
    /// Since when nothing has played, with the decks ZenJ's.
    quiet: Option<Instant>,
    /// The tracks waiting on a deck with nothing on air, each told to the
    /// conductor once to be put at its own tempo.
    opened: Vec<(u8, TrackId)>,
    /// The songs in a row Spotify has not given (§7.2).
    outage: Outage,
    /// Who had the decks at the last look.
    holder: Holder,
    /// What each deck held when a person last took them: anything else on one
    /// after is what they put there.
    found: Vec<(u8, TrackId)>,
    /// The hour's level, as the conductor was last told it.
    level: Option<f32>,
    /// The mix Zen is choosing (`brain::planning`).
    planning: Option<Planning>,
}

impl Loop {
    /// What was made ready or given up on another service forgotten: the
    /// next is made ready afresh.
    pub(super) fn begin_again(&mut self) {
        self.asking = None;
        self.stocked = None;
        self.sent = false;
        self.prepared_at = None;
        self.late_for = None;
        self.outage = Outage::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;
    use crate::sim::rekordbox::Rekordbox;

    /// **The leg to midnight is timed again every 45 s**, for its own track,
    /// until 96 beats before its handover.
    #[test]
    fn the_midnight_leg_is_timed_again() {
        let t0 = Instant::now();
        let m = TrackId("m".into());
        let l = Landing {
            track: m.clone(),
            start: 860.0,
            timed: t0,
        };
        let later = t0 + RETIME;
        assert!(l.again(&m, 763.9, later));
        assert!(!l.again(&m, 764.0, later), "too near the handover");
        assert!(!l.again(&m, 700.0, t0 + Duration::from_secs(44)));
        assert!(!l.again(&TrackId("n".into()), 700.0, later));
    }

    /// **A deck that plays is never loaded, and the browser does one thing
    /// at a time**: taken, it is busy until the work is done, which gives
    /// it back, says what came of it, and answers.
    #[test]
    fn the_browser_works_one_ask_at_a_time() {
        let a = club("a", 120.0, "8A", 0.5);
        let mut rb = Rekordbox::new([a.clone()]);
        rb.load(1, &a.id);
        rb.decks[0].playing = true;
        let snap = rb.snapshot();
        let busy = Arc::new(AtomicBool::new(false));
        assert_eq!(
            browse(&busy, Some((&snap, 1))),
            Some("deck 1 is playing: a deck that plays is never loaded".into())
        );
        assert!(!busy.load(Ordering::SeqCst));
        assert_eq!(browse(&busy, Some((&snap, 2))), None);
        assert_eq!(
            browse(&busy, None),
            Some("the browser is busy: ask again in a moment".into())
        );
        let events = Arc::new(Events::new());
        let (tx, mut rx) = oneshot::channel();
        browsed(&busy, &events, "X to deck 2".into(), Some(tx))(Err("no rows".into()));
        assert!(!busy.load(Ordering::SeqCst));
        assert_eq!(rx.try_recv(), Ok("X to deck 2: failed: no rows".into()));
        let said = events.since(0, 8);
        assert_eq!(said.last().map(|e| e.kind), Some(Kind::Fault));
        assert_eq!(browse(&busy, None), None);
        browsed(&busy, &events, "S".into(), None)(Ok("Spotify: 3 of 3".into()));
        assert_eq!(
            events.since(0, 8).last().map(|e| (e.kind, e.text.clone())),
            Some((Kind::Rekordbox, "Spotify: 3 of 3".into()))
        );
    }
}
