//! `zenj` — Zen as DJ (`docs/zenj.md`). Started on BlackWorld, in the console
//! session, from the repository's root, by `zenj-watch` — the logon task's
//! launcher, running keep's stable file (`docs/zenj.md` §3.2):
//!
//! | Command | |
//! |---|---|
//! | `zenj` | the night: reader, hands, conductor, brain, room, screens, tools |
//! | `zenj login <account>` | sign in once: `spotify-john`, `spotify-yen`, `tidal` |
//! | `zenj library sync` | taste → TIDAL → crates, ahead of the night |
//! | `zenj library analyse` | rekordbox's analysis into the library, once it has analysed the crates |
//! | `zenj library tag` | what Zen knows of each track: singalong, classic, its year |
//! | `zenj library playlists <person>` | every playlist of theirs with every track in it, a line each |
//! | `zenj library recent <person> <since>` | the songs added to their playlists since a day, and by whom, the playlist added to last first |
//! | `zenj ascent` | the knowledge base's `songs.yaml` worked into its ranking and cards |
//! | `zenj midi monitor` | each FLX4 message as the map names it, to check the map on the wire |
//! | `zenj midi port` | make the virtual controller's port, list the ports MIDI 1.0 applications see, and hold it until standard input closes |
//! | `zenj midi send <control> [at]` | send one control into the virtual controller's port |
//! | `zenj learn` | send each virtual control on Enter, for rekordbox's MIDI LEARN |
//! | `zenj link [seconds]` | the Ableton Link session rekordbox publishes: peers, tempo, transport, beat |
//! | `zenj offsets explain` | the code in rekordbox's executable reaching each global the deck reader starts from |
//! | `zenj offsets sign` | this release's offsets block with signatures of that code, for `offsets/rekordbox.txt` |
//! | `zenj offsets map` | rekordbox's live objects along each chain, by class and field |
//! | `zenj offsets find <pattern> [depth]` | every global pointing at an object of a class |
//! | `zenj offsets probe <global> [hops…] --press <control>` | what moves in an object as a control is pressed |
//! | `zenj browser --press <controls>` | the browser and the display data's texts, after each press |
//! | `zenj browse <steps…>` | songs loaded to decks by the browse keys alone, steered by memory |
//! | `zenj stereo` | every UPnP device on the network, and the house's stereo read beside the plan the decks would make |

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{self, BufRead, Write as _};
use std::net::SocketAddr;
use std::panic;
use std::path::{Path, PathBuf};
use std::process::{exit, Command as Program, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context};
use arc_swap::ArcSwap;
use axum::Router;
use chrono::NaiveDateTime;
use clap::{Parser, Subcommand};
use cluster::upgrade::switch::PROOF;
use cluster::version::info::{answer_if_asked, Opens, ZENJ};
use effector_bridge::show::arrange::Mood;
use effector_bridge::show::stage::now_ms;
use mcp_server::SealedStore;
use rtrb::RingBuffer;
use tokio::net::TcpListener;
use tokio::sync::OnceCell;
use tokio::task::spawn_blocking;
use tokio::time::sleep;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};
use web::log_file::RotatingFileLog;
#[cfg(windows)]
use windows_sys::Win32::System::Power::{
    SetThreadExecutionState, ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED,
};
use winit::event_loop::EventLoop;
use zenj::ascent::listing::take_rows;
use zenj::ascent::measured::Analysed;
use zenj::ascent::studied::{self, identify, take_in, Studied};
use zenj::ascent::{agree, place, songs, Ranking};
use zenj::brain::budget::Budget;
use zenj::brain::curve::Curve;
use zenj::brain::effects::{surveyed, World};
use zenj::brain::mixing::Sheets;
use zenj::brain::night::Night;
use zenj::brain::run::{Ask, Brain};
use zenj::brain::serving::Service;
use zenj::bus::{music_answer, Bus, Music};
use zenj::conductor::{Command, Conductor, State as ConductorState};
use zenj::config::{local, Config, ScreenCfg, ScreensCfg};
use zenj::control::{Button, Control};
use zenj::deck::browser::{self, Browser, Vtables as BrowserVtables, LIST, ROWS};
use zenj::deck::display::{self, DISPLAY};
use zenj::deck::find::{data_areas, find};
use zenj::deck::heap;
use zenj::deck::lamps::{Feedback, Outputs};
use zenj::deck::listed::{listed, Listed};
use zenj::deck::map::{fields, map, SPAN};
use zenj::deck::memory::{Memory as _, Process as MemProcess};
use zenj::deck::offsets::{self, DeckChains, Offsets};
use zenj::deck::players::{self, Vtables, PLAYER, STATE};
use zenj::deck::probe::{changes, take};
use zenj::deck::reader::{self, Published, EXE};
use zenj::deck::rtti::class_of;
use zenj::deck::tree;
use zenj::deck::{Known, Snapshot, Tracks};
use zenj::events::{Events, Kind};
use zenj::follow::behind::quieten;
use zenj::follow::cfg::FollowCfg;
use zenj::follow::feed::{serve as serve_followers, Feed, Kits};
use zenj::follow::kit::Kit;
use zenj::follow::pulse::Followers;
use zenj::follow::run::Heard;
use zenj::follow::seek::PORT as FOLLOW_PORT;
use zenj::hands::{Hands, Holder};
use zenj::http::router;
use zenj::library::crates::crates_of;
use zenj::library::ranked::{file_ranked, Analyses};
use zenj::library::streams::{analyse_streams, found as found_streams, service_of};
use zenj::library::sync::{analyse, build, file_crates, Person};
use zenj::library::{spotify_crates, tags, Library};
use zenj::lights::decks::view;
use zenj::lights::feed::feed;
use zenj::lights::house::House;
use zenj::lights::planned::planned;
use zenj::lights::reactions::Reactions;
use zenj::lights::watch::watch_hands;
use zenj::link::{self, LinkView};
use zenj::live::Live;
use zenj::lyrics;
use zenj::lyrics::carry::carry_over;
use zenj::lyrics::gather::gather;
use zenj::lyrics::lrclib::Lrclib;
use zenj::lyrics::store::{Found, Lyrics};
use zenj::lyrics::taken::{taken, Take};
use zenj::midi::{ports, service, Map, Message, Out, Reading, Sink};
use zenj::mixer::Mixer;
use zenj::music::{Profile, TrackId};
use zenj::next::{self, Next, Source};
use zenj::ntp;
use zenj::oauth::{login, Account};
use zenj::page::api::router as page_routes;
use zenj::page::{Page, Parts};
use zenj::party::kept::Kept as SetKept;
use zenj::party::run::Party;
use zenj::party::shown::Shown;
use zenj::party::tv::Tv;
use zenj::presence;
use zenj::rekordbox::analyse as read_analysis;
use zenj::rekordbox::anlz::sections;
use zenj::rekordbox::binary::classes::classes;
use zenj::rekordbox::binary::explain::explain;
use zenj::rekordbox::binary::sign::sign_block;
use zenj::rekordbox::binary::{offsets_for, Pe};
use zenj::rekordbox::collection::Collection;
use zenj::rekordbox::control::{put_in, Rekordbox};
use zenj::rekordbox::hands_lock;
use zenj::rekordbox::installed::newest;
use zenj::rekordbox::mapping::{self, Mapping};
use zenj::rekordbox::masterdb::{contents, decrypt_to, Content};
use zenj::rekordbox::process::running;
use zenj::rekordbox::scenario::inventory::Inventory;
use zenj::rekordbox::scenario::keys::Keys as _;
use zenj::rekordbox::scenario::live_keys::{Kept, LiveKeys, Press};
use zenj::rekordbox::scenario::midi_hands::MidiHands;
use zenj::rekordbox::scenario::target::{self, Target};
use zenj::rekordbox::screen::drive::Icons;
use zenj::rekordbox::spotify_log::Refusals;
use zenj::rekordbox::study::{self, Streams};
use zenj::rgb;
use zenj::rgb::glow::Glow;
use zenj::rgb::keeper::light;
use zenj::rgb::rehearse::rehearse;
use zenj::room::air::{Air, Cast};
use zenj::room::capture::{self, Capture, Readers};
use zenj::room::tape::{self, Tape};
use zenj::room::{Analyser, Listener, Room, BLOCK};
use zenj::screens::catalogue::library as library_of;
use zenj::screens::picking::pick;
use zenj::screens::{Screens, Shared};
use zenj::spotify::api::Track;
use zenj::spotify::export::read_dir as read_export;
use zenj::spotify::{listing, ordered, recent};
use zenj::spotify::{Decks, Spotify, Watch};
use zenj::stereo::run::{say, Stereo};
use zenj::tidal::decks::Decks as TidalDecks;
use zenj::tidal::Tidal;
use zenj::tools::{screen, Dj};
use zenj::visual::picked::Picks;
use zenj::visual::playing::{follow, Playing};
use zenj::zen::Zen;

/// The offsets for each rekordbox release, shipped in the binary: the
/// release is held from the freeze (§4.2), and the binary with it.
const OFFSETS: &str = include_str!("../offsets/rekordbox.txt");
/// How long rekordbox is given to act on a probe's press before its objects
/// are read again.
const PROBE_SETTLE_MS: u64 = 400;
/// The bytes on a line of a section shown in hex: a build agent's log cuts
/// its lines at 500 characters.
const HEX_LINE: usize = 200;
const LOG_NAME: &str = "zenj.log";
/// Tracks taken from each person's taste.
const PER_PERSON: usize = 1500;

#[derive(Parser)]
struct Args {
    /// The machine's file, `zenj/zenj.yaml` for a command that needs one. The
    /// decks' machine names it; started with nothing said, as somebody who
    /// has downloaded it does, this is a follower.
    #[arg(long)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Sign in once as an account: spotify-<person> or tidal.
    Login { account: String },
    #[command(subcommand)]
    Library(LibraryCmd),
    /// Work the knowledge base's songs.yaml into its ranking and its cards
    /// (`ascent::place`); run from the repository's root.
    Ascent,
    #[command(subcommand)]
    Midi(MidiCmd),
    /// Send each virtual control on Enter, for rekordbox's MIDI LEARN.
    Learn,
    /// Join this machine's screens and lights to the ZenJ that has the decks,
    /// wherever in the house it is (`follow`): on the monitors `file` says, or
    /// the first.
    Follow {
        file: Option<PathBuf>,
        /// The screens alone, as the follower itself starts them; they end with
        /// it.
        #[arg(long, hide = true)]
        screens: bool,
    },
    /// This computer's own lights, each named, and lit `colour` (`ff8000`)
    /// until Enter is pressed; or taken through a made-up set (`show`).
    Rgb {
        colour: Option<String>,
        /// The lights' process, as ZenJ starts it.
        #[arg(long, hide = true)]
        keep: bool,
    },
    #[command(subcommand)]
    Offsets(OffsetsCmd),
    /// Listen to the Ableton Link session for `seconds`, saying each second
    /// its peers, tempo, transport and beat.
    Link {
        #[arg(default_value_t = 30)]
        seconds: u64,
    },
    /// Each tagged section of rekordbox analysis files: its code, lengths and
    /// first bytes.
    Anlz { files: Vec<PathBuf> },
    /// `zenj_screen`'s act, here: its arguments as JSON, e.g.
    /// `{"act":"read"}`; a picture is written to `screen.png` in the state
    /// folder.
    Screen { args: String },
    /// rekordbox's browser as its memory shows it — the open playlist, its
    /// rows, the selected row — and, with `press`, again after each of
    /// `times` presses of that control over MIDI: what a key does where.
    Browser {
        #[arg(long, value_delimiter = ',')]
        press: Vec<String>,
        #[arg(long, default_value_t = 1)]
        times: usize,
        /// Each tree item too: its name, its parent's, and its fields'
        /// bytes from +30 to +B0.
        #[arg(long)]
        tree: bool,
    },
    /// Each step by the browse keys alone, steered by rekordbox's memory: a
    /// key (`back`, `forward`, `up`, `down`), or a song loaded to a deck,
    /// `<deck>=<source>/<playlist>/<song>` — `2=Spotify/NYE 2027/Rihanna`.
    Browse { steps: Vec<String> },
    /// Every UPnP device on the network, and the house's stereo read with
    /// the volume plan the decks would make taking it now; nothing is moved.
    Stereo,
}

/// The deck reader's offsets, studied in rekordbox's executable and memory.
#[derive(Subcommand)]
enum OffsetsCmd {
    /// The code reaching each global of this release's chains, disassembled.
    Explain,
    /// This release's block with signatures of that code, for the offsets
    /// file: what finds the globals in the next release.
    Sign,
    /// The live objects along each chain, by class and field (rekordbox
    /// running).
    Map,
    /// Every global pointing at a live object whose class's name holds
    /// `pattern`, each laid out `depth` objects deep (rekordbox running).
    Find {
        pattern: String,
        #[arg(default_value_t = 1)]
        depth: usize,
    },
    /// What moves in the object at the global `global` (hex, from the
    /// module's base; `@<hex>` for an object's own address), through the
    /// field offsets `hops` (hex), and in the objects it points to `depth`
    /// deep, as `press` is sent `times` over MIDI — or, with no press, as
    /// `every` milliseconds pass `times` over, for a hand or a click on the
    /// screen to act between (rekordbox running): `offsets probe 05F38738
    /// 238 --press browser.down`.
    Probe {
        global: String,
        hops: Vec<String>,
        #[arg(long)]
        press: Option<String>,
        #[arg(long, default_value_t = 3)]
        times: usize,
        #[arg(long, default_value_t = 1)]
        depth: usize,
        #[arg(long, default_value_t = 5000)]
        every: u64,
    },
    /// Every C++ class of rekordbox's executable whose name holds
    /// `pattern`, with its vtables' RVAs and their offsets into an object.
    Classes { pattern: String },
    /// The live objects of each class whose name holds `pattern` (rekordbox
    /// running), at most `limit` a class, each laid out `depth` deep.
    Instances {
        pattern: String,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long, default_value_t = 0)]
        depth: usize,
    },
    /// Where rekordbox's heap holds `text`, UTF-8 or UTF-16, each with the
    /// object it lies in, and who points at the text.
    Text {
        text: String,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// The heap's places holding the `i32`s `values` (comma-separated, one
    /// after another), narrowed after each `every` milliseconds to those
    /// holding the next `then` — for a hand or a click on the screen to
    /// change between — and said with the objects they lie in.
    Narrow {
        #[arg(long)]
        values: String,
        #[arg(long)]
        then: Vec<String>,
        #[arg(long, default_value_t = 12000)]
        every: u64,
        #[arg(long, default_value_t = 20_000_000)]
        limit: usize,
    },
    /// The object at `address` (hex) laid out field by field, the objects it
    /// points to `depth` deep, with small integers shown too.
    Show {
        address: String,
        #[arg(long, default_value_t = 0)]
        depth: usize,
    },
    /// Who in rekordbox's heap points at `address` (hex), each with the
    /// object it lies in.
    Refs {
        address: String,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
}

#[derive(Subcommand)]
enum LibraryCmd {
    Sync,
    Analyse,
    /// The night's ranked songs filed in the library with rekordbox's
    /// analysis of each, named as the playlist open in rekordbox lists them
    /// (`library::ranked`); run from the repository's root. Spotify is not
    /// asked.
    Ranked,
    /// Ask Zen what it knows of each track not yet tagged.
    Tag,
    /// rekordbox's library rows whose title or artist holds `words`, as the
    /// analysis pass reads them, and what ZenJ's library has under each
    /// one's ISRC or service id.
    Rows {
        words: String,
    },
    /// What rekordbox measured of the Spotify track `id`, printed
    /// (`ascent::measured`), and its files' sections; with `section`, that
    /// one's bytes in hex.
    Measured {
        id: String,
        #[arg(long)]
        section: Option<String>,
    },
    /// Each ranked song's track found in `person`'s playlist `playlist` (its
    /// name) and its timed words in LRCLIB, and when it is sung written to
    /// the knowledge base's studied.json (`ascent::studied`); run from the
    /// repository's root.
    Lyrics {
        person: String,
        playlist: String,
    },
    /// `lyrics` for the songs `songs.yaml` gives a track by its id, each
    /// track read from `found`, a file of what `search` printed: Spotify is
    /// not asked.
    LyricsFound {
        found: PathBuf,
    },
    /// The timed words of the edits the ranked songs were before, as `was` —
    /// an earlier studied.json — has them, carried to the mixes they are now
    /// where the voice heard bears them out (`lyrics::carry`); run from the
    /// repository's root.
    LyricsCarried {
        was: PathBuf,
    },
    /// LRCLIB's entry `entry` taken as the words of the ranked song whose
    /// Spotify id is `id`, where a search does not find it as the song's own
    /// (`lyrics::taken`); run from the repository's root.
    LyricsTaken {
        id: String,
        entry: u64,
        /// How much later the song sings them than the entry says, in
        /// milliseconds.
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        shift_ms: i64,
        /// Its words alone, as its times are another recording's.
        #[arg(long, conflicts_with = "shift_ms")]
        untimed: bool,
    },
    /// The words in the file `words` taken, untimed, as those of the ranked
    /// song whose Spotify id is `id`, where LRCLIB has none; run from the
    /// repository's root.
    LyricsWords {
        id: String,
        words: PathBuf,
    },
    /// Every analysis this machine's rekordbox has of a ranked song, and the
    /// tempo the playlist open in it shows for each, written to the
    /// knowledge base's studied.json (`ascent::studied`); run from the
    /// repository's root.
    Studied,
    /// How far the voice rekordbox heard in each ranked song agrees with the
    /// song's timed words, and the songs they disagree on (`ascent::agree`);
    /// run from the repository's root.
    Voices,
    /// What the house's lights will do for each ranked song whose name has
    /// all of `words`, slice by slice (`lights::planned`); run from the
    /// repository's root.
    Lights {
        words: Vec<String>,
    },
    /// Each ranked song rekordbox's list did not show when it was last read
    /// (`studied`), and whether Spotify plays it where `person` is; run from
    /// the repository's root.
    Unlisted {
        person: String,
    },
    /// The tracks Spotify's search gives first for each of `words`, or, of a
    /// track id, whether it plays where `person` is; it stops at Spotify's
    /// first refusal, naming the words it had come to.
    Search {
        person: String,
        words: Vec<String>,
    },
    /// Every playlist of `person`'s, with every track in it, printed: from
    /// the API, then from their export the playlists the API did not give.
    Playlists {
        person: String,
    },
    /// The songs added to `person`'s playlists since `since` (a date such as
    /// 2026-12-05), and by whom, the playlist added to last first
    /// (`spotify::recent`).
    Recent {
        person: String,
        since: String,
    },
    /// `songs` added in order to `person`'s playlist `target` — its id, or
    /// the name of a new one — and the songs Spotify did not find
    /// (`spotify::ordered`).
    Build {
        person: String,
        target: String,
        songs: Vec<String>,
    },
    /// `person`'s playlist `playlist` (its id) made exactly `songs`, in
    /// order, replacing what it held, and the songs Spotify did not find
    /// (`spotify::ordered`).
    Refill {
        person: String,
        playlist: String,
        songs: Vec<String>,
    },
    /// `person`'s playlist `playlist` (its id) renamed `name`.
    Rename {
        person: String,
        playlist: String,
        name: String,
    },
}

#[derive(Subcommand)]
enum MidiCmd {
    Monitor,
    /// Make the virtual controller's port, list the ports MIDI 1.0
    /// applications such as rekordbox see, check what is sent comes out,
    /// and hold it until standard input closes.
    Port,
    /// Send one control into the virtual controller's port: a button
    /// pressed and released, or a knob set to `at` (0 to 1).
    Send {
        control: String,
        at: Option<f32>,
    },
}

fn logging(state: &Path) {
    let filter = || EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    let to_file = RotatingFileLog::new(state, LOG_NAME).map(|w| {
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(w)
            .with_filter(filter())
    });
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(io::stderr)
                .with_filter(filter()),
        )
        .with(to_file)
        .init();
    // A thread that panics is in the log with where, and not on standard
    // error alone, which nobody keeps.
    let printed = panic::take_hook();
    panic::set_hook(Box::new(move |p| {
        tracing::error!("a thread broke off: {p}");
        printed(p);
    }));
}

/// Standard error, for one that may outlive whoever reads it: what cannot be
/// written is let go.
struct Unread;

impl io::Write for Unread {
    fn write(&mut self, said: &[u8]) -> io::Result<usize> {
        let _ = io::stderr().write_all(said);
        Ok(said.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The lights' process: ZenJ again, with only the lights to see to.
fn keep_lights() {
    tracing_subscriber::fmt()
        .with_writer(|| Unread)
        .with_ansi(false)
        .without_time()
        .with_level(false)
        .with_target(false)
        .with_env_filter(EnvFilter::new("info"))
        .init();
    rgb::run::serve(io::BufReader::new(io::stdin()), rgb::run::find);
}

/// Logging to standard error alone.
fn to_stderr() {
    tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
}

fn main() -> anyhow::Result<()> {
    answer_if_asked(ZENJ, Opens::default);
    let args = Args::parse();

    let command = match (args.command, &args.config) {
        (None, None) => Some(Cmd::Follow {
            file: None,
            screens: false,
        }),
        (command, _) => command,
    };
    // A follower is any computer of the house, which has no file of ours.
    match command {
        Some(Cmd::Follow { file, screens }) => {
            to_stderr();
            return match screens {
                true => follow_screens(file.as_deref()),
                false => follow_master(file),
            };
        }
        Some(Cmd::Rgb { keep: true, .. }) => {
            keep_lights();
            return Ok(());
        }
        Some(Cmd::Rgb { colour, .. }) => {
            to_stderr();
            return match colour.as_deref() {
                Some("show") => Ok(rehearse()?),
                c => light_up(c),
            };
        }
        _ => {}
    }
    let file = args.config.unwrap_or_else(|| "zenj/zenj.yaml".into());
    let config = Config::load(&file).map_err(|e| anyhow!(e))?;
    std::fs::create_dir_all(&config.state).with_context(|| config.state.display().to_string())?;
    // The watchdog logs nothing of its own: the zenj it runs does. A
    // playlists listing, or one of what was added to them, runs beside the
    // night's zenj and leaves its log alone; a build or a rename says what
    // Spotify answers on standard error only, so a long build shows its
    // waits.
    match command {
        Some(Cmd::Ascent)
        | Some(Cmd::Library(LibraryCmd::Playlists { .. }))
        | Some(Cmd::Library(LibraryCmd::Recent { .. }))
        | Some(Cmd::Library(LibraryCmd::Lyrics { .. }))
        | Some(Cmd::Library(LibraryCmd::LyricsFound { .. }))
        | Some(Cmd::Library(LibraryCmd::LyricsCarried { .. }))
        | Some(Cmd::Library(LibraryCmd::LyricsTaken { .. }))
        | Some(Cmd::Library(LibraryCmd::LyricsWords { .. }))
        | Some(Cmd::Library(LibraryCmd::Unlisted { .. }))
        | Some(Cmd::Library(LibraryCmd::Voices))
        | Some(Cmd::Library(LibraryCmd::Lights { .. }))
        | Some(Cmd::Library(LibraryCmd::Search { .. }))
        | Some(Cmd::Library(LibraryCmd::Studied)) => {}
        Some(Cmd::Library(LibraryCmd::Build { .. }))
        | Some(Cmd::Library(LibraryCmd::Refill { .. }))
        | Some(Cmd::Library(LibraryCmd::Rename { .. })) => to_stderr(),
        _ => logging(&config.state),
    }
    match command {
        None => night(config),
        Some(Cmd::Follow { .. } | Cmd::Rgb { .. }) => {
            unreachable!("a command with no file of the machine's is carried out above")
        }
        Some(Cmd::Login { account }) => runtime()?.block_on(sign_in(&config, &account)),
        Some(Cmd::Library(LibraryCmd::Sync)) => runtime()?.block_on(sync(&config)),
        Some(Cmd::Library(LibraryCmd::Analyse)) => runtime()?.block_on(analyse_library(&config)),
        Some(Cmd::Library(LibraryCmd::Ranked)) => file_ranked_songs(&config),
        Some(Cmd::Library(LibraryCmd::Tag)) => runtime()?.block_on(tag(&config)),
        Some(Cmd::Library(LibraryCmd::Rows { words })) => library_rows(&config, &words),
        Some(Cmd::Library(LibraryCmd::Measured { id, section })) => {
            let (share, rows) = collected(&config)?;
            let analysed = Analysed::of(&share, &rows);
            let m = analysed.measured(&id).map_err(|e| anyhow!(e))?;
            println!("{}", m.written());
            // Its files too, each section by its code and length: `zenj anlz`
            // says them whole.
            let dat = analysed.file(&id).map_err(|e| anyhow!(e))?;
            for ext in ["DAT", "EXT", "2EX", "3EX"] {
                let path = dat.with_extension(ext);
                let Ok(bytes) = fs::read(&path) else {
                    continue;
                };
                let found = sections(&bytes).map_err(|e| anyhow!("{}: {e}", path.display()))?;
                let said: Vec<String> = found
                    .iter()
                    .map(|s| format!("{} {}", String::from_utf8_lossy(&s.fourcc), s.len))
                    .collect();
                println!("{}: {}", path.display(), said.join(", "));
                let wanted = found
                    .iter()
                    .filter(|s| section.as_deref().map(str::as_bytes) == Some(&s.fourcc[..]));
                for s in wanted {
                    for line in bytes[s.at..s.at + s.len].chunks(HEX_LINE) {
                        println!(
                            "{}",
                            line.iter().map(|b| format!("{b:02x}")).collect::<String>()
                        );
                    }
                }
            }
            Ok(())
        }
        Some(Cmd::Library(LibraryCmd::Lyrics { person, playlist })) => {
            runtime()?.block_on(find_lyrics(&config, &person, &playlist))
        }
        Some(Cmd::Library(LibraryCmd::LyricsFound { found })) => {
            runtime()?.block_on(find_lyrics_of(&config, &found))
        }
        Some(Cmd::Library(LibraryCmd::LyricsCarried { was })) => carry_lyrics(&config, &was),
        Some(Cmd::Library(LibraryCmd::LyricsTaken {
            id,
            entry,
            shift_ms,
            untimed,
        })) => {
            let how = match untimed {
                true => Take::Words,
                false => Take::Timed { shift_ms },
            };
            runtime()?.block_on(take_lyrics(&config, &id, entry, how))
        }
        Some(Cmd::Library(LibraryCmd::LyricsWords { id, words })) => {
            let words = fs::read_to_string(&words).with_context(|| words.display().to_string())?;
            keep_words(&config, &id, Found::Untimed { words })
        }
        Some(Cmd::Library(LibraryCmd::Studied)) => take_in_analyses(&config),
        Some(Cmd::Library(LibraryCmd::Voices)) => {
            let (_, _, all) = ranked_songs(&config)?;
            for line in agree::said(&all) {
                println!("{line}");
            }
            Ok(())
        }
        Some(Cmd::Library(LibraryCmd::Lights { words })) => {
            let (_, ranking, all) = ranked_songs(&config)?;
            for song in planned(&ranking, &all, &words) {
                println!("{song}\n");
            }
            Ok(())
        }
        Some(Cmd::Library(LibraryCmd::Unlisted { person })) => {
            runtime()?.block_on(unlisted(&config, &person))
        }
        Some(Cmd::Library(LibraryCmd::Search { person, words })) => {
            runtime()?.block_on(search(&config, &person, &words))
        }
        Some(Cmd::Library(LibraryCmd::Playlists { person })) => {
            runtime()?.block_on(playlists(&config, &person))
        }
        Some(Cmd::Library(LibraryCmd::Recent { person, since })) => {
            runtime()?.block_on(recently_added(&config, &person, &since))
        }
        Some(Cmd::Library(LibraryCmd::Build {
            person,
            target,
            songs,
        })) => runtime()?.block_on(build_playlist(&config, &person, &target, &songs, false)),
        Some(Cmd::Library(LibraryCmd::Refill {
            person,
            playlist,
            songs,
        })) => runtime()?.block_on(build_playlist(&config, &person, &playlist, &songs, true)),
        Some(Cmd::Library(LibraryCmd::Rename {
            person,
            playlist,
            name,
        })) => runtime()?.block_on(rename_playlist(&config, &person, &playlist, &name)),
        Some(Cmd::Ascent) => {
            println!(
                "{}",
                place::run(Path::new(&config.kb)).map_err(|e| anyhow!(e))?
            );
            Ok(())
        }
        Some(Cmd::Midi(MidiCmd::Monitor)) => monitor(),
        Some(Cmd::Midi(MidiCmd::Port)) => port(&config),
        Some(Cmd::Midi(MidiCmd::Send { control, at })) => send(&control, at),
        Some(Cmd::Learn) => learn(&config),
        Some(Cmd::Offsets(cmd)) => offsets_cmd(&config, cmd),
        Some(Cmd::Link { seconds }) => link_watch(seconds),
        Some(Cmd::Anlz { files }) => anlz_sections(&files),
        Some(Cmd::Screen { args }) => screen_act(&config, &args),
        Some(Cmd::Browser { press, times, tree }) => browser_watch(&config, &press, times, tree),
        Some(Cmd::Browse { steps }) => browse(&config, &steps),
        Some(Cmd::Stereo) => {
            let said = runtime()?.block_on(say(&config.stereo));
            println!("{}", said.map_err(|e| anyhow!(e))?);
            Ok(())
        }
    }
}

/// The browser's classes in rekordbox's executable `exe`: none when it
/// names no track list or rows.
fn browser_vtables(exe: &Pe) -> Option<BrowserVtables> {
    let vtable = |name: &str| {
        classes(exe, name)
            .into_iter()
            .find(|c| c.name == name && c.offset == 0)
            .map(|c| c.vtable)
    };
    Some(BrowserVtables {
        list: vtable(LIST)?,
        rows: vtable(ROWS)?,
        display: vtable(DISPLAY),
        tree: classes(exe, TREE_ITEMS)
            .into_iter()
            .filter(|c| c.offset == 0 && c.name.starts_with(TREE_SPACE))
            .map(|c| c.vtable)
            .collect(),
        players: vtable(PLAYER).map(|player| Vtables {
            player,
            state: vtable(STATE),
        }),
    })
}

/// One step of `zenj browse`.
enum BrowseStep {
    /// A key pressed alone, to leave the browser elsewhere.
    Key(Button),
    /// The song a target names loaded to a deck.
    Load { deck: u8, target: Target },
    /// Every playlist of a source read into the inventory.
    Survey(Source),
}

/// A step as written: `back`, `forward`, `up`, `down`, `play=<deck>` (play
/// or pause it), `press=<button>` (any button of the virtual controller by
/// its map name, `deck1.auto_loop`), `<deck>=<source>/<playlist>/<song>`
/// (`rekordbox::scenario::target`), or `survey=<source>`.
fn browse_step(s: &str) -> anyhow::Result<BrowseStep> {
    let key = |b| Ok(BrowseStep::Key(b));
    match s {
        "back" => return key(Button::BrowseBack),
        "forward" => return key(Button::BrowseForward),
        "up" => return key(Button::BrowseUp),
        "down" => return key(Button::BrowseDown),
        _ => {}
    }
    let (deck, target) = s.split_once('=').ok_or_else(|| {
        anyhow!("{s:?}: a key, play=<deck>, press=<button>, <deck>=<source>/<playlist>/<song> or survey=<source>")
    })?;
    if deck.trim() == "play" {
        return key(Button::Play(target.trim().parse().context("the deck")?));
    }
    if deck.trim() == "press" {
        return match target.trim().parse::<Control>().map_err(|e| anyhow!(e))? {
            Control::Button(b) => key(b),
            other => Err(anyhow!("{other} is a knob, not a button to press")),
        };
    }
    if deck.trim() == "survey" {
        return match target.trim().to_lowercase().as_str() {
            "spotify" => Ok(BrowseStep::Survey(Source::Spotify)),
            "tidal" => Ok(BrowseStep::Survey(Source::Tidal)),
            other => Err(anyhow!("{other:?}: spotify or tidal")),
        };
    }
    Ok(BrowseStep::Load {
        deck: deck.trim().parse().context("the deck")?,
        target: target::parse(target).map_err(|e| anyhow!(e))?,
    })
}

/// `zenj browse`: each step carried out by the browse keys alone, steered
/// by rekordbox's memory (`rekordbox::scenario::midi_hands`), and what
/// memory then shows — the place, the selected row, each deck's song —
/// said after it, with how long it took. What the keys read goes into the
/// inventory, kept after each step. Fails after all have run if any did.
fn browse(config: &Config, steps: &[String]) -> anyhow::Result<()> {
    let steps = steps
        .iter()
        .map(|s| browse_step(s))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let vt = browser_vtables(&executable(config)?)
        .ok_or_else(|| anyhow!("rekordbox's executable names no browser classes"))?;
    let _held =
        hands_lock::take(&config.state, "zenj browse", hands_lock::WAIT).map_err(|e| anyhow!(e))?;
    let map = Map::hands();
    let mut out = Out::open(&service::send_name(&map.port)).map_err(|e| anyhow!(e))?;
    let press: Press = Box::new(move |b| {
        let msgs = map
            .press(Control::Button(b))
            .ok_or_else(|| format!("{} is not in the map", Control::Button(b)))?;
        out.send(&msgs)
    });
    let path = config.inventory_path();
    let inventory = Arc::new(Mutex::new(Inventory::load(&path).map_err(|e| anyhow!(e))?));
    let chains = offsets_of(config)?.decks;
    let refusals = Refusals::of(&config.rekordbox.dir);
    let keys =
        LiveKeys::open(vt, chains, press, refusals, Kept::default()).map_err(|e| anyhow!(e))?;
    let mut hands = MidiHands::new(keys, inventory.clone());
    let mut failed = 0;
    for (i, step) in steps.iter().enumerate() {
        let started = Instant::now();
        let (what, done) = match step {
            BrowseStep::Key(b) => (
                Control::Button(*b).to_string(),
                hands.keys.press(*b).map_err(|e| e.to_string()),
            ),
            BrowseStep::Load { deck, target } => match hands.load_target(target, *deck) {
                Ok(r) => (
                    format!("{target} to deck {deck}: {} — {}", r.artist, r.title),
                    Ok(()),
                ),
                Err(e) => (format!("{target} to deck {deck}"), Err(e.to_string())),
            },
            BrowseStep::Survey(source) => match hands.survey(*source) {
                Ok(read) => (surveyed(*source, &read), Ok(())),
                Err(e) => (format!("{} surveyed", source.name()), Err(e.to_string())),
            },
        };
        let kept = inventory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .save(&path);
        kept.map_err(|e| anyhow!(e))?;
        hands.keys.wait(300);
        let secs = started.elapsed().as_secs_f32();
        match &done {
            Ok(()) => println!("{}. {what}: done in {secs:.1} s", i + 1),
            Err(e) => {
                failed += 1;
                println!("{}. {what}: FAILED in {secs:.1} s: {e}", i + 1)
            }
        }
        let l = hands.keys.look(true).map_err(|e| anyhow!(e))?;
        let row = l
            .list
            .as_ref()
            .and_then(|b| Some((b.selected?, b.selected_row()?)))
            .map_or("nothing selected".into(), |(n, r)| {
                format!("row {n} {} — {}", r.artist, r.title)
            });
        println!(
            "   at {:?}, {row}; deck 1 {}; deck 2 {}",
            l.place,
            l.said(1),
            l.said(2)
        );
    }
    match failed {
        0 => Ok(()),
        n => Err(anyhow!("{n} of {} steps failed", steps.len())),
    }
}

/// What the browse tree's items' classes are named with: its sources',
/// folders' and playlists', all rekordbox's own (`browse::`) — JUCE's base
/// class's vtable is in every freed item too.
const TREE_ITEMS: &str = "TreeViewItem";
const TREE_SPACE: &str = "browse::";

/// The browse tree, an item a line, each indented under its parent, its
/// fields said; `classes` names each item class's vtable.
fn tree_lines(process: &MemProcess, classes: &HashMap<u64, String>) -> Vec<String> {
    fn say(item: &tree::Item, depth: usize, classes: &HashMap<u64, String>, out: &mut Vec<String>) {
        let class = classes.get(&item.vtable).map_or("?", |c| c.as_str());
        out.push(format!(
            "{}{:?} {class} {:#x} uid {:#x} y {} h {} total {} flags {:#x} {:?}",
            "  ".repeat(depth),
            item.name,
            item.at,
            item.uid,
            item.y,
            item.height,
            item.total,
            item.flags,
            item.openness
        ));
        for c in &item.children {
            say(c, depth + 1, classes, out);
        }
    }
    let vtables: Vec<u64> = classes.keys().copied().collect();
    let objects = heap::of_classes(process, &vtables, 512).concat();
    let mut out = Vec::new();
    for root in tree::roots(process, &objects) {
        if let Some(item) = tree::item(process, root) {
            say(&item, 0, classes, &mut out);
        }
    }
    out
}

/// `zenj browser`: rekordbox's browser from its memory — found afresh each
/// time, as a playlist opened makes its objects anew — with every text its
/// display data holds, before and after each of `times` presses of each of
/// `press` in turn.
fn browser_watch(
    config: &Config,
    press: &[String],
    times: usize,
    tree: bool,
) -> anyhow::Result<()> {
    let process = MemProcess::open(EXE).map_err(|e| anyhow!(e.to_string()))?;
    let exe = executable(config)?;
    let objects = |name: &str| -> Vec<usize> {
        classes(&exe, name)
            .into_iter()
            .filter(|c| c.name == name && c.offset == 0)
            .flat_map(|c| heap::words(&process, (process.base() + c.vtable as usize) as u64, 512))
            .collect()
    };
    let tree_classes: HashMap<u64, String> = classes(&exe, TREE_ITEMS)
        .into_iter()
        .filter(|c| c.offset == 0 && c.name.starts_with(TREE_SPACE))
        .map(|c| ((process.base() + c.vtable as usize) as u64, c.name))
        .collect();
    let shown = RefCell::new(Vec::<String>::new());
    let say = |when: &str| {
        let lists = objects(LIST);
        let views = objects(ROWS);
        let displays = objects(DISPLAY);
        let line = match browser::find(&process, &lists, &views, &displays)
            .and_then(|f| browser::read(&process, &f))
        {
            Some(b) => {
                let sel = match (b.selected, b.selected_row()) {
                    (Some(i), Some(r)) => format!("row {i}: {} — {}", r.artist, r.title),
                    _ => "nothing selected".into(),
                };
                format!("{} ({} rows), {sel}", b.playlist, b.rows.len())
            }
            None => format!(
                "unread:\n  {}",
                browser::explain(&process, &lists, &views).join("\n  ")
            ),
        };
        println!("{when}: {line}");
        for d in displays {
            let texts: Vec<String> = display::texts(&process, d)
                .into_iter()
                .map(|(o, t)| format!("+{o:X} {t:?}"))
                .collect();
            println!("  display: {}", texts.join(" · "));
        }
        if !tree {
            return;
        }
        let lines = tree_lines(&process, &tree_classes);
        let old = shown.replace(lines.clone());
        for l in lines.iter().filter(|l| !old.contains(l)) {
            println!("  {l}");
        }
    };
    say("now");
    for p in press {
        for i in 1..=times {
            send(p, None)?;
            thread::sleep(Duration::from_millis(PROBE_SETTLE_MS));
            say(&format!("after {p} #{i}"));
        }
    }
    Ok(())
}

/// `zenj screen`: one of `zenj_screen`'s acts on this machine's rekordbox,
/// its text said and its picture written beside the state.
fn screen_act(config: &Config, args: &str) -> anyhow::Result<()> {
    let args: serde_json::Value = serde_json::from_str(args).context("the arguments' JSON")?;
    let answer = screen::act_holding(EXE, &config.state, &args).map_err(|e| anyhow!(e))?;
    println!("{}", answer.text);
    if let Some(png) = answer.png {
        let path = config.state.join("screen.png");
        fs::write(&path, png).with_context(|| path.display().to_string())?;
        println!("picture: {}", path.display());
    }
    Ok(())
}

/// `zenj anlz`: each section of each file, its first 48 bytes after the
/// tag's code and lengths in hex; and for a `.DAT`, the track's sound bar by
/// bar — each beat's bands' means and held mids, and what the entry point
/// takes it for: `.` silent, `F` full, `c` clean — and where it arrives.
fn anlz_sections(files: &[PathBuf]) -> anyhow::Result<()> {
    let mut out = io::stdout().lock();
    for path in files {
        let bytes = fs::read(path).with_context(|| path.display().to_string())?;
        writeln!(out, "{} ({} bytes)", path.display(), bytes.len())?;
        for s in sections(&bytes).map_err(|e| anyhow!("{}: {e}", path.display()))? {
            let body = &bytes[s.at + 12..(s.at + s.len).min(s.at + 60)];
            let hex: Vec<String> = body.iter().map(|b| format!("{b:02x}")).collect();
            writeln!(
                out,
                "  {} at {:#x}: header {}, length {}: {}",
                String::from_utf8_lossy(&s.fourcc),
                s.at,
                s.header,
                s.len,
                hex.join(" ")
            )?;
        }
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("DAT"))
        {
            continue;
        }
        let a = match read_analysis(path) {
            Ok(a) => a,
            Err(e) => {
                writeln!(out, "  no sound: {e}")?;
                continue;
            }
        };
        for (i, p) in a.phrases.iter().enumerate() {
            writeln!(
                out,
                "  phrase {i}: {:?} beats {}..{}",
                p.kind, p.start, p.end
            )?;
        }
        let s = &a.sound;
        for (bar, beats) in s.beats.chunks(4).enumerate() {
            let line: Vec<String> = beats
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let n = (bar * 4 + i) as u32;
                    let verdict = match () {
                        _ if s.silent(n) => '.',
                        _ if s.full(n) => 'F',
                        _ => 'c',
                    };
                    format!(
                        "{verdict} {:3} {:3} {:3} {:3}",
                        b.low, b.mid, b.high, b.held
                    )
                })
                .collect();
            writeln!(
                out,
                "  bar {:3} (beat {:4}): {}",
                bar + 1,
                bar * 4,
                line.join(" | ")
            )?;
        }
        writeln!(out, "  arrives at beat {:?}", s.arrives(0))?;
    }
    Ok(())
}

/// The executable of the newest rekordbox installed.
fn executable(config: &Config) -> anyhow::Result<Pe> {
    let path = newest(&config.rekordbox.programs, EXE).map_err(|e| anyhow!(e))?;
    let file = fs::read(&path).with_context(|| path.display().to_string())?;
    Pe::parse(&file).map_err(|e| anyhow!("{}: {e}", path.display()))
}

/// The deck reader's chains for the newest rekordbox installed.
fn offsets_of(config: &Config) -> anyhow::Result<Offsets> {
    let all = offsets::parse(OFFSETS).map_err(|e| anyhow!(e))?;
    offsets_for(&all, &executable(config)?).map_err(|e| anyhow!(e))
}

/// `zenj offsets …`: the code reaching each global explained, the block
/// signed, or the live objects mapped.
fn offsets_cmd(config: &Config, cmd: OffsetsCmd) -> anyhow::Result<()> {
    let off = offsets_of(config)?;
    let lines = match cmd {
        OffsetsCmd::Explain => explain(&off, &executable(config)?),
        OffsetsCmd::Sign => sign_block(&off, &executable(config)?)
            .map_err(|e| anyhow!(e))?
            .to_string()
            .lines()
            .map(str::to_string)
            .collect(),
        OffsetsCmd::Map => {
            let process = MemProcess::open(EXE).map_err(|e| anyhow!(e.to_string()))?;
            map(&process, &off)
        }
        OffsetsCmd::Classes { pattern } => classes(&executable(config)?, &pattern)
            .into_iter()
            .map(|c| format!("{} vtable {:08X} offset {:X}", c.name, c.vtable, c.offset))
            .collect(),
        OffsetsCmd::Instances {
            pattern,
            limit,
            depth,
        } => {
            let process = MemProcess::open(EXE).map_err(|e| anyhow!(e.to_string()))?;
            let mut lines = Vec::new();
            for c in classes(&executable(config)?, &pattern)
                .into_iter()
                .filter(|c| c.offset == 0)
            {
                let vt = process.base() as u64 + u64::from(c.vtable);
                let found = heap::words(&process, vt, limit);
                lines.push(format!(
                    "{} (vtable {vt:#x}): {} found",
                    c.name,
                    found.len()
                ));
                for o in found {
                    lines.push(format!("  object {o:#x}"));
                    fields(&process, o, depth, 2, &mut BTreeSet::new(), &mut lines);
                }
            }
            lines
        }
        OffsetsCmd::Text { text, limit } => {
            let process = MemProcess::open(EXE).map_err(|e| anyhow!(e.to_string()))?;
            let mut lines = Vec::new();
            for (at, enc) in heap::text(&process, &text, limit) {
                lines.push(format!("{at:#x} {enc:?} {}", owner_line(&process, at)));
                for r in heap::words(&process, at as u64, 5) {
                    lines.push(format!("  ← {r:#x} {}", owner_line(&process, r)));
                }
            }
            lines
        }
        OffsetsCmd::Narrow {
            values,
            then,
            every,
            limit,
        } => {
            let process = MemProcess::open(EXE).map_err(|e| anyhow!(e.to_string()))?;
            let parse = |s: &str| -> anyhow::Result<Vec<u8>> {
                let v = s
                    .split(',')
                    .map(|x| x.trim().parse::<i32>())
                    .collect::<Result<Vec<i32>, _>>()
                    .map_err(|e| anyhow!("{s}: {e}"))?;
                Ok(heap::i32s(&v))
            };
            let mut at = heap::places(&process, &parse(&values)?, limit);
            let mut lines = vec![format!("{values}: {} places", at.len())];
            for next in &then {
                eprintln!("narrow: {} places; next look in {every} ms", at.len());
                thread::sleep(Duration::from_millis(every));
                at = heap::narrow(&process, &at, &parse(next)?);
                lines.push(format!("then {next}: {} places", at.len()));
            }
            for a in at.iter().take(50) {
                lines.push(format!("{a:#x} {}", owner_line(&process, *a)));
            }
            lines
        }
        OffsetsCmd::Show { address, depth } => {
            let process = MemProcess::open(EXE).map_err(|e| anyhow!(e.to_string()))?;
            let at = usize::from_str_radix(address.trim_start_matches(['@', '0', 'x']), 16)
                .map_err(|e| anyhow!("{address} is no hex address: {e}"))?;
            let class = class_of(&process, at).unwrap_or_else(|| "-".into());
            let mut lines = vec![format!("{at:#x} {class}")];
            fields(&process, at, depth, 1, &mut BTreeSet::new(), &mut lines);
            lines.extend(small_ints(&process, at));
            lines
        }
        OffsetsCmd::Refs { address, limit } => {
            let process = MemProcess::open(EXE).map_err(|e| anyhow!(e.to_string()))?;
            let target = u64::from_str_radix(address.trim_start_matches("0x"), 16)
                .map_err(|e| anyhow!("{address} is no hex address: {e}"))?;
            heap::words(&process, target, limit)
                .into_iter()
                .map(|r| format!("{r:#x} {}", owner_line(&process, r)))
                .collect()
        }
        OffsetsCmd::Find { pattern, depth } => {
            let process = MemProcess::open(EXE).map_err(|e| anyhow!(e.to_string()))?;
            let pe = executable(config)?;
            let sections: Vec<(u32, usize, bool)> = pe
                .sections
                .iter()
                .map(|s| (s.rva, s.bytes.len(), s.executable))
                .collect();
            let mut lines = Vec::new();
            for f in find(&process, &data_areas(&sections), &pattern) {
                lines.push(format!(
                    "global {:08X} → {:#x} {}",
                    f.global, f.object, f.class
                ));
                let mut seen = BTreeSet::new();
                fields(&process, f.object, depth, 1, &mut seen, &mut lines);
            }
            lines
        }
        OffsetsCmd::Probe {
            global,
            hops,
            press,
            times,
            depth,
            every,
        } => {
            let process = MemProcess::open(EXE).map_err(|e| anyhow!(e.to_string()))?;
            let hex = |s: &str| {
                usize::from_str_radix(s.trim_start_matches("0x"), 16)
                    .map_err(|e| anyhow!("{s} is no hex offset: {e}"))
            };
            let mut obj = match global.strip_prefix('@') {
                Some(at) => hex(at)?,
                None => process
                    .read_u64(process.base() + hex(&global)?)
                    .map_err(|e| anyhow!(e.to_string()))? as usize,
            };
            for h in &hops {
                obj = process
                    .read_u64(obj + hex(h)?)
                    .map_err(|e| anyhow!(e.to_string()))? as usize;
            }
            let class = class_of(&process, obj).unwrap_or_else(|| "-".into());
            let mut series = vec![take(&process, obj, depth)];
            for i in 0..times {
                match &press {
                    Some(p) => {
                        send(p, None)?;
                        thread::sleep(Duration::from_millis(PROBE_SETTLE_MS));
                    }
                    None => {
                        eprintln!("probe: taken {}; next in {every} ms", i + 1);
                        thread::sleep(Duration::from_millis(every));
                    }
                }
                series.push(take(&process, obj, depth));
            }
            let how = match &press {
                Some(p) => format!("{p} sent {times} times"),
                None => format!("taken {} times, {every} ms apart", times + 1),
            };
            let mut lines = vec![format!(
                "{obj:#x} {class}: {} objects, {how}",
                series[0].objects.len()
            )];
            lines.extend(changes(&series));
            lines
        }
    };
    let mut out = io::stdout().lock();
    for l in lines {
        writeln!(out, "{l}")?;
    }
    Ok(())
}

/// The object at `at`'s 4-byte fields holding small integers (1 to 100,000),
/// which `fields` does not name: counts, indices, flags.
fn small_ints(mem: &MemProcess, at: usize) -> Vec<String> {
    let mut b = vec![0u8; SPAN];
    if mem.read_into(at, &mut b).is_err() {
        return Vec::new();
    }
    b.as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter_map(|(i, w)| {
            let v = i32::from_le_bytes(*w);
            (1..=100_000)
                .contains(&v)
                .then(|| format!("  +{:X} i32 {v}", i * 4))
        })
        .collect()
}

/// The object `at` lies in, as `in <class> +<offset> (object <start>)`.
fn owner_line(mem: &MemProcess, at: usize) -> String {
    match heap::owner(mem, at) {
        Some((start, class, off)) => format!("in {class} +{off:X} (object {start:#x})"),
        None => "in no object with a class".into(),
    }
}

/// `zenj link`: the Link session, said once a second.
fn link_watch(seconds: u64) -> anyhow::Result<()> {
    let view = Arc::new(ArcSwap::from_pointee(LinkView::default()));
    let stop = Arc::new(AtomicBool::new(false));
    link::listen(view.clone(), stop.clone()).map_err(|e| anyhow!(e))?;
    for _ in 0..seconds {
        thread::sleep(Duration::from_secs(1));
        let v = view.load();
        let beat = v
            .beat_at(link::host_micros())
            .map(|b| {
                format!(
                    "beat {b:.2} (bar {}, beat {})",
                    (b / 4.0).floor() as i64 + 1,
                    (b.rem_euclid(4.0)).floor() as i64 + 1
                )
            })
            .unwrap_or_else(|| "beat not measured yet".into());
        println!(
            "peers {} · {} · {} · {beat}",
            v.peers,
            v.bpm.map_or("no tempo".into(), |b| format!("{b:.2} BPM")),
            match v.playing {
                Some(true) => "playing",
                Some(false) => "stopped",
                None => "no transport",
            }
        );
    }
    stop.store(true, Ordering::Relaxed);
    Ok(())
}

/// This computer's lights named, and lit `colour` when one is given.
fn light_up(colour: Option<&str>) -> anyhow::Result<()> {
    let mut found = rgb::run::find();
    if found.is_empty() {
        println!("This computer has no lights ZenJ can drive.");
    }
    for d in &found {
        println!("{}", d.name());
    }
    let Some(colour) = colour else { return Ok(()) };
    let c = u32::from_str_radix(colour, 16).context("a colour is six hex digits: ff8000")?;
    let [_, r, g, b] = c.to_be_bytes();
    let glow = Glow {
        calm: true,
        lights: vec![[r, g, b]],
        header: None,
    };
    for d in &mut found {
        let began = Instant::now();
        let shown = d.show(&glow);
        println!("{}: {shown:?} in {:?}", d.name(), began.elapsed());
    }
    println!("Enter puts them back as they were.");
    io::stdin().read_line(&mut String::new())?;
    for d in &mut found {
        println!("{}: {:?}", d.name(), d.restore());
    }
    Ok(())
}

/// This computer joined to the ZenJ with the decks: its own lights from now
/// on, and its screens, run as a process of their own that is started again
/// whenever it ends — with the set, or by a fault of the picture's, which the
/// lights do not see.
fn follow_master(file: Option<PathBuf>) -> anyhow::Result<()> {
    eprintln!("ZenJ: joining the house. Close this window to leave.");
    let cfg = file.as_deref();
    let cfg = cfg.map_or_else(|| Ok(FollowCfg::default()), FollowCfg::load);
    let heard = Heard::default();
    let rt = runtime()?;
    rt.spawn(heard.clone().follow(FOLLOW_PORT));
    if let Some(behind) = cfg.map_err(|e| anyhow!(e))?.behind {
        if let Some(drive) = behind.drive.clone() {
            rt.spawn(quieten(drive, heard.snapshot.clone()));
        }
        behind.keep();
    }
    light(heard.snapshot.clone(), move || {
        Glow::clone(&heard.glow.load())
    });
    let exe = std::env::current_exe()?;
    loop {
        // Its input is held for as long as this runs: the screens end when it
        // closes.
        let mut screens = Program::new(&exe)
            .arg("follow")
            .args(&file)
            .arg("--screens")
            .stdin(Stdio::piped())
            .spawn()?;
        let ear = screens.stdin.take();
        let ended = screens.wait()?;
        drop(ear);
        tracing::info!("follow: the screens ended: {ended}");
        thread::sleep(Duration::from_secs(2));
    }
}

/// The scenes this machine draws with, the same as the master's: taken from it
/// once it is found.
async fn same_scenes(heard: &Heard, outputs: Vec<ScreenCfg>) -> (ScreensCfg, NaiveDateTime) {
    let http = reqwest::Client::new();
    let mut said = String::new();
    loop {
        let got = async {
            let at = heard.master.load().ok_or("the master is not found yet")?;
            let kit = Kit::here()?;
            kit.fetch(&http, at).await?;
            kit.screens(outputs.clone())
        };
        match got.await {
            Ok(got) => return got,
            Err::<_, String>(e) if e != said => {
                tracing::info!("follow: no scenes yet: {e}");
                said = e;
            }
            Err(_) => {}
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// The screens `file` says, fed by the ZenJ with the decks.
fn follow_screens(file: Option<&Path>) -> anyhow::Result<()> {
    let cfg = file.map_or_else(|| Ok(FollowCfg::default()), FollowCfg::load);
    let cfg = cfg.map_err(|e| anyhow!(e))?;
    // Whoever started this holds its input open.
    thread::spawn(|| {
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        exit(0);
    });
    let behind = cfg.behind.is_some();
    let heard = Heard::default();
    let rt = runtime()?;
    rt.spawn(heard.clone().follow(FOLLOW_PORT));
    let (screens, midnight) = rt.block_on(same_scenes(&heard, cfg.outputs));
    let midnight = local(midnight).map_err(|e| anyhow!(e))?;
    heard.wait(true, behind);
    stay_awake();
    // Closed with the set: another is started, which waits for the next one
    // and draws nothing until it.
    let until = heard.clone();
    thread::spawn(move || {
        until.wait(false, behind);
        tracing::info!("follow: the scenes are not to be up");
        exit(0);
    });
    // The room is the master's to hear: a follower's scenes are given no
    // sound but the decks'.
    let silent = screens.outputs.iter().map(|_| RingBuffer::new(1).1);
    let mut screens = Screens::new(
        screens.clone(),
        Shared {
            live: heard.live,
            snapshot: heard.snapshot,
            playing: heard.playing,
            mixer: heard.mixer,
            midnight,
            sample_rate: 48_000,
            stop: Arc::new(AtomicBool::new(false)),
        },
        silent.collect(),
    );
    if screens.scenes() == 0 {
        return Err(anyhow!("no scenes came from the master"));
    }
    EventLoop::new()?.run_app(&mut screens)?;
    Ok(())
}

/// Keep the display on while this process runs.
fn stay_awake() {
    #[cfg(windows)]
    // SAFETY: a plain call that sets this thread's own request.
    unsafe {
        SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED);
    }
}

fn runtime() -> anyhow::Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?)
}

fn account(config: &Config, name: &str) -> anyhow::Result<Account> {
    let provider = if name == Config::TIDAL_ACCOUNT {
        config.tidal.provider.clone()
    } else {
        config.spotify.provider.clone()
    };
    Account::open(provider, config.state.clone(), name).map_err(|e| anyhow!(e))
}

async fn sign_in(config: &Config, name: &str) -> anyhow::Result<()> {
    let provider = if name == Config::TIDAL_ACCOUNT {
        config.tidal.provider.clone()
    } else if config
        .names()
        .iter()
        .any(|p| Config::spotify_account(p) == name)
    {
        config.spotify.provider.clone()
    } else {
        return Err(anyhow!(
            "`{name}` is no account: tidal, or one of {}",
            config
                .names()
                .iter()
                .map(|p| Config::spotify_account(p))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    };
    login(&provider, &config.state, name)
        .await
        .map_err(|e| anyhow!(e))?;
    println!("Signed in as {name}.");
    Ok(())
}

/// rekordbox's `share` folder on this machine, and its library's rows.
fn collected(config: &Config) -> anyhow::Result<(PathBuf, Vec<Content>)> {
    let plain = config.state.join("master.plain.db");
    decrypt_to(&config.rekordbox.dir.join("master.db"), &plain).map_err(|e| anyhow!(e))?;
    let rows = contents(&plain).map_err(|e| anyhow!(e))?;
    Ok((config.rekordbox.dir.join("share"), rows))
}

/// The knowledge base's folder, its ranking, and what is studied of each of
/// its songs.
fn ranked_songs(config: &Config) -> anyhow::Result<(PathBuf, Ranking, Vec<Studied>)> {
    let dir = PathBuf::from(&config.kb);
    let ranking = Ranking::load(&dir, &config.kb).map_err(|e| anyhow!(e))?;
    let was = studied::load(&dir).map_err(|e| anyhow!(e))?;
    let songs = studied::ranked(&ranking, was);
    Ok((dir, ranking, songs))
}

/// `zenj library lyrics <person> <playlist>` (`lyrics::gather`).
async fn find_lyrics(config: &Config, person: &str, playlist: &str) -> anyhow::Result<()> {
    let spotify = Spotify::new(account(config, &Config::spotify_account(person))?);
    let list = spotify
        .playlists()
        .await
        .map_err(|e| anyhow!(e))?
        .into_iter()
        .find(|p| p.name == playlist)
        .ok_or_else(|| anyhow!("{person} has no playlist {playlist:?}"))?;
    let items = spotify.items(&list.id).await.map_err(|e| anyhow!(e))?;
    let tracks: Vec<_> = items.into_iter().filter_map(|i| i.track).collect();
    words_of(config, &tracks, playlist).await
}

/// `zenj library lyrics-found <found>`: the tracks of the file that
/// `songs.yaml` names, since a search gives other recordings of a song too.
async fn find_lyrics_of(config: &Config, found: &Path) -> anyhow::Result<()> {
    let wanted = songs::load(Path::new(&config.kb)).map_err(|e| anyhow!(e))?;
    let named: BTreeSet<&str> = wanted.iter().filter_map(|s| s.id.as_deref()).collect();
    let text = fs::read_to_string(found).with_context(|| found.display().to_string())?;
    let tracks: Vec<Track> = text
        .lines()
        .filter_map(Track::heard)
        .filter(|t| t.id.as_deref().is_some_and(|id| named.contains(id)))
        .collect();
    words_of(config, &tracks, &found.display().to_string()).await
}

/// Each ranked song given its track of `tracks`, which `source` holds, and
/// its words sought (`lyrics::gather`).
async fn words_of(config: &Config, tracks: &[Track], source: &str) -> anyhow::Result<()> {
    let (dir, ranking, mut all) = ranked_songs(config)?;
    let wanted = songs::load(&dir).map_err(|e| anyhow!(e))?;
    for song in identify(&mut all, &ranking, &wanted, tracks) {
        println!("{song}: not in {source}");
    }
    let lrclib = Lrclib::new().map_err(|e| anyhow!(e))?;
    let kept = config.state.join(lyrics::store::FILE);
    let failed = gather(&lrclib, &mut all, &kept, |line| println!("{line}"))
        .await
        .map_err(|e| anyhow!(e))?;
    studied::save(&dir, &all).map_err(|e| anyhow!(e))?;
    println!("{}", studied::said(&all));
    match failed.len() {
        0 => Ok(()),
        n => Err(anyhow!("{n} songs were not answered for: run it again")),
    }
}

/// `zenj library lyrics-carried <was>` (`lyrics::carry`).
fn carry_lyrics(config: &Config, was: &Path) -> anyhow::Result<()> {
    let (dir, _, mut all) = ranked_songs(config)?;
    let text = fs::read_to_string(was).with_context(|| was.display().to_string())?;
    let was: Vec<Studied> = serde_json::from_str(&text)?;
    let path = config.state.join(lyrics::store::FILE);
    let mut kept = Lyrics::load(&path).map_err(|e| anyhow!(e))?;
    for song in carry_over(&mut all, &was, &mut kept) {
        println!("{song}: words carried from another edit");
    }
    kept.save(&path).map_err(|e| anyhow!(e))?;
    studied::save(&dir, &all).map_err(|e| anyhow!(e))?;
    println!("{}", studied::said(&all));
    Ok(())
}

/// `zenj library lyrics-taken <id> <entry>` (`lyrics::taken`).
async fn take_lyrics(config: &Config, id: &str, entry: u64, how: Take) -> anyhow::Result<()> {
    let lrclib = Lrclib::new().map_err(|e| anyhow!(e))?;
    let entry = lrclib.entry(entry).await.map_err(|e| anyhow!(e))?;
    println!("{} – {}:", entry.artist_name, entry.track_name);
    keep_words(config, id, taken(&entry, how).map_err(|e| anyhow!(e))?)
}

/// `found` kept as the words of the ranked song whose Spotify id is `id`.
fn keep_words(config: &Config, id: &str, found: Found) -> anyhow::Result<()> {
    let (dir, _, mut all) = ranked_songs(config)?;
    let song = all
        .iter_mut()
        .find(|s| s.id.as_deref() == Some(id))
        .with_context(|| format!("no ranked song has the id {id}"))?;
    song.hear(&found);
    println!("{}: {:?}", song.song, song.words);
    let path = config.state.join(lyrics::store::FILE);
    let mut kept = Lyrics::load(&path).map_err(|e| anyhow!(e))?;
    kept.0.insert(id.to_string(), found);
    kept.save(&path).map_err(|e| anyhow!(e))?;
    studied::save(&dir, &all).map_err(|e| anyhow!(e))?;
    Ok(())
}

/// `zenj library unlisted <person>`: asked by id, a second apart, once for a
/// song however often it is ranked.
async fn unlisted(config: &Config, person: &str) -> anyhow::Result<()> {
    let spotify = Spotify::new(account(config, &Config::spotify_account(person))?);
    let (_, _, all) = ranked_songs(config)?;
    let mut asked: Vec<&str> = Vec::new();
    for s in all.iter().filter(|s| s.listed_bpm.is_none()) {
        if asked.contains(&s.song.as_str()) {
            continue;
        }
        asked.push(&s.song);
        let Some(id) = s.id.as_deref() else {
            println!("{}: no Spotify track known", s.song);
            continue;
        };
        let playable = spotify.playable(id).await.map_err(|e| anyhow!(e))?;
        println!("{}: {}", s.song, playable.said());
        sleep(Duration::from_secs(1)).await;
    }
    Ok(())
}

/// `zenj library search <person> <words>…`: a search every three seconds.
async fn search(config: &Config, person: &str, words: &[String]) -> anyhow::Result<()> {
    let spotify = Spotify::new(account(config, &Config::spotify_account(person))?);
    for w in words {
        if ordered::is_id(w) {
            let playable = spotify.playable(w).await.map_err(|e| anyhow!("{w}: {e}"))?;
            println!("{w}\t{}", playable.said());
        } else {
            let hits = spotify.hits(w).await.map_err(|e| anyhow!("{w}: {e}"))?;
            println!("# {w}");
            for t in hits {
                println!("{}", t.said());
            }
        }
        sleep(Duration::from_secs(3)).await;
    }
    Ok(())
}

/// `zenj library studied` (`ascent::studied::take_in`).
fn take_in_analyses(config: &Config) -> anyhow::Result<()> {
    let (dir, ranking, mut all) = ranked_songs(config)?;
    match open_rows(config)? {
        Some(open) => {
            let spotify = |l: &Listed| service_of(&l.row.path) == Some(Source::Spotify);
            if !open.iter().any(spotify) {
                return Err(anyhow!(
                    "the list open in rekordbox holds no Spotify track: open the night's playlist under Spotify"
                ));
            }
            for stray in take_rows(&mut all, &ranking, &open) {
                println!("{stray}: listed, and no ranked song");
            }
        }
        None => println!("no playlist is open in rekordbox: nothing read from its list"),
    }
    let (share, rows) = collected(config)?;
    let streams = Streams::load(&config.state.join(study::FILE)).map_err(|e| anyhow!(e))?;
    for e in take_in(&mut all, &Analysed::of(&share, &rows), &streams) {
        println!("{e}");
    }
    studied::save(&dir, &all).map_err(|e| anyhow!(e))?;
    for line in studied::unanalysed(&all) {
        println!("{line}");
    }
    println!("{}", studied::said(&all));
    Ok(())
}

/// `zenj library ranked` (`library::ranked`).
fn file_ranked_songs(config: &Config) -> anyhow::Result<()> {
    let (_, ranking, all) = ranked_songs(config)?;
    let rows = open_rows(config)?.ok_or_else(|| {
        anyhow!("open the night's playlist in rekordbox: its rows name the songs")
    })?;
    let mut lib = Library::load(&config.library_path()).map_err(|e| anyhow!(e))?;
    let share = config.rekordbox.dir.join("share");
    let streams = Streams::load(&config.state.join(study::FILE)).map_err(|e| anyhow!(e))?;
    let analyses = Analyses {
        share: &share,
        files: &found_streams(&share),
        streams: &streams,
    };
    let done = file_ranked(&mut lib, &all, &ranking, &rows, &analyses, &config.names());
    lib.save(&config.library_path()).map_err(|e| anyhow!(e))?;
    for line in done.waiting.iter().chain(&done.failed) {
        println!("{line}");
    }
    println!(
        "{} ranked songs filed, {} waiting, {} failed; {} of the library's {} tracks can be played",
        done.analysed,
        done.waiting.len(),
        done.failed.len(),
        lib.playable().len(),
        lib.tracks.len()
    );
    Ok(())
}

/// The rows of the playlist open in rekordbox with their tempos
/// (`deck::listed`); none when it is closed or shows none.
fn open_rows(config: &Config) -> anyhow::Result<Option<Vec<Listed>>> {
    let Ok(process) = MemProcess::open(EXE) else {
        return Ok(None);
    };
    let vtables = browser_vtables(&executable(config)?);
    let found = vtables.and_then(|vt| browser::search(&process, &vt));
    Ok(found.and_then(|f| listed(&process, &f)))
}

/// `zenj library playlists <person>`: every playlist of theirs with every
/// track in it, a line each (`spotify::listing::lines`).
async fn playlists(config: &Config, person: &str) -> anyhow::Result<()> {
    let spotify = Spotify::new(account(config, &Config::spotify_account(person))?);
    let mut lists = listing::read(&spotify).await.map_err(|e| anyhow!(e))?;
    let export = config
        .people
        .iter()
        .find(|p| p.name == person)
        .and_then(|p| p.export.clone())
        .filter(|d| d.is_dir());
    if let Some(dir) = export {
        let taste = read_export(&dir).map_err(|e| anyhow!(e))?;
        let more = listing::from_export(&taste, &lists);
        lists.extend(more);
    }
    let mut out = io::stdout().lock();
    for line in listing::lines(&lists) {
        writeln!(out, "{line}")?;
    }
    Ok(())
}

/// `zenj library recent <person> <since>`: the songs added to their playlists
/// since `since`, and by whom (`spotify::recent::lines`).
async fn recently_added(config: &Config, person: &str, since: &str) -> anyhow::Result<()> {
    let spotify = Spotify::new(account(config, &Config::spotify_account(person))?);
    let read = recent::read(&spotify).await.map_err(|e| anyhow!(e))?;
    let mut out = io::stdout().lock();
    for line in recent::lines(&read, since) {
        writeln!(out, "{line}")?;
    }
    Ok(())
}

/// `zenj library build <person> <target> <songs>…`: the songs added in order
/// to a playlist of theirs; `zenj library refill`, with `refill`, the
/// playlist made exactly them (`spotify::ordered`).
async fn build_playlist(
    config: &Config,
    person: &str,
    target: &str,
    songs: &[String],
    refill: bool,
) -> anyhow::Result<()> {
    let rows = ordered::parse(songs);
    let spotify = Spotify::new(account(config, &Config::spotify_account(person))?);
    let built = match refill {
        true => ordered::refill(&spotify, target, &rows).await,
        false => ordered::build(&spotify, target, &rows).await,
    }
    .map_err(|e| anyhow!(e))?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "playlist https://open.spotify.com/playlist/{} — {} of {} songs",
        built.playlist,
        built.placed,
        rows.len()
    )?;
    for song in &built.missing {
        writeln!(out, "not found\t{song}")?;
    }
    Ok(())
}

/// `zenj library rename <person> <playlist> <name>`.
async fn rename_playlist(
    config: &Config,
    person: &str,
    playlist: &str,
    name: &str,
) -> anyhow::Result<()> {
    let spotify = Spotify::new(account(config, &Config::spotify_account(person))?);
    spotify
        .rename(playlist, name)
        .await
        .map_err(|e| anyhow!(e))?;
    writeln!(io::stdout().lock(), "renamed {playlist} to {name}")?;
    Ok(())
}

/// `zenj library sync`: the library built from everyone's taste — matched on
/// TIDAL when ZenJ is signed in to it, Spotify's alone when not — and its
/// crates filed on the service rekordbox plays from.
async fn sync(config: &Config) -> anyhow::Result<()> {
    let tidal = account(config, Config::TIDAL_ACCOUNT)
        .ok()
        .map(|a| Tidal::new(a, &config.tidal.country));
    if tidal.is_none() {
        println!("Not signed in to TIDAL: the library is Spotify's alone.");
    }
    let people: Vec<Person> = config
        .people
        .iter()
        .map(|p| Person {
            name: p.name.clone(),
            export: p.export.clone().filter(|d| d.is_dir()),
            spotify: account(config, &Config::spotify_account(&p.name))
                .ok()
                .map(Spotify::new),
        })
        .collect();
    let mut lib = build(&people, tidal.as_ref(), PER_PERSON)
        .await
        .map_err(|e| anyhow!(e))?;
    // What was analysed before is kept: a sync does not undo an analysis.
    if let Ok(old) = Library::load(&config.library_path()) {
        lib.playlists = old.playlists.clone();
        for t in old.tracks.into_iter().filter(|t| t.anlz.is_some()) {
            if let Some(new) = lib.get_mut(&t.id) {
                let liked = new.liked.clone();
                *new = t;
                new.liked = liked;
            }
        }
    }
    if let Some(tidal) = &tidal {
        tidal_crates(&mut lib, tidal, &config.names()).await?;
    }
    if config.rekordbox.source == Source::Spotify {
        let spotify = people
            .iter()
            .find_map(|p| p.spotify.as_ref())
            .ok_or_else(|| anyhow!("the decks play from Spotify, and no one is signed in to it"))?;
        for (name, n) in spotify_crates::file(&lib, spotify, &config.names())
            .await
            .map_err(|e| anyhow!(e))?
        {
            println!("  {name}: {n} tracks");
        }
    }
    lib.save(&config.library_path()).map_err(|e| anyhow!(e))?;
    println!(
        "{} tracks, {} unmatched:",
        lib.tracks.len(),
        lib.unmatched.len()
    );
    for u in &lib.unmatched {
        println!("  {} — {}: {}", u.artist, u.title, u.why);
    }
    Ok(())
}

/// The crates and *NYE Next* on ZenJ's TIDAL.
async fn tidal_crates(lib: &mut Library, tidal: &Tidal, people: &[String]) -> anyhow::Result<()> {
    file_crates(lib, tidal, people)
        .await
        .map_err(|e| anyhow!(e))?;
    if !lib.playlists.contains_key(next::NAME) {
        let id = tidal
            .create_playlist(next::NAME, "Kept by ZenJ for New Year's Eve")
            .await
            .map_err(|e| anyhow!(e))?;
        lib.playlists.insert(next::NAME.to_string(), id);
    }
    Ok(())
}

/// `zenj library rows`: rekordbox's rows matching `words`, each field the
/// analysis pass matches on, and ZenJ's library track it would land on.
fn library_rows(config: &Config, words: &str) -> anyhow::Result<()> {
    let lib = Library::load(&config.library_path()).unwrap_or_default();
    let plain = config.state.join("master.plain.db");
    decrypt_to(&config.rekordbox.dir.join("master.db"), &plain).map_err(|e| anyhow!(e))?;
    let want = words.to_lowercase();
    for c in contents(&plain).map_err(|e| anyhow!(e))? {
        let hay = format!("{} {}", c.title, c.artist).to_lowercase();
        if !hay.contains(&want) {
            continue;
        }
        println!("row {}: {} — {}", c.id, c.artist, c.title);
        println!("  path: {}", c.folder_path);
        println!("  analysis: {}", c.anlz.as_deref().unwrap_or("(none)"));
        println!(
            "  bpm {} · key {} · isrc {} · tidal {} · spotify {}",
            c.bpm,
            c.key.as_deref().unwrap_or("-"),
            c.isrc.as_deref().unwrap_or("-"),
            c.tidal_id().as_deref().unwrap_or("-"),
            c.spotify_id().unwrap_or("-"),
        );
        let ours = lib.tracks.iter().find(|t| {
            (c.isrc.is_some() && t.isrc == c.isrc)
                || (c.spotify_id().is_some() && t.spotify_id.as_deref() == c.spotify_id())
        });
        match ours {
            Some(t) => println!(
                "  ZenJ's: {} (isrc {}, spotify {})",
                t.id,
                t.isrc.as_deref().unwrap_or("-"),
                t.spotify_id.as_deref().unwrap_or("-")
            ),
            None => println!("  ZenJ's: none by ISRC or Spotify id"),
        }
    }
    for t in lib.search(words) {
        println!(
            "ZenJ's library: {} — {} (id {}, isrc {}, spotify {})",
            t.artist_line(),
            t.title,
            t.id,
            t.isrc.as_deref().unwrap_or("-"),
            t.spotify_id.as_deref().unwrap_or("-")
        );
    }
    Ok(())
}

/// `zenj library analyse`: rekordbox's analysis landed on the library — by
/// its rows for files and TIDAL streams, by its analysis files for Spotify
/// streams, whose rows it keeps without a title it can be matched by.
async fn analyse_library(config: &Config) -> anyhow::Result<()> {
    let mut lib = Library::load(&config.library_path()).map_err(|e| anyhow!(e))?;
    let plain = config.state.join("master.plain.db");
    decrypt_to(&config.rekordbox.dir.join("master.db"), &plain).map_err(|e| anyhow!(e))?;
    let c = contents(&plain).map_err(|e| anyhow!(e))?;
    let share = config.rekordbox.dir.join("share");
    let names = config.names();
    let rows = analyse(&mut lib, &c, &share, &names);
    let spotify = names
        .iter()
        .find_map(|n| account(config, &Config::spotify_account(n)).ok())
        .map(Spotify::new);
    let streams = analyse_streams(&mut lib, &share, spotify.as_ref(), &names).await;
    lib.save(&config.library_path()).map_err(|e| anyhow!(e))?;
    println!(
        "{} analysed by rekordbox's rows, {} waiting, {} failed; {} Spotify streams analysed, {} \
         not placed, {} failed",
        rows.analysed,
        rows.waiting.len(),
        rows.failed.len(),
        streams.analysed,
        streams.waiting.len(),
        streams.failed.len()
    );
    for w in streams.waiting.iter().take(20) {
        println!("  stream not placed: {w}");
    }
    for f in rows.failed.iter().chain(&streams.failed) {
        println!("  failed: {f}");
    }
    Ok(())
}

async fn tag(config: &Config) -> anyhow::Result<()> {
    let mut lib = Library::load(&config.library_path()).map_err(|e| anyhow!(e))?;
    let zen = Zen::new(config.zen.clone(), Path::new(".")).map_err(|e| anyhow!(e))?;
    let untagged: Vec<TrackId> = lib
        .tracks
        .iter()
        .filter(|t| t.tags.is_empty())
        .map(|t| t.id.clone())
        .collect();
    let names = config.names();
    for batch in untagged.chunks(tags::BATCH) {
        let tracks: Vec<&Profile> = batch.iter().filter_map(|id| lib.get(id)).collect();
        let answer = zen
            .ask(tags::SYSTEM, &tags::prompt(&tracks))
            .await
            .map_err(|e| anyhow!(e))?;
        let known = tags::read(&answer, batch.len());
        for (i, (found, year)) in known {
            if let Some(t) = lib.get_mut(&batch[i]) {
                t.tags = found;
                t.year = t.year.or(year);
                t.crate_name = crates_of(t, &names).first().map(|c| c.to_string());
            }
        }
        lib.save(&config.library_path()).map_err(|e| anyhow!(e))?;
        println!("tagged {} of {}", batch.len(), untagged.len());
    }
    Ok(())
}

fn monitor() -> anyhow::Result<()> {
    let map = Map::flx4();
    println!(
        "MIDI inputs: {:?}",
        ports::input_names().map_err(|e| anyhow!(e))?
    );
    println!("Listening to {}; Ctrl+C to stop.", map.port);
    let (tx, mut rx) = RingBuffer::new(1024);
    let _conn = ports::observe(map, tx).map_err(|e| anyhow!(e))?;
    loop {
        while let Ok(t) = rx.pop() {
            let reading = match t.reading {
                Reading::At(v) => format!("{v:.4}"),
                Reading::Pressed => "pressed".into(),
                Reading::Released => "released".into(),
            };
            println!("{:<20} {reading}", t.control.to_string());
        }
        thread::sleep(Duration::from_millis(5));
    }
}

fn port(config: &Config) -> anyhow::Result<()> {
    let map = Map::hands();
    let held = service::port(&config.state, &map.port).map_err(|e| anyhow!(e))?;
    match held {
        Some(_) => println!("made the {} port", map.port),
        None => println!("the {} port stands already", map.port),
    }
    println!(
        "MIDI outputs: {:?}",
        ports::output_names().map_err(|e| anyhow!(e))?
    );
    println!(
        "MIDI inputs: {:?}",
        ports::input_names().map_err(|e| anyhow!(e))?
    );
    // What zenj sends arrives where rekordbox listens.
    let (tx, rx) = mpsc::channel();
    let listening = ports::listen(&map.port, tx).map_err(|e| anyhow!(e))?;
    let mut out = Out::open(&service::send_name(&map.port)).map_err(|e| anyhow!(e))?;
    let probe = Message::Control {
        channel: 15,
        control: 127,
        value: 64,
    };
    let sent = probe.encode();
    out.send(&[probe]).map_err(|e| anyhow!(e))?;
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(bytes) => println!("sent {sent:02X?}, heard {bytes:02X?} on {}", map.port),
        Err(_) => println!("sent {sent:02X?}, heard nothing on {} in 2 s", map.port),
    }
    // Its ports closed before the port is removed under them.
    drop((listening, out));
    println!("holding the {} port until standard input closes", map.port);
    io::stdout().flush()?;
    io::copy(&mut io::stdin().lock(), &mut io::sink())?;
    drop(held);
    println!("removed the {} port", map.port);
    Ok(())
}

fn send(control: &str, at: Option<f32>) -> anyhow::Result<()> {
    let map = Map::hands();
    let c: Control = control.parse().map_err(|e: String| anyhow!(e))?;
    let msgs = match (c, at) {
        (Control::Knob(k), Some(v)) => map.set(k, v.clamp(0.0, 1.0)),
        (Control::Knob(_), None) => return Err(anyhow!("{c} is a knob: say where, 0 to 1")),
        (Control::Button(_) | Control::Unnamed(..) | Control::Volume, _) => map.press(c),
    }
    .ok_or_else(|| anyhow!("{c} is not in the {} map", map.port))?;
    let mut out = Out::open(&service::send_name(&map.port)).map_err(|e| anyhow!(e))?;
    out.send(&msgs).map_err(|e| anyhow!(e))?;
    let bytes: Vec<String> = msgs
        .iter()
        .map(|m| format!("{:02X?}", m.encode()))
        .collect();
    println!("sent {c}: {}", bytes.join(" "));
    Ok(())
}

fn learn(config: &Config) -> anyhow::Result<()> {
    let map = Map::hands();
    // A running zenj holds the port already; otherwise it is made here.
    let _port = service::port(&config.state, &map.port)
        .map_err(|e| println!("The {} port is not made here: {e}", map.port))
        .ok();
    println!(
        "MIDI outputs: {:?}",
        ports::output_names().map_err(|e| anyhow!(e))?
    );
    let mut out = Out::open(&service::send_name(&map.port)).map_err(|e| anyhow!(e))?;
    println!(
        "In rekordbox: MIDI → the {} port → LEARN. For each control, choose its function, \
         then press Enter here to send it.",
        map.port
    );
    let stdin = io::stdin();
    let controls: Vec<Control> = map.controls().map(|(c, _)| *c).collect();
    for c in controls {
        print!("{c:<20} Enter to send… ");
        io::stdout().flush()?;
        let mut line = String::new();
        stdin.lock().read_line(&mut line)?;
        let msgs = match c {
            Control::Knob(k) => [0.0, 0.5, 1.0, 0.5]
                .iter()
                .flat_map(|v| map.set(k, *v).unwrap_or_default())
                .collect(),
            Control::Button(_) | Control::Unnamed(..) | Control::Volume => {
                map.press(c).unwrap_or_default()
            }
        };
        out.send(&msgs).map_err(|e| anyhow!(e))?;
        println!("sent");
    }
    Ok(())
}

/// The night.
fn night(config: Config) -> anyhow::Result<()> {
    let config = Arc::new(config);
    let stop = Arc::new(AtomicBool::new(false));
    let library = Library::load(&config.library_path()).unwrap_or_else(|e| {
        tracing::warn!(
            "no library yet ({e}): run `zenj library sync`, then `zenj library analyse`"
        );
        Library::default()
    });
    tracing::info!(
        tracks = library.tracks.len(),
        playable = library.playable().len(),
        "library read"
    );
    let events = Arc::new(Events::recorded_at(&config.record_path()).map_err(|e| anyhow!(e))?);

    // The tracks the decks can name: ZenJ's library, then rekordbox's whole
    // collection, its rows read on a thread of their own.
    let collection = Arc::new(Collection::new(&config.rekordbox.dir, &config.state));
    collection.keep_reading();
    let known = Arc::new(Known::new(library.clone(), collection));

    // The deck reader, which also says whether rekordbox runs.
    let snapshot = Arc::new(ArcSwap::from_pointee(Snapshot::blind("not read yet")));
    let browser: Arc<ArcSwap<Option<Browser>>> = Arc::new(ArcSwap::from_pointee(None));
    let rekordbox_running = Arc::new(AtomicBool::new(false));
    // The browser's classes, for its reader and the scenario's keys.
    let mut browser_vt = None;
    let off = offsets_of(&config)?;
    let chains = off.decks.clone();
    let shipped = offsets::parse(OFFSETS).map_err(|e| anyhow!(e))?;
    if !shipped.contains_key(&off.version) {
        // A release found by its code: its block, to be kept in the file.
        tracing::warn!(
            "rekordbox {} has no offsets of its own; found by the code of the last signed \
             release, to be added to offsets/rekordbox.txt:\n{off}",
            off.version
        );
    }
    // What rekordbox says of each deck on the ZenJ port, decoded by the
    // mapping file's own output columns.
    let feedback = Arc::new(Mutex::new(Feedback::new(
        Outputs::parse(mapping::SHIPPED).map_err(|e| anyhow!(e))?,
        config.rekordbox.decks,
    )));
    {
        let tracks: Arc<dyn Tracks + Send + Sync> = known.clone();
        let out = Published {
            snapshot: snapshot.clone(),
            running: rekordbox_running.clone(),
        };
        // Each deck's song, as rekordbox's players show it: the players
        // found by their class's vtable, named in the executable.
        let songs = Arc::new(ArcSwap::from_pointee(HashMap::new()));
        let exe = executable(&config)?;
        let vtable = |name: &str| {
            classes(&exe, name)
                .into_iter()
                .find(|c| c.name == name && c.offset == 0)
                .map(|c| c.vtable)
        };
        match browser_vtables(&exe) {
            Some(vt) => {
                browser_vt = Some(vt.clone());
                let (out, stop) = (browser.clone(), stop.clone());
                thread::Builder::new()
                    .name("zenj-browser".into())
                    .spawn(move || browser::run(vt, out, stop))?;
            }
            None => {
                events.push(
                    Kind::Fault,
                    format!(
                        "rekordbox's executable names no {LIST} or {ROWS}: the browser is unread"
                    ),
                );
            }
        }
        match vtable(PLAYER) {
            Some(player) => {
                let vt = Vtables {
                    player,
                    state: vtable(STATE),
                };
                let (songs, stop) = (songs.clone(), stop.clone());
                thread::Builder::new()
                    .name("zenj-players".into())
                    .spawn(move || players::run(vt, songs, stop))?;
            }
            None => {
                events.push(
                    Kind::Fault,
                    format!(
                        "rekordbox's executable names no {PLAYER}: the decks' songs are unread"
                    ),
                );
            }
        }
        let (stop, decks, lamps) = (stop.clone(), config.rekordbox.decks, feedback.clone());
        thread::Builder::new()
            .name("zenj-deck-reader".into())
            .spawn(move || reader::run(off, decks, tracks, lamps, songs, out, stop))?;
    }

    // The hands: the FLX4 observed, the virtual controller opened.
    let (touch_tx, touch_rx) = RingBuffer::new(1024);
    let flx4 = Map::flx4();
    let _observed = match ports::observe(flx4, touch_tx) {
        Ok(c) => Some(c),
        Err(e) => {
            events.push(Kind::Fault, format!("the FLX4 is not observed: {e}"));
            None
        }
    };
    let hands_map = Map::hands();
    // The virtual controller's port, made by zenj and held while it runs.
    let _port = match service::port(&config.state, &hands_map.port) {
        Ok(Some(p)) => {
            tracing::info!(port = %p.name, send = %p.send, "the virtual controller's port is made");
            Some(p)
        }
        Ok(None) => {
            tracing::info!(port = %hands_map.port, "the virtual controller's port stands already");
            None
        }
        Err(e) => {
            events.push(
                Kind::Fault,
                format!("the {} port is not made: {e}", hands_map.port),
            );
            None
        }
    };
    // rekordbox's lamps, back on the port zenj sends into.
    let _hearing = match ports::hear(&service::send_name(&hands_map.port), feedback.clone()) {
        Ok(c) => Some(c),
        Err(e) => {
            events.push(
                Kind::Fault,
                format!("rekordbox's word on its decks is not heard: {e}"),
            );
            None
        }
    };
    let out: Option<Box<dyn Sink>> = match Out::open(&service::send_name(&hands_map.port)) {
        Ok(o) => Some(Box::new(o)),
        Err(e) => {
            events.push(
                Kind::Fault,
                format!("the virtual controller is not open: {e}"),
            );
            None
        }
    };

    // The conductor, which also keeps the mixer as the hands leave it.
    let mixer = Arc::new(ArcSwap::from_pointee(Mixer::default()));
    let conductor_state = Arc::new(ArcSwap::from_pointee(ConductorState::default()));
    let (cmd_tx, cmd_rx) = mpsc::channel();
    {
        let c = Conductor {
            map: hands_map,
            out,
            touches: touch_rx,
            commands: cmd_rx,
            snapshot: snapshot.clone(),
            browser: browser.clone(),
            refusals: Refusals::of(&config.rekordbox.dir),
            state: conductor_state.clone(),
            events: events.clone(),
            hands: Hands::new(config.midi.combos.clone()),
            cooldown: Duration::from_secs(config.midi.cooldown_s),
            // At ~125 BPM a beat is 480 ms: the lead in beats is near enough
            // constant across the night's tempos.
            lead_beats: config.midi.lead_ms / 480.0,
            mixer: mixer.clone(),
        };
        let stop = stop.clone();
        thread::Builder::new()
            .name("zenj-conductor".into())
            .spawn(move || c.run(stop))?;
    }

    // The room: the FLX4's output for the room's levels and every screen.
    let landing = Arc::new(AtomicU32::new(0.5f32.to_bits()));
    let (room_tx, mut room_rx) = RingBuffer::new(1 << 16);
    let mut mono = vec![room_tx];
    let mut screen_pcm = Vec::new();
    for _ in &config.screens.outputs {
        let (tx, rx) = RingBuffer::new(1 << 15);
        mono.push(tx);
        screen_pcm.push(rx);
    }
    let (to_tape, master) = RingBuffer::new(tape::QUEUE);
    let (to_air, aired) = RingBuffer::new(tape::QUEUE);
    let stereo = vec![to_tape, to_air];
    let readers = Readers { mono, stereo };
    let master_rate = Arc::new(AtomicU32::new(0));
    let rate = capture::rate(&config.audio_device).unwrap_or(48_000);
    {
        let (device, events, stop) = (config.audio_device.clone(), events.clone(), stop.clone());
        let (mut missed, heard_at) = (false, master_rate.clone());
        let say = move |c: Result<&Capture, &str>| match c {
            Ok(c) => {
                heard_at.store(c.rate, Ordering::Relaxed);
                tracing::info!(device = %c.device, rate = c.rate, "room: capturing");
                if missed {
                    events.push(Kind::Moment, "the room is heard again".to_string());
                }
                missed = false;
            }
            Err(e) => {
                missed = true;
                events.push(Kind::Fault, format!("the room is not heard: {e}"));
            }
        };
        thread::Builder::new()
            .name("zenj-capture".into())
            .spawn(move || capture::keep(&device, readers, say, &stop))?;
    }
    // The set as put on for the whole house, as a `zenj` before this one
    // left it (§14.2).
    let kept = SetKept::load(&config.state.join(SET));
    let party_on = Arc::new(AtomicBool::new(kept.phase.has_the_house()));
    // The set recorded, for as long as the house is its.
    {
        let tape = Tape {
            dir: config.state.join(MIXES),
            on: party_on.clone(),
            rate: master_rate.clone(),
            events: events.clone(),
            heard: master,
        };
        let stop = stop.clone();
        thread::Builder::new()
            .name("zenj-tape".into())
            .spawn(move || tape.run(&stop))?;
    }
    // And heard live on the page.
    let air = Arc::new(Air::default());
    {
        let cast = Cast {
            air: air.clone(),
            on: party_on.clone(),
            rate: master_rate,
            heard: aired,
        };
        let stop = stop.clone();
        thread::Builder::new()
            .name("zenj-air".into())
            .spawn(move || cast.run(&stop))?;
    }
    // Live music's mood as the room hears it, for the house's lights to
    // follow when no deck is on air (`docs/house_lights.md` §6.9).
    let heard: Arc<Mutex<Option<Mood>>> = Arc::new(Mutex::new(None));
    {
        let (landing, stop, heard) = (landing.clone(), stop.clone(), heard.clone());
        thread::Builder::new()
            .name("zenj-room".into())
            .spawn(move || {
                let mut a = Analyser::new(rate);
                let mut room = Room::new();
                let mut listener = Listener::new(rate);
                let mut block = Vec::with_capacity(BLOCK);
                while !stop.load(Ordering::Relaxed) {
                    while let Ok(x) = room_rx.pop() {
                        block.push(x);
                        if block.len() == BLOCK {
                            let now = Instant::now();
                            let levels = a.levels(&block);
                            room.push(now, levels);
                            listener.push(now, levels);
                            landing.store(room.landing(now).to_bits(), Ordering::Relaxed);
                            *heard.lock().unwrap_or_else(|e| e.into_inner()) = listener.mood(now);
                            block.clear();
                        }
                    }
                    thread::sleep(Duration::from_millis(10));
                }
            })?;
    }

    // The tracks as the visual feed looks them up, and the mixer it reads.
    let (seen, mixing) = (known.clone(), mixer.clone());
    // The decks' tracks, looked up for the screens and the page.
    let playing = Arc::new(ArcSwap::from_pointee(Vec::new()));
    // The scenes Zen picked for the ranking's songs ahead of the night.
    let picks = Picks::load(Path::new(&config.kb), &config.kb).unwrap_or_else(|e| {
        events.push(Kind::Fault, format!("no song's scenes are picked: {e}"));
        Picks::default()
    });
    let picks = Arc::new(picks);
    {
        let (snapshot, playing, stop) = (snapshot.clone(), playing.clone(), stop.clone());
        let picks = picks.clone();
        thread::Builder::new()
            .name("zenj-visual".into())
            .spawn(move || follow(|| snapshot.load_full(), &seen, &picks, &playing, &stop))?;
    }
    // The brain, the tools and the cluster, on their runtime.
    let live = Arc::new(ArcSwap::from_pointee(Live::default()));
    let midnight = config.midnight().map_err(|e| anyhow!(e))?;
    {
        let (config, live, events, snapshot, playing, picks) = (
            config.clone(),
            live.clone(),
            events.clone(),
            snapshot.clone(),
            playing.clone(),
            picks.clone(),
        );
        thread::Builder::new()
            .name("zenj-runtime".into())
            .spawn(move || {
                let rt = match runtime() {
                    Ok(rt) => rt,
                    Err(e) => {
                        tracing::error!("zenj: no runtime: {e}");
                        return;
                    }
                };
                if let Err(e) = rt.block_on(serve(
                    config,
                    library,
                    known,
                    mixer,
                    live,
                    events,
                    snapshot,
                    playing,
                    picks,
                    conductor_state,
                    cmd_tx,
                    landing,
                    rekordbox_running,
                    heard,
                    browser,
                    browser_vt,
                    chains,
                    kept,
                    party_on,
                    air,
                )) {
                    tracing::error!("zenj: {e:#}");
                }
            })?;
    }

    // The screens own the main thread, as windows on Windows want.
    if config.screens.outputs.is_empty() {
        loop {
            thread::park();
        }
    }
    let event_loop = EventLoop::new()?;
    let mut screens = Screens::new(
        config.screens.clone(),
        Shared {
            live,
            snapshot,
            playing,
            mixer: mixing,
            midnight,
            sample_rate: rate,
            stop: stop.clone(),
        },
        screen_pcm,
    );
    if screens.scenes() == 0 {
        let (dir, list) = (&config.screens.presets, &config.screens.list);
        events.push(
            Kind::Fault,
            format!(
                "the screens have no scenes: {} names no preset in {}",
                list.display(),
                dir.display()
            ),
        );
    }

    event_loop.run_app(&mut screens)?;
    stop.store(true, Ordering::Relaxed);
    Ok(())
}

/// The file in ZenJ's data folder a set is kept in.
const SET: &str = "set.json";
/// The folder there the sets are recorded in.
const MIXES: &str = "mixes";

#[allow(clippy::too_many_arguments)]
async fn serve(
    config: Arc<Config>,
    library: Library,
    known: Arc<Known>,
    mixer: Arc<ArcSwap<Mixer>>,
    live: Arc<ArcSwap<Live>>,
    events: Arc<Events>,
    snapshot: Arc<ArcSwap<Snapshot>>,
    playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    picks: Arc<Picks>,
    conductor: Arc<ArcSwap<ConductorState>>,
    commands: mpsc::Sender<Command>,
    landing: Arc<AtomicU32>,
    rekordbox_running: Arc<AtomicBool>,
    heard: Arc<Mutex<Option<Mood>>>,
    browser: Arc<ArcSwap<Option<Browser>>>,
    browser_vt: Option<BrowserVtables>,
    chains: Vec<DeckChains>,
    kept: SetKept,
    party_on: Arc<AtomicBool>,
    air: Arc<Air>,
) -> anyhow::Result<()> {
    // What the DJ's hands do, for the house's lights: the decks and the
    // mixer watched every 10 ms, each change waiting for the lights to take
    // it over the bus (`docs/house_lights.md` §6.6).
    let reactions = Arc::new(Reactions::default());
    tokio::spawn(watch_hands(
        snapshot.clone(),
        mixer.clone(),
        known.clone(),
        reactions.clone(),
        config.midnight().map_err(|e| anyhow!(e))?,
    ));
    // What plays, as the house's lights and the decks' terminal ask for it
    // over the bus: the music's feed — the track on air as the decks know
    // it, or the room's music as it is heard — and the decks' view beside it.
    let music: Music = {
        let (snapshot, live, known) = (snapshot.clone(), live.clone(), known.clone());
        let mixer = mixer.clone();
        Arc::new(move || {
            let mood = heard.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let (read, mixer) = (snapshot.load(), mixer.load());
            let snap = mixer.led(&read);
            let zenj_next = live
                .load()
                .next
                .as_ref()
                .map(|n| format!("{} — {} (ZenJ's next)", n.artist, n.title));
            music_answer(
                &feed(&snap, &known, mood, now_ms()),
                &view(&snap, &known, &mixer, zenj_next),
            )
        })
    };
    let curve = Curve::of(config.night, &config.curve).map_err(|e| anyhow!(e))?;
    let end = config.end().map_err(|e| anyhow!(e))?;
    let hours = (curve.points()[0].0, end);
    let budget = Budget::new(
        config
            .people
            .iter()
            .map(|p| (p.name.clone(), p.share))
            .collect(),
        config.request_share,
    );
    let tidal_next_id = library.playlists.get(next::NAME).cloned();
    let mut night = Night::new(
        library,
        curve,
        budget,
        config.midnight().map_err(|e| anyhow!(e))?,
        end,
        config.ambience().map_err(|e| anyhow!(e))?,
    );
    night.walk(match Ranking::load(Path::new(&config.kb), &config.kb) {
        Ok(r) => Some(Arc::new(r)),
        Err(e) => {
            events.push(
                Kind::Fault,
                format!("the night's ranking is not read, the curve chooses: {e}"),
            );
            None
        }
    });
    let zen = match Zen::new(config.zen.clone(), Path::new(".")) {
        Ok(z) => Some(Arc::new(z)),
        Err(e) => {
            events.push(
                Kind::Fault,
                format!("Zen is not reachable, the shortlist chooses: {e}"),
            );
            None
        }
    };
    // The scenes of a song the ranking has not, asked of Zen as it is loaded.
    if let Some(zen) = zen.clone().filter(|_| !config.screens.outputs.is_empty()) {
        let (known, playing) = (known.clone(), playing.clone());
        let screens = config.screens.clone();
        tokio::spawn(async move {
            match spawn_blocking(move || library_of(&screens)).await {
                Ok(scenes) => pick(zen, known, picks, playing, scenes).await,
                Err(e) => tracing::warn!("screens: no scenes to pick from: {e}"),
            }
        });
    }
    // NYE Next, on the first person's Spotify and on ZenJ's TIDAL.
    let spotify_next = config
        .people
        .first()
        .map(|p| Config::spotify_account(&p.name))
        .ok_or_else(|| "no person is named".to_string())
        .and_then(|n| account(&config, &n).map_err(|e| e.to_string()))
        .map(|a| Decks::new(Spotify::new(a)))
        .map_err(|e| {
            events.push(
                Kind::Fault,
                format!("NYE Next is not kept on Spotify: not signed in: {e}"),
            )
        })
        .ok();
    let tidal_next = match (account(&config, Config::TIDAL_ACCOUNT), &tidal_next_id) {
        (Ok(a), Some(id)) => Some(TidalDecks::new(
            Arc::new(Tidal::new(a, &config.tidal.country)),
            id.clone(),
        )),
        (Err(e), _) => {
            events.push(
                Kind::Fault,
                format!("NYE Next is not kept on TIDAL: not signed in: {e}"),
            );
            None
        }
        (Ok(_), None) => {
            events.push(
                Kind::Fault,
                "NYE Next is not kept on TIDAL: the library has no such playlist; run `zenj library sync`",
            );
            None
        }
    };
    let nye_next = Arc::new(Next {
        spotify: spotify_next,
        tidal: tidal_next,
    });
    let (ask_tx, ask_rx) = tokio::sync::mpsc::channel::<Ask>(256);
    let inventory = Arc::new(Mutex::new(
        Inventory::load(&config.inventory_path()).map_err(|e| anyhow!(e))?,
    ));
    // The house's stereo: held for the decks while someone is connected to
    // the decks' terminal, asked over the bus.
    let stereo_said: Arc<ArcSwap<Option<String>>> = Arc::new(ArcSwap::from_pointee(None));
    // The countdown and the midnight drop go by the true time.
    ntp::keep();
    let party_commands = commands.clone();
    // Off, but for a set gone on with that had it on.
    let aloud = Arc::new(AtomicBool::new(kept.aloud && kept.phase.has_the_house()));
    let stereo = match Stereo::new(
        config.stereo.clone(),
        live.clone(),
        commands.clone(),
        stereo_said.clone(),
        party_on.clone(),
        aloud.clone(),
    ) {
        Ok(s) => {
            let s = Arc::new(s);
            tokio::spawn(s.clone().run());
            Some(s)
        }
        Err(e) => {
            events.push(Kind::Fault, format!("the stereo is not held: {e}"));
            None
        }
    };
    let has = conductor.clone();
    let sheets = Sheets::load(Path::new(&config.kb), &config.state).unwrap_or_else(|e| {
        events.push(
            Kind::Fault,
            format!("Zen plans no mix, the methods do: {e}"),
        );
        Sheets::default()
    });
    let mut brain = Brain {
        night,
        snapshot: snapshot.clone(),
        mixer: mixer.clone(),
        conductor,
        commands: commands.clone(),
        events: events.clone(),
        live: live.clone(),
        effects: Arc::new(World {
            zen,
            next: nye_next,
            exe: EXE.to_string(),
            source: Arc::new(ArcSwap::from_pointee(config.rekordbox.source)),
            browser: browser.clone(),
            keys: browser_vt,
            commands,
            inventory: inventory.clone(),
            inventory_path: config.inventory_path(),
            hands: config.state.clone(),
            chains,
            refusals: Refusals::of(&config.rekordbox.dir),
            found: Kept::default(),
            share: config.rekordbox.dir.join("share"),
            library: config.library_path(),
            people: config.names(),
            theirs: Arc::new(move || has.load().holder == Holder::Human),
            icons: Icons::default(),
        }),
        sheets: Arc::new(sheets),
        studying: Arc::new(Mutex::new(None)),
        browser,
        stocked: Arc::new(Mutex::new(None)),
        unlisted: Arc::default(),
        unready: Arc::default(),
        absent: Arc::default(),
        prepared: Arc::new(Mutex::new(None)),
        preparing: Arc::new(AtomicBool::new(false)),
        landing,
        rekordbox: rekordbox_running.clone(),
        known: known.clone(),
        service: Service::of(config.rekordbox.source),
        through: Arc::new(Mutex::new(None)),
        mixing: None,
        skipping: None,
        afresh: false,
    };
    // Another service than the library's own: its songs taken up at the start.
    if config.rekordbox.source != Source::Spotify {
        brain.serve(config.rekordbox.source, None);
    }
    tokio::spawn(brain.run(ask_rx));

    // rekordbox itself, opened and closed for the house: by Zen's tool, and
    // by the house's mode switch over the gateway's bus.
    // The ZenJ port's mapping: put in now if rekordbox is closed, and before
    // every open.
    let mapping = Mapping {
        csv: mapping::SHIPPED,
        folder: mapping::folder(&config.rekordbox.dir),
        port: Map::hands().port,
    };
    if !running(EXE) {
        put_in(&mapping, &events);
    }
    let rekordbox = Arc::new(Rekordbox::new(
        config.rekordbox.programs.clone(),
        EXE,
        live.clone(),
        events.clone(),
        rekordbox_running.clone(),
        Some(mapping),
    ));
    {
        let rekordbox = rekordbox.clone();
        tokio::spawn(async move { rekordbox.keep_open().await });
    }
    // The house's lights, as the page sees and switches them.
    let house = Arc::new(House::default());
    let tv = Arc::new(Tv::default());
    match fs::read_to_string(&config.zen.key_file) {
        Ok(key) => {
            let bus = Bus::at(&config.zen.gateway, &config.zen.host, key.trim());
            tokio::spawn(bus.serve(
                rekordbox.clone(),
                stereo.clone(),
                music,
                reactions,
                house.clone(),
                tv.clone(),
            ));
        }
        Err(e) => {
            events.push(
                Kind::Fault,
                format!(
                    "the house's asks of rekordbox are not answered: {}: {e}",
                    config.zen.key_file.display()
                ),
            );
        }
    }

    // Requests from the phones.
    let requests_owner = config
        .people
        .first()
        .map(|p| Config::spotify_account(&p.name));
    match requests_owner.and_then(|n| account(&config, &n).ok()) {
        Some(a) if !config.spotify.requests_playlist.is_empty() => {
            let spotify = Spotify::new(a);
            let mut watch = Watch::new(config.spotify_people());
            let (list, every, asks, events) = (
                config.spotify.requests_playlist.clone(),
                Duration::from_secs(config.spotify.poll_s),
                ask_tx.clone(),
                events.clone(),
            );
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(every);
                loop {
                    tick.tick().await;
                    let read = async {
                        let snap = spotify.snapshot(&list).await?;
                        if !watch.moved(&snap) {
                            return Ok(Vec::new());
                        }
                        let items = spotify.items(&list).await?;
                        Ok::<_, String>(watch.read(&snap, &items))
                    }
                    .await;
                    match read {
                        Ok(asked) => {
                            for a in asked {
                                let (reply, _) = tokio::sync::oneshot::channel();
                                let query = a
                                    .isrc
                                    .clone()
                                    .unwrap_or_else(|| format!("{} {}", a.artist, a.title));
                                let _ = asks
                                    .send(Ask::Request {
                                        query,
                                        by: a.by,
                                        note: String::new(),
                                        urgency: 0.5,
                                        now: false,
                                        reply,
                                    })
                                    .await;
                            }
                        }
                        Err(e) => {
                            events.push(Kind::Fault, format!("requests could not be read: {e}"));
                        }
                    }
                }
            });
        }
        _ => {
            events.push(
                Kind::Fault,
                "requests from the phones are not read: no Spotify sign-in or no requests playlist",
            );
        }
    }

    let screens_up = Arc::new(AtomicBool::new(!kept.closed));
    let shown = Shown::new(config.tv_scenes.clone(), screens_up.clone(), kept.flip);
    let party = Arc::new(Party {
        live: live.clone(),
        snapshot: snapshot.clone(),
        stereo: stereo.clone(),
        house: house.clone(),
        tv,
        rekordbox: rekordbox.clone(),
        asks: ask_tx.clone(),
        commands: party_commands,
        events: events.clone(),
        input: config.tv_input.clone(),
        hours,
        file: config.state.join(SET),
        on: party_on,
        aloud,
        screens: screens_up,
        shown: Arc::new(shown),
        kept: Mutex::new(kept),
        turn: AtomicU64::new(0),
    });
    tokio::spawn(party.clone().keep());
    let dj = Arc::new(Dj {
        live,
        stereo: stereo_said,
        party: party.clone(),
        house,
        events,
        asks: ask_tx,
        rekordbox,
        people: config
            .people
            .iter()
            .filter_map(|p| Some((p.email.clone()?.to_ascii_lowercase(), p.name.clone())))
            .collect(),
        store: Arc::new(SealedStore),
        inventory,
        hands: config.state.clone(),
    });
    // This machine's own lights.
    let house = dj.house.clone();
    light(snapshot.clone(), move || house.glow(now_ms()));
    // What the screens and lights of the house's other machines are drawn
    // from. A night with no followers is a night all the same.
    let fed = Feed {
        live: dj.live.clone(),
        snapshot: snapshot.clone(),
        mixer: mixer.clone(),
        playing: playing.clone(),
        house: dj.house.clone(),
        screens: party.screens.clone(),
        shown: party.shown.clone(),
        kits: Kits {
            screens: config.screens.clone(),
            midnight: config.midnight,
            packed: OnceCell::new(),
        },
        began: Instant::now(),
        followers: Followers::default(),
    };
    let events = dj.clone();
    tokio::spawn(async move {
        if let Err(e) = serve_followers(fed, FOLLOW_PORT).await {
            let said = format!("no other machine can follow: {e}");
            events.events.push(Kind::Fault, said);
        }
    });
    let parts = Parts {
        dj: dj.clone(),
        snapshot,
        mixer,
        playing,
        stereo,
        air,
        mixes: config.state.join(MIXES),
    };
    // A page that cannot open its files costs the page and never the night.
    let page = match Page::open(&config.page, &config.state.join("page"), parts) {
        Ok(page) => {
            let page = Arc::new(page);
            tokio::spawn(page.clone().tend());
            page_routes(page)
        }
        Err(e) => {
            dj.events
                .push(Kind::Fault, format!("the page is not served: {e}"));
            Router::new()
        }
    };
    let app = router(dj, page, config.trusted_gateways.clone().into());
    let listener = TcpListener::bind(&config.bind)
        .await
        .with_context(|| config.bind.clone())?;
    presence::join(&config, app.clone())?;
    tracing::info!(bind = %config.bind, "serving");
    eprintln!("{PROOF}");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Any button is pressed by its map name**: a loop on deck 1, its
    /// length doubled; a knob, or a name no control has, is refused.
    #[test]
    fn a_button_is_pressed_by_its_name() {
        let pressed = |s: &str| match browse_step(s) {
            Ok(BrowseStep::Key(b)) => Ok(b),
            Ok(_) => Err("not a key".to_string()),
            Err(e) => Err(e.to_string()),
        };
        assert_eq!(pressed("press=deck1.auto_loop"), Ok(Button::AutoLoop(1)));
        assert_eq!(
            pressed("press=deck1.loop_double"),
            Ok(Button::LoopDouble(1))
        );
        assert_eq!(pressed("play=2"), Ok(Button::Play(2)));
        assert!(pressed("press=deck1.fader").is_err());
        assert!(pressed("press=deck9.nothing").is_err());
    }
}
