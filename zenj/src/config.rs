//! ZenJ's configuration: one file for the machine the decks are cabled to
//! (`zenj/zenj.yaml`, BlackWorld's). Paths in it are read from the
//! repository's root, where `zenj` is started.

use std::collections::BTreeMap;
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Local, NaiveDate, NaiveDateTime, TimeZone};
use serde::Deserialize;

use crate::brain::ambience::Ambience;
use crate::brain::curve::PointCfg;
use crate::hands::Combos;
use crate::next::Source;
use crate::oauth::Provider;
use crate::page::PageCfg;
use crate::party::shown::Hours;
use crate::stereo::run::StereoCfg;
use crate::zen::ZenCfg;

/// The gateway it joins, as the other members name one.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ClusterJoin {
    pub urls: String,
    pub name: String,
    pub group_key: PathBuf,
    pub host: String,
}

/// One person the night is for.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PersonCfg {
    /// The name ZenJ knows them by: `john`, `yen`.
    pub name: String,
    /// The email the gateway signs them in with: who may use ZenJ's tools.
    #[serde(default)]
    pub email: Option<String>,
    /// Their Spotify user id, which names who added a request.
    #[serde(default)]
    pub spotify_user: Option<String>,
    /// Their unpacked Spotify privacy export.
    #[serde(default)]
    pub export: Option<PathBuf>,
    /// Their share of the night's music, `0..=1`.
    pub share: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpotifyCfg {
    #[serde(flatten)]
    pub provider: Provider,
    /// The shared *ZenJ Requests* playlist the phones add to.
    pub requests_playlist: String,
    /// How often it is looked at, in seconds.
    #[serde(default = "default_poll")]
    pub poll_s: u64,
}

fn default_poll() -> u64 {
    5
}

#[derive(Debug, Clone, Deserialize)]
pub struct TidalCfg {
    #[serde(flatten)]
    pub provider: Provider,
    /// The catalogue's country: `AU`.
    pub country: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RekordboxCfg {
    pub decks: usize,
    /// `%APPDATA%/Pioneer/rekordbox`: `master.db` and `share/` are in it.
    pub dir: PathBuf,
    /// Where its installer puts releases, each in a folder of its own. The
    /// newest is opened for the house, and picks the reader's offsets
    /// (`rekordbox::installed`, `offsets/rekordbox.txt`).
    pub programs: PathBuf,
    /// The service the decks play from when ZenJ starts: `spotify` (the
    /// default) or `tidal`. ZenJ keeps the playlist on both.
    #[serde(default)]
    pub source: Source,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MidiCfg {
    /// How far ahead of the beat a move is sent, for the MIDI path.
    #[serde(default = "default_lead")]
    pub lead_ms: f64,
    /// How long after a person last touched the decks ZenJ has them back
    /// (`conductor::lent`), in seconds.
    pub cooldown_s: u64,
    #[serde(default)]
    pub combos: Combos,
}

fn default_lead() -> f64 {
    8.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScreenCfg {
    /// Which monitor, in the order Windows lists them.
    pub monitor: usize,
    /// Milliseconds the output shows a frame late (the TV's), which its
    /// scenes lead the beat by.
    #[serde(default)]
    pub latency_ms: f64,
    /// Whether it shares the monitor with the decks: rekordbox has its left
    /// half and the scenes its right. Not said, and they have the whole of it.
    #[serde(default)]
    pub beside_decks: bool,
    /// Whether it stays above every other program's window.
    #[serde(default)]
    pub on_top: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScreensCfg {
    /// The MilkDrop presets the scenes are drawn from.
    pub presets: PathBuf,
    /// The scenes' list, `zenj/kb/nye/scenes.tsv`: the presets fit to be
    /// shown, and what each looks like.
    pub list: PathBuf,
    /// The names of those that draw a thing one could name,
    /// `zenj/kb/nye/figures.txt`: the screens lean to them.
    pub figures: PathBuf,
    /// How each of the list moves to a beat, `zenj/kb/nye/dances.tsv`: one not
    /// in it is not shown.
    pub dances: PathBuf,
    /// The pictures some of them draw with, by name.
    pub textures: PathBuf,
    /// The scene shown while nothing plays, by its file's name; left out, the
    /// last one stays.
    #[serde(default)]
    pub idle: Option<String>,
    pub outputs: Vec<ScreenCfg>,
}

/// The afternoon before the doors, as the file writes it.
#[derive(Debug, Clone, Deserialize)]
pub struct AmbienceCfg {
    /// The doors, `2026-12-31T20:00:00`.
    pub until: NaiveDateTime,
    pub tags: Vec<String>,
    /// The channel level tracks come in at, `0..=1`.
    pub level: f32,
}

/// `t` on this machine's clock.
pub fn local(t: NaiveDateTime) -> Result<DateTime<Local>, String> {
    Local
        .from_local_datetime(&t)
        .earliest()
        .ok_or_else(|| format!("{t} does not exist here"))
}

/// What the file says.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// Where it listens: the address the gateway's route names as its
    /// upstream, and keep's guard reads.
    pub bind: String,
    pub trusted_gateways: Vec<IpAddr>,
    pub cluster: ClusterJoin,
    /// Its data folder: the library, tokens, the nights' records, its node.
    pub state: PathBuf,
    pub people: Vec<PersonCfg>,
    /// The requests' share of the night.
    pub request_share: f32,
    /// The night: the date it starts on.
    pub night: NaiveDate,
    /// When midnight is, `2027-01-01T00:00:00`.
    pub midnight: NaiveDateTime,
    /// When the set ends, `2027-01-01T03:00:00`: no track starts after it.
    pub end: NaiveDateTime,
    pub ambience: AmbienceCfg,
    pub curve: Vec<PointCfg>,
    /// The night's knowledge base, `zenj/kb/nye`: the ranking the party
    /// walks from the doors and the cards Zen picks over. The path is the
    /// repository's, which ZenJ is started from, and is how zend names its
    /// files.
    pub kb: String,
    pub spotify: SpotifyCfg,
    pub tidal: TidalCfg,
    pub rekordbox: RekordboxCfg,
    pub midi: MidiCfg,
    /// The output device the FLX4 plays the master through.
    pub audio_device: String,
    pub zen: ZenCfg,
    pub screens: ScreensCfg,
    /// The house's stereo the FLX4 plays through, and its volume plan.
    pub stereo: StereoCfg,
    /// The input of the house's television the second machine is on, `hdmi2`,
    /// which a set puts it on (§14.2); left out, no set touches it.
    #[serde(default)]
    pub tv_input: Option<String>,
    /// When the scenes are on that television, over the game behind them, by
    /// the night's clock (§8.1).
    #[serde(default)]
    pub tv_scenes: Vec<Hours>,
    /// The page (§14.1).
    pub page: PageCfg,
}

impl Config {
    pub fn load(path: &Path) -> Result<Config, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let c: Config =
            serde_yaml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let total: f32 = c.people.iter().map(|p| p.share).sum::<f32>() + c.request_share;
        if (total - 1.0).abs() > 0.01 {
            return Err(format!(
                "{}: the people's shares and the requests' add to {total:.2}, not 1",
                path.display()
            ));
        }
        Ok(c)
    }

    pub fn midnight(&self) -> Result<DateTime<Local>, String> {
        local(self.midnight)
    }

    pub fn end(&self) -> Result<DateTime<Local>, String> {
        local(self.end)
    }

    pub fn ambience(&self) -> Result<Ambience, String> {
        let a = &self.ambience;
        if !(0.0..=1.0).contains(&a.level) {
            return Err(format!("the ambience's level is 0 to 1, not {}", a.level));
        }
        Ok(Ambience {
            until: local(a.until)?,
            tags: a.tags.clone(),
            level: a.level,
        })
    }

    /// The emails that may use ZenJ's tools.
    pub fn emails(&self) -> Vec<String> {
        self.people
            .iter()
            .filter_map(|p| p.email.clone())
            .map(|e| e.to_ascii_lowercase())
            .collect()
    }

    /// Spotify user id → person.
    pub fn spotify_people(&self) -> BTreeMap<String, String> {
        self.people
            .iter()
            .filter_map(|p| Some((p.spotify_user.clone()?, p.name.clone())))
            .collect()
    }

    pub fn names(&self) -> Vec<String> {
        self.people.iter().map(|p| p.name.clone()).collect()
    }

    /// The token name of `person`'s Spotify account.
    pub fn spotify_account(person: &str) -> String {
        format!("spotify-{person}")
    }

    pub const TIDAL_ACCOUNT: &'static str = "tidal";

    pub fn library_path(&self) -> PathBuf {
        self.state.join("library.json")
    }

    /// What rekordbox's browser holds, as the MIDI hands read it
    /// (`rekordbox::scenario::inventory`).
    pub fn inventory_path(&self) -> PathBuf {
        self.state.join("inventory.json")
    }

    pub fn record_path(&self) -> PathBuf {
        self.state
            .join("nights")
            .join(format!("{}.jsonl", self.night))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stereo::plan::Plan;

    /// **BlackWorld's file reads**: its shares add up, midnight is the new
    /// year's, its offsets are the shipped ones.
    #[test]
    fn blackworlds_config_reads() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("zenj.yaml");
        let c = Config::load(&path).unwrap();
        assert_eq!(c.bind, "127.0.0.1:8097");
        assert_eq!(c.cluster.host, "blackworld");
        assert_eq!(c.names(), ["john", "yen"]);
        assert_eq!(c.emails(), ["johnathan.sharratt@gmail.com"]);
        assert_eq!(
            c.midnight().unwrap().format("%Y-%m-%d %H:%M").to_string(),
            "2027-01-01 00:00"
        );
        assert_eq!(
            c.end().unwrap().format("%Y-%m-%d %H:%M").to_string(),
            "2027-01-01 03:00"
        );
        let a = c.ambience().unwrap();
        assert_eq!(
            (a.until.format("%H:%M").to_string(), a.tags, a.level),
            ("20:00".to_string(), vec!["r&b".to_string()], 1.0)
        );
        assert!(
            c.rekordbox.programs.ends_with("Program Files/rekordbox"),
            "where releases are installed: {}",
            c.rekordbox.programs.display()
        );
        assert_eq!(
            c.spotify.provider.redirect,
            "http://127.0.0.1:43821/callback"
        );
        assert_eq!(
            c.record_path(),
            c.state.join("nights").join("2026-12-31.jsonl")
        );
        assert!(!c.midi.combos.zenj.is_empty() && !c.midi.combos.assist.is_empty());
        assert_eq!(c.tv_input.as_deref(), Some("hdmi2"));
        // The scene of rest is one the screens have.
        let idle = format!("/{}.milk\t", c.screens.idle.unwrap());
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        for list in [c.screens.list, c.screens.dances] {
            let text = fs::read_to_string(root.join(list)).unwrap();
            assert!(text.contains(&idle), "{idle}");
        }
        // The stereo's plan, taken by the decks at 20:00 on the night: −25
        // at the doors, −15 at midnight, −35 by two.
        let at = |h, m| {
            let day = if h >= 12 {
                c.night
            } else {
                c.night.succ_opt().unwrap()
            };
            Local
                .from_local_datetime(&day.and_hms_opt(h, m, 0).unwrap())
                .earliest()
                .unwrap()
        };
        let doors = at(20, 0);
        let plan = Plan::tonight(doors, &c.stereo.volume)
            .unwrap()
            .anchored(doors, c.stereo.start_db)
            .unwrap();
        let level = |h, m| plan.level(at(h, m)).db();
        assert_eq!(c.stereo.model, "VSX-935");
        assert_eq!(c.stereo.input().unwrap().1, "CD");
        assert_eq!(
            [level(20, 0), level(0, 0), level(1, 0), level(2, 0)],
            [-25.0, -15.0, -15.0, -35.0]
        );
    }

    #[test]
    fn shares_that_do_not_add_up_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let text = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("zenj.yaml"))
            .unwrap()
            .replace("request_share: 0.2", "request_share: 0.5");
        let path = dir.path().join("z.yaml");
        fs::write(&path, text).unwrap();
        assert!(Config::load(&path)
            .unwrap_err()
            .ends_with("add to 1.30, not 1"));
    }
}
