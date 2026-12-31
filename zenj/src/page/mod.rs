//! ZenJ's page (§14.1): the night in a browser, served by `zenj` itself at
//! its root and reached at zenj.tokera.com, whose sign-in is the gateway's. What plays,
//! the decks, the house's lights over its floor, the visuals drawn in the
//! browser, and the songs people ask for.
//!
//! | Module | |
//! |---|---|
//! | [`people`] | who may do what, and `people.yaml` |
//! | [`asked`] | the songs asked for, and `requests.json` |
//! | [`votes`] | the votes on songs, and `votes.json` |
//! | [`kept`] | a file written whole |
//! | [`feed`] | the decks and the music, as the pages are drawn from them |
//! | [`api`] | the routes and who each is for |
//! | [`mixes`] | the sets recorded, to be taken away |
//! | [`set`] | the set started, skipped on, begun again and stopped |
//! | [`files`] | the pages, scripts and pictures themselves |
//!
//! **Anyone may load the page; nothing is told to somebody who has not
//! signed in and been let in by an admin.** Whoever has may look, and hear the mix live. A contributor asks for songs. An
//! admin works the set, the lights and the stereo's volume, votes on songs, takes the recordings away and says who comes in and who contributes,
//! and each of those is checked here, on every request.

pub mod api;
pub mod asked;
pub mod feed;
pub mod files;
pub mod kept;
mod mixes;
pub mod people;
mod set;
#[cfg(test)]
mod shown_tests;
pub mod votes;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use arc_swap::ArcSwap;
use chrono::Local;
use serde::Deserialize;
use web::auth::role::NamedPrincipal;

use crate::deck::Snapshot;
use crate::mixer::Mixer;
use crate::room::air::Air;
use crate::stereo::run::Stereo;
use crate::tools::Dj;
use crate::visual::playing::Playing;
use asked::Requests;
use people::People;
use votes::KeptVotes;

/// Where the page is, and all it asks ZenJ for, as the gateway is told. The
/// gateway serves the site switcher and the estate's marks itself.
pub const PAGE_PATH: &str = "/";
pub const PAGE_FILES: &str = "/files/:name";
pub const PAGE_API: &str = "/api/*rest";

/// How often the deck on air is looked at for a request it plays.
const LOOK: Duration = Duration::from_secs(2);

/// The page, as the config writes it.
#[derive(Debug, Clone, Deserialize)]
pub struct PageCfg {
    /// Its admins, each by `email`, `email_sha256` or `sub`.
    pub admins: Vec<NamedPrincipal>,
}

/// What the page shows and works.
pub struct Page {
    pub dj: Arc<Dj>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    pub stereo: Option<Arc<Stereo>>,
    pub air: Arc<Air>,
    /// The folder the sets are recorded in.
    pub mixes: PathBuf,
    people: Mutex<People>,
    requests: Mutex<Requests>,
    votes: Mutex<KeptVotes>,
}

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The night's parts the page reads.
pub struct Parts {
    pub dj: Arc<Dj>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    pub stereo: Option<Arc<Stereo>>,
    pub air: Arc<Air>,
    pub mixes: PathBuf,
}

impl Page {
    /// The page over `parts`, its people and requests kept in `folder`.
    pub fn open(cfg: &PageCfg, folder: &Path, parts: Parts) -> Result<Page, String> {
        let people = People::open(folder.join("people.yaml"), cfg.admins.clone())?;
        let requests = Requests::open(folder.join("requests.json"))?;
        let votes = KeptVotes::open(folder.join("votes.json"))?;
        Ok(Page {
            dj: parts.dj,
            snapshot: parts.snapshot,
            mixer: parts.mixer,
            playing: parts.playing,
            stereo: parts.stereo,
            air: parts.air,
            mixes: parts.mixes,
            people: Mutex::new(people),
            requests: Mutex::new(requests),
            votes: Mutex::new(votes),
        })
    }

    /// Tell the brain the votes and ask it again for the songs still waiting
    /// from before `zenj` started, then mark each request as it plays, until
    /// the process ends.
    pub async fn tend(self: Arc<Self>) {
        let votes = held(&self.votes).all().clone();
        self.tell_votes(votes).await;
        let waiting = held(&self.requests).waiting(Local::now());
        for r in waiting {
            self.place(&r.track, &r.by, "").await;
        }
        loop {
            tokio::time::sleep(LOOK).await;
            let snap = self.snapshot.load();
            let air = self
                .mixer
                .load()
                .led(&snap)
                .on_air()
                .and_then(|d| d.track.clone());
            let Some(track) = air else { continue };
            if let Err(e) = held(&self.requests).on_air(track.as_str(), Local::now()) {
                tracing::warn!("page: the requests are not kept: {e}");
            }
        }
    }
}
