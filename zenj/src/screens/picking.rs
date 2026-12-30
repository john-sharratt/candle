//! The scenes of a song nobody picked for ahead of the night, asked of Zen
//! while it waits on a deck (§8). Its mix is Zen's first work, so the scenes
//! are asked some seconds after it is loaded; and the screens wait for no
//! answer: they choose for themselves until one comes, and go on doing so when
//! none does.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;

use super::asking::Question;
use super::catalogue::Scene;
use crate::deck::Known;
use crate::music::TrackId;
use crate::visual::picked::{Picked, Picks};
use crate::visual::playing::Playing;
use crate::zen::Zen;

/// How often the decks are looked at.
const LOOK: Duration = Duration::from_secs(1);
/// How long after a song is loaded its scenes are asked.
const AFTER: Duration = Duration::from_secs(20);
/// How long they are waited for.
const WITHIN: Duration = Duration::from_secs(60);

/// The songs seen on the decks, and since when; each is due once.
#[derive(Debug, Default)]
struct Waiting(HashMap<TrackId, Option<Instant>>);

impl Waiting {
    /// The song of `on` to ask of at `now`: one with no scenes picked, some
    /// seconds on its deck.
    fn due(&mut self, on: &[Arc<Playing>], now: Instant) -> Option<Arc<Playing>> {
        self.0.retain(|id, _| on.iter().any(|p| p.track == *id));
        on.iter().filter(|p| p.picked.is_none()).find_map(|p| {
            let since = self.0.entry(p.track.clone()).or_insert(Some(now));
            let passed = since.is_some_and(|s| now.duration_since(s) >= AFTER);
            passed.then(|| {
                *since = None;
                p.clone()
            })
        })
    }
}

/// What `zen` picks for the song `q`; else why nothing.
pub async fn asked(zen: &Zen, q: &Question) -> Result<Picked, String> {
    let text = zen.scenes(q, WITHIN).await?;
    q.read(&text)
        .ok_or_else(|| "it picked none of those offered".to_string())
}

/// `held` with `picked` for `track`.
pub fn with(held: &[Arc<Playing>], track: &TrackId, picked: &Picked) -> Vec<Arc<Playing>> {
    let set = |p: &Arc<Playing>| match p.track == *track {
        true => Arc::new(Playing {
            picked: Some(picked.clone()),
            ..Playing::clone(p)
        }),
        false => p.clone(),
    };
    held.iter().map(set).collect()
}

/// Ask `zen` for the scenes, of `library`, of each song that comes to a deck
/// with none, for as long as ZenJ runs.
pub async fn pick(
    zen: Arc<Zen>,
    known: Arc<Known>,
    picks: Arc<Picks>,
    playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    library: Vec<Scene>,
) {
    let mut waiting = Waiting::default();
    loop {
        tokio::time::sleep(LOOK).await;
        let Some(p) = waiting.due(&playing.load(), Instant::now()) else {
            continue;
        };
        let Some(song) = known.profile(&p.track) else {
            continue;
        };
        let artists = song.artists.join(", ");
        let Some(q) = Question::of(&song, &artists, &p, &library, &picks.used()) else {
            continue;
        };
        match asked(&zen, &q).await {
            Ok(picked) => {
                tracing::info!(song = song.title, why = picked.why, "screens: Zen's scenes");
                playing.rcu(|held| with(held, &p.track, &picked));
                picks.put(p.track.clone(), picked);
            }
            Err(e) => {
                tracing::info!(
                    song = song.title,
                    "screens: they choose for themselves: {e}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    /// **A song with no scenes is asked of once**, twenty seconds after it is
    /// loaded; one with them is not; and one loaded again is.
    #[test]
    fn a_song_is_asked_of_once() {
        let a = Arc::new(Playing::of(club("a", 120.0, "8A", 1.0)));
        let picked = Picked {
            scenes: [].into(),
            black: true,
            why: String::new(),
        };
        let on = std::slice::from_ref(&a);
        let has = with(on, &a.track, &picked);
        assert_eq!(has[0].picked, Some(picked));
        let (mut w, t) = (Waiting::default(), Instant::now());
        let mut due = |on: &[Arc<Playing>], s| w.due(on, t + Duration::from_secs(s)).is_some();
        assert!(!due(on, 0) && !due(on, 19) && due(on, 20) && !due(on, 60));
        assert!(!due(&[], 61));
        assert!(!due(on, 62) && due(on, 82));
        assert!(!due(&has, 200));
    }
}
