//! The decks and the mixer watched for the lights (`docs/house_lights.md`
//! §6.6): every [`EVERY`] the deck reader's snapshot and the mixer as the
//! hands left it are read into what the lights see ([`seen`]), the
//! [`Reactor`] says what changed, and each reaction waits for the house's
//! lights to take it ([`Reactions`]).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use chrono::{DateTime, Local};
use tokio::time::{interval, MissedTickBehavior};

use super::midnight::Stroke;
use super::react::{loop_beats, DeckSeen, Reactor, Seen};
use super::reactions::Reactions;
use crate::clock;
use crate::control::{Band, Button, Knob};
use crate::deck::{Known, Snapshot};
use crate::mixer::Mixer;
use crate::music::feel::genre;
use crate::music::TrackId;

/// How often the decks are looked at: well inside a sixteenth at any tempo.
pub const EVERY: Duration = Duration::from_millis(10);

/// What a loaded track is to the lights.
#[derive(Debug, Clone, Default)]
pub struct TrackFacts {
    pub key: Option<String>,
    /// Its genre, as its map on air names it.
    pub genre: Option<String>,
    /// Its grid's tempo.
    pub grid_bpm: Option<f64>,
}

/// The decks and the mixer as the lights read them; `facts` names each
/// loaded track's key, genre and grid.
pub fn seen(snap: &Snapshot, mixer: &Mixer, facts: impl Fn(&TrackId) -> TrackFacts) -> Seen {
    let decks = snap
        .decks
        .iter()
        .map(|d| {
            let of = d.track.as_ref().map(&facts).unwrap_or_default();
            let knob = |k: Knob| mixer.knob(k).unwrap_or(k.rest());
            let grid = of.grid_bpm.unwrap_or(f64::from(d.bpm.max(1.0)));
            DeckSeen {
                number: d.number,
                playing: d.playing,
                air: mixer.air(d.number),
                low: knob(Knob::Eq(d.number, Band::Low)),
                filter: knob(Knob::Filter(d.number)),
                loop_beats: d.looping.map(|l| loop_beats(l.length_ms, grid)),
                loaded: d.loaded,
                key: of.key,
                genre: of.genre,
                cues_held: mixer
                    .held
                    .iter()
                    .filter(|b| matches!(b, Button::HotCue(n, _) if *n == d.number))
                    .count(),
                beat: d.beat,
                bpm: d.bpm,
            }
        })
        .collect();
    Seen {
        decks,
        on_air: snap.on_air().map(|d| d.number),
        blind: snap.blind.is_some(),
    }
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1_000.0)
}

/// Watch the decks for as long as `zenj` runs, putting every reaction in
/// `out`, and `midnight` when the night comes to it.
pub async fn watch_hands(
    snapshot: Arc<ArcSwap<Snapshot>>,
    mixer: Arc<ArcSwap<Mixer>>,
    known: Arc<Known>,
    out: Arc<Reactions>,
    midnight: DateTime<Local>,
) {
    let mut reactor = Reactor::default();
    let mut stroke = Stroke::default();
    // A track's facts read once, not on every look.
    let mut facts: HashMap<TrackId, TrackFacts> = HashMap::new();
    let mut tick = interval(EVERY);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tick.tick().await;
        let (read, mixer) = (snapshot.load(), mixer.load());
        let snap = mixer.led(&read);
        for d in &snap.decks {
            if let Some(id) = &d.track {
                facts.entry(id.clone()).or_insert_with(|| {
                    known
                        .profile(id)
                        .map_or_else(TrackFacts::default, |p| TrackFacts {
                            key: p.key.map(|k| k.to_string()),
                            genre: genre(&p).map(str::to_string),
                            grid_bpm: Some(f64::from(p.grid.bpm)),
                        })
                });
            }
        }
        let look = seen(&snap, &mixer, |id| {
            facts.get(id).cloned().unwrap_or_default()
        });
        let to_ms = (midnight - clock::now()).as_seconds_f64() * 1_000.0;
        let said = stroke.step(to_ms, now_ms());
        for r in reactor.step(look, now_ms()).into_iter().chain(said) {
            tracing::debug!(?r, "lights: a reaction");
            out.push(r);
        }
        if facts.len() > 256 {
            facts.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::{Deck, Looping};
    use crate::midi::{Reading, Touch};
    use std::time::Instant;

    fn deck(number: u8, playing: bool) -> Deck {
        Deck {
            number,
            loaded: true,
            song: None,
            track: Some(TrackId(format!("t{number}"))),
            bpm: 126.0,
            position_ms: 0.0,
            beat: Some(8.0),
            playing,
            looping: None,
            lamps: Lamps::default(),
        }
    }

    /// **The decks read as the lights see them**: the air through the
    /// faders, the low EQ and filter where the hands left them or at rest,
    /// a loop's length off the track's grid, the key, the hot cues held.
    #[test]
    fn the_decks_as_the_lights_see_them() {
        let mut one = deck(1, true);
        one.looping = Some(Looping {
            length_ms: 1_000.0,
            for_ms: 0.0,
        });
        let snap = Snapshot {
            decks: vec![one, deck(2, false)],
            master: Some(1),
            blind: None,
        };
        let mut m = Mixer::default();
        let touch = |c, r| Touch {
            control: c,
            reading: r,
            at: Instant::now(),
        };
        m.touch(&touch(Knob::Eq(1, Band::Low).into(), Reading::At(0.0)));
        m.touch(&touch(Knob::Crossfader.into(), Reading::At(0.0)));
        m.touch(&touch(Button::HotCue(1, 3).into(), Reading::Pressed));
        let s = seen(&snap, &m, |id| match id.0.as_str() {
            "t1" => TrackFacts {
                key: Some("8A".into()),
                genre: Some("trance".into()),
                grid_bpm: Some(120.0),
            },
            _ => TrackFacts::default(),
        });
        assert_eq!(s.on_air, Some(1));
        assert!(!s.blind);
        let (a, b) = (&s.decks[0], &s.decks[1]);
        assert_eq!((a.low, a.filter, a.air), (0.0, 0.5, 1.0));
        assert_eq!(b.air, 0.0, "the crossfader hard left");
        assert_eq!(a.loop_beats, Some(2.0), "a second at 120 on the grid");
        assert_eq!(a.key.as_deref(), Some("8A"));
        assert_eq!(a.genre.as_deref(), Some("trance"));
        assert_eq!((a.cues_held, b.cues_held), (1, 0));
        assert_eq!(b.loop_beats, None);
    }
}
