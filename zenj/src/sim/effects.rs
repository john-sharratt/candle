//! The brain's effects on the simulated rekordbox (§2): *NYE Next* stocked
//! in its browser at once, as the service would show it, and the load
//! scenario run against it by its own eyes and hands.

use std::sync::{Arc, Mutex};

use super::rekordbox::Rekordbox;
use super::scenario::{SimEyes, SimHands};
use crate::brain::effects::{Effects, Prepared, Stocked};
use crate::music::Profile;
use crate::next::{Source, NAME};
use crate::rekordbox::scenario::goal::Song;
use crate::rekordbox::scenario::load::ready_to_load;
use crate::rekordbox::scenario::runner::run;

/// The brain's effects, on the simulated rekordbox.
pub struct SimEffects(pub Arc<Mutex<Rekordbox>>);

impl Effects for SimEffects {
    fn stock(&self, track: Profile, done: Stocked) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .playlists
            .insert(NAME.into(), vec![track.id]);
        done(Vec::new());
    }

    fn prepare(&self, song: Song, done: Prepared) {
        let eyes = SimEyes(self.0.clone());
        let mut hands = SimHands(self.0.clone());
        done(run(
            &ready_to_load(Source::Spotify, &song),
            &eyes,
            &mut [&mut hands],
            &|_| {},
        ));
    }
}
