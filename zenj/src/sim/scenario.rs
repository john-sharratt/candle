//! The scenario's eyes and hands on the simulated rekordbox (§2): its
//! browser judged as rekordbox's memory is (`scenario::eyes::judge`), and
//! its states reached at once — a source chosen, a playlist opened, a row
//! selected — as rekordbox's screen and MIDI reach them in their time.

use std::sync::{Arc, Mutex, MutexGuard};

use super::rekordbox::Rekordbox;
use crate::library::matching::same_song;
use crate::rekordbox::scenario::eyes::{judge, Eyes};
use crate::rekordbox::scenario::goal::Goal;
use crate::rekordbox::scenario::hands::Hands;
use crate::rekordbox::screen::drive::Fault;

fn locked(rb: &Mutex<Rekordbox>) -> MutexGuard<'_, Rekordbox> {
    rb.lock().unwrap_or_else(|e| e.into_inner())
}

/// The simulated rekordbox, seen.
pub struct SimEyes(pub Arc<Mutex<Rekordbox>>);

impl Eyes for SimEyes {
    fn met(&self, goal: &Goal) -> Option<bool> {
        let rb = locked(&self.0);
        match goal {
            Goal::NoDialog => Some(!rb.dialog),
            Goal::Source(s) => Some(rb.source == *s),
            Goal::LinkOn => Some(rb.link),
            _ => judge(&rb.browser()?, goal),
        }
    }
}

/// The simulated rekordbox, worked.
pub struct SimHands(pub Arc<Mutex<Rekordbox>>);

impl Hands for SimHands {
    fn name(&self) -> &'static str {
        "the simulated rekordbox"
    }

    fn achieve(&mut self, goal: &Goal) -> Result<(), Fault> {
        let mut rb = locked(&self.0);
        match goal {
            Goal::NoDialog => {
                rb.dialog = false;
                Ok(())
            }
            Goal::Source(s) => {
                rb.source = *s;
                Ok(())
            }
            Goal::Holds { playlist, .. } => match rb.playlists.contains_key(playlist) {
                true => {
                    rb.open = Some(playlist.clone());
                    rb.selected = None;
                    Ok(())
                }
                false => Err(Fault::NotFound(format!(
                    "\"{playlist}\" in the browser's tree"
                ))),
            },
            Goal::Selected(song) => {
                let b = rb
                    .browser()
                    .ok_or_else(|| Fault::NotFound("an open playlist".into()))?;
                let i = b
                    .rows
                    .iter()
                    .position(|r| same_song(&r.title, &r.artist, &song.title, &song.artists))
                    .ok_or_else(|| {
                        Fault::NotFound(format!("the row \"{}\" in the open list", song.title))
                    })?;
                rb.selected = Some(i);
                Ok(())
            }
            Goal::LinkOn => {
                rb.link = true;
                Ok(())
            }
        }
    }
}
