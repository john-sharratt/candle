//! The service the decks play from (§7.2), changed while the night runs: by
//! a person, or by the brain when Spotify gives no songs. The library as the
//! other service has it is read beside the brain (`Effects::serve`) and taken
//! up between two looks: a track on a deck stays as it is there, and the
//! next, chosen but not loaded, stands only if the other service has it.

use std::sync::{Arc, Mutex};

use tokio::sync::oneshot;

use super::effects::{Served, Serving};
use super::run::{locked, Brain, Loop};
use crate::events::Kind;
use crate::next::Source;

/// Who asked for a service, told that it is played from, or why it is not.
pub type Reply = oneshot::Sender<Result<String, String>>;
/// What came of asking for a service, and whom to tell.
pub type Came = (Result<Served, String>, Option<Reply>);

/// The service played from, and the change under way.
pub struct Service {
    pub source: Source,
    /// What came of the last asking, until the next look.
    pub came: Arc<Mutex<Option<Came>>>,
    /// Whether one is under way.
    pub asked: bool,
}

impl Service {
    pub fn of(source: Source) -> Service {
        Service {
            source,
            came: Arc::default(),
            asked: false,
        }
    }

    /// The service to turn to when this one gives nothing.
    pub fn other(&self) -> Source {
        match self.source {
            Source::Spotify => Source::Tidal,
            Source::Tidal => Source::Spotify,
        }
    }
}

impl Brain {
    /// `source` asked for, to play from; `reply` once it is taken up, or why
    /// it is not.
    pub fn serve(&mut self, source: Source, reply: Option<Reply>) {
        if self.service.asked {
            if let Some(r) = reply {
                let _ = r.send(Err(
                    "a change of service is under way: ask again in a moment".into(),
                ));
            }
            return;
        }
        self.service.asked = true;
        let came = self.service.came.clone();
        let done: Serving = Box::new(move |served| *locked(&came) = Some((served, reply)));
        self.effects.serve(source, done);
    }

    /// What came of the service asked for taken up, when it has come.
    pub fn take_up(&mut self, l: &mut Loop) {
        let Some((came, reply)) = locked(&self.service.came).take() else {
            return;
        };
        self.service.asked = false;
        let said = match came {
            Err(e) => {
                let line = format!(
                    "the decks still play from {}: {e}",
                    self.service.source.name()
                );
                self.events.push(Kind::Fault, line.clone());
                Err(line)
            }
            Ok(s) => {
                let line = format!(
                    "the decks play from {}: {} songs ready",
                    s.source.name(),
                    s.playable
                );
                self.swap(s);
                l.begin_again();
                self.events.push(Kind::Moment, line.clone());
                Ok(line)
            }
        };
        if let Some(r) = reply {
            let _ = r.send(said);
        }
    }

    fn swap(&mut self, s: Served) {
        let mut library = s.library;
        let snap = self.snapshot.load();
        for held in snap.decks.iter().filter_map(|d| d.track.as_ref()) {
            if let Some(p) = self.night.library.get(held) {
                library.put(p.clone());
            }
        }
        self.known.library.store(Arc::new(library.clone()));
        self.night.serve_from(library);
        self.service.source = s.source;
        locked(&self.unlisted).clear();
        locked(&self.unready).clear();
        locked(&self.absent).clear();
        *locked(&self.prepared) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The service turned to is the other one.**
    #[test]
    fn the_other_service_is_turned_to() {
        assert_eq!(Service::of(Source::Spotify).other(), Source::Tidal);
        assert_eq!(Service::of(Source::Tidal).other(), Source::Spotify);
    }
}
