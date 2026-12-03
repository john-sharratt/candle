//! What the brain has done beside its loop (§2): *NYE Next* stocked with the
//! next track through the services, and the browser made ready to load it
//! (`rekordbox::scenario::load`). Each says when it is done through the
//! callback it is given. The world's effects run on the runtime — the
//! services awaited, the scenario on the blocking pool — while a simulated
//! night's run at once, in its virtual time (`sim`).

use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arc_swap::ArcSwap;

use crate::deck::browser::Browser;
use crate::music::Profile;
use crate::next::{Next, Source};
use crate::rekordbox::scenario::eyes::Memory;
use crate::rekordbox::scenario::goal::Song;
use crate::rekordbox::scenario::load::ready_to_load;
use crate::rekordbox::scenario::runner::run;
use crate::rekordbox::scenario::screen_hands::ScreenHands;
use crate::rekordbox::screen::drive::ui::Screen;
use crate::rekordbox::screen::drive::Drive;

/// When *NYE Next* is stocked: each service's fault, none when all took it.
pub type Stocked = Box<dyn FnOnce(Vec<String>) + Send>;
/// When the browser is ready to load, or why it is not.
pub type Prepared = Box<dyn FnOnce(Result<(), String>) + Send>;

/// The brain's effects on the world.
pub trait Effects: Send + Sync {
    /// *NYE Next* holding `track` alone; `done` once the services answered —
    /// never, when no service keeps it.
    fn stock(&self, track: Profile, done: Stocked);
    /// rekordbox's browser made ready to load `song`; `done` with how it
    /// went.
    fn prepare(&self, song: Song, done: Prepared);
}

/// The world's effects: the services, and rekordbox's screen judged by its
/// memory.
pub struct World {
    pub next: Arc<Next>,
    /// rekordbox's process, whose screen the scenario works.
    pub exe: String,
    /// The service rekordbox's browser takes *NYE Next* from.
    pub source: Source,
    /// rekordbox's browser as its memory shows it.
    pub browser: Arc<ArcSwap<Option<Browser>>>,
}

impl Effects for World {
    fn stock(&self, track: Profile, done: Stocked) {
        if !self.next.kept() {
            return;
        }
        let next = self.next.clone();
        tokio::spawn(async move {
            done(next.stock(&track).await);
        });
    }

    fn prepare(&self, song: Song, done: Prepared) {
        let (exe, source) = (self.exe.clone(), self.source);
        let eyes = Memory {
            browser: self.browser.clone(),
        };
        tokio::task::spawn_blocking(move || {
            let mut screen = ScreenHands {
                drive: Drive::new(Screen::new(exe)),
            };
            let wait = |ms| thread::sleep(Duration::from_millis(ms));
            done(run(
                &ready_to_load(source, &song),
                &eyes,
                &mut [&mut screen],
                &wait,
            ));
        });
    }
}
