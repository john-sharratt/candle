//! The lights' own process, `zenj-lights`: this program again, fed on its
//! input what the lights are to show ([`super::run::serve`]). **It outlives
//! whoever feeds it by as long as it takes to put the lights back**, so they
//! are as they were however ZenJ ends — closed, killed, or fallen over.
//!
//! It runs from a copy with a name of its own: keep finds ZenJ by its file's
//! name, and must neither take this for it nor find the file held when it
//! replaces it.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;

use super::glow::Glow;
use super::run::EVERY;
use crate::deck::Snapshot;
use crate::screens::idle::Rest;

const NAME: &str = "zenj-lights.exe";
/// How long one that could not be begun, or ended, is left before another.
const AGAIN: Duration = Duration::from_secs(5);

fn copied() -> Result<PathBuf, String> {
    let home = std::env::var_os("LOCALAPPDATA").ok_or("no folder to run the lights from")?;
    let dir = Path::new(&home).join("ZenJ");
    let to = dir.join(NAME);
    let us = std::env::current_exe().map_err(|e| e.to_string())?;
    fs::create_dir_all(&dir)
        .and_then(|()| fs::copy(us, &to))
        .map_err(|e| format!("{}: {e}", to.display()))?;
    Ok(to)
}

/// The process begun, what it says put in this one's log. It has no console,
/// so closing this one's does not end it.
fn begin() -> Result<Child, String> {
    let mut child = Command::new(copied()?)
        .args(["rgb", "--keep"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| e.to_string())?;
    if let Some(said) = child.stderr.take() {
        thread::spawn(move || {
            for line in BufReader::new(said).lines().map_while(Result::ok) {
                tracing::info!("{line}");
            }
        });
    }
    Ok(child)
}

/// What the lights are told, from whether the music rests and what the house
/// shows: a change alone, by its line.
#[derive(Default)]
struct Telling {
    last: Option<Glow>,
}

impl Telling {
    /// The line to say, when there is one. A house not heard for a moment
    /// changes nothing.
    fn line(&mut self, rests: bool, glow: Glow) -> Option<String> {
        let now = match rests {
            true => None,
            false if glow.lights.is_empty() => return None,
            false => Some(glow),
        };
        if now == self.last {
            return None;
        }
        self.last = now;
        serde_json::to_string(&self.last).ok()
    }
}

/// Whether there is a show to join: a deck `on_air`, or one the house's lights
/// play by themselves.
fn joins(on_air: bool, glow: &Glow) -> bool {
    on_air || (!glow.calm && !glow.lights.is_empty())
}

/// Keep this computer's lights to what `glow` says for as long as there is a
/// show to join ([`joins`]), let go by the rule the screens rest by
/// ([`crate::screens::idle`]), and leave them as they were otherwise.
pub fn light(decks: Arc<ArcSwap<Snapshot>>, glow: impl Fn() -> Glow + Send + 'static) {
    thread::spawn(move || {
        let began = Instant::now();
        let mut rest = Rest::resting();
        loop {
            let mut child = match begin() {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!("rgb: the lights' process is not begun: {e}");
                    thread::sleep(AGAIN);
                    continue;
                }
            };
            let mut says = child.stdin.take();
            let mut telling = Telling::default();
            while let Some(to) = says.as_mut() {
                let now = glow();
                let show = joins(decks.load().on_air().is_some(), &now);
                let rests = rest.rests(show, began.elapsed().as_secs_f64());
                let said = match telling.line(rests, now) {
                    Some(line) => writeln!(to, "{line}").is_ok(),
                    None => matches!(child.try_wait(), Ok(None)),
                };
                if !said {
                    says = None;
                }
                thread::sleep(EVERY);
            }
            tracing::warn!("rgb: the lights' process ended: {:?}", child.wait());
            thread::sleep(AGAIN);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A show the house plays is joined with nothing on the decks**; its own
    /// look, or a house not heard, is not.
    #[test]
    fn a_show_of_the_houses_is_joined() {
        let of = |calm, lights: &[[u8; 3]]| Glow {
            calm,
            lights: lights.to_vec(),
            header: None,
        };
        assert!(joins(false, &of(false, &[[0, 0, 0]])), "a dark bar of it");
        assert!(!joins(false, &of(true, &[[255, 200, 100]])));
        assert!(!joins(false, &Glow::default()));
        assert!(joins(true, &of(true, &[[255, 200, 100]])));
    }

    /// **The lights are the computer's own until the music plays and again
    /// once it rests**, and what has not changed is not said.
    #[test]
    fn the_lights_are_let_go_when_the_music_rests() {
        let red = || Glow {
            calm: false,
            lights: vec![[255, 0, 0]],
            header: None,
        };
        let mut t = Telling::default();
        assert_eq!(t.line(true, red()), None);
        let said = r#"{"calm":false,"lights":[[255,0,0]]}"#;
        assert_eq!(t.line(false, red()).as_deref(), Some(said));
        assert_eq!(t.line(false, red()), None);
        assert_eq!(t.line(false, Glow::default()), None);
        assert_eq!(t.line(true, red()).as_deref(), Some("null"));
        assert_eq!(t.line(true, red()), None);
    }
}
