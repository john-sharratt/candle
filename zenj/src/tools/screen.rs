//! `zenj_screen`: rekordbox's screen read and worked (`rekordbox::screen`),
//! for what neither MIDI nor its memory reaches — its words read with where
//! each is, a part of it pictured at full size, and clicks, the wheel, text
//! and keys posted where asked. Points are the picture's pixels, as `read`
//! and `look` report them; a click may name the words to click instead.

use std::path::Path;

use serde_json::{json, Value};
use tokio::task;

use super::{Answer, Dj, Tool};
use crate::next::Source;
use crate::rekordbox::hands_lock::{take, WAIT};
use crate::rekordbox::screen::cover::{covering, Cover};
use crate::rekordbox::screen::desktop::whole;
use crate::rekordbox::screen::drive::ui::Screen as DriveScreen;
use crate::rekordbox::screen::drive::{root, Drive, Fault};
use crate::rekordbox::screen::input::{click, click_desktop, press, type_text, wheel, Key};
use crate::rekordbox::screen::ocr::{recognize, Read};
use crate::rekordbox::screen::pixels::{crop, Rect};
use crate::rekordbox::screen::{capture, Screen};

pub struct ScreenTool;

impl Tool for ScreenTool {
    const NAME: &'static str = "zenj_screen";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "rekordbox's screen on BlackWorld, read and worked for what MIDI and its memory do not reach (the Link button, the browser's sources and playlists, the search field). The commands, each checked on the screen after it acts: `ready` (rekordbox up, no dialog in front), `dismiss` (close dialogs by their cross, Escape or a harmless button, never Exit; the STEMS data is answered Yes), `source` (the browser on `source`: spotify or tidal), `open` (the `playlist` of `source` open), `refresh` (the source's lists read again), `rows` (the open list's rows), `select` (the row `text`, by `artist` too), `link` and `link_on` (Ableton Link's button, clicked only when off). The primitives: `read` gives the words on it, each with its box; `look` pictures it, or a part of it at full size; `click` clicks a point or the words named; `wheel` turns the mouse wheel at a point; `type` types text into the field at a point; `key` presses a key there. Points and boxes are the picture's pixels, rekordbox's windows together as they show. Clicks, the wheel and keys are real input: the pointer moves to the point for the click and back at once, and what covers rekordbox there is cleared first: a program's window minimised, Windows' own flyout or dialog left by Escape, never a sign-in or an administrator's prompt. For what stands in front of rekordbox, `covers` lists it, and `desktop` true makes `look`, `read` and `click` the whole desktop's: look at it before clicking it.",
            "inputSchema": {"type": "object", "properties": {
                "act": {"type": "string", "enum": ["ready", "dismiss", "source", "open", "refresh", "rows", "select", "link", "link_on", "covers", "read", "look", "click", "wheel", "type", "key"]},
                "desktop": {"type": "boolean", "description": "For look, read and click: the whole desktop, every program's windows, not rekordbox's alone."},
                "source": {"type": "string", "enum": ["spotify", "tidal"], "description": "For source, open and refresh: the service."},
                "playlist": {"type": "string", "description": "For open: the playlist's name."},
                "artist": {"type": "string", "description": "For select: the row's artist, to tell titles apart."},
                "region": {"type": "object", "description": "For read and look: the part of the screen, {x, y, w, h}.", "properties": {
                    "x": {"type": "integer"}, "y": {"type": "integer"}, "w": {"type": "integer"}, "h": {"type": "integer"}
                }},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "text": {"type": "string", "description": "For click: the words to click, as read (the first, top to bottom, or the `nth`). For type: the text typed. For select: the row's title."},
                "nth": {"type": "integer", "description": "For click by text: which of the places the words were read, from 1."},
                "double": {"type": "boolean", "description": "For click: a double click."},
                "notches": {"type": "integer", "description": "For wheel: notches turned, up when positive."},
                "key": {"type": "string", "enum": ["enter", "escape", "backspace", "tab", "up", "down", "left", "right", "home", "end", "delete"]}
            }, "required": ["act"]},
        })
    }
}

fn region(args: &Value) -> Option<Rect> {
    let r = args.get("region")?;
    let n = |k: &str| r.get(k).and_then(Value::as_i64).map(|v| v as i32);
    Some(Rect {
        x: n("x")?,
        y: n("y")?,
        w: n("w")?,
        h: n("h")?,
    })
}

fn point(args: &Value) -> Option<(i32, i32)> {
    let n = |k: &str| args.get(k).and_then(Value::as_i64).map(|v| v as i32);
    Some((n("x")?, n("y")?))
}

/// The words of `screen`, within `region` when given, in its pixels.
fn read_of(screen: &Screen, region: Option<Rect>) -> Result<Read, String> {
    match region {
        Some(r) => {
            let r = r.within(screen.shot.width, screen.shot.height);
            Ok(recognize(&crop(&screen.shot, r))?.shifted(r.x, r.y))
        }
        None => recognize(&screen.shot),
    }
}

/// What was read, a line each: its text and box.
fn lines(read: &Read) -> String {
    read.lines
        .iter()
        .map(|l| format!("{} @ {},{} {}×{}", l.text, l.at.x, l.at.y, l.at.w, l.at.h))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The service `args` names in `source`: Spotify unless TIDAL.
fn source_of(args: &Value) -> Source {
    match args
        .get("source")
        .and_then(Value::as_str)
        .map(str::to_lowercase)
    {
        Some(s) if s == "tidal" => Source::Tidal,
        _ => Source::Spotify,
    }
}

/// One of the higher commands (`rekordbox::screen::drive`), if `what` names
/// one: its answer, or the fault that stopped it as an error.
fn command(exe: &str, what: &str, args: &Value) -> Option<Answer> {
    let mut d = Drive::new(DriveScreen::new(exe));
    let text = |k: &str| {
        args.get(k)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let done: Result<String, Fault> = match what {
        "ready" => d
            .ready()
            .map(|v| format!("rekordbox ready: {} windows", v.windows.len())),
        "dismiss" => d.dismiss().map(|t| match t.is_empty() {
            true => "no dialog was in front".into(),
            false => format!("closed: {}", t.join(", ")),
        }),
        "source" => d
            .source(source_of(args))
            .map(|_| format!("the browser is on {}", root(source_of(args)))),
        "open" => {
            let name = text("playlist");
            d.open_playlist(source_of(args), &name).map(|n| match n {
                Some(n) => format!("{name} is open: {n} tracks"),
                None => format!("{name} is open"),
            })
        }
        "refresh" => {
            let name = text("playlist");
            d.refresh(source_of(args), &name).map(|n| match n {
                Some(n) => format!("{name} read again: {n} tracks"),
                None => format!("{name} read again"),
            })
        }
        "rows" => d.rows().map(|rows| {
            rows.iter()
                .map(|r| format!("{} — {} — {} BPM — {}", r.title, r.artist, r.bpm, r.time))
                .collect::<Vec<_>>()
                .join("\n")
        }),
        "select" => {
            let artist = text("artist");
            let artist = (!artist.is_empty()).then_some(artist.as_str());
            d.select(&text("text"), artist).map(|r| {
                format!(
                    "selected {} — {} at {},{}",
                    r.title, r.artist, r.at.x, r.at.y
                )
            })
        }
        "link" => d
            .link()
            .map(|on| format!("Link is {}", if on { "on" } else { "off" })),
        "link_on" => d.link_on().map(|_| "Link is on".into()),
        _ => return None,
    };
    Some(match done {
        Ok(t) => Answer::ok(t),
        Err(f) => Answer::error(f.to_string()),
    })
}

/// Whether `args` ask for the whole desktop, not rekordbox's windows alone:
/// `true`, or the word, as a caller holding an older definition sends it.
fn of_desktop(args: &Value) -> bool {
    args.get("desktop")
        .is_some_and(|d| d.as_bool().unwrap_or(d.as_str() == Some("true")))
}

/// A click where `args` say on what stands in front of rekordbox.
fn click_in_front(args: &Value) -> Result<Answer, String> {
    let screen = whole()?;
    let (x, y) = match args.get("text").and_then(Value::as_str) {
        Some(t) => read_of(&screen, region(args))?
            .find(t)
            .first()
            .ok_or_else(|| format!("\"{t}\" was not read on the desktop"))?
            .centre(),
        None => point(args).ok_or("click needs x and y, or text")?,
    };
    let (sx, sy) = screen.on_screen(x, y);
    let on = click_desktop(sx, sy)?;
    Ok(Answer::ok(format!("clicked {x},{y} on {}", on.said())))
}

/// The act `args` names, on the screen of the rekordbox running as `exe`.
pub fn act(exe: &str, args: &Value) -> Result<Answer, String> {
    let what = args.get("act").and_then(Value::as_str).unwrap_or("");
    if let Some(a) = command(exe, what, args) {
        return Ok(a);
    }
    if what == "covers" {
        let front = covering(exe)?;
        return Ok(Answer::ok(match front.is_empty() {
            true => "nothing stands in front of rekordbox".to_string(),
            false => front.iter().map(Cover::said).collect::<Vec<_>>().join("\n"),
        }));
    }
    let screen = match (of_desktop(args), what) {
        (true, "click") => return click_in_front(args),
        (true, "read" | "look") => whole()?,
        (true, _) => return Err(format!("{what} is rekordbox's alone, not the desktop's")),
        (false, _) => capture(exe)?,
    };
    let at_point = || point(args).ok_or_else(|| format!("{what} needs x and y"));
    match what {
        "read" => {
            let read = read_of(&screen, region(args))?;
            let text = match read.lines.is_empty() {
                true => "nothing read".to_string(),
                false => lines(&read),
            };
            Ok(Answer::ok(format!(
                "rekordbox's screen, {}×{}:\n{text}",
                screen.shot.width, screen.shot.height
            )))
        }
        "look" => {
            let part = match region(args) {
                Some(r) => crop(&screen.shot, r),
                None => screen.shot.clone(),
            };
            Ok(Answer::picture(
                format!(
                    "rekordbox's screen, {}×{}; this part {}×{}",
                    screen.shot.width, screen.shot.height, part.width, part.height
                ),
                part.png()?,
            ))
        }
        "click" => {
            let double = args.get("double").and_then(Value::as_bool).unwrap_or(false);
            let (x, y, said) = match args.get("text").and_then(Value::as_str) {
                Some(t) => {
                    let found = read_of(&screen, region(args))?.find(t);
                    let nth = args.get("nth").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
                    let r = found.get(nth - 1).ok_or_else(|| {
                        format!("\"{t}\" was read {} times on the screen", found.len())
                    })?;
                    let (x, y) = r.centre();
                    (x, y, format!("\"{t}\" at {x},{y}"))
                }
                None => {
                    let (x, y) = at_point()?;
                    (x, y, format!("{x},{y}"))
                }
            };
            let (sx, sy) = screen.on_screen(x, y);
            click(exe, sx, sy, double)?;
            Ok(Answer::ok(format!("clicked {said}")))
        }
        "wheel" => {
            let (x, y) = at_point()?;
            let notches = args.get("notches").and_then(Value::as_i64).unwrap_or(-1) as i32;
            let (sx, sy) = screen.on_screen(x, y);
            wheel(exe, sx, sy, notches)?;
            Ok(Answer::ok(format!("wheel {notches} at {x},{y}")))
        }
        "type" => {
            let (x, y) = at_point()?;
            let text = args
                .get("text")
                .and_then(Value::as_str)
                .ok_or("type needs text")?;
            let (sx, sy) = screen.on_screen(x, y);
            type_text(exe, sx, sy, text)?;
            Ok(Answer::ok(format!("typed \"{text}\" at {x},{y}")))
        }
        "key" => {
            let (x, y) = at_point()?;
            let key: Key = serde_json::from_value(args.get("key").cloned().unwrap_or_default())
                .map_err(|_| "key names no key".to_string())?;
            let (sx, sy) = screen.on_screen(x, y);
            press(exe, sx, sy, key)?;
            Ok(Answer::ok(format!("pressed {key:?} at {x},{y}")))
        }
        other => Err(format!(
            "`{other}` is not read, look, click, wheel, type or key"
        )),
    }
}

/// Whether the act `args` names only reads the screen: it neither waits for
/// nor holds the hands.
fn reads_only(args: &Value) -> bool {
    matches!(
        args.get("act").and_then(Value::as_str),
        Some("read" | "look" | "covers")
    )
}

/// [`act`], holding rekordbox's hands, locked in the state folder `hands`,
/// for an act that works the screen.
pub fn act_holding(exe: &str, hands: &Path, args: &Value) -> Result<Answer, String> {
    let _held = match reads_only(args) {
        true => None,
        false => Some(take(hands, "zenj_screen", WAIT)?),
    };
    act(exe, args)
}

pub async fn call(dj: &Dj, args: &Value) -> Answer {
    let (exe, hands) = (dj.rekordbox.exe.clone(), dj.hands.clone());
    let args = args.clone();
    match task::spawn_blocking(move || act_holding(&exe, &hands, &args)).await {
        Ok(Ok(a)) => a,
        Ok(Err(why)) => Answer::error(why),
        Err(e) => Answer::error(format!("the screen could not be worked: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rekordbox::screen::ocr::{Line, Word};
    use crate::tools::fixture::dj;

    /// **A screen worked takes the hands; a screen read does not**: a read
    /// goes on while another routine holds them, a click is refused.
    #[test]
    fn only_an_act_that_works_the_screen_holds_the_hands() {
        let dir = tempfile::tempdir().unwrap();
        let _held = take(dir.path(), "zenj browse", WAIT).unwrap();
        let exe = "zenj-no-such-process.exe";
        assert_eq!(
            act_holding(exe, dir.path(), &json!({"act": "read"})).unwrap_err(),
            "rekordbox is not running"
        );
        assert!(reads_only(&json!({"act": "look"})));
        assert!(reads_only(&json!({"act": "covers"})));
        assert!(!reads_only(&json!({"act": "click", "desktop": true})));
        assert!(!reads_only(&json!({"act": "click", "x": 1, "y": 1})));
        assert!(!reads_only(&json!({"act": "open"})));
    }

    /// **No rekordbox, no screen**: the fixture's process is never running.
    #[tokio::test]
    async fn no_rekordbox_no_screen() {
        let (dj, _) = dj();
        assert_eq!(
            call(&dj, &json!({"act": "read"})).await,
            Answer::error("rekordbox is not running")
        );
    }

    /// **What is read is a line each, its text and box**.
    #[test]
    fn what_is_read_is_a_line_each() {
        let at = Rect::new(4, 8, 30, 10);
        let r = Read {
            lines: vec![Line {
                text: "LINK".into(),
                at,
                words: vec![Word {
                    text: "LINK".into(),
                    at,
                }],
            }],
        };
        assert_eq!(lines(&r), "LINK @ 4,8 30×10");
    }

    /// **A region and a point are read from the arguments**, and missing
    /// parts are none.
    #[test]
    fn a_region_and_a_point_are_read() {
        let a = json!({"region": {"x": 1, "y": 2, "w": 3, "h": 4}, "x": 5, "y": 6});
        assert_eq!(region(&a), Some(Rect::new(1, 2, 3, 4)));
        assert_eq!(point(&a), Some((5, 6)));
        assert_eq!(region(&json!({"region": {"x": 1}})), None);
        assert_eq!(point(&json!({"x": 1})), None);
    }
}
