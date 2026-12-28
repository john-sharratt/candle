//! The television kept on the picture that goes with the stereo's source
//! (`docs/house_modes.md` §3.3), and whether it is being watched. The table's
//! `screens` says which input of the television each source is on, and which
//! sources are something watched.
//!
//! - **The input is changed once**, when the source changes or the television
//!   comes on: whoever then picks another picture with its remote keeps it.
//! - **How the house is found is left alone**: a daemon starting takes the
//!   source and the picture as they stand.
//! - **A reading missed is no news**: a stereo that did not answer changes
//!   nothing, and a television is off only after [`GONE`] readings of it.
//!
//! Pure: what was read in, what to do out.

use std::collections::BTreeMap;
use std::mem::replace;

use effector_bridge::profile::webos::Standing;

/// How many readings in a row find the television off before it is.
pub const GONE: u8 = 3;

/// What goes with one source of the stereo.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Screen {
    /// The television's input, as its status names it: `hdmi1`.
    pub input: String,
    /// Whether the source is something watched, so the lights round the
    /// screen are dimmed.
    pub watching: bool,
}

/// What to do after a look at the two.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Step {
    /// Whether the television is being watched.
    pub watched: bool,
    /// The input to switch the television to.
    pub input: Option<String>,
}

/// What is known of the stereo and the television so far.
#[derive(Clone, Debug, Default)]
pub struct Screens {
    watched: bool,
    /// Whether the house has been read once.
    begun: bool,
    /// The source the television was last put right for; `None` once it is
    /// off, or before the first reading.
    settled: Option<Option<String>>,
    /// Readings in a row that found the television off.
    off: u8,
}

impl Screens {
    /// The stereo's source is `source` — `None` in standby — and the
    /// television, read only for a source `table` names, stands as `tv`.
    pub fn step(
        &mut self,
        table: &BTreeMap<String, Screen>,
        source: Option<&str>,
        tv: Option<&Standing>,
    ) -> Step {
        let source = source.map(str::to_string);
        let screen = source.as_ref().and_then(|s| table.get(s));
        let first = !replace(&mut self.begun, true);
        let (Some(screen), Some(tv)) = (screen, tv) else {
            self.watched = false;
            self.off = 0;
            self.settled = Some(source);
            return Step::default();
        };
        if !tv.on {
            self.off = self.off.saturating_add(1);
            if first || self.off >= GONE {
                self.watched = false;
                self.settled = None;
            } else {
                self.watched &= screen.watching;
            }
            return Step {
                watched: self.watched,
                input: None,
            };
        }
        self.off = 0;
        self.watched = screen.watching;
        let settled = self.settled.replace(source.clone());
        let wrong = tv.showing.as_deref() != Some(screen.input.as_str());
        Step {
            watched: self.watched,
            input: (!first && settled != Some(source) && wrong).then(|| screen.input.clone()),
        }
    }

    /// The television did not take the change: it is asked again at the next
    /// look.
    pub fn refused(&mut self) {
        self.settled = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> BTreeMap<String, Screen> {
        let screen = |input: &str, watching| Screen {
            input: input.into(),
            watching,
        };
        BTreeMap::from([
            ("Stream Box".to_string(), screen("hdmi1", true)),
            ("CD".to_string(), screen("hdmi2", false)),
        ])
    }

    fn on(showing: &str) -> Standing {
        Standing {
            on: true,
            showing: Some(showing.into()),
        }
    }

    fn step(watched: bool, input: Option<&str>) -> Step {
        Step {
            watched,
            input: input.map(str::to_string),
        }
    }

    /// **The television follows the stereo's source**, and is watched only on
    /// a source that is something watched.
    #[test]
    fn the_television_follows_the_stereo() {
        let (t, mut s) = (table(), Screens::default());
        assert_eq!(s.step(&t, None, None), step(false, None));
        assert_eq!(
            s.step(&t, Some("Stream Box"), Some(&on("hdmi2"))),
            step(true, Some("hdmi1"))
        );
        assert_eq!(
            s.step(&t, Some("Stream Box"), Some(&on("hdmi1"))),
            step(true, None)
        );
        assert_eq!(
            s.step(&t, Some("CD"), Some(&on("hdmi1"))),
            step(false, Some("hdmi2"))
        );
        assert_eq!(s.step(&t, Some("Tuner"), None), step(false, None));
        assert_eq!(
            s.step(&t, Some("CD"), Some(&on("hdmi2"))),
            step(false, None),
            "on it already"
        );
    }

    /// **A picture picked by hand is kept** until the source changes, and a
    /// house found one way when the daemon starts is left that way.
    #[test]
    fn a_picture_picked_by_hand_is_kept() {
        let (t, mut s) = (table(), Screens::default());
        assert_eq!(
            s.step(&t, Some("Stream Box"), Some(&on("netflix"))),
            step(true, None),
            "found that way"
        );
        assert_eq!(
            s.step(&t, Some("CD"), Some(&on("netflix"))),
            step(false, Some("hdmi2"))
        );
        assert_eq!(
            s.step(&t, Some("CD"), Some(&on("youtube"))),
            step(false, None),
            "changed by hand"
        );
    }

    /// **A television coming on is put on the source's picture**; one missed
    /// reading is not a television turned off.
    #[test]
    fn a_television_coming_on_is_put_right() {
        let (t, mut s) = (table(), Screens::default());
        let off = Standing::default();
        let stream = Some("Stream Box");
        assert_eq!(s.step(&t, stream, Some(&off)), step(false, None));
        assert_eq!(
            s.step(&t, stream, Some(&on("hdmi2"))),
            step(true, Some("hdmi1"))
        );
        assert_eq!(s.step(&t, stream, Some(&off)), step(true, None), "missed");
        assert_eq!(s.step(&t, stream, Some(&on("youtube"))), step(true, None));
        s.step(&t, stream, Some(&off));
        s.step(&t, stream, Some(&off));
        assert_eq!(s.step(&t, stream, Some(&off)), step(false, None), "off");
        assert_eq!(
            s.step(&t, stream, Some(&on("youtube"))),
            step(true, Some("hdmi1"))
        );
    }

    /// **A change the television did not take is asked again.**
    #[test]
    fn a_change_not_taken_is_asked_again() {
        let (t, mut s) = (table(), Screens::default());
        s.step(&t, None, None);
        let want = step(true, Some("hdmi1"));
        assert_eq!(s.step(&t, Some("Stream Box"), Some(&on("hdmi2"))), want);
        s.refused();
        assert_eq!(s.step(&t, Some("Stream Box"), Some(&on("hdmi2"))), want);
    }
}
