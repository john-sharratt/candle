//! The house's lights as the page sees and switches them (§14.1). The house
//! keeps an ask open on the bus's [`crate::bus::LIGHTS_TOPIC`], saying how its
//! lights stand and what they play on which floor; the page's wish answers
//! it. The show is drawn here on the same lights the bulbs are drawn on, so
//! what the page shows is what each bulb is told.

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use effector_bridge::show::colour::Glow;
use effector_bridge::show::conductor::{Conductor, Drawings};
use effector_bridge::show::floor::{Floor, Lights, Staged};
use effector_bridge::show::render::Cell;
use tokio::sync::Notify;

use crate::rgb::glow::Glow as Seen;

/// How long what the house last said stands: past it the house is not
/// listening.
const FRESH: Duration = Duration::from_secs(12);

/// How long a wish waits for the house to take it: a light switched long
/// after it was asked for is a surprise.
const LAPSES: Duration = Duration::from_secs(10);

/// The show drawn on its lights.
struct Drawn {
    floor: Floor,
    names: Vec<String>,
    /// The show's lights in the order they hang round the house.
    round: Vec<usize>,
    show: Conductor,
}

/// What the house last said.
struct Heard {
    at: Instant,
    lights: Lights,
    drawn: Option<Drawn>,
    /// What keeps them from taking a show, in the house's words.
    trouble: Option<String>,
}

/// The house, as last heard, and what the page wants of it.
#[derive(Default)]
pub struct House {
    heard: Mutex<Option<Heard>>,
    drawings: Mutex<Drawings>,
    want: Mutex<Option<(Lights, Instant)>>,
    /// What a person last switched them to.
    by_hand: Mutex<Option<Lights>>,
    /// What the computers' own lights are tried with, and until when.
    trying: Mutex<Option<(Seen, Instant)>>,
    came: Notify,
}

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a screen shows for `cell`; `None` for a light on its own.
fn shown(cell: Cell) -> Option<[u8; 3]> {
    let glow = match cell {
        Cell::Glow(g) => g,
        Cell::White { kelvin, level } => Glow::kelvin(kelvin).times(level),
        Cell::Back => return None,
    };
    Some(glow.0.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8))
}

impl House {
    /// The house said its lights stand as `lights`, playing `staged`, with
    /// `trouble` keeping them from it. A show that cannot be drawn is no show.
    pub fn hear(
        &self,
        lights: Lights,
        staged: Option<Staged>,
        trouble: Option<String>,
        now: Instant,
    ) {
        let drawn = staged.and_then(|s| {
            let show = Conductor::draw(&s.timeline, &s.lights, &mut held(&self.drawings));
            let mut round: Vec<usize> = (0..s.lights.len()).collect();
            round.sort_by(|a, b| s.lights[*a].angle.total_cmp(&s.lights[*b].angle));
            Some(Drawn {
                floor: s.floor,
                round,
                names: s.lights.into_iter().map(|l| l.name).collect(),
                show: show
                    .map_err(|e| tracing::debug!("page: the house's show: {e}"))
                    .ok()?,
            })
        });
        *held(&self.heard) = Some(Heard {
            at: now,
            lights,
            drawn,
            trouble,
        });
    }

    /// How the lights stand; none while the house is not listening.
    pub fn stands(&self, now: Instant) -> Option<Lights> {
        let heard = held(&self.heard);
        let h = heard.as_ref()?;
        (now.duration_since(h.at) < FRESH).then_some(h.lights)
    }

    /// How the lights stand and what the show puts on them at `unix_ms`, in a
    /// line.
    pub fn said(&self, now: Instant, unix_ms: f64) -> String {
        let how = match self.stands(now) {
            None => return "The house's lights are not listening.".into(),
            Some(Lights::On) => "follow the music",
            Some(Lights::Off) => "are off",
            Some(Lights::Dim) => "are held dim",
            Some(Lights::Bright) => "are held bright",
            Some(Lights::House) => "are the house's own",
        };
        let colours = self.colours(unix_ms);
        let lit = colours.iter().flatten().filter(|c| **c != [0; 3]).count();
        let said = format!(
            "The house's lights {how}: the show lights {lit} of the {} on its floor now.",
            colours.len()
        );
        match held(&self.heard).as_ref().and_then(|h| h.trouble.as_ref()) {
            Some(trouble) => format!("{said} In trouble: {trouble}"),
            None => said,
        }
    }

    /// A person's ask of the house for `want`: why not, when it is not
    /// listening.
    pub fn wish(&self, want: Lights, now: Instant) -> Result<(), String> {
        self.ask(want, now)?;
        *held(&self.by_hand) = Some(want);
        Ok(())
    }

    /// What a person last switched them to, since [`Self::forget_wish`].
    pub fn wished(&self) -> Option<Lights> {
        *held(&self.by_hand)
    }

    pub fn forget_wish(&self) {
        *held(&self.by_hand) = None;
    }

    /// Ask the house for `want` for the set: why not, when it is not
    /// listening.
    pub fn ask(&self, want: Lights, now: Instant) -> Result<(), String> {
        if self.stands(now).is_none() {
            return Err("The house's lights are not listening just now.".into());
        }
        *held(&self.want) = Some((want, now));
        self.came.notify_one();
        Ok(())
    }

    /// The wish waiting, taken; one that has lapsed is let go.
    fn take(&self, now: Instant) -> Option<Lights> {
        let (want, since) = held(&self.want).take()?;
        (now.duration_since(since) < LAPSES).then_some(want)
    }

    /// Wait up to `wait` for a wish.
    pub async fn wait(&self, wait: Duration) -> Option<Lights> {
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            let came = self.came.notified();
            if let Some(want) = self.take(Instant::now()) {
                return Some(want);
            }
            if tokio::time::timeout_at(deadline, came).await.is_err() {
                return None;
            }
        }
    }

    /// The floor the lights hang over.
    pub fn floor(&self) -> Option<Floor> {
        Some(held(&self.heard).as_ref()?.drawn.as_ref()?.floor.clone())
    }

    /// Have the computers' own lights show `what` until `until`, whatever the
    /// house's do.
    pub fn try_out(&self, what: Seen, until: Instant) {
        *held(&self.trying) = Some((what, until));
    }

    /// What the lights show at `unix_ms` round the house, for a computer's own
    /// (`crate::rgb`); or what those are tried with.
    pub fn glow(&self, unix_ms: f64) -> Seen {
        if let Some((what, until)) = &*held(&self.trying) {
            if Instant::now() < *until {
                return what.clone();
            }
        }
        let heard = held(&self.heard);
        let Some((h, d)) = heard.as_ref().and_then(|h| Some((h, h.drawn.as_ref()?))) else {
            return Seen::default();
        };
        let cells = d.show.frame(unix_ms).map(|s| s.cells).unwrap_or_default();
        let round = d.round.iter().filter_map(|i| cells.get(*i).copied());
        Seen {
            // The lights switched off are a dark show to the house, and no
            // show to join.
            calm: h.lights == Lights::Off || !cells.iter().any(|c| matches!(c, Cell::Glow(_))),
            lights: round.filter_map(shown).collect(),
            header: None,
        }
    }

    /// What each light of the floor shows at `unix_ms`, in the floor's order;
    /// `None` for one the show does not hold.
    pub fn colours(&self, unix_ms: f64) -> Vec<Option<[u8; 3]>> {
        let heard = held(&self.heard);
        let Some(d) = heard.as_ref().and_then(|h| h.drawn.as_ref()) else {
            return Vec::new();
        };
        let frame = d.show.frame(unix_ms).map(|s| s.cells).unwrap_or_default();
        let of = |name: &String| {
            let i = d.names.iter().position(|n| n == name)?;
            shown(*frame.get(i)?)
        };
        d.floor.lights.iter().map(|l| of(&l.name)).collect()
    }
}

#[cfg(test)]
mod tests {
    use effector_bridge::show::arrange::Planned;
    use effector_bridge::show::conductor::When;
    use effector_bridge::show::floor::Hung;
    use effector_bridge::show::light::Light;
    use effector_bridge::show::timeline::Timeline;
    use effector_bridge::show::transition::Transition;

    use super::*;

    fn staged() -> Staged {
        let light = |name: &str, angle: f64| Light {
            name: name.into(),
            angle,
            depth: 0.0,
            run: "lounge".into(),
            at: [0.0, 0.0],
        };
        let hung = |name: &str| Hung {
            name: name.into(),
            at: [0.0, 0.0],
            bearing: None,
        };
        let lights = vec![light("b", 0.0), light("a", 180.0)];
        let mut timeline = Timeline::default();
        let red = Planned {
            name: "red".into(),
            score: "tempo 120\n1 bar: wash #ff0000".into(),
            when: When::Now,
            repeat: true,
            transition: Transition::Cut,
        };
        timeline.ask(1_000.0, &red, &lights).unwrap();
        Staged {
            floor: Floor {
                lights: vec![hung("a"), hung("unreached"), hung("b")],
                ..Floor::default()
            },
            lights,
            timeline,
        }
    }

    /// **What the computers' lights are tried with is all they show until its
    /// time is up**, and the house's again after.
    #[test]
    fn a_trial_ends_by_itself() {
        let h = House::default();
        let red = Seen {
            lights: vec![[255, 0, 0]],
            ..Seen::default()
        };
        h.try_out(red.clone(), Instant::now() + Duration::from_secs(60));
        assert_eq!(h.glow(0.0), red);
        h.try_out(red, Instant::now());
        assert_eq!(h.glow(0.0), Seen::default());
    }

    /// **The page is told each light's colour in the floor's order**, a light
    /// the show does not hold left blank.
    #[test]
    fn the_floors_lights_show_what_the_bulbs_are_told() {
        let h = House::default();
        assert_eq!(h.colours(1_500.0), Vec::new());
        h.hear(Lights::On, Some(staged()), None, Instant::now());
        let red = Some([255, 0, 0]);
        assert_eq!(h.colours(1_500.0), vec![red, None, red]);
        assert_eq!(h.colours(500.0), vec![None, None, None], "before it began");
        let glow = h.glow(1_500.0);
        assert_eq!((glow.calm, glow.lights), (false, vec![[255, 0, 0]; 2]));
        h.hear(Lights::Off, Some(staged()), None, Instant::now());
        assert!(h.glow(1_500.0).calm, "switched off is no show to join");
        h.hear(Lights::House, Some(staged()), None, Instant::now());
        assert!(!h.glow(1_500.0).calm, "one played by hand is");
        h.hear(Lights::On, Some(staged()), None, Instant::now());
        assert_eq!(h.glow(500.0).lights, Vec::<[u8; 3]>::new());
        let now = Instant::now();
        assert_eq!(
            h.said(now, 1_500.0),
            "The house's lights follow the music: the show lights 2 of the 3 on its floor now."
        );
        assert_eq!(
            h.said(now + FRESH, 1_500.0),
            "The house's lights are not listening."
        );
        assert_eq!(h.floor().unwrap().lights.len(), 3);
        h.hear(Lights::House, None, Some("a wants the key.".into()), now);
        assert_eq!(
            h.said(now, 1_500.0),
            "The house's lights are the house's own: the show lights 0 of the 0 on its floor now. \
             In trouble: a wants the key."
        );
    }

    /// **A wish reaches a house that listens, once, and lapses**; one that
    /// does not listen refuses it.
    #[tokio::test]
    async fn a_wish_reaches_a_house_that_listens() {
        let h = House::default();
        let now = Instant::now();
        assert!(h.wish(Lights::Off, now).is_err(), "never heard");
        h.hear(Lights::On, None, None, now);
        assert_eq!(h.stands(now), Some(Lights::On));
        assert_eq!(h.stands(now + FRESH), None);
        h.wish(Lights::Off, now).unwrap();
        assert_eq!(h.wait(Duration::ZERO).await, Some(Lights::Off));
        assert_eq!(h.wait(Duration::ZERO).await, None);
        h.wish(Lights::On, now).unwrap();
        assert_eq!(h.take(now + LAPSES), None);
    }
}
