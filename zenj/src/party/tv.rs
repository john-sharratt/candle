//! The house's television for a set. The house works it — it holds the
//! pairing — so what is wanted goes in the answers to its ask about the lights
//! ([`crate::bus`]), and how it stands comes with the ask: looked at every two
//! seconds while it is watched, and put right when it is not as wanted.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use effector_bridge::profile::webos::Standing;
use serde_json::{json, Value};

/// How long an act is given before it is asked for again: a television takes
/// some seconds to wake, and a moment to change its input.
const AGAIN: Duration = Duration::from_secs(8);

/// The next act that brings a television standing as `now` to `want`; none
/// when it stands so.
pub fn step(want: &Standing, now: &Standing) -> Option<Value> {
    match (want.on, now.on) {
        (false, true) => Some(json!({"action": "off"})),
        (true, false) => Some(json!({"action": "on"})),
        (true, true) if want.showing.is_some() && want.showing != now.showing => {
            Some(json!({"action": "launch", "app": want.showing}))
        }
        _ => None,
    }
}

#[derive(Default)]
struct Side {
    watched: bool,
    stands: Option<Standing>,
    /// Whether it said so twice running.
    steady: bool,
    want: Option<Standing>,
    asked: Option<(Value, Instant)>,
}

/// The television, as the house last said, and what is wanted of it.
#[derive(Default)]
pub struct Tv(Mutex<Side>);

impl Tv {
    fn side(&self) -> MutexGuard<'_, Side> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Have the house say how it stands, or no longer.
    pub fn watch(&self, watched: bool) {
        *self.side() = Side {
            watched,
            ..Side::default()
        };
    }

    /// Bring it to `want`, and keep it there.
    pub fn want(&self, want: Standing) {
        self.side().want = Some(want);
    }

    /// The house said it stands so; none when it could not say.
    pub fn hear(&self, stands: Option<Standing>) {
        let mut s = self.side();
        if s.watched {
            s.steady = stands.is_some() && s.stands == stands;
            s.stands = stands;
        }
    }

    /// How it stands, said twice running: one that once does not answer is
    /// not taken to be off.
    pub fn stands(&self) -> Option<Standing> {
        let s = self.side();
        s.stands.clone().filter(|_| s.steady)
    }

    /// Whether it stands as wanted.
    pub fn done(&self) -> bool {
        let s = self.side();
        match (&s.want, &s.stands) {
            (Some(want), Some(now)) => step(want, now).is_none(),
            _ => false,
        }
    }

    /// What the house is answered of it at `now`; none while it is not
    /// watched.
    pub fn answer(&self, now: Instant) -> Option<Value> {
        let mut s = self.side();
        if !s.watched {
            return None;
        }
        let act = match (&s.want, &s.stands) {
            (Some(want), Some(stands)) => step(want, stands),
            _ => None,
        };
        let act = act.filter(|a| {
            let last = s.asked.as_ref().filter(|(last, _)| last == a);
            last.is_none_or(|(_, at)| now.duration_since(*at) >= AGAIN)
        });
        Some(match act {
            Some(act) => {
                s.asked = Some((act.clone(), now));
                json!({"do": [act]})
            }
            None => json!({}),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on(showing: &str) -> Standing {
        Standing {
            on: true,
            showing: Some(showing.into()),
        }
    }

    /// **It is woken, put on the input and kept there**, each act given its
    /// time, and one changed in the middle of a set changed back.
    #[test]
    fn it_is_brought_to_what_is_wanted() {
        let (tv, t) = (Tv::default(), Instant::now());
        let s = |n| t + Duration::from_secs(n);
        assert_eq!(tv.answer(t), None, "nobody watches it");
        tv.watch(true);
        assert_eq!(tv.answer(t), Some(json!({})), "how does it stand");
        tv.hear(Some(Standing::default()));
        assert_eq!(tv.answer(t), Some(json!({})), "nothing wanted yet");
        tv.want(on("hdmi2"));
        let wake = json!({"do": [{"action": "on"}]});
        assert_eq!(tv.answer(t), Some(wake.clone()));
        assert_eq!(tv.answer(s(2)), Some(json!({})));
        assert_eq!(tv.answer(s(8)), Some(wake));
        tv.hear(Some(on("home")));
        let input = json!({"do": [{"action": "launch", "app": "hdmi2"}]});
        assert_eq!(tv.answer(s(9)), Some(input.clone()));
        assert!(!tv.done());
        tv.hear(Some(on("hdmi2")));
        assert!(tv.done());
        assert_eq!(tv.answer(s(11)), Some(json!({})));
        tv.hear(Some(on("netflix")));
        assert_eq!(tv.answer(s(60)), Some(input));
        tv.hear(None);
        assert_eq!(tv.answer(s(90)), Some(json!({})), "not said");
    }

    /// **One that was off goes off again**, whatever it shows.
    #[test]
    fn one_that_was_off_goes_off() {
        let off = Standing::default();
        assert_eq!(step(&off, &on("hdmi2")), Some(json!({"action": "off"})));
        assert_eq!(step(&off, &off), None);
    }
}
