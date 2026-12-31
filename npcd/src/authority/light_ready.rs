//! The lights made ready to follow the music (`docs/house_lights.md` §6.9):
//! what is done as they are told to, so that a set never begins over lights
//! that only look as if they follow it.
//!
//! - **A light the rooms place that the house cannot reach is looked for**:
//!   one switched off at the wall when the network was last surveyed is found
//!   once it has power. While one is still missing, or its bulb has stopped
//!   answering, the house is surveyed again: every [`LOOK_EVERY`] while the
//!   lights follow the music, every [`LOOK_AT_HOME`] while they are the
//!   house's own.
//! - **Every light is asked to take a change**: what it shows, set again, so
//!   nobody sees it. A bulb answers what it shows to anyone and refuses a
//!   change unsigned, so only a change tells whether the show can move it.
//!   What refuses is kept in the world ([`LightShow::trouble`]) and said
//!   wherever the lights are, until they take one.
//!
//! [`LightShow::trouble`]: crate::sim::light_show::LightShow::trouble

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent::wire::BridgeCall;
use effector_bridge::profile::wiz::TRY;
use effector_bridge::proto::wiz::SILENT;
use futures::future::join_all;
use serde_json::Map;

use super::terminals::{bridged, with_device};
use crate::bridge::finding::WIZ;
use crate::engine::runtime::Runtime;
use crate::house::bulbs::marked_args;
use crate::sim::terminals::Device;
use crate::world::Hosted;

/// How often a light still missing is looked for while the lights follow the
/// music.
pub const LOOK_EVERY: Duration = Duration::from_secs(300);

/// How often it is while they show the house's look: a light may be off at
/// the wall for days.
pub const LOOK_AT_HOME: Duration = Duration::from_secs(1800);

/// What the house's lights made of a change.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tried {
    pub took: usize,
    /// The lights that said nothing, by name.
    pub silent: Vec<String>,
    /// Why each light that answered did not take it.
    pub refused: Vec<String>,
}

impl Tried {
    /// `answers`, each light's name with whether it took the change and what
    /// it said.
    pub fn of(answers: impl IntoIterator<Item = (String, (bool, String))>) -> Tried {
        let mut t = Tried::default();
        for (name, (ok, line)) in answers {
            match ok {
                true => t.took += 1,
                false if line.contains(SILENT) => t.silent.push(name),
                false => t.refused.push(line),
            }
        }
        t
    }

    /// Why the show cannot move the lights, while any refuses.
    pub fn trouble(&self) -> Option<String> {
        let first = self.refused.first()?;
        let of = self.took + self.silent.len() + self.refused.len();
        Some(format!(
            "{} of {of} lights refuse a change: {first}",
            self.refused.len()
        ))
    }

    /// It, said.
    pub fn line(&self) -> String {
        let of = self.took + self.silent.len() + self.refused.len();
        let mut said = match self.trouble() {
            Some(why) => format!("{why}."),
            None => format!("{} of {of} lights take a change.", self.took),
        };
        if !self.silent.is_empty() {
            let names = self.silent.join(", ");
            said.push_str(&format!(
                " No answer from {names}: off at the wall, or gone from the network."
            ));
        }
        said
    }
}

impl Runtime {
    /// Make world `hosted`'s lights ready for a show: the missing looked for,
    /// each asked to take a change, and what refuses kept in the world.
    /// Whether any takes one, and it, said.
    pub(super) async fn ready_lights(&self, hosted: &Hosted) -> (bool, String) {
        let mut looked = self.lights_missing(hosted);
        if looked {
            self.look_for_lights(hosted).await;
        }
        let mut tried = self.try_lights(hosted).await;
        if !looked && !tried.silent.is_empty() {
            looked = true;
            self.look_for_lights(hosted).await;
            tried = self.try_lights(hosted).await;
        }
        let trouble = tried.trouble();
        if hosted.sim(|s| s.lights.trouble != trouble) {
            hosted.with_sim(|s| s.lights.trouble = trouble.clone());
        }
        let line = tried.line();
        match &trouble {
            Some(_) => tracing::warn!(looked, "lights: {line}"),
            None => tracing::info!(looked, "lights: {line}"),
        }
        (tried.took > 0, line)
    }

    /// Survey the house for lights it cannot reach.
    async fn look_for_lights(&self, hosted: &Hosted) {
        let (ok, line) = self.survey_house(hosted).await;
        if !ok {
            tracing::warn!("lights: the missing could not be looked for: {line}");
        }
    }

    /// Ask every light of `hosted` to take a change, all at once.
    async fn try_lights(&self, hosted: &Hosted) -> Tried {
        let agents = self.agents();
        let (bulbs, house) = hosted.sim(|s| {
            let bulbs: Vec<Device> = s.terminals.lights().into_iter().cloned().collect();
            (bulbs, s.terminals.house_creds(WIZ))
        });
        let marked = self.rgb_only();
        let asked = bulbs.iter().map(|b| {
            let call = BridgeCall::Work {
                profile: WIZ.to_string(),
                name: b.name.clone(),
                address: b.finding.address.clone(),
                action: TRY.to_string(),
                args: marked_args(with_device(&Map::new(), b, &house), &b.name, &marked),
            };
            bridged(agents.as_ref(), call, None)
        });
        let answers = join_all(asked).await;
        Tried::of(bulbs.into_iter().map(|b| b.name).zip(answers))
    }
}

/// When each world's missing lights were last looked for.
#[derive(Default)]
pub struct Looks(HashMap<String, Instant>);

impl Looks {
    /// Whether `world` is due a look at `now`, one being made `every` so
    /// often, which is noted when it is.
    pub fn due(&mut self, world: &str, now: Instant, every: Duration) -> bool {
        let last = self.0.get(world);
        let due = last.is_none_or(|at| now.duration_since(*at) >= every);
        if due {
            self.0.insert(world.to_string(), now);
        }
        due
    }

    /// Look for `hosted`'s missing lights when it is time to, beside the show,
    /// which plays on meanwhile; `gone` when a bulb has stopped answering.
    pub(super) fn look(
        &mut self,
        rt: &Arc<Runtime>,
        hosted: &Arc<Hosted>,
        following: bool,
        gone: bool,
    ) {
        let lit = hosted.sim(|s| s.lights.playing.is_some());
        let every = match following {
            true => LOOK_EVERY,
            false => LOOK_AT_HOME,
        };
        let missing = (following || lit) && (gone || rt.lights_missing(hosted));
        if missing && self.due(hosted.id(), Instant::now(), every) {
            let (rt, hosted) = (rt.clone(), hosted.clone());
            tokio::spawn(async move { rt.look_for_lights(&hosted).await });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answers(of: &[(&str, bool, &str)]) -> Tried {
        Tried::of(
            of.iter()
                .map(|(n, ok, line)| (n.to_string(), (*ok, line.to_string()))),
        )
    }

    /// **Lights that refuse a change are trouble, said with why**; one that
    /// says nothing is off at the wall, and is none.
    #[test]
    fn a_refusal_is_trouble_and_silence_is_not() {
        let t = answers(&[
            ("a", true, "The a takes a change."),
            ("b", false, "the bulb at 192.168.0.5 did not answer"),
        ]);
        assert_eq!(t.trouble(), None);
        assert_eq!(
            t.line(),
            "1 of 2 lights take a change. No answer from b: off at the wall, or gone from the \
             network."
        );
        let t = answers(&[
            ("a", false, "the a takes only a signed change"),
            ("b", false, "the b takes only a signed change"),
        ]);
        assert_eq!(
            t.trouble().unwrap(),
            "2 of 2 lights refuse a change: the a takes only a signed change"
        );
        assert_eq!(
            t.line(),
            "2 of 2 lights refuse a change: the a takes only a signed change."
        );
    }

    /// **The missing are looked for at once, then every five minutes**, each
    /// world on its own.
    #[test]
    fn the_missing_are_looked_for_every_five_minutes() {
        let (mut l, now) = (Looks::default(), Instant::now());
        assert!(l.due("moon", now, LOOK_EVERY));
        assert!(!l.due("moon", now + Duration::from_secs(299), LOOK_EVERY));
        assert!(l.due("mars", now + Duration::from_secs(299), LOOK_EVERY));
        assert!(!l.due("moon", now + LOOK_EVERY, LOOK_AT_HOME));
        assert!(l.due("moon", now + LOOK_EVERY, LOOK_EVERY));
    }
}
