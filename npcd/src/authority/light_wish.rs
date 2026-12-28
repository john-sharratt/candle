//! The room's lights switched from the DJ's page (`docs/zenj.md` §14.1): the
//! world's leaseholder keeps an ask open on the bus's [`LIGHTS_TOPIC`], saying
//! how the lights stand and what they play on which floor ([`Staged`]), which
//! the page draws, and `zenj` answers it when an admin on the page wants them
//! otherwise.
//!
//! **On** is the lights following the music (`docs/house_lights.md` §6.9):
//! the house's look between tracks, the show while one plays. **House** is
//! the look alone, whatever show had the room ended. **Off** is
//! every light of the house's rooms dark, the music no longer followed. The
//! dark is a script on the show's own timeline, so it is kept as any show is
//! — the house's look waits behind it — and `lights_stop` ends it too.

use std::sync::Arc;
use std::time::Duration;

use cluster::member::AppMember;
use effector_bridge::show::arrange::Planned;
use effector_bridge::show::conductor::When;
use effector_bridge::show::floor::{floor, Lights, Staged};
use effector_bridge::show::light::Light;
use effector_bridge::show::transition::Transition;
use host::cluster::bus::{ask, Unasked};
use serde_json::{json, Value};

use super::house_tv::{self, Tv};
use super::light_show::{hand_back, unix_ms};
use super::looks::{on_stage, Stage};
use crate::engine::runtime::Runtime;
use crate::house::rooms::{HOUSE, PLAN};
use crate::sim::light_show::LightShow;
use crate::world::Hosted;

/// What the page's wish for the lights is asked on.
pub const LIGHTS_TOPIC: &str = "dj/lights";

/// How long `zenj` may hold an ask open before answering with nothing: what
/// the page draws is as old as this at most, as the music's feed is.
const HOLD: Duration = Duration::from_secs(2);

/// How long past the hold the gateway waits for its answer.
const MARGIN: Duration = Duration::from_secs(2);

/// How long to wait before asking again when nothing listens, or when this
/// member holds no house.
const IDLE: Duration = Duration::from_secs(5);

/// How long the room takes to go dark, or to come back, in beats at
/// [`DARK_SCORE`]'s tempo of one a second.
const FADE: f64 = 2.0;

/// What the dark is called on the timeline.
const DARK: &str = "lights off";

/// The dark: nothing lit, over and over.
const DARK_SCORE: &str = "tempo 60\n8 bars: black";

/// How `show` stands at `now`.
pub fn stands(show: &LightShow, now: f64) -> Lights {
    let on = show.playing.as_ref().and_then(|p| p.timeline.playing(now));
    match (on, show.following) {
        (Some(DARK), _) => Lights::Off,
        (_, true) => Lights::On,
        _ => Lights::House,
    }
}

/// What an answer on [`LIGHTS_TOPIC`] wants of the lights; `None` for one
/// that wants nothing.
pub fn wanted(answer: &Value) -> Option<Lights> {
    serde_json::from_value(answer.get("set")?.clone()).ok()
}

/// The room dark from `now`, everything scheduled let go. Whether it was not
/// already.
pub fn darken(show: &mut LightShow, now: f64, lights: &[Light]) -> Result<bool, String> {
    if stands(show, now) == Lights::Off {
        return Ok(false);
    }
    let dark = Planned {
        name: DARK.into(),
        score: DARK_SCORE.into(),
        when: When::Interrupt,
        repeat: true,
        transition: Transition::Fade(FADE),
    };
    let p = show.playing_mut();
    p.timeline.ask(now, &dark, lights)?;
    p.song = None;
    p.mood = None;
    Ok(true)
}

/// Any show ended at `now`, the dark too: the room handed back to the house.
/// Whether one had it.
pub fn go_home(show: &mut LightShow, now: f64, lights: &[Light]) -> Result<bool, String> {
    if on_stage(show, now) != Stage::Show {
        return Ok(false);
    }
    hand_back(show, now, Transition::Fade(FADE), lights).map(|()| true)
}

/// The dark ended at `now`: the room handed back to the house. Whether it was
/// dark.
pub fn relight(show: &mut LightShow, now: f64, lights: &[Light]) -> Result<bool, String> {
    if stands(show, now) != Lights::Off {
        return Ok(false);
    }
    hand_back(show, now, Transition::Fade(FADE), lights).map(|()| true)
}

impl Runtime {
    /// The worlds this member holds that keep the house's lights.
    fn lit_houses(&self) -> Vec<Arc<Hosted>> {
        self.hosted
            .ids()
            .into_iter()
            .filter(|w| self.standing.role(w).is_authority())
            .filter_map(|w| self.hosted.get(&w))
            .filter(|h| h.sim(|s| s.lights.look.is_some() || s.lights.following))
            .collect()
    }

    /// World `hosted`'s floor and what its lights play; `None` when its rooms
    /// cannot be read.
    fn staged(&self, hosted: &Hosted) -> Option<Staged> {
        let mind = self.mind_files()?;
        let rooms = mind.list(HOUSE);
        let floor = rooms.iter().find_map(|room| {
            let path = format!("{HOUSE}/{}/{PLAN}", room.strip_suffix('/')?);
            floor(&path, &mind.read(&path)?).ok()
        })?;
        Some(Staged {
            floor,
            lights: self.placed(hosted).ok()?.lights(),
            timeline: hosted
                .sim(|s| s.lights.playing.as_ref().map(|p| p.timeline.clone()))
                .unwrap_or_default(),
        })
    }

    /// Switch world `hosted`'s lights as `want` says.
    async fn switch_lights(&self, hosted: &Hosted, want: Lights) -> (bool, String) {
        match want {
            Lights::Off => {
                hosted.with_sim(|s| s.lights.following = false);
                self.change_show(hosted, "The lights are off already.", darken)
                    .await
            }
            Lights::On => {
                hosted.with_sim(|s| s.lights.following = true);
                self.change_show(hosted, "The lights were not off.", relight)
                    .await
            }
            Lights::House => {
                hosted.with_sim(|s| s.lights.following = false);
                self.change_show(hosted, "The lights were the house's own.", go_home)
                    .await
            }
        }
    }
}

/// Keep the page's wish asked after for as long as the daemon runs, while
/// this member holds a house with lights, and carry each out.
pub async fn wishes(rt: Arc<Runtime>, member: Arc<AppMember>) {
    let tv = Arc::new(Tv::default());
    loop {
        if rt.stopping() {
            return;
        }
        let houses = rt.lit_houses();
        let Some(first) = houses.first() else {
            tokio::time::sleep(IDLE).await;
            continue;
        };
        let now = unix_ms();
        let id = format!("{:x}", now as u64);
        let reply = format!("{LIGHTS_TOPIC}/result/{id}");
        let payload = json!({
            "id": id,
            "wait_ms": HOLD.as_millis() as u64,
            "lights": first.sim(|s| stands(&s.lights, now)),
            "staged": rt.staged(first),
            "trouble": first.sim(|s| s.lights.trouble.clone()),
            "tv": tv.stands(),
        });
        let answer = match ask(&member, LIGHTS_TOPIC, payload, &reply, HOLD + MARGIN).await {
            Ok(a) => a,
            Err(Unasked::Timeout) => continue,
            Err(e) => {
                tracing::debug!("lights: the DJ's page could not be asked after: {e:?}");
                tokio::time::sleep(IDLE).await;
                continue;
            }
        };
        match house_tv::wanted(&answer) {
            Some(want) => tv.work(&rt, first, want),
            None => tv.forget(),
        }
        let Some(want) = wanted(&answer) else {
            continue;
        };
        for hosted in &houses {
            let (ok, line) = rt.switch_lights(hosted, want).await;
            tracing::info!(ok, ?want, "lights: switched for the DJ: {line}");
            if want == Lights::On {
                // Beside the next ask, which says how the lights stand while
                // the missing are looked for.
                let (rt, hosted) = (rt.clone(), hosted.clone());
                tokio::spawn(async move { rt.ready_lights(&hosted).await });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use effector_bridge::show::conductor::{Conductor, Drawings};
    use effector_bridge::show::render::Cell;
    use effector_bridge::show::timeline::Piece;

    use super::*;
    use crate::sim::light_show::LookOn;

    fn room() -> Vec<Light> {
        vec![Light {
            name: "wiz_0".into(),
            angle: 0.0,
            depth: 0.0,
            run: "lounge".into(),
            at: [0.0, 0.0],
        }]
    }

    /// **Off is dark and stays dark; on hands the room back to the house's
    /// look**, and each is a change only once.
    #[test]
    fn off_is_dark_until_on() {
        let mut show = LightShow {
            look: Some(LookOn {
                name: "evening".into(),
                mode: None,
                score: "tempo 60\n1 bar: white 2700 @0.5".into(),
                targets: BTreeMap::new(),
            }),
            ..LightShow::default()
        };
        assert_eq!(stands(&show, 0.0), Lights::House);
        assert_eq!(darken(&mut show, 1_000.0, &room()), Ok(true));
        assert_eq!(stands(&show, 90_000_000.0), Lights::Off, "a day on");
        assert_eq!(darken(&mut show, 2_000.0, &room()), Ok(false));
        assert_eq!(relight(&mut show, 3_000.0, &room()), Ok(true));
        assert_eq!(stands(&show, 3_000.0), Lights::House);
        let playing = show.playing.as_ref().unwrap();
        assert_eq!(playing.timeline.playing(3_000.0), Some("look: evening"));
        assert_eq!(relight(&mut show, 4_000.0, &room()), Ok(false));
        show.following = true;
        assert_eq!(stands(&show, 4_000.0), Lights::On);
    }

    /// **Given back to the house, a show ends with all that rode on it**: the
    /// look alone is left, whatever the DJ's hands had put over the show.
    #[test]
    fn a_show_goes_home_with_nothing_over_the_look() {
        let mut show = LightShow {
            look: Some(LookOn {
                name: "day".into(),
                mode: None,
                score: "tempo 60\n1 bar: white 5000 @0.5".into(),
                targets: BTreeMap::new(),
            }),
            following: true,
            ..LightShow::default()
        };
        assert_eq!(go_home(&mut show, 0.0, &room()), Ok(false), "nothing plays");
        let red = Planned {
            name: "peak".into(),
            score: "tempo 120\n1 bar: wash red".into(),
            when: When::Now,
            repeat: true,
            transition: Transition::Cut,
        };
        let pink = Piece::of("pink", "tempo 120\n1 bar: wash #ff00bf", &room()).unwrap();
        let t = &mut show.playing_mut().timeline;
        t.ask(0.0, &red, &room()).unwrap();
        t.overlay(0.0, 0.0, "blend", Some(pink), true);
        t.trim(0.0, 0.0, 0.4, 0.0);
        assert_eq!(go_home(&mut show, 1_000.0, &room()), Ok(true));
        let t = &show.playing.as_ref().unwrap().timeline;
        let drawn = Conductor::draw(t, &room(), &mut Drawings::default()).unwrap();
        assert_eq!(
            drawn.frame(9_000.0).unwrap().cells,
            [Cell::White {
                kelvin: 5000.0,
                level: 0.5
            }]
        );
        assert_eq!(go_home(&mut show, 9_000.0, &room()), Ok(false));
    }

    #[test]
    fn an_answer_wants_on_off_or_nothing() {
        assert_eq!(wanted(&json!({"set": "on"})), Some(Lights::On));
        assert_eq!(wanted(&json!({"set": "off"})), Some(Lights::Off));
        assert_eq!(wanted(&json!({})), None);
        assert_eq!(wanted(&json!({"set": "purple"})), None);
    }
}
