//! The stereo and the television looked at every [`EVERY`] by the world's
//! leaseholder (`docs/house_modes.md` §3.3): the television switched to the
//! picture that goes with the stereo's source, and whether it is watched kept
//! with the house, for the lights ([`super::looks`]). What to do is
//! [`crate::house::screens`]'; this reads and works the two devices.
//!
//! Neither is ever turned on or off from here. The television is read only
//! while the stereo is on a source the house's table names, or off where it
//! names `standby`. The watching mode turns the stereo off itself to watch the
//! television alone, so in it the stereo off changes nothing.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use effector_bridge::profile::receiver::source_said;
use effector_bridge::profile::webos::Standing;
use serde_json::{Map, Value};
use tokio::time::{interval, MissedTickBehavior};

use crate::bridge::finding::RECEIVER;
use crate::engine::runtime::Runtime;
use crate::house::screens::{named, Screens};
use crate::house::Mode;
use crate::world::Hosted;

/// How often the two are looked at.
pub const EVERY: Duration = Duration::from_secs(4);

/// Keep the television on the stereo's source in every world this member
/// holds, for as long as the daemon runs.
pub async fn keep(rt: Arc<Runtime>) {
    let mut tick = interval(EVERY);
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut known: BTreeMap<String, Screens> = BTreeMap::new();
    loop {
        tick.tick().await;
        if rt.stopping() {
            return;
        }
        for world in rt.hosted.ids() {
            if !rt.standing.role(&world).is_authority() {
                known.remove(&world);
                continue;
            }
            if let Some(hosted) = rt.hosted.get(&world) {
                rt.look_at_screens(&hosted, known.entry(world).or_default())
                    .await;
            }
        }
    }
}

impl Runtime {
    /// Look at world `hosted`'s stereo and television once, and do what
    /// `known` makes of them.
    async fn look_at_screens(&self, hosted: &Hosted, known: &mut Screens) {
        let table = hosted.sim(|s| s.house.table().map(|t| t.screens.clone()));
        let Some(table) = table.filter(|t| !t.is_empty()) else {
            if hosted.sim(|s| s.house.watched) {
                hosted.with_sim(|s| s.house.watched = false);
            }
            return;
        };
        let stereo = self
            .on_device(
                hosted,
                RECEIVER,
                |d| d.finding.profile == RECEIVER,
                "status".into(),
                Map::new(),
            )
            .await;
        let Some(source) = stereo.and_then(|(ok, line)| ok.then(|| source_said(&line))?) else {
            return;
        };
        let alone = source.is_none() && hosted.sim(|s| s.house.mode() == Some(Mode::Watching));
        let tv = match !alone && table.contains_key(named(source.as_deref())) {
            true => self
                .on_tv(hosted, "status".into(), Map::new())
                .await
                .map(|(ok, line)| Standing::of(ok, &line)),
            false => None,
        };
        let step = known.step(&table, source.as_deref(), tv.as_ref());
        if hosted.sim(|s| s.house.watched) != step.watched {
            hosted.with_sim(|s| s.house.watched = step.watched);
            tracing::info!(watched = step.watched, ?source, "house: the television");
        }
        let Some(input) = step.input else {
            return;
        };
        let args = Map::from_iter([("input".to_string(), Value::from(input.clone()))]);
        match self.on_tv(hosted, "input".into(), args).await {
            Some((true, line)) => {
                tracing::info!(?source, "house: the television to {input}: {line}")
            }
            other => {
                known.refused();
                tracing::warn!(?source, "house: the television to {input}: {other:?}");
            }
        }
    }
}
