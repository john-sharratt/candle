//! The stereo found on the network by its model — the UPnP description it
//! serves, found by SSDP, so a new address from the router is followed —
//! read every [`EVERY`], and ridden
//! ([`super::ride`]): each move made, the stereo read again after it. What
//! it last said is published for `zenj_now`.

use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use chrono::{Local, NaiveDate};
use effector_bridge::profile::receiver::{input_name, Receiver, Status};
use effector_bridge::proto::ssdp::{devices, Description};
use serde::Deserialize;
use tokio::time::{interval, MissedTickBehavior};

use super::plan::{LevelCfg, Plan};
use super::ride::{Move, Rider};

/// How often the stereo is read and ridden.
pub const EVERY: Duration = Duration::from_secs(30);
/// How long the search listens for answers.
const SEARCH: Duration = Duration::from_millis(2500);
/// How long a device is given to serve its description.
const DESCRIBE: Duration = Duration::from_secs(3);
/// The most moves made at one look: on, input, a volume step, and one spare.
const MOVES: usize = 4;

/// The stereo, as the config writes it.
#[derive(Debug, Clone, Deserialize)]
pub struct StereoCfg {
    /// Its model as its UPnP description names it, `VSX-935`.
    pub model: String,
    /// The input the FLX4 is cabled to, `cd`.
    pub input: String,
    /// The night's volume plan.
    pub volume: Vec<LevelCfg>,
}

impl StereoCfg {
    /// The rider for the night starting on `night`.
    pub fn rider(&self, night: NaiveDate) -> Result<Rider, String> {
        let input = input_name(&self.input)
            .ok_or_else(|| format!("the stereo has no input `{}`", self.input))?;
        Ok(Rider::new(Plan::of(night, &self.volume)?, input))
    }
}

/// Where the device whose model is `model` is, among `found`.
pub fn named(found: &[(Ipv4Addr, Description)], model: &str) -> Option<Ipv4Addr> {
    found
        .iter()
        .find(|(_, d)| d.model.eq_ignore_ascii_case(model))
        .map(|(at, _)| *at)
}

/// Every UPnP device on the house's network, described.
async fn search() -> Result<Vec<(Ipv4Addr, Description)>, String> {
    devices(SEARCH, DESCRIBE).await.map_err(|e| e.to_string())
}

/// The stereo `cfg` names, ridden by `rider` until the process ends, each
/// look's line stored in `said`.
pub async fn run(cfg: StereoCfg, mut rider: Rider, said: Arc<ArcSwap<Option<String>>>) {
    let mut at: Option<Ipv4Addr> = None;
    let mut tick = interval(EVERY);
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        let line = look(&cfg, &mut rider, &mut at).await;
        said.store(Arc::new(Some(line)));
    }
}

/// One look: the stereo found if it is not known, read, and ridden.
async fn look(cfg: &StereoCfg, rider: &mut Rider, at: &mut Option<Ipv4Addr>) -> String {
    let model = &cfg.model;
    let address = match *at {
        Some(a) => a,
        None => match search().await.map(|found| named(&found, model)) {
            Ok(Some(a)) => *at.insert(a),
            Ok(None) => return format!("No {model} answers on the network."),
            Err(e) => return format!("The network could not be asked for the {model}: {e}"),
        },
    };
    let r = Receiver::found(address);
    let mut s = match read(&r, at).await {
        Ok(s) => s,
        Err(e) => return format!("The {model} at {address} did not answer: {e}"),
    };
    for _ in 0..MOVES {
        let Some(m) = rider.next(Local::now(), &s) else {
            break;
        };
        let made = match m {
            Move::PowerOn => r.power_on().await.map(drop),
            Move::Input => r.set_input(&cfg.input).await.map(drop),
            Move::Volume(level) => r.set_volume(level).await.map(drop),
        };
        if let Err(e) = made {
            tracing::warn!("the stereo did not take {m:?}: {e}");
            break;
        }
        tracing::info!("the stereo: {m:?}");
        s = match read(&r, at).await {
            Ok(s) => s,
            Err(e) => return format!("The {model} at {address} did not answer: {e}"),
        };
        rider.done(m, &s);
    }
    rider.line(Local::now(), &s)
}

/// The stereo's status; its address forgotten when it does not answer, so
/// the next look finds it again.
async fn read(r: &Receiver, at: &mut Option<Ipv4Addr>) -> Result<Status, String> {
    let read = r.status().await.map_err(|e| e.to_string());
    if read.is_err() {
        *at = None;
    }
    read
}

/// What `zenj stereo` prints: every UPnP device on the network, and the one
/// `cfg` names read with the plan beside it. Nothing is moved.
pub async fn say(cfg: &StereoCfg, night: NaiveDate) -> Result<String, String> {
    let rider = cfg.rider(night)?;
    let found = search().await?;
    let mut out: Vec<String> = found
        .iter()
        .map(|(at, d)| format!("{} {} \"{}\" at {at}", d.maker, d.model, d.friendly))
        .collect();
    let Some(at) = named(&found, &cfg.model) else {
        out.push(format!("no {} answers", cfg.model));
        return Ok(out.join("\n"));
    };
    let s = Receiver::found(at)
        .status()
        .await
        .map_err(|e| e.to_string())?;
    out.push(rider.line(Local::now(), &s));
    Ok(out.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The stereo is the device its model names**, matched case-blind,
    /// whatever it calls itself — the VSX-935 calls itself "Living Room
    /// speaker" (2026-12-03).
    #[test]
    fn the_stereo_is_the_device_its_model_names() {
        let device = |maker: &str, model: &str, friendly: &str| Description {
            maker: maker.into(),
            model: model.into(),
            friendly: friendly.into(),
            ..Description::default()
        };
        let found = [
            (
                Ipv4Addr::new(192, 168, 1, 180),
                device("Sonos, Inc.", "Sonos Era 100", "Kitchen"),
            ),
            (
                Ipv4Addr::new(192, 168, 1, 122),
                device("Pioneer", "VSX-935", "Living Room speaker"),
            ),
        ];
        assert_eq!(
            named(&found, "vsx-935"),
            Some(Ipv4Addr::new(192, 168, 1, 122))
        );
        assert_eq!(named(&found, "VSX-LX305"), None);
    }
}
