//! The stereo found on the network by its model — eISCP discovery, so a new
//! address from the router is followed — read every [`EVERY`], and ridden
//! ([`super::ride`]): each move made, the stereo read again after it. What
//! it last said is published for `zenj_now`.

use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use chrono::{Local, NaiveDate};
use effector_bridge::profile::receiver::{input_name, Receiver, Status};
use effector_bridge::proto::eiscp_discover::{discover, Found};
use serde::Deserialize;
use tokio::time::{interval, MissedTickBehavior};

use super::plan::{LevelCfg, Plan};
use super::ride::{Move, Rider};

/// How often the stereo is read and ridden.
pub const EVERY: Duration = Duration::from_secs(30);
/// How long discovery waits for answers.
const DISCOVERY: Duration = Duration::from_secs(2);
/// The most moves made at one look: on, input, a volume step, and one spare.
const MOVES: usize = 4;

/// The stereo, as the config writes it.
#[derive(Debug, Clone, Deserialize)]
pub struct StereoCfg {
    /// Its model as it answers discovery, `VSX-935`.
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

/// The receiver whose model is `model`, among those answering discovery.
pub async fn find(model: &str) -> Result<Option<Found>, String> {
    let found = discover(DISCOVERY).await.map_err(|e| e.to_string())?;
    Ok(found
        .into_iter()
        .find(|f| f.model.eq_ignore_ascii_case(model)))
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
        None => match find(model).await {
            Ok(Some(f)) => *at.insert(f.address),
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

/// What `zenj stereo` prints: every receiver answering discovery, and the
/// one `cfg` names read with the plan beside it. Nothing is moved.
pub async fn say(cfg: &StereoCfg, night: NaiveDate) -> Result<String, String> {
    let rider = cfg.rider(night)?;
    let found = discover(DISCOVERY).await.map_err(|e| e.to_string())?;
    let mut out: Vec<String> = found
        .iter()
        .map(|f| format!("{} answers at {}", f.model, f.address))
        .collect();
    let Some(f) = found
        .iter()
        .find(|f| f.model.eq_ignore_ascii_case(&cfg.model))
    else {
        out.push(format!("no {} answers", cfg.model));
        return Ok(out.join("\n"));
    };
    let s = Receiver::found(f.address)
        .status()
        .await
        .map_err(|e| e.to_string())?;
    out.push(rider.line(Local::now(), &s));
    Ok(out.join("\n"))
}
