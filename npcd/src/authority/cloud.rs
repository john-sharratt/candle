//! The cloud over a house read for its day look (`docs/house_lights.md`
//! §4.2): asked for by the world's leaseholder alone, when the world's own
//! count says a reading is due and the sun is up, off the lights' keeping so
//! a slow answer holds up no light. A house whose day names no windows asks
//! for none.

use std::sync::Arc;
use std::time::Duration;

use reqwest::header::RETRY_AFTER;
use reqwest::Client;
use serde_json::Value;

use super::light_show::unix_ms;
use crate::house::looks::cloud::{address, percent_of};
use crate::house::looks::sun::up;
use crate::house::looks::Looks;
use crate::world::Hosted;

/// The longest an answer is waited for.
const WAIT: Duration = Duration::from_secs(10);

/// Why a reading was not had, and how long the service asked to be left.
struct Miss {
    why: String,
    wait_ms: Option<u64>,
}

impl Miss {
    fn of(why: impl ToString) -> Miss {
        Miss {
            why: why.to_string(),
            wait_ms: None,
        }
    }
}

/// The percent of the sky under cloud, read at `url`.
async fn read(url: &str) -> Result<u8, Miss> {
    let client = Client::builder().timeout(WAIT).build().map_err(Miss::of)?;
    let answer = client.get(url).send().await.map_err(Miss::of)?;
    let status = answer.status();
    if !status.is_success() {
        let wait_ms = answer
            .headers()
            .get(RETRY_AFTER)
            .and_then(|v| v.to_str().ok()?.trim().parse::<u64>().ok())
            .map(|s| s.saturating_mul(1000));
        return Err(Miss {
            why: format!("answered {status}"),
            wait_ms,
        });
    }
    let said: Value = answer.json().await.map_err(Miss::of)?;
    percent_of(&said).ok_or_else(|| Miss::of("the answer says no cloud"))
}

/// Read the cloud over `hosted`'s house when a reading is due at `now`.
pub(super) fn keep_cloud(hosted: &Arc<Hosted>, looks: &Looks, now: f64) {
    let p = &looks.place;
    if looks.day.windows.is_empty() || !up(p.lat, p.lon, now) {
        return;
    }
    if hosted.sim(|s| (now as u64) < s.lights.cloud.due) {
        return;
    }
    if !hosted.with_sim(|s| s.lights.cloud.take_turn(now as u64)) {
        return;
    }
    let (hosted, url) = (hosted.clone(), address(p.lat, p.lon));
    tokio::spawn(async move {
        let got = read(&url).await;
        let at = unix_ms() as u64;
        match got {
            Ok(percent) => {
                hosted.with_sim(|s| s.lights.cloud.had(percent, at));
                tracing::info!(percent, "lights: the cloud over the house read");
            }
            Err(miss) => {
                let due = hosted.with_sim(|s| {
                    s.lights.cloud.missed(at, miss.wait_ms);
                    s.lights.cloud.due
                });
                let minutes = due.saturating_sub(at) / 60_000;
                tracing::warn!(
                    minutes,
                    "lights: the cloud was not read, asked again after the wait: {}",
                    miss.why
                );
            }
        }
    });
}
