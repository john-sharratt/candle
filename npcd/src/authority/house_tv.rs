//! The house's television, worked for a DJ's set (`docs/zenj.md` §14.2): the
//! world holds its pairing, so `zenj` says what it wants of it in its answers
//! on the lights' ask ([`super::light_wish`]), and the next ask says how it
//! stands. It is asked after only while `zenj` watches it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use agent::wire::BridgeCall;
use effector_bridge::profile::webos::Standing;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::terminals::with_device;
use crate::bridge::finding::WEBOS;
use crate::engine::runtime::Runtime;
use crate::sim::terminals::Device;
use crate::world::Hosted;

/// What an answer on the lights' ask wants of the television.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Wanted {
    /// The profile's acts to take, in order, each with its arguments.
    #[serde(default, rename = "do")]
    pub acts: Vec<TvAct>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TvAct {
    pub action: String,
    #[serde(flatten)]
    pub args: Map<String, Value>,
}

/// What `answer` wants of the television; `None` while it is not watched.
pub fn wanted(answer: &Value) -> Option<Wanted> {
    serde_json::from_value(answer.get("tv")?.clone()).ok()
}

/// The television as last read, while it is watched.
#[derive(Default)]
pub struct Tv {
    stands: Mutex<Option<Standing>>,
    watched: AtomicBool,
    busy: AtomicBool,
}

impl Tv {
    pub fn stands(&self) -> Option<Standing> {
        self.stands
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn set(&self, s: Option<Standing>) {
        *self.stands.lock().unwrap_or_else(PoisonError::into_inner) = s;
    }

    /// Nobody watches it: what was read of it is old from now on, and so is
    /// what is being read.
    pub fn forget(&self) {
        self.watched.store(false, Ordering::SeqCst);
        self.set(None);
    }

    /// Do what `want` asks of `hosted`'s television and read it, beside the
    /// ask that brought it; one at a time.
    pub fn work(self: &Arc<Self>, rt: &Arc<Runtime>, hosted: &Arc<Hosted>, want: Wanted) {
        self.watched.store(true, Ordering::SeqCst);
        if self.busy.swap(true, Ordering::SeqCst) {
            return;
        }
        let (tv, rt, hosted) = (self.clone(), rt.clone(), hosted.clone());
        tokio::spawn(async move {
            for act in want.acts {
                let (action, args) = (act.action.clone(), act.args);
                match rt.on_tv(&hosted, act.action, args).await {
                    Some((ok, line)) => tracing::info!(ok, "tv: {action} for the DJ: {line}"),
                    None => tracing::warn!("tv: {action} for the DJ: it cannot be reached"),
                }
            }
            let read = rt.on_tv(&hosted, "status".into(), Map::new()).await;
            if tv.watched.load(Ordering::SeqCst) {
                tv.set(read.map(|(ok, line)| Standing::of(ok, &line)));
            }
            tv.busy.store(false, Ordering::SeqCst);
        });
    }
}

impl Runtime {
    /// `action` on `hosted`'s paired television: whether it was done and what
    /// was said; `None` when there is none, or no agent to work it.
    async fn on_tv(
        &self,
        hosted: &Hosted,
        action: String,
        args: Map<String, Value>,
    ) -> Option<(bool, String)> {
        let (tv, house) = hosted.sim(|s| {
            let tv: Option<Device> = s
                .terminals
                .devices()
                .into_iter()
                .find(|d| d.finding.profile == WEBOS && !d.creds.is_empty())
                .cloned();
            (tv, s.terminals.house_creds(WEBOS))
        });
        let tv = tv?;
        let call = BridgeCall::Work {
            profile: WEBOS.to_string(),
            name: tv.name.clone(),
            address: tv.finding.address.clone(),
            action,
            args: with_device(&args, &tv, &house),
        };
        let (b, _) = self.agents()?.bridge_on(&call, None).await.ok()?;
        Some((b.ok, b.line))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// **An answer says what it wants of the television**, and one that says
    /// nothing of it does not watch it.
    #[test]
    fn an_answer_says_what_it_wants() {
        assert_eq!(wanted(&json!({"set": "on"})), None);
        assert_eq!(wanted(&json!({"tv": {}})), Some(Wanted::default()));
        let w = wanted(&json!({"tv": {"do": [
            {"action": "on"},
            {"action": "launch", "app": "hdmi2"}
        ]}}))
        .unwrap();
        assert_eq!(w.acts[0].action, "on");
        assert!(w.acts[0].args.is_empty());
        assert_eq!(w.acts[1].args.get("app"), Some(&json!("hdmi2")));
    }
}
