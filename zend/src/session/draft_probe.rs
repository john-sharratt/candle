//! Backs `POST /v1/substrate/zend/calibrations/probe`: sections' drafts asked
//! under each framing named, all at once, read back and grounded, nothing
//! sealed (`calibrate::draft_probe`).

use serde::{Deserialize, Serialize};

use super::*;
use crate::calibrate::draft_probe::{probe, DraftProbe};
use crate::calibrate::framing::Framing;

/// The most drafts one probe asks: each is a turn of a few thousand tokens.
pub const MAX_DRAFTS: usize = 64;

/// One section to draft: the file by workspace path, the section from 0.
#[derive(Debug, Clone, Deserialize)]
pub struct ProbeUnit {
    pub path: String,
    pub section: usize,
}

/// Every unit drafted under every framing.
#[derive(Debug, Clone, Deserialize)]
pub struct ProbeReq {
    pub units: Vec<ProbeUnit>,
    pub framings: Vec<Framing>,
}

/// One draft's outcome: what it wrote, or why it did not.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum ProbeOutcome {
    Drafted(DraftProbe),
    Failed {
        path: String,
        section: usize,
        framing: Framing,
        error: String,
    },
}

impl ZendSession {
    /// Draft every unit of `req` under every framing, together. `None` while
    /// the model is not loaded.
    pub fn probe_drafts(&self, req: &ProbeReq) -> Option<anyhow::Result<Vec<ProbeOutcome>>> {
        let state = self.inference.load_full()?;
        let n = req.units.len() * req.framings.len();
        if n == 0 || n > MAX_DRAFTS {
            return Some(Err(anyhow::anyhow!(
                "{n} drafts asked: a probe asks 1..={MAX_DRAFTS}"
            )));
        }
        let Some(spec) = state
            .branch_layers
            .iter()
            .find_map(|(il, _)| il.calibrate.as_deref())
        else {
            return Some(Err(anyhow::anyhow!("no layer declares a calibration")));
        };
        let asks: Vec<(&ProbeUnit, &Framing)> = req
            .units
            .iter()
            .flat_map(|u| req.framings.iter().map(move |f| (u, f)))
            .collect();
        let outcomes = std::thread::scope(|s| {
            let running: Vec<_> = asks
                .iter()
                .map(|&(u, f)| {
                    let state = &state;
                    s.spawn(move || {
                        probe(&state.engine, spec, &state.base_conv, &u.path, u.section, f)
                    })
                })
                .collect();
            running
                .into_iter()
                .zip(&asks)
                .map(|(h, &(u, f))| match h.join() {
                    Ok(Ok(drafted)) => ProbeOutcome::Drafted(drafted),
                    Ok(Err(e)) => ProbeOutcome::Failed {
                        path: u.path.clone(),
                        section: u.section,
                        framing: *f,
                        error: format!("{e:#}"),
                    },
                    Err(_) => ProbeOutcome::Failed {
                        path: u.path.clone(),
                        section: u.section,
                        framing: *f,
                        error: "the draft panicked".to_string(),
                    },
                })
                .collect()
        });
        Some(Ok(outcomes))
    }
}
