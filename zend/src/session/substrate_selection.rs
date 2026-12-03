//! Answers `POST /v1/substrate/zend/selection-probe`: the base conversation's
//! probe captures each question, and the engine runs it through the three
//! phases of selection (`candle_conversation::ProbeCtx::selection_probe`).

use super::*;
use crate::api::selection_probe::{SelectionAnswer, SelectionProbeReq, SelectionTimingsView};
use candle_conversation::{SelectionOptions, SelectionQuestion};

impl ZendSession {
    /// `None` until the model is loaded; a failed probe answers its error.
    pub fn substrate_selection_probe(&self, req: SelectionProbeReq) -> Option<SelectionAnswer> {
        let state = self.inference.load_full()?;
        let questions: Vec<SelectionQuestion> = req
            .questions
            .into_iter()
            .map(|q| SelectionQuestion {
                id: q.id,
                text: q.text,
                answers: q.answers,
            })
            .collect();
        let opts = SelectionOptions {
            decode: req.decode.max(1),
            max_depth: req.max_depth,
        };
        let ctx = { state.base_conv.probe_ctx() };
        Some(match ctx.selection_probe(&questions, opts) {
            Ok(report) => {
                let t = report.timings;
                SelectionAnswer::Dump {
                    bytes: report.dump.encode(),
                    timings: SelectionTimingsView {
                        capture_ms: t.capture_ms,
                        pool_ms: t.pool_ms,
                        lock_ms: t.lock_ms,
                        reverse_ms: t.reverse_ms,
                        forward_ms: t.forward_ms,
                        forward_keys_ms: t.forward_keys_ms,
                        forward_card_ms: t.forward_card_ms,
                        strips_built: t.strips_built,
                        k_written: t.k_written,
                        sections: t.sections,
                        tokens: t.tokens,
                    },
                }
            }
            Err(e) => {
                tracing::warn!("selection probe failed: {e:#}");
                SelectionAnswer::Failed(format!("{e:#}"))
            }
        })
    }
}
