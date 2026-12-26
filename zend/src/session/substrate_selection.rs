//! Answers `POST /v1/substrate/zend/selection-probe`: the base conversation's
//! probe captures each question, and the engine runs it through the three
//! phases of selection (`candle_conversation::ProbeCtx::selection_probe`)
//! under the settings the request names over production's.

use super::*;
use crate::api::selection_probe::{SelectionAnswer, SelectionProbeReq, SelectionTimingsView};
use candle_conversation::provenance::sig_v2::lock_score::THETA;
use candle_conversation::provenance::sig_v2::lock_weights::LOCK_BETA;
use candle_conversation::provenance::three_phase::dials::Dials;
use candle_conversation::provenance::three_phase::readings::Agg;
use candle_conversation::{SelectionOptions, SelectionQuestion};

/// The settings `req` asks to place under: production's, each one it names
/// replaced.
pub fn requested_dials(req: &SelectionProbeReq) -> Dials {
    let mut d = Dials::production();
    if let Some(v) = req.shortlist {
        d.shortlist = v;
    }
    if let Some(v) = req.reverse_temp {
        d.reverse_temp = v;
    }
    if let Some(v) = &req.reverse_layers {
        d.reverse_layers = v.clone();
    }
    if let Some(v) = req.cut_tau {
        d.cut_tau = v;
    }
    if let Some(v) = req.cut_prior {
        d.cut_prior = v;
    }
    if let Some(v) = req.forward_temp {
        d.forward_temp = v;
    }
    if let Some(v) = req.forward_top {
        d.forward_agg = match v {
            0 => Agg::Mean,
            k => Agg::Top(k),
        };
    }
    if let Some(v) = req.cut_spares {
        d.cut_spares = v;
    }
    if let Some(v) = req.order_prior {
        d.order_prior = v;
    }
    if let Some(v) = req.order_size {
        d.order_size = v;
    }
    if let Some(v) = req.budget {
        d.budget = v;
    }
    if let Some(v) = req.lock_reserve {
        d.lock_reserve = v;
    }
    if let Some(v) = req.exact_weight {
        d.exact_weight = v;
    }
    d
}

impl ZendSession {
    /// `None` until the model is loaded; a failed probe answers its error.
    pub fn substrate_selection_probe(&self, req: SelectionProbeReq) -> Option<SelectionAnswer> {
        let state = self.inference.load_full()?;
        let opts = SelectionOptions {
            decode: req.decode.max(1),
            max_depth: req.max_depth,
            dials: requested_dials(&req),
            theta: req.theta.unwrap_or(THETA),
            beta: req.lock_beta.unwrap_or(LOCK_BETA),
            questions_per_section: req.questions_per_section,
        };
        let questions: Vec<SelectionQuestion> = req
            .questions
            .into_iter()
            .map(|q| SelectionQuestion {
                id: q.id,
                text: q.text,
                answers: q.answers,
            })
            .collect();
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
                        exact_ms: t.exact_ms,
                        reverse_ms: t.reverse_ms,
                        forward_ms: t.forward_ms,
                        forward_keys_ms: t.forward_keys_ms,
                        forward_card_ms: t.forward_card_ms,
                        strips_built: t.strips_built,
                        k_written: t.k_written,
                        sections: t.sections,
                        tokens: t.tokens,
                        forward_sections: t.forward_sections,
                        calibrations: t.calibrations,
                        gallery_bytes: t.gallery_bytes,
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

#[cfg(test)]
mod tests {
    use super::*;

    /// **A request places under production's settings, each one it names
    /// replaced.**
    #[test]
    fn a_request_replaces_only_the_settings_it_names() {
        let req: SelectionProbeReq = serde_json::from_str(
            r#"{"questions": [], "cut_tau": 0.5, "cut_prior": 0, "cut_spares": 7, "forward_top": 5,
                "order_prior": 0, "order_size": 1, "lock_reserve": 4, "exact_weight": 0}"#,
        )
        .unwrap();
        let d = requested_dials(&req);
        let p = Dials::production();
        assert_eq!(d.cut_tau, 0.5);
        assert_eq!(d.cut_prior, 0.0);
        assert_eq!(d.cut_spares, 7);
        assert_eq!((d.order_prior, d.order_size), (0.0, 1.0));
        assert_eq!(d.forward_agg, Agg::Top(5));
        assert_eq!(d.lock_reserve, 4);
        assert_eq!(d.exact_weight, 0.0);
        assert_eq!(
            (d.shortlist, d.reverse_temp, d.forward_temp, d.budget),
            (p.shortlist, p.reverse_temp, p.forward_temp, p.budget)
        );
    }
}
