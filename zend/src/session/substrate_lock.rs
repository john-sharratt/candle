//! Answers `POST /v1/substrate/zend/lock-score`: the base conversation's probe
//! captures each question, and the engine scores them by the phase lock
//! against the knowledge base (`candle_conversation::ProbeCtx::lock_score`).

use super::*;
use crate::api::lock_score::{LockLaunchView, LockQuestionView, LockScoreReq, LockScoreView};
use candle_conversation::{LockQuestion, LockReport};

impl ZendSession {
    /// `None` until the model is loaded; a failed pass answers its error.
    pub fn substrate_lock_score(&self, req: LockScoreReq) -> Option<LockScoreView> {
        let state = self.inference.load_full()?;
        let questions: Vec<LockQuestion> = req
            .questions
            .into_iter()
            .map(|q| LockQuestion {
                id: q.id,
                text: q.text,
                answers: q.answers,
            })
            .collect();
        let ctx = { state.base_conv.probe_ctx() };
        let scored = ctx.lock_score(&questions, req.decode.max(1), req.top, req.max_depth);
        Some(match scored {
            Ok(report) => view(report),
            Err(e) => {
                tracing::warn!("lock score failed: {e:#}");
                LockScoreView {
                    error: Some(format!("{e:#}")),
                    questions: Vec::new(),
                    pool_sections: 0,
                    pool_files: 0,
                    pool_ms: 0.0,
                    launches: Vec::new(),
                }
            }
        })
    }
}

fn view(report: LockReport) -> LockScoreView {
    LockScoreView {
        error: None,
        questions: report
            .questions
            .into_iter()
            .map(|q| LockQuestionView {
                id: q.id,
                rows: q.rows,
                capture_ms: q.capture_ms,
                answer_rank: q.answer_rank,
                answer_scores: q.answer_scores,
                top: q.top,
                locked_files: q.locked_files,
            })
            .collect(),
        pool_sections: report.pool_sections,
        pool_files: report.pool_files,
        pool_ms: report.pool_ms,
        launches: report
            .launches
            .into_iter()
            .map(|l| LockLaunchView {
                rows: l.sd.len() / 3,
                tokens: l.tokens,
                pages: l.pages,
                uploaded_turns: l.uploaded_turns,
                uploaded_bytes: l.uploaded_bytes,
                gallery_bytes: l.gallery_bytes,
                ensure_ms: l.ensure_ms,
                tables_ms: l.tables_ms,
                kernel_ms: l.kernel_ms,
                sd: l.sd,
            })
            .collect(),
    }
}
