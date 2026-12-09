//! Answers `POST /v1/substrate/zend/lock-score`: the base conversation's probe
//! captures each question, or the question brings its own signatures, and the
//! engine scores them by the phase lock against the knowledge base
//! (`candle_conversation::ProbeCtx::lock_score`).

use super::*;
use crate::api::lock_score::{
    CandidatesView, DumpFileView, DumpRowView, DumpRunView, DumpSectionView, LockLaunchView,
    LockQuestionReq, LockQuestionView, LockRunView, LockScoreReq, LockScoreView,
};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::provenance::sig_v2::{decode_records, SigRecord};
use candle_conversation::{LockOptions, LockQuestion, LockReport};

/// A question's own records from its request: base64 of a PSV2 history, its
/// first `tokens` of them. `Ok(None)` when it brings none.
fn brought_records(q: &LockQuestionReq) -> Result<Option<Vec<SigRecord>>, String> {
    let Some(b64) = &q.sigs else {
        return Ok(None);
    };
    let bytes = STANDARD
        .decode(b64)
        .map_err(|e| format!("{}: its signatures are not base64: {e}", q.id))?;
    let mut recs = decode_records(&bytes)
        .map_err(|e| format!("{}: its signatures are not a history: {e:?}", q.id))?;
    if let Some(n) = q.tokens {
        if n > recs.len() {
            return Err(format!(
                "{}: {n} question tokens, but {} signatures",
                q.id,
                recs.len()
            ));
        }
        recs.truncate(n);
    }
    Ok(Some(recs))
}

fn failed(error: String) -> LockScoreView {
    LockScoreView {
        error: Some(error),
        questions: Vec::new(),
        pool_sections: 0,
        pool_files: 0,
        pool_ms: 0.0,
        launches: Vec::new(),
        spreads: Vec::new(),
    }
}

impl ZendSession {
    /// `None` until the model is loaded; a failed pass answers its error.
    pub fn substrate_lock_score(&self, req: LockScoreReq) -> Option<LockScoreView> {
        let state = self.inference.load_full()?;
        let mut questions: Vec<LockQuestion> = Vec::with_capacity(req.questions.len());
        for q in &req.questions {
            let records = match brought_records(q) {
                Ok(r) => r,
                Err(e) => return Some(failed(e)),
            };
            questions.push(LockQuestion {
                id: q.id.clone(),
                text: q.text.clone(),
                answers: q.answers.clone(),
                records,
            });
        }
        let opts = LockOptions {
            decode: req.decode.max(1),
            top: req.top,
            max_depth: req.max_depth,
            check: req.check,
            dump: req.dump,
        };
        let ctx = { state.base_conv.probe_ctx() };
        Some(match ctx.lock_score(&questions, opts) {
            Ok(report) => view(report),
            Err(e) => {
                tracing::warn!("lock score failed: {e:#}");
                failed(format!("{e:#}"))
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
                checked: q.checked,
                clamped: q.clamped,
                answer_float: q.answer_float,
                mismatches: q
                    .mismatches
                    .into_iter()
                    .map(|m| (m.path, m.device, m.host))
                    .collect(),
                window: q.window,
                runs: q
                    .runs
                    .into_iter()
                    .map(|r| LockRunView {
                        path: r.path,
                        answer: r.answer,
                        score: r.score,
                        rows: (r.rows.start, r.rows.end),
                        question: r.question,
                        text: r.text,
                        context: r.context,
                    })
                    .collect(),
                candidates: q.candidates.map(|c| CandidatesView {
                    rows: c
                        .rows
                        .into_iter()
                        .map(|r| DumpRowView {
                            token: r.token,
                            text: r.text,
                            scales: r.scales,
                            sd: r.sd,
                            count: r.count,
                            df: r.df,
                        })
                        .collect(),
                    files: c
                        .files
                        .into_iter()
                        .map(|f| DumpFileView {
                            path: f.path,
                            answer: f.answer,
                            score: f.score,
                            rank: f.rank,
                            exact_value: f.exact_value,
                            sections: f
                                .sections
                                .into_iter()
                                .map(|s| DumpSectionView {
                                    score: s.score,
                                    tokens: s.tokens,
                                    runs: s
                                        .runs
                                        .into_iter()
                                        .map(|r| DumpRunView {
                                            rows: (r.rows.start, r.rows.end),
                                            tokens: (r.tokens.start, r.tokens.end),
                                            values: r.values,
                                        })
                                        .collect(),
                                    exact_rows: (s.exact.rows.start, s.exact.rows.end),
                                    exact_tokens: (s.exact.tokens.start, s.exact.tokens.end),
                                })
                                .collect(),
                        })
                        .collect(),
                }),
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
        spreads: report
            .spreads
            .into_iter()
            .map(|s| (s.device, s.host))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::provenance::sig_v2::encode_history;
    use candle_conversation::provenance::sig_v2::models::qwen4exp;

    fn req(sigs: Option<String>, tokens: Option<usize>) -> LockQuestionReq {
        LockQuestionReq {
            id: "e01".into(),
            text: String::new(),
            answers: Vec::new(),
            sigs,
            tokens,
        }
    }

    /// **A question's own signatures are its first `tokens` records**; none
    /// brought is none; more tokens than records, or bytes that are no
    /// history, are refused by name.
    #[test]
    fn a_questions_own_signatures_are_its_first_tokens() {
        let mut recs = vec![SigRecord::default(); 5];
        for (i, r) in recs.iter_mut().enumerate() {
            r.0[8] = i as u8;
        }
        let b64 = STANDARD.encode(encode_history(&qwen4exp::params(), &recs));
        let got = brought_records(&req(Some(b64.clone()), Some(3)))
            .unwrap()
            .unwrap();
        assert_eq!(
            got.iter().map(|r| r.token()).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            brought_records(&req(Some(b64.clone()), None))
                .unwrap()
                .unwrap()
                .len(),
            5
        );
        assert_eq!(brought_records(&req(None, Some(3))).unwrap(), None);
        assert!(brought_records(&req(Some(b64), Some(6)))
            .unwrap_err()
            .contains("6 question tokens"));
        assert!(brought_records(&req(Some(STANDARD.encode(b"nope")), None))
            .unwrap_err()
            .contains("not a history"));
    }
}
