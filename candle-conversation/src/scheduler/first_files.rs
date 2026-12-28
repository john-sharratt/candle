//! The knowledge bases of the requests whose first readings stand, chosen
//! together (`docs/provenance_selection_v2.md` §9.10).
//!
//! A request's first reading stops at its boundary and its view waits there
//! ([`Scheduler::read_first`]). The views waiting are taken as one batch: each
//! one's question is read off its blocks here, and the three phases run for all
//! of them on a thread of their own, so the pool is walked once, a launch
//! carries every question, and the decodes stand still for the launches alone
//! ([`RemotePhases`]). What was chosen comes back as
//! [`SchedulerRequest::FirstFilesChosen`], and each reading is then scored and
//! its turn submitted again (`first_reading`). One batch runs at a time: the
//! requests that arrive meanwhile are the next.
//!
//! Chosen one after another on this thread, sixteen questions asked at once held
//! every decode for half a second each, and the last waited for all of them
//! (BlackWorld, 2026-12-28).

use std::collections::HashMap;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use super::*;
use crate::projection::{Builder, Conversation, TimelineId};
use crate::provenance::sig_v2::{active_params, SigParams};
use crate::provenance::three_phase::chosen::{FilesChoice, Question};
use crate::provenance::three_phase::run::Captured;

/// What a batch came to for each of its views.
pub(super) type ChosenFiles = Vec<(SequenceId, Result<FilesChoice, ConversationError>)>;

/// The first readings that wait for their knowledge base.
#[derive(Default)]
pub(super) struct FirstFiles {
    /// Stopped at their boundary, for the next batch.
    waiting: Vec<SequenceId>,
    /// The batch being chosen: each view's question, and when it was asked.
    choosing: HashMap<SequenceId, (Arc<Captured>, Instant)>,
    /// A batch is out: its answer has not come back.
    running: bool,
}

/// One question of a batch.
struct Asked {
    view: SequenceId,
    conversation: Conversation,
    projection: Arc<Builder>,
    target: TimelineId,
    captured: Captured,
}

/// A batch's answer on its way back. Dropping it sends it, whatever became of
/// the thread that held it — done, unwound by a panic, or never started — so
/// the views never wait on a batch that is gone.
struct Answer {
    tx: Sender<SchedulerRequest>,
    views: Vec<SequenceId>,
    chosen: Vec<Result<FilesChoice, ConversationError>>,
}

impl Drop for Answer {
    fn drop(&mut self) {
        let mut chosen = std::mem::take(&mut self.chosen).into_iter();
        let chosen = std::mem::take(&mut self.views)
            .into_iter()
            .map(|view| {
                let lost = || {
                    Err(first_reading_error(
                        "its batch ended before it was answered",
                    ))
                };
                (view, chosen.next().unwrap_or_else(lost))
            })
            .collect();
        // With the scheduler gone there is nobody to answer.
        let _ = self.tx.send(SchedulerRequest::FirstFilesChosen { chosen });
    }
}

/// A first reading's error, saying what failed.
pub(super) fn first_reading_error(why: impl std::fmt::Display) -> ConversationError {
    ConversationError::Other(format!("first reading: {why}"))
}

/// Choose for every question of `asked`, in its order: those of one substrate
/// together, since a substrate has a knowledge base of its own.
fn choose(
    asked: Vec<Asked>,
    params: &SigParams,
    launches: &RemotePhases<'_>,
) -> Vec<Result<FilesChoice, ConversationError>> {
    let mut out: Vec<Option<Result<FilesChoice, ConversationError>>> =
        asked.iter().map(|_| None).collect();
    let mut left: Vec<(usize, Asked)> = asked.into_iter().enumerate().collect();
    while let Some((_, first)) = left.first() {
        let conversation = first.conversation.clone();
        let (own, others): (Vec<_>, Vec<_>) = left
            .into_iter()
            .partition(|(_, a)| a.conversation.same_substrate(&conversation));
        left = others;
        let questions: Vec<Question<'_>> = own
            .iter()
            .map(|(_, a)| Question {
                schema: a.projection.schema(),
                target: a.target,
                captured: a.captured.clone(),
            })
            .collect();
        let chosen = conversation.choose_files(&questions, params, launches);
        for ((i, _), c) in own.iter().zip(chosen) {
            out[*i] = Some(c);
        }
    }
    out.into_iter()
        .map(|c| c.expect("every question is of one substrate"))
        .collect()
}

impl Scheduler {
    /// `view_id`'s first reading stands at its boundary: its knowledge base is
    /// chosen with the next batch ([`Self::choose_first_files`]).
    pub(super) fn read_first(&mut self, view_id: SequenceId) {
        self.first_files.waiting.push(view_id);
    }

    /// Choose for the first readings that wait, unless a batch is still out.
    pub(super) fn choose_first_files(&mut self) {
        if self.first_files.running {
            return;
        }
        let mut asked: Vec<Asked> = Vec::new();
        for view in std::mem::take(&mut self.first_files.waiting) {
            // A view withdrawn since has nobody waiting on it.
            let Some(question) = self.first_question(view) else {
                continue;
            };
            match question {
                Err(e) => self.finish_first_reading(view, Err(e)),
                // Nothing to rank by, or nothing to rank with: chosen empty.
                Ok((policy, None)) => {
                    let target = policy.target.timeline;
                    policy.substrate.update(|s| s.files_choose(target, &[]));
                    self.finish_first_reading(view, Ok((FilesChoice::default(), None)));
                }
                Ok((policy, Some(captured))) => {
                    asked.push(Asked {
                        view,
                        conversation: policy.substrate,
                        projection: policy.projection,
                        target: policy.target.timeline,
                        captured: captured.clone(),
                    });
                    self.first_files
                        .choosing
                        .insert(view, (Arc::new(captured), Instant::now()));
                }
            }
        }
        if asked.is_empty() {
            return;
        }
        let views: Vec<SequenceId> = asked.iter().map(|a| a.view).collect();
        let (Some(tx), Some(params)) = (
            self.request_tx.as_ref().and_then(|w| w.upgrade()),
            active_params(),
        ) else {
            for view in views {
                self.first_files.choosing.remove(&view);
                let why = "the engine is stopping, or no signature parameters are published";
                self.finish_first_reading(view, Err(first_reading_error(why)));
            }
            return;
        };
        self.first_files.running = true;
        let mut answer = Answer {
            tx,
            views,
            chosen: Vec::new(),
        };
        // A thread that does not start drops its answer, which says so.
        let _ = thread::Builder::new()
            .name("first-reading".into())
            .spawn(move || {
                let tx = answer.tx.clone();
                answer.chosen = choose(asked, params, &RemotePhases(&tx));
                drop(answer);
            });
    }

    /// A batch came back: each of its readings is scored and its turn submitted
    /// again, and the readings that waited meanwhile are chosen for.
    pub(super) fn first_files_chosen(&mut self, chosen: ChosenFiles) {
        self.first_files.running = false;
        let together = chosen.len();
        for (view, choice) in chosen {
            let Some((question, asked)) = self.first_files.choosing.remove(&view) else {
                continue;
            };
            if let Ok(c) = &choice {
                report(c, together, asked);
            }
            self.finish_first_reading(view, choice.map(|c| (c, Some(question))));
        }
        self.choose_first_files();
    }
}

/// Say what `choice` came to, `together` questions chosen for at once since
/// `asked`.
fn report(choice: &FilesChoice, together: usize, asked: Instant) {
    let t = &choice.timings;
    tracing::info!(
        target: "candle_conversation::provenance",
        together,
        files = choice.files.len(),
        sections = choice.sections,
        pool_sections = t.sections,
        ms = asked.elapsed().as_millis() as u64,
        pool_ms = t.pool_ms as u64,
        lock_ms = t.lock_ms as u64,
        lock_turns = t.lock_turns,
        lock_uploaded = t.lock_uploaded_turns,
        lock_uploaded_mib = t.lock_uploaded_bytes >> 20,
        lock_ensure_ms = t.lock_ensure_ms as u64,
        lock_tables_ms = t.lock_tables_ms as u64,
        lock_kernel_ms = t.lock_kernel_ms as u64,
        exact_ms = t.exact_ms as u64,
        reverse_ms = t.reverse_ms as u64,
        index_ms = t.index_ms as u64,
        index_read_ms = t.index_read_ms as u64,
        index_lay_ms = t.index_lay_ms as u64,
        index_card_ms = t.index_card_ms as u64,
        index_sections = t.index_sections,
        placed = %choice.files.join(" "),
        "first reading chose the knowledge base by the three phases"
    );
}

#[cfg(test)]
mod tests {
    use flume::unbounded;

    use super::*;

    /// **A batch always answers every view it took**: one whose thread ended
    /// with nothing chosen answers each with an error, and one that chose for
    /// some answers those and errs the rest.
    #[test]
    fn a_batch_answers_every_view_it_took() {
        for done in 0..=2usize {
            let (tx, rx) = unbounded();
            drop(Answer {
                tx,
                views: vec![SequenceId(4), SequenceId(9)],
                chosen: (0..done).map(|_| Ok(FilesChoice::default())).collect(),
            });
            let Ok(SchedulerRequest::FirstFilesChosen { chosen }) = rx.try_recv() else {
                panic!("the batch did not answer");
            };
            let got: Vec<(usize, bool)> = chosen.iter().map(|(v, c)| (v.0, c.is_ok())).collect();
            assert_eq!(got, vec![(4, done > 0), (9, done > 1)]);
            assert!(rx.try_recv().is_err(), "one answer a batch");
        }
    }
}
