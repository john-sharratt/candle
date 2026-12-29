//! Reasoning windows searched together (`docs/provenance_selection_v2.md`
//! §9.10).
//!
//! A window's three launches hold every decode while they run, and a launch
//! that carries several windows costs little more than one that carries one. So
//! the windows go in batches: one runs at a time on a thread of its own, and
//! the windows that come due meanwhile are the next, at most [`TOGETHER`] of
//! them, so that no launch holds the decodes for long. A window alone does not
//! wait for company.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::by_substrate::by_substrate;
use super::RemotePhases;
use crate::projection::{Builder, Conversation, TimelineId};
use crate::provenance::sig_v2::SigParams;
use crate::provenance::three_phase::chosen::{FilesWidening, Question};
use crate::provenance::three_phase::run::Captured;

/// The most windows one batch carries.
pub(super) const TOGETHER: usize = 8;

/// What a window does with its answer, and how many were searched with it.
pub(super) type Finish = Box<dyn FnOnce(crate::Result<FilesWidening>, usize) + Send>;

/// One window to widen its target's knowledge base by.
pub(super) struct Window {
    pub conversation: Conversation,
    pub projection: Arc<Builder>,
    pub target: TimelineId,
    pub captured: Captured,
    pub finish: Finish,
}

/// Search for every window of `batch` and hand each its answer.
pub(super) fn widen_together(batch: Vec<Window>, params: &SigParams, launches: &RemotePhases<'_>) {
    let together = batch.len();
    let widened = by_substrate(
        &batch,
        |w| &w.conversation,
        |conversation, windows| {
            let questions: Vec<Question<'_>> = windows
                .iter()
                .map(|w| Question {
                    schema: w.projection.schema(),
                    target: w.target,
                    captured: w.captured.clone(),
                })
                .collect();
            conversation.widen_files(&questions, params, launches)
        },
    );
    for (window, widened) in batch.into_iter().zip(widened) {
        (window.finish)(widened, together);
    }
}

/// Items that wait, and whether a runner is taking them.
struct Queue<W> {
    waiting: Vec<W>,
    running: bool,
}

/// Items run in batches by one runner at a time.
pub(super) struct Batches<W>(Arc<Mutex<Queue<W>>>);

impl<W> Default for Batches<W> {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(Queue {
            waiting: Vec::new(),
            running: false,
        })))
    }
}

/// The queue, whatever a panic left of it: every change to it is whole.
fn lock<W>(queue: &Mutex<Queue<W>>) -> MutexGuard<'_, Queue<W>> {
    queue.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<W> Batches<W> {
    /// `item` waits for the next batch. Answers the runner to start when none
    /// is running.
    #[must_use]
    pub(super) fn push(&self, item: W) -> Option<Runner<W>> {
        let mut q = lock(&self.0);
        q.waiting.push(item);
        if q.running {
            return None;
        }
        q.running = true;
        Some(Runner {
            queue: Arc::clone(&self.0),
            stopped: false,
        })
    }
}

/// The one that takes the batches. Dropped with items still waiting — its
/// thread never started, or a batch panicked — it lets them go, so nothing
/// waits on a runner that is gone and the next item starts another.
pub(super) struct Runner<W> {
    queue: Arc<Mutex<Queue<W>>>,
    /// It found nothing waiting and gave up its place: another may stand in it
    /// by now, whose items are not this one's to let go of.
    stopped: bool,
}

impl<W> Runner<W> {
    /// The next batch: the longest waiting, at most `most`. `None` when nothing
    /// waits, and then this runner has stopped.
    fn next(&mut self, most: usize) -> Option<Vec<W>> {
        let mut q = lock(&self.queue);
        if q.waiting.is_empty() {
            q.running = false;
            self.stopped = true;
            return None;
        }
        let n = q.waiting.len().min(most);
        Some(q.waiting.drain(..n).collect())
    }

    /// Run `batch` over every batch until nothing waits.
    pub(super) fn run(mut self, most: usize, mut batch: impl FnMut(Vec<W>)) {
        while let Some(items) = self.next(most) {
            batch(items);
        }
    }
}

impl<W> Drop for Runner<W> {
    fn drop(&mut self) {
        if self.stopped {
            return;
        }
        let left = {
            let mut q = lock(&self.queue);
            q.running = false;
            std::mem::take(&mut q.waiting)
        };
        // Dropped outside the lock: an item may do work as it goes.
        drop(left);
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use super::*;

    /// **What comes due during a batch is the next batch**: one alone runs at
    /// once; the ten that arrive while it runs go eight and two.
    #[test]
    fn what_arrives_during_a_batch_goes_together() {
        let batches = Batches::default();
        let runner = batches.push(0).expect("nothing runs: one is started");
        let mut ran: Vec<Vec<i32>> = Vec::new();
        runner.run(TOGETHER, |items| {
            if items == [0] {
                for i in 1..=10 {
                    assert!(batches.push(i).is_none(), "the one running takes it");
                }
            }
            ran.push(items);
        });
        assert_eq!(ran, vec![vec![0], (1..=8).collect(), vec![9, 10]]);
        assert!(batches.push(11).is_some(), "it stopped: another is started");
    }

    /// **A runner that is lost lets go of what waited**, and the next item
    /// starts another: one whose batch panics, and one never run at all.
    #[test]
    fn a_lost_runner_strands_nothing() {
        let batches = Batches::default();
        let waits = Arc::new(());
        let runner = batches.push(Arc::clone(&waits)).unwrap();
        let ended = catch_unwind(AssertUnwindSafe(|| {
            runner.run(TOGETHER, |_| {
                let _ = batches.push(Arc::clone(&waits));
                panic!("the batch panics");
            })
        }));
        assert!(ended.is_err());
        assert_eq!(Arc::strong_count(&waits), 1, "both were let go");

        let runner = batches
            .push(Arc::clone(&waits))
            .expect("another is started");
        drop(runner);
        assert_eq!(Arc::strong_count(&waits), 1);
        assert!(batches.push(Arc::clone(&waits)).is_some());
    }
}
