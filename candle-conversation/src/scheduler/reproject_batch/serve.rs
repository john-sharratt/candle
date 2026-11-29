//! Running a batch's jobs side by side, and serving their launches.
//!
//! The jobs run on scoped threads — the batch's own, never the global pool a
//! background scan may be holding — and reach the arena through a
//! [`LocalArena`]. The scheduler thread serves their launches as they arrive:
//! every launch waiting is taken at once, and those that read the same
//! segments under the same weights run as one ([`HeldScan::merged`]), the
//! answer's rows cut back to their senders. The batch ends when every job has
//! returned and dropped its handle.

use std::panic::resume_unwind;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use flume::Receiver;

use super::local_arena::{Asked, LocalArena};
use crate::provenance::gallery_arena::{
    split_rows, BeliefArena, GalleryArena, HeldScan, ScanAnswer, ScanReply,
};

/// How a batch's launches were served: asked for, and run.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(in crate::scheduler) struct Served {
    /// Launches the jobs asked for.
    pub(in crate::scheduler) asked: usize,
    /// Launches the arena ran — fewer than asked by the merges.
    pub(in crate::scheduler) run: usize,
}

/// Run `work` over every job side by side, each with a handle on `arena` when
/// there is one, and their results in the jobs' order, with how the launches
/// were served.
pub(in crate::scheduler) fn in_parallel<J, R>(
    jobs: &[J],
    arena: Option<&GalleryArena>,
    work: impl Fn(&J, Option<&dyn BeliefArena>) -> R + Sync,
) -> (Vec<R>, Served)
where
    J: Sync,
    R: Send,
{
    let n = jobs.len();
    // One job with no launches to serve has no one to run beside: it runs
    // here, on the caller's thread. With an arena its launches are served and
    // counted like any batch's.
    if n == 1 && arena.is_none() {
        return (vec![work(&jobs[0], None)], Served::default());
    }
    let workers = thread::available_parallelism()
        .map_or(4, |p| p.get())
        .min(n)
        .max(1);
    let n_groups = arena.map(GalleryArena::n_groups);
    let cursor = AtomicUsize::new(0);
    let (tx, rx) = flume::unbounded::<Asked>();
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    let served = thread::scope(|s| {
        let (cursor, work) = (&cursor, &work);
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let tx = tx.clone();
                s.spawn(move || {
                    let local = n_groups.map(|groups| LocalArena::new(tx, groups));
                    let mut done = Vec::new();
                    loop {
                        let i = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = jobs.get(i) else {
                            return done;
                        };
                        done.push((i, work(job, local.as_ref().map(|a| a as &dyn BeliefArena))));
                    }
                })
            })
            .collect();
        drop(tx);
        let served = match arena {
            Some(arena) => serve(&rx, |scan| scan.run(arena)),
            None => Served::default(),
        };
        for handle in handles {
            match handle.join() {
                Ok(done) => {
                    for (i, result) in done {
                        out[i] = Some(result);
                    }
                }
                Err(panic) => resume_unwind(panic),
            }
        }
        served
    });
    let out = out
        .into_iter()
        .map(|r| r.expect("every job ran once"))
        .collect();
    (out, served)
}

/// Serve `rx` until every sender is gone, running each launch — or each merge
/// of launches — with `run`.
pub(super) fn serve(rx: &Receiver<Asked>, run: impl Fn(&HeldScan) -> ScanReply) -> Served {
    let mut served = Served::default();
    while let Ok(first) = rx.recv() {
        let mut waiting = vec![first];
        waiting.extend(rx.try_iter());
        served.asked += waiting.len();
        for group in by_merge_key(waiting) {
            served.run += 1;
            answer(group, &run);
        }
    }
    served
}

/// `waiting` gathered into the launches that run: each group shares a merge
/// key, and a launch with none runs alone.
fn by_merge_key(waiting: Vec<Asked>) -> Vec<Vec<Asked>> {
    let mut groups: Vec<(Option<u64>, Vec<Asked>)> = Vec::new();
    for asked in waiting {
        let key = asked.0.merge_key();
        match key.and_then(|k| groups.iter_mut().find(|(g, _)| *g == Some(k))) {
            Some((_, group)) => group.push(asked),
            None => groups.push((key, vec![asked])),
        }
    }
    groups.into_iter().map(|(_, group)| group).collect()
}

/// Run `group` as one launch and answer each sender with its own rows; the
/// arena's split goes to the first, so the batch counts it once.
fn answer(group: Vec<Asked>, run: &impl Fn(&HeldScan) -> ScanReply) {
    if group.len() == 1 {
        let (scan, reply) = group.into_iter().next().expect("one launch");
        let _ = reply.send(run(&scan));
        return;
    }
    let scans: Vec<&HeldScan> = group.iter().map(|(scan, _)| scan).collect();
    let counts: Vec<usize> = scans.iter().map(|s| s.probe_count()).collect();
    let ScanReply { answer, split } = run(&HeldScan::merged(&scans));
    let parts: Vec<ScanAnswer> = match answer {
        ScanAnswer::Scores(Ok(rows)) => match split_rows(rows, &counts) {
            Some(rows) => rows
                .into_iter()
                .map(|r| ScanAnswer::Scores(Ok(r)))
                .collect(),
            None => scores_err(
                "arena scan: a merged launch answered the wrong number of rows",
                group.len(),
            ),
        },
        ScanAnswer::Scores(Err(e)) => scores_err(&e, group.len()),
        // No index under the plan and none of them sent segments: each sends
        // its own, and the launches meet again.
        ScanAnswer::Unindexed => (0..group.len()).map(|_| ScanAnswer::Unindexed).collect(),
        _ => scores_err(
            "arena scan: a merged scores launch answered with something else",
            group.len(),
        ),
    };
    let mut split = Some(split);
    for ((_, reply), answer) in group.into_iter().zip(parts) {
        let _ = reply.send(ScanReply {
            answer,
            split: split.take().unwrap_or_default(),
        });
    }
}

/// `n` scores answers, each the error `e`.
fn scores_err(e: &str, n: usize) -> Vec<ScanAnswer> {
    (0..n)
        .map(|_| ScanAnswer::Scores(Err(e.to_string())))
        .collect()
}
