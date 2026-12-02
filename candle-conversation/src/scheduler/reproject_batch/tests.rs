//! A batch's launches served and merged, and its jobs run side by side.

use std::cell::Cell;

use super::local_arena::Asked;
use super::serve::serve;
use super::*;
use crate::persistence::streams::StreamId;
use crate::provenance::gallery_arena::scan_split::ArenaScanSplit;
use crate::provenance::gallery_arena::{
    GroupSet, HeldScan, Holder, Keep, PagedSegment, PagedWindow, ScanAnswer, ScanReply, TurnSigs,
};
use crate::provenance::sig_v2::fixtures::{probe, record};
use crate::provenance::{SigRecord, VoteLaw};

fn sig(fill: u8) -> SigRecord {
    record(fill)
}

fn rows(fill: i8) -> ProbeRows {
    probe(fill)
}

fn segment(sigs: &[SigRecord], sid: u64) -> PagedSegment<'_> {
    PagedSegment {
        windows: vec![PagedWindow {
            sid: StreamId(sid),
            fingerprint: 0xBEEF,
            turn: TurnSigs::from(sigs),
            start: 0,
            end: sigs.len(),
            case: 0,
        }],
        n_cases: 1,
        holder: Holder::Shared,
        groups: GroupSet::all(3),
        keep: Keep::All,
        law: VoteLaw::SINGLE,
    }
}

/// A stand-in arena: each probe's row is its first value, and each launch run
/// is counted.
fn rows_of(scan: &HeldScan, runs: &Cell<usize>) -> ScanReply {
    runs.set(runs.get() + 1);
    ScanReply {
        answer: ScanAnswer::Scores(Ok(scan
            .probes()
            .iter()
            .map(|p| vec![p[0].values[0][0] as f32])
            .collect())),
        split: ArenaScanSplit {
            scans: 1,
            ..ArenaScanSplit::default()
        },
    }
}

/// **Launches over the same segments run as one, and each sender gets its own
/// rows**; a launch over other segments runs apart. The arena's split goes to
/// one sender, so the batch counts it once.
#[test]
fn launches_over_the_same_segments_run_as_one() {
    let gallery = vec![sig(1), sig(2)];
    let other = vec![sig(3)];
    let (tx, rx) = flume::unbounded::<Asked>();
    let ask = |seg: &PagedSegment, probes: &[&[ProbeRows]]| {
        let (reply_tx, reply_rx) = flume::bounded(1);
        tx.send((
            HeldScan::weighted(std::slice::from_ref(seg), probes, &[1.0]),
            reply_tx,
        ))
        .unwrap();
        reply_rx
    };
    let (p5, p6, p7, p8) = (vec![rows(5)], vec![rows(6)], vec![rows(7)], vec![rows(8)]);
    let first = ask(&segment(&gallery, 9), &[&p5, &p6]);
    let second = ask(&segment(&gallery, 9), &[&p7]);
    let apart = ask(&segment(&other, 10), &[&p8]);
    drop(tx);
    let runs = Cell::new(0);
    let served = serve(&rx, |scan| rows_of(scan, &runs));
    assert_eq!(served, Served { asked: 3, run: 2 });
    assert_eq!(runs.get(), 2);
    let a = first.recv().unwrap();
    let b = second.recv().unwrap();
    assert_eq!(a.answer, ScanAnswer::Scores(Ok(vec![vec![5.0], vec![6.0]])));
    assert_eq!(b.answer, ScanAnswer::Scores(Ok(vec![vec![7.0]])));
    assert_eq!(
        a.split.scans + b.split.scans,
        1,
        "the merged launch counted once"
    );
    assert_eq!(
        apart.recv().unwrap().answer,
        ScanAnswer::Scores(Ok(vec![vec![8.0]]))
    );
}

/// **A merged launch's failure is every sender's**, in its words.
#[test]
fn a_merged_launchs_failure_is_every_senders() {
    let gallery = vec![sig(1)];
    let (tx, rx) = flume::unbounded::<Asked>();
    let mut replies = Vec::new();
    for p in [vec![rows(5)], vec![rows(6)]] {
        let (reply_tx, reply_rx) = flume::bounded(1);
        tx.send((
            HeldScan::weighted(&[segment(&gallery, 9)], &[&p], &[1.0]),
            reply_tx,
        ))
        .unwrap();
        replies.push(reply_rx);
    }
    drop(tx);
    serve(&rx, |_| ScanReply {
        answer: ScanAnswer::Scores(Err("paged scan: no backend".into())),
        split: ArenaScanSplit::default(),
    });
    for r in replies {
        assert_eq!(
            r.recv().unwrap().answer,
            ScanAnswer::Scores(Err("paged scan: no backend".into()))
        );
    }
}

/// **Every job runs once and its result comes back in the jobs' order**,
/// however the threads took them.
#[test]
fn jobs_run_side_by_side_and_come_back_in_order() {
    let jobs: Vec<u64> = (0..50).collect();
    let (out, served) = in_parallel(&jobs, None, |j, arena| {
        assert!(arena.is_none(), "no arena, no handle");
        j * 2
    });
    assert_eq!(out, (0..50).map(|j| j * 2).collect::<Vec<_>>());
    assert_eq!(served, Served::default());
}
