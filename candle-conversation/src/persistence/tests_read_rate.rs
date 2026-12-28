//! How fast many sealed records are read at once, by what each read pays for.
//!
//! A gallery upload reads thousands of signature windows of a few hundred KiB
//! in parallel, unbuffered. The drive is one cost of a read; opening the
//! segment and allocating its buffers are two more, and each is measured here
//! against the same records.

use std::cell::RefCell;
use std::fs;
use std::path::Path;
use std::time::Instant;

use candle::direct_io::AlignedScratch;
use candle::direct_write::{Access, UnbufferedFile};
use rayon::prelude::*;

use super::manifest::RecordLoc;
use super::record::{encode_record, RecordHeader, RecordType};
use super::record_reader::RecordReader;
use super::segmented_log::{segment_path, SegmentedLog};

const RECORDS: usize = 8192;
const PAYLOAD: usize = 350 << 10;
const SEGMENTS: usize = 8;

fn write_records(dir: &Path) -> (SegmentedLog, Vec<RecordLoc>) {
    let mut log = SegmentedLog::open_with_sink(dir, |_| {})
        .expect("open")
        .segments;
    let mut locs = Vec::with_capacity(RECORDS);
    for i in 0..RECORDS {
        let payload: Vec<u8> = (0..PAYLOAD).map(|b| (b * 31 + i) as u8).collect();
        let header = RecordHeader {
            record_type: RecordType::Tokens,
            payload_len: payload.len() as u64,
            stream_id: i as u64 + 1,
            ..RecordHeader::NONE
        };
        let bytes = encode_record(&header, &payload);
        let (segment, offset) = log.stage(&bytes);
        locs.push(RecordLoc {
            segment,
            offset,
            payload_len: payload.len() as u64,
            record_size: bytes.len() as u64,
        });
        if (i + 1) % 64 == 0 {
            log.commit().expect("commit");
        }
        if (i + 1) % (RECORDS / SEGMENTS) == 0 {
            log.seal_and_rotate().expect("seal");
        }
    }
    (log, locs)
}

fn timed(name: &str, locs: &[RecordLoc], read: impl Fn(&RecordLoc) -> u64 + Sync) {
    let t = Instant::now();
    let bytes: u64 = locs.par_iter().map(&read).sum();
    let secs = t.elapsed().as_secs_f64();
    println!(
        "{name:<44} {:>7.0} MiB/s  {:>6.0} ms",
        bytes as f64 / (1 << 20) as f64 / secs,
        secs * 1e3
    );
}

/// Prints the rate of each way of reading the same records.
#[test]
#[ignore = "writes 3 GB and measures the drive"]
fn sealed_records_read_in_parallel_by_cost() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target");
    fs::create_dir_all(&root).expect("target");
    let dir = tempfile::tempdir_in(root).expect("tempdir");
    let (log, locs) = write_records(dir.path());
    let reader = log.sealed_reader();
    let path = |l: &RecordLoc| segment_path(dir.path(), l.segment);

    for round in 0..2 {
        println!("round {round}");
        timed("the reader, a record a call", &locs, |l| {
            let (_, payload) = reader.read(l, None).expect("sealed").expect("read");
            payload.len() as u64
        });
        timed("open a read, buffers a read", &locs, |l| {
            let file = UnbufferedFile::open(&path(l), Access::ReadOnly).expect("open");
            let mut out = vec![0u8; l.record_size as usize];
            file.read_span(l.offset, &mut out, &mut AlignedScratch::new())
                .expect("read");
            out.len() as u64
        });
        thread_local! {
            static SCRATCH: RefCell<(AlignedScratch, Vec<u8>)> =
                RefCell::new((AlignedScratch::new(), Vec::new()));
        }
        let reused = |file: &UnbufferedFile, l: &RecordLoc| {
            SCRATCH.with_borrow_mut(|(scratch, out)| {
                out.resize(l.record_size as usize, 0);
                file.read_span(l.offset, out, scratch).expect("read");
                out.len() as u64
            })
        };
        timed("open a read, buffers kept", &locs, |l| {
            let file = UnbufferedFile::open(&path(l), Access::ReadOnly).expect("open");
            reused(&file, l)
        });
        let files: Vec<_> = locs
            .iter()
            .step_by(RECORDS / SEGMENTS)
            .map(|l| {
                let file = UnbufferedFile::open(&path(l), Access::ReadOnly).expect("open");
                (l.segment, file)
            })
            .collect();
        timed("files kept, buffers kept", &locs, |l| {
            let (_, file) = files.iter().find(|(s, _)| *s == l.segment).expect("open");
            reused(file, l)
        });
    }
}
