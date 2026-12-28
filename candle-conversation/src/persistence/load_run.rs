//! What one run of the cold-load pipeline carries: the batches of as many streams as
//! fit its buffer, laid end to end in it.
//!
//! **A run costs what it costs whatever it carries.** Reader threads are started, the
//! staging is claimed, and the device is waited for once to scatter and once to check.
//! Paid a section at a time, those and the allocations between them were 17 s of a
//! rush of 32 conversations that read 544 sections, of which the disk was 0.9 s
//! (BlackWorld, 2026-12-28). So the streams a caller wants go through together, in as
//! few runs as the buffer allows ([`pack_runs`]).
//!
//! A run is laid out flat ([`LoadRun::lay_out`]): every part's 1 MiB units and records,
//! each naming its part, so the pipeline works through them without asking whose they
//! are until a record's place or a fault is somebody's.

use super::chunk_plan::{plan_units, ChunkBatch, ChunkedReadPlan, PlannedRecord, SourceLog, Unit};

/// One stream's batch in a run.
pub struct RunPart<'a> {
    /// The stream it is of, by its place among the load's.
    pub stream: usize,
    pub batch: &'a ChunkBatch,
    /// Where its bytes begin in the run's buffer.
    pub at: usize,
}

/// See the module documentation.
#[derive(Default)]
pub struct LoadRun<'a> {
    pub parts: Vec<RunPart<'a>>,
    pub total_bytes: usize,
}

/// The batches of `plans`, one plan a stream, in runs of at most `buffer_size` bytes.
/// Their order is kept: a stream's batches run one after another, and no run is held
/// open for a batch further on that would still fit it.
pub fn pack_runs<'a>(
    plans: impl IntoIterator<Item = (usize, &'a ChunkedReadPlan)>,
    buffer_size: usize,
) -> Vec<LoadRun<'a>> {
    let mut runs: Vec<LoadRun<'a>> = Vec::new();
    for (stream, plan) in plans {
        for batch in &plan.chunks {
            let fits = |run: &LoadRun| run.total_bytes + batch.total_bytes <= buffer_size;
            if !runs.last().is_some_and(fits) {
                runs.push(LoadRun::default());
            }
            let run = runs.last_mut().expect("one was just pushed");
            run.parts.push(RunPart {
                stream,
                batch,
                at: run.total_bytes,
            });
            run.total_bytes += batch.total_bytes;
        }
    }
    runs
}

/// A unit of a run: where it is read from, and where in the run's buffer it lands.
pub struct RunUnit {
    pub unit: Unit,
    pub source: SourceLog,
    pub part: usize,
}

/// A record of a run, at `buf_offset` in its buffer.
pub struct RunRecord<'a> {
    pub part: usize,
    pub record: &'a PlannedRecord,
    pub buf_offset: usize,
}

/// A run's units and records, and which wait for which.
pub struct RunLayout<'a> {
    pub units: Vec<RunUnit>,
    pub records: Vec<RunRecord<'a>>,
    /// By unit, the records with bytes in it.
    pub unit_records: Vec<Vec<usize>>,
    /// By record, the units its bytes are in.
    pub record_units: Vec<u32>,
}

impl LoadRun<'_> {
    /// Lay the run out in units of at most `unit_size` bytes.
    pub fn lay_out(&self, unit_size: usize) -> RunLayout<'_> {
        let mut out = RunLayout {
            units: Vec::new(),
            records: Vec::new(),
            unit_records: Vec::new(),
            record_units: Vec::new(),
        };
        for (p, part) in self.parts.iter().enumerate() {
            let plan = plan_units(part.batch, unit_size);
            let first = out.units.len();
            out.units.extend(plan.units.iter().map(|u| RunUnit {
                unit: Unit {
                    buf_offset: part.at + u.buf_offset,
                    ..*u
                },
                source: part.batch.source,
                part: p,
            }));
            out.unit_records.resize(out.units.len(), Vec::new());
            for (record, range) in part.batch.records.iter().zip(&plan.record_units) {
                for u in range.first_unit..=range.last_unit {
                    out.unit_records[first + u as usize].push(out.records.len());
                }
                out.record_units
                    .push(range.last_unit - range.first_unit + 1);
                out.records.push(RunRecord {
                    part: p,
                    record,
                    buf_offset: part.at + record.buf_offset,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::chunk_plan::ChunkStripe;
    use super::*;

    /// A batch of records of `sizes` bytes, end to end in the file from `file`.
    fn batch(file: u64, sizes: &[usize]) -> ChunkBatch {
        let mut at = 0;
        let records = sizes
            .iter()
            .enumerate()
            .map(|(i, &size)| {
                let r = PlannedRecord {
                    source: SourceLog::Active,
                    chunk_idx: i as u64,
                    file_offset: file + at as u64,
                    record_size: size as u64,
                    payload_len: size as u64,
                    token_count: 32,
                    buf_offset: at,
                };
                at += size;
                r
            })
            .collect();
        ChunkBatch {
            source: SourceLog::Active,
            stripes: vec![ChunkStripe {
                file_offset: file,
                len: at,
                buf_offset: 0,
            }],
            records,
            total_bytes: at,
        }
    }

    fn plan(batches: Vec<ChunkBatch>) -> ChunkedReadPlan {
        ChunkedReadPlan {
            total_bytes: batches.iter().map(|b| b.total_bytes).sum(),
            n_records: batches.iter().map(|b| b.records.len()).sum(),
            chunks: batches,
        }
    }

    /// **Streams share runs, in order, up to the buffer.** Of 40, 50, 20 + 90 and 10
    /// bytes in runs of 100: the first two; the third's first batch; its second and
    /// the last, exactly full.
    #[test]
    fn streams_share_runs_up_to_the_buffer() {
        let plans = [
            plan(vec![batch(0, &[40])]),
            plan(vec![batch(0, &[50])]),
            plan(vec![batch(0, &[20]), batch(0, &[90])]),
            plan(vec![batch(0, &[10])]),
        ];
        let runs = pack_runs(plans.iter().enumerate(), 100);
        let shape: Vec<Vec<(usize, usize)>> = runs
            .iter()
            .map(|r| r.parts.iter().map(|p| (p.stream, p.at)).collect())
            .collect();
        assert_eq!(
            shape,
            vec![vec![(0, 0), (1, 40)], vec![(2, 0)], vec![(2, 0), (3, 90)]]
        );
        let bytes: Vec<usize> = runs.iter().map(|r| r.total_bytes).collect();
        assert_eq!(bytes, [90, 20, 100]);
        let empty = plan(vec![]);
        assert!(pack_runs([(0, &empty)], 100).is_empty());
    }

    /// **A part's units and records stand past the parts before it, and wait for its
    /// own alone.** Two parts in units of 8: records of 6 and 6 bytes read from 100,
    /// then one of 5 read from 900.
    #[test]
    fn a_run_is_laid_out_part_after_part() {
        let plans = [
            plan(vec![batch(100, &[6, 6])]),
            plan(vec![batch(900, &[5])]),
        ];
        let runs = pack_runs(plans.iter().enumerate(), 64);
        let l = runs[0].lay_out(8);
        let units: Vec<(u64, usize, usize, usize)> = l
            .units
            .iter()
            .map(|u| (u.unit.file_offset, u.unit.buf_offset, u.unit.length, u.part))
            .collect();
        assert_eq!(units, [(100, 0, 8, 0), (108, 8, 4, 0), (900, 12, 5, 1)]);
        let records: Vec<(usize, usize)> =
            l.records.iter().map(|r| (r.part, r.buf_offset)).collect();
        assert_eq!(records, [(0, 0), (0, 6), (1, 12)]);
        assert_eq!(l.unit_records, [vec![0, 1], vec![1], vec![2]]);
        assert_eq!(l.record_units, [1, 2, 1]);
    }
}
