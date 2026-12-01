//! One layer's attention over the whole knowledge base: a question's query at
//! that layer — its raw captured Q, or the Q's signs as a signature would
//! keep them — against the keys of **every** file at the same layer, judged
//! as phase 1 and phase 2 ([`crate::whole_kind`]).
//!
//! A file's attention is kept as four readings (hardest key or per key at
//! ×8, over the mean or the top 3 query tokens). Its keys are streamed a
//! batch of files at a time and dropped.

use std::path::Path;
use std::time::Instant;

use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::substrate::Substrate;
use rayon::prelude::*;

use crate::attend::read_captured;
use crate::attention::{aggregate, Agg};
use crate::battery_sample::read_questions;
use crate::key_reads::{read_layer_keys, section_streams, SectionStream};
use crate::layer_sweep::{attend_layers, select, LayerKeys, LayerQueries};
use crate::remote_gallery::Daemon;
use crate::whole_kind::{evaluate, prepare};

/// The attention readings kept per (question, file): name, temperature
/// index into `layer_sweep::TEMPS` (`None` for the hardest key), and the
/// query-token aggregate.
const READINGS: [(&str, Option<usize>, Agg); 4] = [
    ("hardest key, mean", None, Agg::Mean),
    ("hardest key, top 3", None, Agg::Top(3)),
    ("per key ×8, mean", Some(3), Agg::Mean),
    ("per key ×8, top 3", Some(3), Agg::Top(3)),
];
/// Files whose keys are held at once.
const KEY_BATCH: usize = 32;

pub struct ScanAttend<'a> {
    pub batteries: &'a [&'a Path],
    pub limit: usize,
    pub captured: &'a Path,
    /// The KV layer read.
    pub layer: usize,
    pub sign: bool,
    pub sub: &'a Substrate,
    pub sp: &'a mut SubstratePersistence,
    pub daemon: &'a Daemon,
}

pub fn run(a: ScanAttend) -> anyhow::Result<()> {
    let mut questions = Vec::new();
    let mut queries = Vec::new();
    for q in read_questions(a.batteries, a.limit)? {
        if let Some((captured, question)) = read_captured(a.captured, &q.id)? {
            anyhow::ensure!(a.layer < captured.layers, "no KV layer {}", a.layer);
            let one = select(&captured, Some(a.layer), a.sign);
            queries.push(LayerQueries::new(&one, 0, question)?);
            questions.push(q);
        }
    }
    anyhow::ensure!(!questions.is_empty(), "no captured Q");
    let model_layer = 4 * a.layer + 3;
    println!(
        "{} questions, L{model_layer} {} against every file's L{model_layer} keys",
        questions.len(),
        if a.sign { "sign(Q)" } else { "raw Q" }
    );
    let wk = prepare(a.daemon, questions)?;
    let index = wk.index();

    // Every file's attention, a batch of files' keys at a time.
    let paths = wk.all.iter().cloned().collect();
    let streams = section_streams(a.sub, &paths);
    let mut by_file: Vec<Vec<&SectionStream>> = vec![Vec::new(); wk.all.len()];
    for s in &streams {
        by_file[index[s.path.as_str()]].push(s);
    }
    let mut values = vec![vec![vec![f32::MIN; READINGS.len()]; wk.all.len()]; wk.questions.len()];
    let (mut read_s, mut attend_s) = (0f64, 0f64);
    let mut buf = Vec::new();
    let files: Vec<usize> = (0..wk.all.len())
        .filter(|&f| !by_file[f].is_empty())
        .collect();
    for (b, batch) in files.chunks(KEY_BATCH).enumerate() {
        let t = Instant::now();
        let mut keys: Vec<(usize, Vec<LayerKeys>)> = Vec::with_capacity(batch.len());
        for &f in batch {
            let mut secs = Vec::new();
            for s in &by_file[f] {
                let (k, n) = read_layer_keys(a.sp, a.sub, s, a.layer..a.layer + 1, &mut buf)?;
                secs.push(LayerKeys::new(&k, 1, n)?);
            }
            keys.push((f, secs));
        }
        read_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let got: Vec<Vec<(usize, Vec<f32>)>> = queries
            .par_iter()
            .map(|q| {
                keys.iter()
                    .map(|(f, secs)| {
                        let refs: Vec<&LayerKeys> = secs.iter().collect();
                        let att = attend_layers(q, &refs, 1)?;
                        let r = READINGS
                            .iter()
                            .map(|(_, temp, agg)| aggregate(&att.token_values(&[0], *temp), *agg))
                            .collect();
                        Ok((*f, r))
                    })
                    .collect::<candle::Result<Vec<_>>>()
            })
            .collect::<candle::Result<_>>()?;
        for (qi, per) in got.into_iter().enumerate() {
            for (f, r) in per {
                values[qi][f] = r;
            }
        }
        attend_s += t.elapsed().as_secs_f64();
        if b % 50 == 0 {
            println!(
                "  {} of {} files — read {read_s:.1}s, attended {attend_s:.1}s",
                b * KEY_BATCH + batch.len(),
                files.len()
            );
        }
    }
    println!(
        "every file: {} sections of {} files read in {read_s:.1}s, attended in {attend_s:.1}s",
        streams.len(),
        files.len()
    );
    let names: Vec<String> = READINGS
        .iter()
        .map(|(n, ..)| format!("attention: {n}"))
        .collect();
    evaluate(&wk, a.sub, &names, &values)
}
