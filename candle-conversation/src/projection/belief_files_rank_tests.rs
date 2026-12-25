//! The calibration ranking's launches through the production scan
//! (`scan_file_scans`), on the card: a question scores the same whatever
//! launch it rides, and what a launch costs the wave thread a question at
//! each width, over a gallery shaped as the knowledge base's `scopes` kind is
//! (`docs/calibration_ranking.md` §4).

use std::time::Instant;

use super::*;
use crate::card_alone::cuda_alone;
use crate::normalization::{pooled_band, robust_band, Pool};
use crate::projection::Builder;
use crate::provenance::gallery_arena::scan_split::{self, ArenaScanSplit};
use crate::provenance::sig_v2::fixtures::{seeded_record, seeded_rows, window};
use crate::provenance::{GalleryArena, SigRecord};

/// The `scopes` kind's scan: one competition of every section, a case each,
/// each probe token's best 8 votes square-rooted, every signed layer alike.
fn scopes() -> GroupSchema {
    let yaml = r#"
system_prompt:
  sections:
    - id: frame
      content: "frame"
layers:
  - name: files
    window: 8000
    summary:
      turns:
        max_tokens: 256
        user:
          system_prompt: compress
          user_prompt: compress
        assistant:
          system_prompt: compress
          user_prompt: compress
    score_formula: max
    budget:
      priority: 40
    groups:
      - id: scopes
        selection: { kind: top_k, k: 2 }
        policy:
          fusion: { mode: additive }
          cases: file
          layer_weights: [1.0, 1.0, 1.0]
          calibration_layer_weights: [1.0, 1.0, 1.0]
          calibration_weight: 1.0
          vote_top_k: 8
          vote_power: 0.5
"#;
    Builder::from_yaml(yaml).unwrap().schema().layers[0].groups[0].clone()
}

/// A section of one `tokens`-token content turn, seeded from `seed`, with no
/// calibration: the ranking's gallery.
fn section(timeline: u64, seed: u64, tokens: usize) -> FileScan {
    let sigs: Vec<SigRecord> = (0..tokens)
        .map(|t| seeded_record(seed * 1_000_000 + t as u64))
        .collect();
    let tl = TimelineId::for_test(timeline);
    let windows = vec![(0usize, 0usize, tokens, 0usize)];
    FileScan {
        timeline: tl,
        gallery: Arc::new(FileGallery {
            arc_turn: vec![TurnIndex(0)],
            ex_ranges: (0..1).map(|e| e..e + 1).collect(),
            n_slots: 1,
            arc_sids: vec![turn_stream_id(tl.raw(), 0)],
            windows: windows.clone(),
            arcs_kept: vec![window(&sigs)],
        }),
        windows,
        cal_windows: Vec::new(),
        cal: None,
    }
}

/// `n` questions of `tokens` probe tokens, each drawn near section `i % n`'s
/// content (every other token one of its own), the rest fresh — a question
/// that finds its section among many.
fn questions(
    n: usize,
    tokens: usize,
    sections: usize,
    content: usize,
    seed: u64,
) -> Vec<Vec<ProbeRows>> {
    (0..n)
        .map(|q| {
            let own = (q % sections) as u64 + 1;
            (0..tokens)
                .map(|t| {
                    if t % 2 == 0 {
                        seeded_rows(own * 1_000_000 + (t % content) as u64)
                    } else {
                        seeded_rows(seed * 7_919 + (q * tokens + t) as u64 + (1 << 40))
                    }
                })
                .collect()
        })
        .collect()
}

/// Each question's score on each section — the head case, as the ranking
/// reads it.
fn heads(raws: &[Vec<(Vec<f32>, Vec<f32>)>]) -> Vec<Vec<f32>> {
    raws.iter()
        .map(|per| per.iter().map(|(f, _)| f[0]).collect())
        .collect()
}

/// **A question scores the same whatever launch it rides.** Twelve questions
/// scored one launch each and then all in one launch, each on a fresh arena so
/// neither answers from the other's cached rows: every section's score,
/// bit-identical — the width the pace chooses changes the ranking's cost,
/// never a rank.
#[test]
fn a_questions_scores_do_not_depend_on_its_launch() {
    let Some(device) = cuda_alone(0) else {
        return;
    };
    let group = scopes();
    let files: Vec<FileScan> = (0..200).map(|i| section(i + 1, i + 1, 32)).collect();
    let qs = questions(12, 24, 200, 32, 3);
    let refs: Vec<&[ProbeRows]> = qs.iter().map(Vec::as_slice).collect();

    let one_by_one = {
        let arena = GalleryArena::new(&device).unwrap();
        let plans = ScanPlans::default();
        let mut out = Vec::new();
        for r in &refs {
            out.extend(heads(&scan_file_scans(
                &files,
                &group,
                std::slice::from_ref(r),
                Some(&arena),
                Holder::Shared,
                &plans,
            )));
        }
        out
    };
    let together = {
        let arena = GalleryArena::new(&device).unwrap();
        heads(&scan_file_scans(
            &files,
            &group,
            &refs,
            Some(&arena),
            Holder::Shared,
            &ScanPlans::default(),
        ))
    };
    assert_eq!(one_by_one.len(), 12);
    assert!(
        one_by_one.iter().all(|q| q.iter().any(|&v| v > 0.0)),
        "every question votes somewhere"
    );
    assert_eq!(one_by_one, together);
}

/// One width's cost, summed over its launches.
#[derive(Default)]
struct Cost {
    questions: usize,
    launches: usize,
    split: ArenaScanSplit,
    /// The caller's own time beyond the arena's: the scan's host side.
    caller_us: u64,
    /// Each question's band and standing.
    standing_us: u64,
}

impl Cost {
    fn add(&mut self, s: &ArenaScanSplit) {
        let t = &mut self.split;
        t.index_us += s.index_us;
        t.view_us += s.view_us;
        t.upload_us += s.upload_us;
        t.kernel_us += s.kernel_us;
        t.kernel_gpu_us += s.kernel_gpu_us;
        t.readback_us += s.readback_us;
        t.rows_us += s.rows_us;
        t.tally_us += s.tally_us;
        t.fresh_tokens += s.fresh_tokens;
    }

    fn print(&self, width: usize) {
        let q = self.questions.max(1) as f64;
        let ms = |us: u64| us as f64 / 1e3 / q;
        let s = &self.split;
        println!(
            "  width {width:>3}: launches {:>4} | a question: wave {:7.3} ms own {:7.3} \
             (kernel {:7.3} upload {:6.3} readback {:6.3} rows {:6.3} tally {:6.3} index {:6.3}) \
             caller {:6.3} standing {:6.3} | a launch: wave {:8.2} ms",
            self.launches,
            ms(s.wave_us()),
            ms(s.own_us()),
            ms(s.kernel_gpu_us),
            ms(s.upload_us),
            ms(s.readback_us),
            ms(s.rows_us),
            ms(s.tally_us),
            ms(s.index_us),
            ms(self.caller_us),
            ms(self.standing_us),
            s.wave_us() as f64 / 1e3 / self.launches.max(1) as f64,
        );
    }
}

/// Every width's cost a question, scoring `q_lengths`-token questions against
/// `sections` sections of `content` tokens each in one competition, the
/// `scopes` policy. Fresh questions every launch, so the row cache never
/// answers.
fn bench_shape(sections: usize, content: usize, q_lengths: &[usize], widths: &[usize]) {
    let device = cuda_alone(0).expect("a CUDA card");
    let group = scopes();
    let t_build = Instant::now();
    let files: Vec<FileScan> = (0..sections)
        .map(|i| section(i as u64 + 1, i as u64 + 1, content))
        .collect();
    let arena = GalleryArena::new(&device).unwrap();
    let plans = ScanPlans::default();
    println!(
        "{sections} sections x {content} tokens = {} gallery tokens (built in {:.1} s)",
        sections * content,
        t_build.elapsed().as_secs_f64()
    );
    // The first launch uploads the gallery and builds the index.
    let warm = questions(1, 8, sections, content, 1);
    let warm_refs: Vec<&[ProbeRows]> = warm.iter().map(Vec::as_slice).collect();
    let t_warm = Instant::now();
    scan_file_scans(
        &files,
        &group,
        &warm_refs,
        Some(&arena),
        Holder::Shared,
        &plans,
    );
    println!(
        "  first launch (upload + index): {:.1} s",
        t_warm.elapsed().as_secs_f64()
    );
    let mut seed = 100u64;
    for &q_tokens in q_lengths {
        println!(" questions of {q_tokens} tokens");
        for &width in widths {
            let mut cost = Cost::default();
            // At least 16 questions and 4 launches a width.
            let launches = (16 / width).max(4);
            for _ in 0..launches {
                seed += 1;
                let qs = questions(width, q_tokens, sections, content, seed);
                let refs: Vec<&[ProbeRows]> = qs.iter().map(Vec::as_slice).collect();
                scan_split::take();
                let t = Instant::now();
                let raws =
                    scan_file_scans(&files, &group, &refs, Some(&arena), Holder::Shared, &plans);
                let wall = t.elapsed().as_micros() as u64;
                let split = scan_split::take();
                cost.add(&split);
                cost.caller_us += wall.saturating_sub(split.wave_us());
                let t = Instant::now();
                for per in heads(&raws) {
                    let band = pooled_band(&robust_band::<&str>(&per, None), &per, Pool::START);
                    std::hint::black_box(band);
                }
                cost.standing_us += t.elapsed().as_micros() as u64;
                cost.questions += width;
                cost.launches += 1;
            }
            cost.print(width);
        }
    }
}

/// **What a ranking launch costs the wave thread, a question, at each
/// width, against the whole kind** — 21,000 sections in one competition,
/// top-8 votes, three signed layers: the `scopes` kind's shape, its content
/// scaled down. Run with the card otherwise idle:
///
/// `cargo test --release -p candle-conversation --lib bench_question_ranking_launch -- --ignored --nocapture`
#[test]
#[ignore = "benchmark: needs an idle card"]
fn bench_question_ranking_launch() {
    for content in [64usize, 256] {
        bench_shape(21_000, content, &[48, 128, 256], &[1, 2, 4, 8, 16, 32, 64]);
    }
}

/// **The same against a ranking batch's field** (`rank_field`): 512 sections
/// at the knowledge base's ~1,224 content tokens a section, the widths the
/// pace reaches at ~1 ms a question.
///
/// `cargo test --release -p candle-conversation --lib bench_question_ranking_field -- --ignored --nocapture`
#[test]
#[ignore = "benchmark: needs an idle card"]
fn bench_question_ranking_field() {
    bench_shape(512, 1_224, &[128, 256], &[8, 32, 80, 128, 256]);
}
