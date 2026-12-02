//! The provenance gates over a real substrate, offline
//! (`docs/provenance_scoped_signatures.md` §3.2–§3.4, §4).
//!
//! Opens a workspace's substrate **read-only** — beside a running daemon, which
//! keeps writing it — and never touches the GPU. Probes are cut by the
//! projection's own boundary rule and window shape (`provenance::boundaries`,
//! `provenance::probe_windows`) and scored by late fusion's votes
//! (`provenance::window_score`): summed per file, which is today's scorer, and
//! tallied per window under each file aggregate.
//!
//! - **Gate 2** (`corpus::coverage`): every `code_reading` turn's signature
//!   tokens against its tokens.
//! - **Gate 3** (`retrieval`): recall of a file from probes that are not its
//!   own tokens, and the size bias of each rule.
//! - **Gate 4** (`paper`): the paper conversation's projections against
//!   written and mechanical expectations.
//! - **Questions** (`questions`): each file's calibration questions probing
//!   for it, their own turn left out, with and without the questions in the
//!   gallery.
//! - **Normalization** (`normalization`): every question scored raw and as
//!   production normalizes it, and against each file's background.
//! - **Chunk factor** (`chunk-factor`): a calibration factor per stored
//!   signature chunk, from the votes it wins on other files' questions.
//! - **Density** (`density`): each file's question 0 against galleries holding
//!   more and more of every file's other questions.
//! - **Question cut** (`question-cut`): the anomalous-signal exclusion over a
//!   gallery that holds calibration questions.
//! - **Competitions** (`competitions`): calibration questions scored in a
//!   competition of their own, combined with the content's.
//! - **Thinking** (`thinking`): question and thinking probes against the
//!   calibration competition whole, cut to its questions, or to its thinking.
//! - **Calibration cut** (`calibration-cut`): the calibration competition's
//!   cut as production learns it, over every calibrated file, judged on a
//!   question held out of both the learning and the gallery.
//! - **Momentum** (`momentum`): each file's held-out questions asked in
//!   sequence, their scans fed through the working set's momentum, staying on
//!   one file and switching to another.
//! - **Layers** (`layers`): fold-group weightings for content and for the
//!   calibration competition apart, from one scan each.
//! - **Dedup** (`dedup`): the content gallery reduced by a learned codebook —
//!   near duplicates within a file, codes common across files — sized, and
//!   judged on calibration questions.
//! - **Sample** (`sample`): a seeded pick of calibrated files, every one of
//!   their questions scored once against every file, written out labelled —
//!   the data a normalization is fitted to.
//! - **Battery sample** (`battery-sample`): the dependency battery's questions
//!   and the reasoning the model decodes after them, scored against every
//!   section, labelled by the files the battery says answer them — held-out
//!   data no gallery holds.
//! - **Battery common** (`battery-common`): the same probes with their
//!   commonest tokens taken out — measured against a background of calibration
//!   questions and one of code-reading sections — and scored again for each
//!   count of rarest tokens kept.
//! - **Hit map** (`hit-map`): one battery probe against one file's best
//!   section, the agreement of every token pair written out to be drawn.
//! - **Rerank** (`rerank`): the two-phase selection on the battery — the scan
//!   over every section, every file ranked, each question's top candidates
//!   read again by their phase locks and by their stored keys against the
//!   question's `sign(Q)`, both phases timed, each formula's hit rates.
//! - **Attend** (`attend`): phase 2 as real attention — each question's
//!   queries (its signature bits, or its captured Q) softmaxed over every
//!   key of a pool of candidate files from the log, each file scored by the
//!   mass it draws, under every pool size, layer set, dim set and temperature.
//! - **Query–key self-check** (`qk-self`): sampled sections' own stored
//!   query signs attended over a pool of sections, whether each draws to its
//!   own keys — that stored queries and keys are read in one space.
//! - **Calibration attend** (`cal-attend`): sampled calibration questions,
//!   each among its own file and a background of random files, read by real
//!   attention over their keys and by the scan's signature readings — the
//!   readings measured on many questions and apart from phase 1.
//! - **Layer sweep** (`layer-sweep`): the battery's captured raw Q attending
//!   over its candidates' keys at each of the model's attention layers, each
//!   layer and group of layers read alone and fused with phase 1 + locks.
//! - **Scan by attention** (`scan-attend`): one layer's query (raw or its
//!   signs) against every file's keys at that layer, as phase 1 by recall
//!   and fused with the scan, then phase 2 on each phase 1's top 100.
//! - **Reverse attention** (`reverse-attend`): every file's stored content
//!   `sign(Q)` against the question's captured keys — no key read from disk —
//!   judged as phase 1 and phase 2.
//! - **Capture Q** (`capture-q`): each battery question's raw Q from a
//!   running daemon's probe, kept for `attend`.
//! - **Calibration compare** (`cal-compare`): one battery question beside the
//!   calibration questions of its answer files — their words, and how their
//!   signatures meet the real question's — against other files' calibrations.
//! - **Momentum** (`momentum`): each battery turn replayed reprojection by
//!   reprojection, both phases scored at every step, for momentum to be
//!   simulated over.
//! - **Region profile** (`region-profile`): one battery question along its
//!   answer files' content, window by window, the windows holding the
//!   identifier it names marked, against other files' windows.
//! - **Identifier match** (`ident-match`): each question token against the
//!   content tokens that spell the identifier it names, where the answer files
//!   use it, placed among its agreements with every other token of the files.
//! - **Lab** (`lab`): the dependency battery's questions, probed once as a
//!   chat's opening probes them, ranked against the files that answer them
//!   under a formula read from a YAML file — re-ranked on every save with
//!   `--watch`, so the scoring formula is iterated without restarting the
//!   daemon (`lab`, `lab_formula`, `lab.yaml`).
//!
//! The sweep, gate 4, the questions gate, the normalization probe and the
//! chunk factor scan on a running daemon's gallery
//! (`POST /v1/substrate/zend/scan`, `remote_gallery`), named by
//! `--daemon <url> --node <member hex>`; the rest scans on the CPU.
//!
//! Run, from the repository root:
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> files [path filter]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> retrieval [probes per source]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> sweep [probes per source] [background probes] [only this source] \
//!     --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> paper <dialogue timeline, hex> <expectations.yaml> \
//!     --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> questions [probes per file] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> normalization [path filter …] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> chunk-factor --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> density --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> question-cut --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> competitions --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> thinking --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> calibration-cut --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> momentum --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> layers --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> sample [files] [seed] [out.csv] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> battery-sample [files] [seed] [out.csv] [questions] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> battery-common [files] [seed] [out.csv] [questions] [agreement] \
//!     --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> rerank [candidates] [questions] [out.csv] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> cal-compare <question id> --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> attend [candidates] [questions] [out.csv] [window] [captured Q dir] \
//!     --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> capture-q [dir] [questions] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> layer-sweep [candidates] [questions] [out.csv] [captured Q dir] \
//!     [all|L<n>] [raw|sign|forms] \
//!     --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> scan-attend [L<n>] [raw|sign] [questions] [captured Q dir] \
//!     --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> reverse-attend [questions] [captured Q+K dir] [seed] \
//!     --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> qk-self [sections] [seed]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> cal-attend [questions] [background files] [seed] [random|scanned] \
//!     --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> momentum [candidates] [questions] [out.csv] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> region-profile <question id> <needle> --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> ident-match <question id> <needle> --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> hit-map <part> <out dir> <question id | cal<section id>>:<file path>... \
//!     --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> scan-loop [passes] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> dedup [sample files] [questions per file] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     <workspace dir> lab <battery.yaml> <formula.yaml> [--watch] [--topk] [--decode <tokens>] \
//!     --daemon <url> --node <hex>

mod anomaly;
mod attend;
mod attention;
mod attribution;
mod background;
mod battery_common;
mod battery_sample;
mod boilerplate;
mod cal_attend;
mod cal_compare;
mod calibration_cut;
mod capture_q;
mod chunk_factor;
mod codebook;
mod competitions;
mod corpus;
mod dedup_gate;
mod density;
mod fusion;
mod hit_map;
mod ident_match;
mod judge;
mod key_reads;
mod lab;
mod lab_formula;
mod lab_probes;
mod lab_runs;
mod layer_sweep;
mod layers_gate;
mod momentum;
mod momentum_gate;
mod norm_probe;
mod paper;
mod phase_lock;
mod q_stats;
mod qk_score;
mod qk_self;
mod question_cut;
mod questions_gate;
mod ranking;
mod region_profile;
mod regions;
mod remote_gallery;
mod rerank;
mod retrieval;
mod reverse_attend;
mod rules;
mod sample_gate;
mod scan_attend;
mod scan_loop;
mod sig_params;
mod stats;
mod sweep;
mod thinking_gate;
mod whole_kind;

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::boundaries::BoundaryRule;
use candle_conversation::substrate::Substrate;
use candle_conversation::{REPROJECT_EVERY_N_TOKENS, REPROJECT_TRIGGER_TEXTS};
use tokenizers::Tokenizer;

use corpus::{Gallery, ANALYSIS, CODE_READING, DIALOGUE};
use remote_gallery::Daemon;

/// `args` less `--daemon <url>` and `--node <hex>`, and the daemon they name
/// when both are given.
fn split_daemon(args: Vec<String>) -> anyhow::Result<(Vec<String>, Option<Daemon>)> {
    let (mut url, mut node, mut rest) = (None, None, Vec::new());
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--daemon" => {
                url = Some(
                    it.next()
                        .ok_or_else(|| anyhow::anyhow!("--daemon needs a url"))?,
                )
            }
            "--node" => {
                node = Some(
                    it.next()
                        .ok_or_else(|| anyhow::anyhow!("--node needs a member"))?,
                )
            }
            _ => rest.push(a),
        }
    }
    let daemon = match (url, node) {
        (Some(url), Some(node)) => Some(Daemon {
            url: url.trim_end_matches('/').to_string(),
            node,
        }),
        (None, None) => None,
        _ => anyhow::bail!("--daemon and --node go together"),
    };
    Ok((rest, daemon))
}

fn main() -> anyhow::Result<()> {
    let (args, daemon) = split_daemon(std::env::args().skip(1).collect())?;
    let dir = PathBuf::from(args.first().map(String::as_str).unwrap_or(".."));
    let command = args.get(1).map(String::as_str).unwrap_or("retrieval");
    let daemon = || {
        daemon.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "`{command}` scans on a running daemon: give --daemon <url> --node <hex>"
            )
        })
    };

    // The battery sample reads nothing from the substrate: its questions are
    // the battery's, probed and scored on the daemon.
    if command == "battery-sample" {
        let count = args.get(2).map(|a| a.parse()).transpose()?.unwrap_or(600);
        let seed = args.get(3).map(|a| a.parse()).transpose()?.unwrap_or(1);
        let out = PathBuf::from(
            args.get(4)
                .map(String::as_str)
                .unwrap_or("target/provenance-sample/battery.csv"),
        );
        let limit = args
            .get(5)
            .map(|a| a.parse())
            .transpose()?
            .unwrap_or(usize::MAX);
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return battery_sample::run(&batteries, limit, count, seed, &out, daemon()?);
    }
    // Capturing Q reads nothing from the substrate either.
    if command == "capture-q" {
        let dir = PathBuf::from(
            args.get(2)
                .map(String::as_str)
                .unwrap_or("target/provenance-sample/captured-q"),
        );
        let limit = args
            .get(3)
            .map(|a| a.parse())
            .transpose()?
            .unwrap_or(usize::MAX);
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return capture_q::run(&batteries, limit, &dir, daemon()?);
    }
    // The captured Q's statistics read only the captures.
    if command == "q-stats" {
        let dir = PathBuf::from(
            args.get(2)
                .map(String::as_str)
                .unwrap_or("target/provenance-sample/captured-q"),
        );
        return q_stats::run(&dir);
    }
    // The signature order from captured Q reads only the captures.
    if command == "sig-params" {
        let dir = PathBuf::from(
            args.get(2)
                .map(String::as_str)
                .unwrap_or("target/provenance-sample/captured-q"),
        );
        return sig_params::run(&dir);
    }

    let t = Instant::now();
    let mut sub = Substrate::new();
    let mut sp = SubstratePersistence::open_in_with_substrate_read_only(&dir, &mut sub)?;
    println!(
        "opened {} read-only in {:.1}s",
        dir.display(),
        t.elapsed().as_secs_f64()
    );
    let tokenizer = match sp.read_tokenizer_bytes()? {
        Some(bytes) => Tokenizer::from_bytes(bytes).map_err(|e| anyhow::anyhow!("{e}"))?,
        None => anyhow::bail!("the substrate holds no tokenizer"),
    };
    // The sample reads the knowledge base's sections through the daemon and
    // only the calibration questions from the substrate.
    if command == "sample" {
        let count = args.get(2).map(|a| a.parse()).transpose()?.unwrap_or(100);
        let seed = args.get(3).map(|a| a.parse()).transpose()?.unwrap_or(1);
        let out = PathBuf::from(
            args.get(4)
                .map(String::as_str)
                .unwrap_or("target/provenance-sample/scores.csv"),
        );
        return sample_gate::run(&corpus::questions(&sub), count, seed, &out, daemon()?);
    }
    if command == "ident-match" {
        let (Some(id), Some(needle)) = (args.get(2), args.get(3)) else {
            anyhow::bail!("ident-match needs <question id> <needle>");
        };
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return ident_match::run(ident_match::IdentMatch {
            batteries: &batteries,
            id,
            needle,
            sub: &sub,
            sp: &mut sp,
            tokenizer: &tokenizer,
            daemon: daemon()?,
        });
    }
    if command == "region-profile" {
        let (Some(id), Some(needle)) = (args.get(2), args.get(3)) else {
            anyhow::bail!("region-profile needs <question id> <needle>");
        };
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return region_profile::run(region_profile::RegionProfile {
            batteries: &batteries,
            id,
            needle,
            sub: &sub,
            sp: &mut sp,
            tokenizer: &tokenizer,
            daemon: daemon()?,
        });
    }
    if command == "momentum" {
        let arg = |i: usize| args.get(i).map(String::as_str);
        let candidates = arg(2).map(str::parse).transpose()?.unwrap_or(300);
        let limit = arg(3).map(str::parse).transpose()?.unwrap_or(usize::MAX);
        let out = PathBuf::from(arg(4).unwrap_or("target/provenance-sample/momentum.csv"));
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return momentum::run(momentum::Momentum {
            batteries: &batteries,
            limit,
            candidates,
            out: &out,
            sub: &sub,
            daemon: daemon()?,
        });
    }
    if command == "cal-compare" {
        let id = args
            .get(2)
            .ok_or_else(|| anyhow::anyhow!("cal-compare needs <question id>"))?;
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        let asked = corpus::questions(&sub);
        return cal_compare::run(cal_compare::CalCompare {
            batteries: &batteries,
            id,
            asked: &asked,
            sub: &sub,
            sp: &mut sp,
            tokenizer: &tokenizer,
            daemon: daemon()?,
        });
    }
    if command == "rerank" {
        let arg = |i: usize| args.get(i).map(String::as_str);
        let candidates = arg(2).map(str::parse).transpose()?.unwrap_or(300);
        let limit = arg(3).map(str::parse).transpose()?.unwrap_or(usize::MAX);
        let out = PathBuf::from(arg(4).unwrap_or("target/provenance-sample/rerank.csv"));
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return rerank::run(rerank::Rerank {
            batteries: &batteries,
            limit,
            candidates,
            out: &out,
            sub: &sub,
            sp: &mut sp,
            daemon: daemon()?,
        });
    }
    if command == "cal-attend" {
        let arg = |i: usize| args.get(i).map(String::as_str);
        let n = arg(2).map(str::parse).transpose()?.unwrap_or(150);
        let background = arg(3).map(str::parse).transpose()?.unwrap_or(99);
        let seed = arg(4).map(str::parse).transpose()?.unwrap_or(1);
        let pool = match arg(5).unwrap_or("random") {
            "random" => cal_attend::PoolKind::Random,
            "scanned" => cal_attend::PoolKind::Scanned,
            other => anyhow::bail!("no pool `{other}`: random or scanned"),
        };
        return cal_attend::run(&sub, &mut sp, n, background, seed, pool, daemon()?);
    }
    if command == "qk-self" {
        let n = args.get(2).map(|a| a.parse()).transpose()?.unwrap_or(60);
        let seed = args.get(3).map(|a| a.parse()).transpose()?.unwrap_or(1);
        return qk_self::run(&sub, &mut sp, n, seed);
    }
    if command == "reverse-attend" {
        let arg = |i: usize| args.get(i).map(String::as_str);
        let limit = arg(2).map(str::parse).transpose()?.unwrap_or(56);
        let captured = PathBuf::from(arg(3).unwrap_or("target/provenance-sample/captured-qk"));
        let seed = arg(4).map(str::parse).transpose()?.unwrap_or(1);
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return reverse_attend::run(reverse_attend::ReverseAttend {
            batteries: &batteries,
            limit,
            captured: &captured,
            seed,
            sub: &sub,
            daemon: daemon()?,
        });
    }
    if command == "scan-attend" {
        let arg = |i: usize| args.get(i).map(String::as_str);
        let model: usize = arg(2).unwrap_or("L15").trim_start_matches('L').parse()?;
        anyhow::ensure!(model % 4 == 3, "layer {model} is not an attention layer");
        let sign = match arg(3).unwrap_or("sign") {
            "raw" => false,
            "sign" => true,
            other => anyhow::bail!("no query `{other}`: raw or sign"),
        };
        let limit = arg(4).map(str::parse).transpose()?.unwrap_or(56);
        let captured = PathBuf::from(arg(5).unwrap_or("target/provenance-sample/captured-q"));
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return scan_attend::run(scan_attend::ScanAttend {
            batteries: &batteries,
            limit,
            captured: &captured,
            layer: (model - 3) / 4,
            sign,
            sub: &sub,
            sp: &mut sp,
            daemon: daemon()?,
        });
    }
    if command == "layer-sweep" {
        let arg = |i: usize| args.get(i).map(String::as_str);
        let candidates = arg(2).map(str::parse).transpose()?.unwrap_or(100);
        let limit = arg(3).map(str::parse).transpose()?.unwrap_or(usize::MAX);
        let out = PathBuf::from(arg(4).unwrap_or("target/provenance-sample/layer_sweep.csv"));
        let captured = PathBuf::from(arg(5).unwrap_or("target/provenance-sample/captured-q"));
        // A model layer (3, 7, …, 47) names its KV layer; "all" reads every one.
        let layer = match arg(6).unwrap_or("all") {
            "all" => None,
            l => {
                let model: usize = l.trim_start_matches('L').parse()?;
                anyhow::ensure!(model % 4 == 3, "layer {model} is not an attention layer");
                Some((model - 3) / 4)
            }
        };
        let (sign, forms) = match arg(7).unwrap_or("raw") {
            "raw" => (false, false),
            "sign" => (true, false),
            "forms" => (false, true),
            other => anyhow::bail!("no query `{other}`: raw, sign or forms"),
        };
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return layer_sweep::run(layer_sweep::LayerSweep {
            batteries: &batteries,
            limit,
            candidates,
            out: &out,
            captured: &captured,
            layer,
            sign,
            forms,
            sub: &sub,
            sp: &mut sp,
            daemon: daemon()?,
        });
    }
    if command == "attend" {
        let arg = |i: usize| args.get(i).map(String::as_str);
        let candidates = arg(2).map(str::parse).transpose()?.unwrap_or(300);
        let limit = arg(3).map(str::parse).transpose()?.unwrap_or(usize::MAX);
        let out = PathBuf::from(arg(4).unwrap_or("target/provenance-sample/attend.csv"));
        let window = battery_sample::Part::named(arg(5).unwrap_or("question"))
            .ok_or_else(|| anyhow::anyhow!("no window `{}`", arg(5).unwrap_or_default()))?;
        let captured = arg(6).map(PathBuf::from);
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return attend::run(attend::Attend {
            batteries: &batteries,
            limit,
            candidates,
            out: &out,
            window,
            captured: captured.as_deref(),
            sub: &sub,
            sp: &mut sp,
            daemon: daemon()?,
        });
    }
    if command == "hit-map" {
        let (Some(part), Some(dir)) = (args.get(2), args.get(3)) else {
            anyhow::bail!("hit-map needs <part> <out dir> <question id>:<file path>...");
        };
        let part = battery_sample::Part::named(part).ok_or_else(|| {
            anyhow::anyhow!("no part `{part}`: question, early, thinking or whole")
        })?;
        let dir = PathBuf::from(dir);
        let cases = args[4..]
            .iter()
            .map(|s| hit_map::Case::parse(s, &dir))
            .collect::<anyhow::Result<Vec<_>>>()?;
        anyhow::ensure!(
            !cases.is_empty(),
            "hit-map needs at least one <question id>:<file path>"
        );
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return hit_map::run(hit_map::HitMap {
            batteries: &batteries,
            part,
            cases: &cases,
            asked: &corpus::questions(&sub),
            sub: &sub,
            daemon: daemon()?,
        });
    }
    if command == "battery-common" {
        let arg = |i: usize| args.get(i).map(String::as_str);
        let count = arg(2).map(str::parse).transpose()?.unwrap_or(600);
        let seed = arg(3).map(str::parse).transpose()?.unwrap_or(1);
        let out = PathBuf::from(arg(4).unwrap_or("target/provenance-sample/battery_common.csv"));
        let limit = arg(5).map(str::parse).transpose()?.unwrap_or(usize::MAX);
        let at = arg(6).map(str::parse).transpose()?.unwrap_or(0.75);
        let batteries = [
            Path::new("zend/examples/dependency_battery/battery.yaml"),
            Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
        ];
        return battery_common::run(battery_common::CommonRun {
            batteries: &batteries,
            limit,
            count,
            seed,
            at,
            out: &out,
            asked: &corpus::questions(&sub),
            sub: &sub,
            daemon: daemon()?,
        });
    }
    let triggers: Vec<String> = REPROJECT_TRIGGER_TEXTS.map(String::from).to_vec();
    let rule = BoundaryRule::from_tokenizer(&tokenizer, &triggers, REPROJECT_EVERY_N_TOKENS);

    let layers: Vec<u32> = [CODE_READING, DIALOGUE]
        .into_iter()
        .chain(ANALYSIS)
        .collect();
    let mut by_layer = corpus::load(&sub, &mut sp, &layers)?;
    let files = corpus::files(&mut by_layer, &tokenizer, corpus::questions(&sub));
    println!(
        "calibration: {} files, {} questions",
        files.iter().filter(|f| !f.questions.is_empty()).count(),
        files.iter().map(|f| f.questions.len()).sum::<usize>()
    );
    corpus::coverage(&files);
    if files.len() < 2 {
        println!("fewer than two code_reading files — nothing to rank yet");
        return Ok(());
    }
    let Some(gallery) = Gallery::build(&files, &rule) else {
        anyhow::bail!("the gallery holds no signature, or signatures of more than one width");
    };
    println!(
        "gallery: {} files, {} tokens, {} windows",
        files.len(),
        gallery.flat.len(),
        gallery.windows.len()
    );
    match command {
        "files" => {
            let filter = args.get(2).map(String::as_str).unwrap_or("");
            let shown = files
                .iter()
                .filter(|f| f.path.as_deref().unwrap_or("").contains(filter));
            for f in shown {
                println!(
                    "{:016x} {} turns {}",
                    f.timeline,
                    f.turns.len(),
                    f.path.as_deref().unwrap_or("<no path>")
                );
            }
        }
        "retrieval" => {
            let per_source = args.get(2).map(|a| a.parse()).transpose()?.unwrap_or(40);
            retrieval::run(&sub, &files, &gallery, &mut by_layer, &rule, per_source);
        }
        "sweep" => {
            let per_source = args.get(2).map(|a| a.parse()).transpose()?.unwrap_or(40);
            let background_probes = args.get(3).map(|a| a.parse()).transpose()?.unwrap_or(64);
            let only = args.get(4).map(String::as_str);
            sweep::run(
                &sub,
                &files,
                &mut by_layer,
                &rule,
                per_source,
                background_probes,
                only,
                daemon()?,
            )?;
        }
        "paper" => {
            let timeline = u64::from_str_radix(
                args.get(2)
                    .ok_or_else(|| anyhow::anyhow!("paper needs the dialogue's timeline"))?,
                16,
            )?;
            let expectations = PathBuf::from(
                args.get(3)
                    .ok_or_else(|| anyhow::anyhow!("paper needs the expectations file"))?,
            );
            paper::run(
                &files,
                &mut by_layer,
                &rule,
                &tokenizer,
                timeline,
                &expectations,
                daemon()?,
            )?;
        }
        "questions" => {
            let per_file = args.get(2).map(|a| a.parse()).transpose()?.unwrap_or(4);
            questions_gate::run(&files, per_file, daemon()?)?;
        }
        "normalization" => {
            norm_probe::run(&files, &args[2..], daemon()?)?;
        }
        "chunk-factor" => {
            chunk_factor::run(&files, &tokenizer, daemon()?)?;
        }
        "density" => {
            density::run(&files, daemon()?)?;
        }
        "question-cut" => {
            question_cut::run(&files, daemon()?)?;
        }
        "competitions" => {
            competitions::run(&files, daemon()?)?;
        }
        "thinking" => {
            thinking_gate::run(&files, daemon()?)?;
        }
        "calibration-cut" => {
            calibration_cut::run(&files, daemon()?)?;
        }
        "momentum" => {
            momentum_gate::run(&files, daemon()?)?;
        }
        "layers" => {
            layers_gate::run(&files, daemon()?)?;
        }
        "scan-loop" => {
            let passes = args.get(2).map(|a| a.parse()).transpose()?.unwrap_or(5);
            scan_loop::run(&files, passes, daemon()?)?;
        }
        "dedup" => {
            let sample = args.get(2).map(|a| a.parse()).transpose()?.unwrap_or(200);
            let per_file = args.get(3).map(|a| a.parse()).transpose()?.unwrap_or(3);
            dedup_gate::run(&files, sample, per_file, daemon()?)?;
        }
        "lab" => {
            let flag = |f: &str| args[2..].iter().any(|a| a == f);
            let rest: Vec<&String> = args[2..].iter().filter(|a| !a.starts_with("--")).collect();
            let (Some(battery), Some(formula)) = (rest.first(), rest.get(1)) else {
                anyhow::bail!(
                    "lab needs <battery.yaml> <formula.yaml> [--watch] [--topk] [--decode <tokens>]"
                );
            };
            let (battery, formula) = (PathBuf::from(battery), PathBuf::from(formula));
            let decode = args
                .iter()
                .position(|a| a == "--decode")
                .and_then(|i| args.get(i + 1))
                .map(|n| n.parse())
                .transpose()?
                .unwrap_or(1);
            lab::run(lab::LabRun {
                files: &files,
                gallery: &gallery,
                chain: lab::chain_files(&sub, &files),
                battery: &battery,
                formula: &formula,
                watch: flag("--watch"),
                topk: flag("--topk"),
                decode,
                daemon: daemon()?,
            })?;
        }
        other => {
            anyhow::bail!(
                "unknown command `{other}`: files, retrieval, sweep, paper, questions, \
                 normalization, chunk-factor, density, question-cut, competitions, thinking, \
                 calibration-cut, momentum, layers, sample, battery-sample, battery-common, \
                 hit-map, rerank, cal-compare, momentum, region-profile, ident-match, scan-loop, \
                 dedup or lab"
            )
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_daemon_flags_come_out_of_the_arguments_anywhere() {
        let args = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        let (rest, daemon) =
            split_daemon(args(".. --daemon http://h:8081/ questions 1 --node 00ab")).unwrap();
        assert_eq!(rest, args(".. questions 1"));
        let daemon = daemon.unwrap();
        assert_eq!(
            (daemon.url.as_str(), daemon.node.as_str()),
            ("http://h:8081", "00ab")
        );
        assert!(split_daemon(args(".. questions")).unwrap().1.is_none());
        assert!(split_daemon(args(".. --node 00ab")).is_err());
    }
}
