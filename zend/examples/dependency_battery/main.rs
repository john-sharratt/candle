//! `dependency_battery` — the codebase dependency battery of
//! `docs/unbounded_agents.md` §9.12, against a running zend.
//!
//! - `run`: ask every question of `battery.yaml` under each arm (`arms.rs`) —
//!   or those `--arms` names (`selection.rs`) — up to its highest run, what
//!   the results file does not already record, sixteen at a time and
//!   interleaved (`schedule.rs`); each answer a fresh conversation over the
//!   daemon's HTTP API with the arm's tools mode, retrieval dials and prompt
//!   (`prompt.rs`; R1's files retrieved by BM25, `rag/`, and R2's the same
//!   ranking filled to the memory's budget in the tokens of the model's
//!   `--tokenizer`), scored (`score.rs`), read back for what its projection
//!   points placed (`placement.rs`) and deleted, one JSON line each — a line
//!   that says what it was asked (`asked.rs`), so an answer recorded before
//!   its question or key was edited is asked again; the card's load
//!   sampled beside it (`telemetry.rs`), and the member's K/V census
//!   (`GET /v1/kv/census`) taken as it starts and ends.
//! - `fill`: R2's files packed for every question and each request checked
//!   against the model's window and the gateway's body limit, nothing asked.
//! - `sweep`: tombstone every conversation of the battery's thread and prove
//!   none is listed after (`sweep.rs`); `run` sweeps before it asks anything
//!   and at its end, so no answer can be placed an earlier run's question.
//! - `analyse`: every figure's data and table of §9.12, §6.5 and §9.6.9 from
//!   those lines (`analyse.rs`, `report.rs`), over the questions every arm
//!   answered (`common.rs`).
//! - `figures`: the paper's ten data figures as inline-SVG snippets, drawn
//!   from those CSVs (`figures/`); the needle figure only where its CSV is.
//! - `rescore`: a recorded run's answers scored again under a battery's key
//!   (`rescore.rs`), for the runs made before a key was corrected: each
//!   line's recall and missed items from the answer text it kept, a line the
//!   key judges as before written byte for byte, into a file `analyse` reads.
//! - `direct`: the direct questions, generated from the source by rule
//!   (`direct.rs`), as `battery.yaml` lists them.
//! - `lock`: the questions scored by the phase lock against the member's whole
//!   knowledge base, no answer asked (`lock.rs`): each answer file's rank,
//!   top-1/5/10, MRR, and the launches' cost.
//!
//! **Start with the light battery.** C1 is the production system — seed files,
//! full projection, re-selection through the reasoning — so a change to
//! retrieval is measured first by C1 alone, one run of the 128 questions
//! (about an hour), against the last full battery's C1:
//!
//! - recall (one run's 95% interval is about ±6 points: it catches a
//!   regression or a large gain, not a point or two);
//! - an answer file placed at the opening and for the first answer token, and
//!   the share of the opening's misses brought in during reasoning — the rise
//!   between the two needs no control arm;
//! - recall with an answer file placed and without.
//!
//! **The direct questions name their function**, which a search for the word
//! answers. `battery_described.yaml` asks for the same functions by what they
//! do, and is run beside the battery, `--battery` naming it, into a file of its
//! own.
//!
//! The full battery — every arm, three runs, about eleven hours — is for
//! confirming what the light one shows, the contrasts (C1 − B1 needs B1 on the
//! same build) and any figure the paper quotes.
//!
//! ```sh
//! # the light battery: C1, one run
//! cargo run -p zend --release --example dependency_battery -- run \
//!   --zend http://192.168.1.2:8081 --node 223ebb209828d84c --repo D:\prog\candle \
//!   --out docs/results/battery_128_<date>/answers.jsonl --arms c1 --runs 1
//! # the full battery; R2 counts its files with the model's tokenizer
//! cargo run -p zend --release --example dependency_battery -- run \
//!   --zend http://192.168.1.2:8081 --node 223ebb209828d84c --repo D:\prog\candle \
//!   --out docs/results/battery_128/answers.jsonl --tokenizer <model>/tokenizer.json
//! # the two baselines' three runs, and three more of C1 and B1, interleaved:
//! cargo run -p zend --release --example dependency_battery -- run \
//!   --zend http://192.168.1.2:8081 --node 223ebb209828d84c --repo D:\prog\candle \
//!   --out docs/results/battery_128/answers.jsonl --arms r1,t1,c1:6,b1:6 --runs 3
//! cargo run -p zend --release --example dependency_battery -- analyse \
//!   --answers docs/results/battery_128/answers.jsonl --kv-layers 12 \
//!   --out docs/results/battery_128
//! # an earlier run under the battery's key as it now stands:
//! cargo run -p zend --release --example dependency_battery -- rescore \
//!   --answers docs/results/battery_128/answers.jsonl \
//!   --battery zend/examples/dependency_battery/battery.yaml \
//!   --out docs/results/battery_128/answers_rescored.jsonl
//! ```

mod analyse;
mod arms;
mod asked;
mod battery;
mod client;
mod common;
mod direct;
mod figures;
mod grounding;
mod hits;
mod load;
mod lock;
mod placement;
mod probe;
mod prompt;
mod rag;
mod report;
mod report_baselines;
mod rescore;
mod run;
mod schedule;
mod score;
mod seen;
mod selected;
mod selection;
mod speed;
mod stats;
mod sweep;
mod telemetry;
mod view;

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context};
use clap::{Parser, Subcommand};
use cluster::dispatch::BODY_LIMIT;
use serde_json::Value;
use tracing_subscriber::EnvFilter;

use arms::{Arm, HELD};
use asked::current;
use battery::{checked, Battery, Question};
use client::{request, Zend};
use prompt::prompt;
use rag::context::Packed;
use rag::token_budget::{Count, ModelTokens, MEMORY_BUDGET_TOKENS};
use rag::Retriever;
use score::words;
use selection::arm_runs;

#[derive(Parser)]
#[command(about = "The §9.12 dependency battery against a running zend")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Ask the battery.
    Run {
        /// The member's HTTP base, e.g. `http://192.168.1.2:8081`, reached
        /// from the member's own machine.
        #[arg(long)]
        zend: String,
        /// The member that answers every question: its zend node id, 16 hex
        /// digits, as `cluster_status` lists it.
        #[arg(long)]
        node: String,
        /// The repository the questions are about, for its files and its
        /// grounding vocabulary.
        #[arg(long)]
        repo: PathBuf,
        /// The battery; defaults to the one beside this example.
        #[arg(long)]
        battery: Option<PathBuf>,
        /// Where the answers' lines go; a run is taken up again from it.
        #[arg(long)]
        out: PathBuf,
        /// Where the telemetry samples go; beside `out` by default.
        #[arg(long)]
        telemetry: Option<PathBuf>,
        /// The thread the battery's conversations are named under.
        #[arg(long, default_value = "battery-128")]
        thread: String,
        /// The highest run each arm is asked to; the runs `out` already
        /// records are not asked again.
        #[arg(long, default_value_t = 3)]
        runs: u32,
        /// Ask only these arms, by id; `id:n` asks that arm to run `n`
        /// instead of `--runs`. Every arm when none is named.
        #[arg(long, value_delimiter = ',')]
        arms: Vec<String>,
        #[arg(long, default_value_t = 16)]
        concurrency: usize,
        /// The queue's shuffle seed.
        #[arg(long, default_value_t = analyse::SEED)]
        seed: u64,
        /// Ask only these question ids.
        #[arg(long, value_delimiter = ',')]
        only: Vec<String>,
        /// The answering model's `tokenizer.json`: R2's files are counted in
        /// its tokens, so R2 is not asked without it.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// The calibration set the held arms draw on; E1 is not asked without it.
        #[arg(long)]
        set: Option<String>,
    },
    /// Pack R2's files for every question and check each request against
    /// what the daemon takes, asking nothing: the tokens its files fill, as
    /// `run` prints them before its first question.
    Fill {
        /// The repository the questions are about.
        #[arg(long)]
        repo: PathBuf,
        /// The battery; defaults to the one beside this example.
        #[arg(long)]
        battery: Option<PathBuf>,
        /// The answering model's `tokenizer.json`.
        #[arg(long)]
        tokenizer: PathBuf,
    },
    /// Tombstone every conversation of the battery's thread, archived ones
    /// included, and fail unless none is listed after (`sweep.rs`). `run`
    /// does this before it asks anything and again at its end.
    Sweep {
        /// The member's HTTP base, reached from the member's own machine.
        #[arg(long)]
        zend: String,
        /// The member whose conversations are swept: its zend node id.
        #[arg(long)]
        node: String,
        /// The thread the battery's conversations are named under.
        #[arg(long, default_value = "battery-128")]
        thread: String,
    },
    /// Write every figure's data and table from a run's answers.
    Analyse {
        #[arg(long)]
        answers: PathBuf,
        /// The telemetry samples; beside `answers` by default.
        #[arg(long)]
        telemetry: Option<PathBuf>,
        /// The K/V layers of the model that answered: the K/V census counts a
        /// token once per layer, the format census once. Flash-Next, for one,
        /// holds K/V on 12 of its 48 layers; Qwen4-35B-A3B on ten of its 40
        /// trunk layers, and a draft head adds a KV layer of its own.
        #[arg(long)]
        kv_layers: u32,
        /// The battery the answers were asked from: given it, an answer to a
        /// question it now words otherwise, or scored by another key than it
        /// now holds, is left out (`asked.rs`).
        #[arg(long)]
        battery: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Score a recorded run's answers again under a battery's key
    /// (`rescore.rs`): each line's recall and missed items from its answer
    /// text, every line otherwise as it was, a line of a question the battery
    /// does not list refused.
    Rescore {
        /// The answers file of the run to score again.
        #[arg(long)]
        answers: PathBuf,
        /// The battery whose key scores it; defaults to the one beside this
        /// example.
        #[arg(long)]
        battery: Option<PathBuf>,
        /// Where the rescored lines go: a file of its own, never `answers`.
        #[arg(long)]
        out: PathBuf,
    },
    /// Draw the paper's ten data figures as inline-SVG snippets from the
    /// CSVs `analyse` wrote into `dir`, into `dir/figures`.
    Figures {
        #[arg(long)]
        dir: PathBuf,
        /// The files the provenance gallery ranked the needle questions
        /// among: the random ranking's denominator.
        #[arg(long)]
        gallery_files: u32,
        /// The BF16 bytes one resident token's K/V takes over every K/V
        /// layer, as `summary.md`'s load table gives it.
        #[arg(long)]
        bf16_per_token: f64,
    },
    /// Score the questions by the phase lock against the member's whole
    /// knowledge base, and write its answer to `out`.
    Lock {
        /// The member's HTTP base, reached from the member's own machine.
        #[arg(long)]
        zend: String,
        /// The member that scores: its zend node id, 16 hex digits.
        #[arg(long)]
        node: String,
        /// The repository the questions are about.
        #[arg(long)]
        repo: PathBuf,
        /// The battery; defaults to the one beside this example.
        #[arg(long)]
        battery: Option<PathBuf>,
        /// An admin's subject, provider and email: a real account's.
        #[arg(long)]
        admin_sub: String,
        #[arg(long, default_value = "google")]
        admin_provider: String,
        #[arg(long)]
        admin_email: String,
        /// Best files reported a question.
        #[arg(long, default_value_t = 10)]
        top: usize,
        /// Pool only the files no deeper than this below their repository.
        #[arg(long)]
        max_depth: Option<usize>,
        /// Score each question's captured signatures (`<dir>/<id>.json`, as
        /// `provenance_gates capture-q` writes them), not its text.
        #[arg(long)]
        captured: Option<PathBuf>,
        /// Have the member score each question's answer and best files again
        /// on the host and report every difference.
        #[arg(long)]
        check: bool,
        #[arg(long)]
        out: PathBuf,
        /// Score only these question ids.
        #[arg(long, value_delimiter = ',')]
        only: Vec<String>,
    },
    /// Print the direct questions generated from `repo`.
    Direct {
        #[arg(long)]
        repo: PathBuf,
        #[arg(long, default_value_t = 43)]
        count: usize,
        #[arg(long, default_value_t = analyse::SEED)]
        seed: u64,
        /// A battery whose functions are not asked again.
        #[arg(long)]
        exclude: Option<PathBuf>,
        /// The ids' letter, `d` by default.
        #[arg(long, default_value = "d")]
        prefix: String,
        /// Write a whole battery file here, under its `questions:` key,
        /// instead of printing the entries.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// Every identifier-like word in the repository's source and documents.
fn vocabulary(repo: &Path) -> anyhow::Result<HashSet<String>> {
    let mut vocab = HashSet::new();
    for entry in ignore::WalkBuilder::new(repo).build() {
        let entry = entry?;
        let p = entry.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if p.is_file()
            && matches!(
                p.extension().and_then(|x| x.to_str()),
                Some("rs" | "cu" | "cuh" | "md" | "yaml" | "toml")
            )
        {
            vocab.extend(words(name).map(str::to_string));
            if let Ok(text) = std::fs::read_to_string(p) {
                vocab.extend(words(&text).map(str::to_string));
            }
        }
    }
    Ok(vocab)
}

/// What of `repo` holds the questions with their answers, and so is no source
/// for them: this example's folder, whose batteries list what each question
/// expects and whose tests quote them; every results folder under
/// `docs/results`; the expectations the provenance gates score by; and the
/// `battery` asked and the folder its `results` go to, wherever they are.
fn answer_keys(repo: &Path, battery: &Path, results: &Path) -> Vec<PathBuf> {
    vec![
        repo.join("zend/examples/dependency_battery"),
        repo.join("docs/results"),
        repo.join("docs/provenance_expectations"),
        battery.to_path_buf(),
        results.to_path_buf(),
    ]
}

/// The files block of each retrieving arm of `arms` for each of `questions`,
/// from `repo` indexed without `exclude` — the battery, whose `expect` lists
/// are its answers, and the folder its results go to. R1's is packed under
/// its own budget; R2's is the same ranking under the memory's, counted by
/// the model's tokenizer at `tokenizer`, and each of its requests is checked
/// against what the daemon takes (`r2_fits`).
fn retrieval(
    repo: &Path,
    exclude: &[PathBuf],
    questions: &[Question],
    arms: &[(Arm, u32)],
    tokenizer: Option<&Path>,
) -> anyhow::Result<HashMap<Arm, HashMap<String, Packed>>> {
    let named = |arm: Arm| arms.iter().any(|(a, _)| *a == arm);
    let mut out = HashMap::new();
    if !named(Arm::R1) && !named(Arm::R2) {
        return Ok(out);
    }
    let retriever = Retriever::build(repo, exclude)?;
    println!(
        "R1 and R2 retrieve from {} files of {}",
        retriever.files(),
        repo.display()
    );
    if named(Arm::R1) {
        out.insert(
            Arm::R1,
            questions
                .iter()
                .map(|q| (q.id.clone(), retriever.retrieve(&q.question)))
                .collect(),
        );
    }
    if named(Arm::R2) {
        let path = tokenizer.context(
            "R2's files are counted in the model's tokens: name its tokenizer.json with \
             --tokenizer, or leave r2 out of --arms",
        )?;
        let count = ModelTokens::load(path)?;
        let mut blocks = HashMap::new();
        let mut tokens = Vec::with_capacity(questions.len());
        for q in questions {
            let (packed, n) =
                retriever.retrieve_tokens(&q.question, MEMORY_BUDGET_TOKENS, &count)?;
            let text = prompt(Arm::R2, &q.question, &packed.text);
            let whole = count.tokens(&text)?;
            r2_fits(&q.id, n, whole, &request("", &text, Arm::R2, None))?;
            tokens.push(n);
            blocks.insert(q.id.clone(), packed);
        }
        println!(
            "R2's files fill {} to {} tokens of {MEMORY_BUDGET_TOKENS} ({} on average), as {} \
             counts them",
            tokens.iter().min().copied().unwrap_or(0),
            tokens.iter().max().copied().unwrap_or(0),
            tokens.iter().sum::<usize>() / tokens.len().max(1),
            path.display()
        );
        out.insert(Arm::R2, blocks);
    }
    Ok(out)
}

/// The tokens R2's prompt may come to: the memory's budget and a question.
/// The model reads 1,048,576 positions and the dialogue layer's window is
/// 500,000 tokens (`zend/src/prompts/projection.yaml`), so a prompt this long
/// is held whole with room for the system prompt and the answer.
const R2_PROMPT_TOKENS: usize = MEMORY_BUDGET_TOKENS + 4_096;

/// Refuse an R2 request the daemon would not take as it is: `files` tokens of
/// files past the memory's budget, a prompt of `prompt` tokens past
/// [`R2_PROMPT_TOKENS`], or a body past the bytes a gateway reads of a
/// request it routes by its conversation (`cluster::dispatch::BODY_LIMIT`,
/// the tightest of the route's limits).
fn r2_fits(id: &str, files: usize, prompt: usize, body: &Value) -> anyhow::Result<()> {
    if files > MEMORY_BUDGET_TOKENS {
        bail!("R2's files for {id} are {files} tokens, over the budget of {MEMORY_BUDGET_TOKENS}");
    }
    if prompt > R2_PROMPT_TOKENS {
        bail!("R2's prompt for {id} is {prompt} tokens, over {R2_PROMPT_TOKENS}");
    }
    // The conversation's id is at most a few hundred bytes more.
    let bytes = serde_json::to_vec(body)?.len() + 512;
    if bytes > BODY_LIMIT {
        bail!("R2's request for {id} is {bytes} bytes, over the {BODY_LIMIT} a gateway routes");
    }
    Ok(())
}

fn default_battery() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/dependency_battery/battery.yaml")
}

fn beside(path: &Path, name: &str) -> PathBuf {
    path.parent().unwrap_or_else(|| Path::new(".")).join(name)
}

fn samples(path: &Path) -> anyhow::Result<Vec<Value>> {
    let Ok(f) = File::open(path) else {
        return Ok(Vec::new());
    };
    let (samples, cut) = telemetry::read(BufReader::new(f))
        .with_context(|| format!("reading {}", path.display()))?;
    if !cut.is_empty() {
        tracing::warn!(lines = ?cut, "telemetry lines cut short by a stopped launch, left out");
    }
    Ok(samples)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    match Cli::parse().cmd {
        Cmd::Run {
            zend,
            node,
            repo,
            battery,
            out,
            telemetry,
            thread,
            runs,
            arms,
            concurrency,
            seed,
            only,
            tokenizer,
            set,
        } => {
            let arms = arm_runs(&arms, runs)?;
            if set.is_none() && arms.iter().any(|(a, _)| HELD.contains(a)) {
                bail!("a held arm draws on a calibration set: name it with --set");
            }
            let battery_path = battery.unwrap_or_else(default_battery);
            let battery = checked(Battery::load(&battery_path)?, &repo, &only)?;
            let questions: Vec<Question> = battery
                .questions
                .into_iter()
                .filter(|q| q.retired.is_none() && (only.is_empty() || only.contains(&q.id)))
                .collect();
            let results_dir = out.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            fs::create_dir_all(&results_dir)?;
            let retrieval = retrieval(
                &repo,
                &answer_keys(&repo, &battery_path, &results_dir),
                &questions,
                &arms,
                tokenizer.as_deref(),
            )?;
            // P1 and the probe arms read the files provenance selected from the
            // same checkout R1 indexes, under the workspace name its readings'
            // paths start with.
            let selection = if arms.iter().any(|(a, _)| *a == Arm::P1 || a.probe()) {
                let name = fs::canonicalize(&repo)?
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_string)
                    .context("the repository's folder name")?;
                Some(Arc::new(run::Selection {
                    files: Retriever::build(
                        &repo,
                        &answer_keys(&repo, &battery_path, &results_dir),
                    )?,
                    repo: name,
                }))
            } else {
                None
            };
            let telemetry = telemetry.unwrap_or_else(|| beside(&out, "telemetry.jsonl"));
            run::run(run::Plan {
                base: &zend,
                node: &node,
                thread: &thread,
                questions,
                vocabulary: vocabulary(&repo)?,
                arms,
                retrieval,
                selection,
                set,
                seed,
                concurrency,
                out: &out,
                telemetry: &telemetry,
                census_dir: out.parent().unwrap_or_else(|| Path::new(".")),
            })
            .await
        }
        Cmd::Fill {
            repo,
            battery,
            tokenizer,
        } => {
            let battery_path = battery.unwrap_or_else(default_battery);
            let questions: Vec<Question> = checked(Battery::load(&battery_path)?, &repo, &[])?
                .questions
                .into_iter()
                .filter(|q| q.retired.is_none())
                .collect();
            let blocks = retrieval(
                &repo,
                &answer_keys(&repo, &battery_path, &repo.join("docs/results")),
                &questions,
                &[(Arm::R2, 1)],
                Some(&tokenizer),
            )?;
            let files: usize = blocks[&Arm::R2].values().map(|p| p.files.len()).sum();
            println!(
                "{} questions packed, {:.1} files a prompt; every request fits",
                questions.len(),
                files as f64 / questions.len().max(1) as f64
            );
            Ok(())
        }
        Cmd::Sweep { zend, node, thread } => {
            let swept = sweep::sweep(&Zend::new(&zend, &node)?, &thread).await?;
            println!("{swept} conversations tombstoned; none is left under {thread}");
            Ok(())
        }
        Cmd::Analyse {
            answers,
            telemetry,
            kv_layers,
            battery,
            out,
        } => {
            let battery = battery.map(|path| Battery::load(&path)).transpose()?;
            let read = current(
                run::lines(&answers)?,
                battery.as_ref().map(|b| b.questions.as_slice()),
            );
            let left_out = format!(
                "Left out of the file's answers: {} asked again later in it, {} to a question \
                 the battery words otherwise, {} scored by another key, {} of questions the \
                 battery does not ask.",
                read.superseded, read.reworded, read.rekeyed, read.unlisted
            );
            println!("{left_out}");
            let lines = read.lines;
            let telemetry = telemetry.unwrap_or_else(|| beside(&answers, "telemetry.jsonl"));
            let census = beside(&answers, "census_start.json");
            let bf16_per_token = match fs::read_to_string(&census) {
                Ok(text) => load::bf16_per_token(
                    &serde_json::from_str(&text)
                        .with_context(|| format!("parsing {}", census.display()))?,
                    kv_layers,
                ),
                Err(_) => None,
            };
            let questions = report::write(
                &lines,
                &left_out,
                &samples(&telemetry)?,
                bf16_per_token,
                &out,
            )?;
            println!("{questions}");
            println!("wrote {}", out.join("summary.md").display());
            Ok(())
        }
        Cmd::Rescore {
            answers,
            battery,
            out,
        } => {
            let battery = battery.unwrap_or_else(default_battery);
            let tally = rescore::run(&answers, &battery, &out)?;
            println!(
                "{} answers scored under {}: {} as before, {} higher, {} lower, {} the same \
                 share of other items; {} views of items the key no longer lists left out",
                tally.lines,
                battery.display(),
                tally.same,
                tally.rose,
                tally.fell,
                tally.rekeyed,
                tally.views_dropped
            );
            for (id, moved) in &tally.questions {
                println!(
                    "  {id:<4} {} higher, {} lower, {} other items",
                    moved.rose, moved.fell, moved.rekeyed
                );
            }
            println!("wrote {}", out.display());
            Ok(())
        }
        Cmd::Figures {
            dir,
            gallery_files,
            bf16_per_token,
        } => {
            for path in figures::write(&dir, gallery_files, bf16_per_token)? {
                println!("wrote {}", path.display());
            }
            Ok(())
        }
        Cmd::Lock {
            zend,
            node,
            repo,
            battery,
            admin_sub,
            admin_provider,
            admin_email,
            top,
            max_depth,
            captured,
            check,
            out,
            only,
        } => {
            let battery = checked(
                Battery::load(&battery.unwrap_or_else(default_battery))?,
                &repo,
                &only,
            )?;
            let questions: Vec<Question> = battery
                .questions
                .into_iter()
                .filter(|q| q.retired.is_none() && (only.is_empty() || only.contains(&q.id)))
                .collect();
            let admin = lock::Admin {
                sub: admin_sub,
                provider: admin_provider,
                email: admin_email,
            };
            lock::run(
                &zend,
                &client::node_id(&node)?,
                &admin,
                &questions,
                &lock::Pass {
                    top,
                    max_depth,
                    captured: captured.as_deref(),
                    check,
                },
                &out,
            )
            .await
        }
        Cmd::Direct {
            repo,
            count,
            seed,
            exclude,
            prefix,
            out,
        } => {
            let files = direct::sources(&repo)?;
            let all: Vec<String> = files.iter().map(|(rel, _)| rel.clone()).collect();
            let mut cands = direct::candidates(&files);
            if let Some(path) = exclude {
                let asked = std::fs::read_to_string(&path)
                    .with_context(|| format!("reading {}", path.display()))?;
                cands = direct::not_asked(cands, &asked);
            }
            eprintln!("{} candidates", cands.len());
            let picked = direct::renumbered(direct::pick(cands, count, seed, &all), &prefix);
            match out {
                Some(path) => {
                    std::fs::write(&path, format!("questions:\n{}", direct::yaml(&picked)))
                        .with_context(|| format!("writing {}", path.display()))?
                }
                None => print!("{}", direct::yaml(&picked)),
            }
            Ok(())
        }
    }
}
