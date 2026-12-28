//! The provenance signature's offline measurements, from captured Q
//! (`docs/provenance_signature_v2.md`, `docs/provenance_selection_v2.md`).
//!
//! - **Capture Q** (`capture-q`): each question's raw Q and K and its turn's
//!   version-2 signatures from a running daemon's probe, written one file a
//!   question.
//! - **Capture diff** (`capture-diff`): two captures of the same questions,
//!   record by record — the question's tokens, and the agreement of its
//!   signatures' signs, levels and scales at each signed layer.
//! - **Q statistics** (`q-stats`): per-dim statistics of the captured Q and K
//!   at the signed layers — the level threshold's and the probe scale's data.
//! - **Signature parameters** (`sig-params`): a model's signature order and
//!   massive dims, derived from the captured Q, printed as the rows of its
//!   parameters file.
//! - **Attention** (`attend`): each captured question's window attending, by
//!   its raw Q and by its signature, to every key the knowledge base holds at
//!   the signed layers, and where its answer ranks under each reading.
//! - **Reverse attention** (`reverse`): every section's stored signatures,
//!   rebuilt as Q, attending to each captured question's K
//!   (`docs/provenance_selection_v2.md` §6).
//! - **Phase-lock score** (`lock-score`): every captured question's signatures
//!   against every section's under each combine, threshold and patch weight,
//!   and where each answer ranks.
//! - **Fused lock kernel** (`lock-score-gpu`): the same questions through
//!   `prov_lock_score.cu` over the whole knowledge base, timed, every score
//!   checked exactly against `sig_v2::lock_score`.
//! - **Lock, then reverse, then forward** (`lock-reverse`): the lock
//!   shortlists each question's best files, reverse attention ranks and cuts
//!   within them, and forward attention orders what the cut keeps into the
//!   projection's budgets.
//! - **Selection probe** (`selection-probe`): a battery's questions through a
//!   running daemon's three phases on its real path, the dump of every phase's
//!   data written to a file (`docs/provenance_selection_v2.md` §9.10).
//! - **Scan rank** (`scan-rank`): a battery's captured questions through a
//!   running daemon's production scan over one kind, and where each answer
//!   lands — under each of a list of ranking cuts (questions a ranked section
//!   brings, 0 for all), each sent with its request, so the cuts are measured
//!   against one another on the same data and the daemon's live dial is never
//!   moved.
//! - **Evaluate** (`evaluate <dump> [exact weight]`): a dump's production
//!   placement checked at the exact-match weight its probe ran at, each
//!   answer followed through the phases, and every reading of phases 2 and 3
//!   over the same data.
//! - **Sweep** (`sweep <dump> [held-out dump]`): every host-side dial of the
//!   three phases, each alone and then in every combination, chosen on a
//!   tuning set and reported on a held-out one, with what each setting reads
//!   and places.
//! - **Lock dump** (`lock-dump <out.json> <questions.yaml> [top]`): a
//!   battery's questions through a running daemon's lock score, each one's
//!   candidates laid open — its rows, and its best files', answers' and rare
//!   exact matches' runs whole — for `rescore`.
//! - **Rescore** (`rescore <tune.json> <held.json>`): phase 1 scored again
//!   offline from two lock dumps under row weights, run shapes, joins and
//!   exact matches, each alone and in a grid, chosen on the tuning dump.
//! - **Requantized keys** (`requant`): phase 3 over a dump's kept files with
//!   the stored keys at L43 and L47 requantized, Q8_0 down to one bit a value.
//! - **Logits from stored keys** (`qk-bench`): forward attention's logits on
//!   the host decoded to floats and read directly from the stored codes,
//!   timed on the same keys and compared.
//! - **K pages** (`kstrip-bench`): what reading, decoding and quantizing the
//!   sections' keys for phase 3 costs, each step timed alone.
//! - **Hit maps** (`hit-map`): a captured question against its answer file's
//!   best section, token by token at each signed layer, raw and phase-lock
//!   filtered, drawn as PNGs.
//! - **Hit grid** (`hit-grid`): a captured question against its answer and
//!   fifteen random sections, signatures with their magnitudes on both sides,
//!   drawn as one 4 × 4 picture.
//! - **Audit** (`audit <workspace> <out>`): every knowledge-base section,
//!   read-only, checked whole — no index missing, committed through its last,
//!   covering its tokens in whole layers — and the paths of the files holding
//!   a broken one written to `out`, for `/v1/substrate/zend/files/reseal`.
//! - **Inspect** (`inspect <workspace> <path>`): every writer's copy of every
//!   section stream of one file, read-only, with the copy a reader resolves to
//!   marked.
//! - **Versions** (`versions <workspace> <repos> <ref> <out>`): the selection
//!   pool's sections, read-only, set against `ref` of each repository under
//!   `repos` — its blob, another blob of a path it holds, or a path it no
//!   longer holds — and the stale and gone ones written to `out`.
//!
//! Run, from the repository root:
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     capture-q <dir> <questions.yaml> [limit] --daemon <url> --node <hex> \
//!     --admin-sub <google:email> --admin-email <email>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     capture-diff <dir> <other dir> <questions.yaml>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     q-stats [dir]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     sig-params [dir]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     attend <dir> <questions.yaml> <workspace> [out.csv]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     reverse <dir> <questions.yaml> <workspace> [out.csv]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     lock-score <dir> <questions.yaml> <workspace> [out.csv] [max depth]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     lock-score-gpu <dir> <questions.yaml> <workspace> [reps] [max depth]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     lock-reverse <dir> <questions.yaml> <workspace> [shortlist] [max depth] [forward reading]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     selection-probe <out.tpd> <questions.yaml> [max depth|-] [settings json|-] \
//!     --daemon <url> --node <hex> --admin-sub <google:email> --admin-email <email>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     scan-rank <dir> <questions.yaml> [group] [cuts, e.g. 0,1,2,4,6] --daemon <url> --node <hex> \
//!     --admin-sub <google:email> --admin-email <email>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     evaluate <dump.tpd>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     requant <dump.tpd> <capture dir> <workspace>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     qk-bench <dir> <questions.yaml> <workspace> [max depth]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     kstrip-bench <workspace> [sections]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     hit-map <dir> <questions.yaml> <workspace> <out dir> [question id...]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     hit-grid <dir> <questions.yaml> <workspace> <out dir> <question id> [seed]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     audit <workspace> <out.txt>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     inspect <workspace> <path>
//!
//! A questions file is the dependency battery's shape: `questions:` of `id`,
//! `question` and the answer `files`.

mod attend;
mod attention;
mod audit;
mod battery;
mod capture_diff;
mod capture_q;
mod captured;
mod daemon;
mod evaluate;
mod fills;
mod forward_cut;
mod gallery_pages;
mod hit_grid;
mod hit_map;
mod inspect;
mod key_reads;
mod kstrip_bench;
mod lock_dump;
mod lock_gpu;
mod lock_reverse;
mod lock_score;
mod lock_score_gpu;
mod lock_sweep;
mod q_stats;
mod qk_bench;
mod queries;
mod readings;
mod requant;
mod rescore;
mod rescore_data;
mod rescore_formulas;
mod reverse;
mod scan_rank;
mod selection_probe;
mod sig_params;
mod summary;
mod sweep;
mod versions;

use std::path::{Path, PathBuf};

use candle_conversation::provenance::three_phase::exact::EXACT_WEIGHT;
use daemon::Daemon;

/// Where the captures are kept, from the repository root.
const CAPTURED: &str = "target/provenance-sample/captured-q";

/// `args` less `--daemon <url>`, `--node <hex>`, `--admin-sub <sub>` and
/// `--admin-email <email>`, and the daemon they name when all four are given.
fn split_daemon(args: Vec<String>) -> anyhow::Result<(Vec<String>, Option<Daemon>)> {
    let (mut url, mut node, mut sub, mut email, mut rest) = (None, None, None, None, Vec::new());
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let slot = match a.as_str() {
            "--daemon" => &mut url,
            "--node" => &mut node,
            "--admin-sub" => &mut sub,
            "--admin-email" => &mut email,
            _ => {
                rest.push(a);
                continue;
            }
        };
        *slot = Some(
            it.next()
                .ok_or_else(|| anyhow::anyhow!("{a} needs a value"))?,
        );
    }
    let daemon = match (url, node, sub, email) {
        (Some(url), Some(node), Some(admin_sub), Some(admin_email)) => Some(Daemon {
            url: url.trim_end_matches('/').to_string(),
            node,
            admin_sub,
            admin_email,
        }),
        (None, None, None, None) => None,
        _ => anyhow::bail!("--daemon, --node, --admin-sub and --admin-email go together"),
    };
    Ok((rest, daemon))
}

/// Argument `i` of `args`, named `what` when it is missing.
fn arg<'a>(args: &'a [String], i: usize, what: &str) -> anyhow::Result<&'a str> {
    args.get(i)
        .map(String::as_str)
        .ok_or_else(|| anyhow::anyhow!("missing {what}"))
}

fn main() -> anyhow::Result<()> {
    let (args, daemon) = split_daemon(std::env::args().skip(1).collect())?;
    let command = args.first().map(String::as_str).unwrap_or("q-stats");
    let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or(CAPTURED));
    match command {
        "capture-q" => {
            let daemon = daemon.ok_or_else(|| {
                anyhow::anyhow!(
                    "`capture-q` asks a running daemon: give --daemon <url> --node <hex>"
                )
            })?;
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let limit = args
                .get(3)
                .map(|a| a.parse())
                .transpose()?
                .unwrap_or(usize::MAX);
            capture_q::run(&[questions], limit, &dir, &daemon)
        }
        "selection-probe" => {
            let daemon = daemon.ok_or_else(|| {
                anyhow::anyhow!(
                    "`selection-probe` asks a running daemon: give --daemon <url> --node <hex>"
                )
            })?;
            // One questions file, or several separated by commas.
            let questions: Vec<&Path> = arg(&args, 2, "the questions file")?
                .split(',')
                .map(Path::new)
                .collect();
            let max_depth = args
                .get(3)
                .filter(|a| a.as_str() != "-")
                .map(|a| a.parse())
                .transpose()?;
            let settings = args
                .get(4)
                .filter(|a| a.as_str() != "-")
                .map(String::as_str);
            selection_probe::run(&questions, &dir, max_depth, settings, &daemon)
        }
        "scan-rank" => {
            let daemon = daemon.ok_or_else(|| {
                anyhow::anyhow!(
                    "`scan-rank` asks a running daemon: give --daemon <url> --node <hex>"
                )
            })?;
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let group = args.get(3).map(String::as_str).unwrap_or("scopes");
            let cuts = scan_rank::parse_cuts(args.get(4).map(String::as_str))?;
            scan_rank::run(&dir, questions, group, &cuts, &daemon)
        }
        "evaluate" => {
            let weight = args
                .get(2)
                .map(|a| a.parse())
                .transpose()?
                .unwrap_or(EXACT_WEIGHT);
            evaluate::run(&dir, weight)
        }
        "lock-dump" => {
            let daemon = daemon.ok_or_else(|| {
                anyhow::anyhow!(
                    "`lock-dump` asks a running daemon: give --daemon <url> --node <hex>"
                )
            })?;
            let questions: Vec<&Path> = arg(&args, 2, "the questions file")?
                .split(',')
                .map(Path::new)
                .collect();
            let top = args.get(3).map(|a| a.parse()).transpose()?.unwrap_or(300);
            lock_dump::run(&questions, &dir, top, &daemon)
        }
        "rescore" => {
            let held = Path::new(arg(&args, 2, "the held-out dump")?);
            rescore::run(&dir, held)
        }
        "sweep" => {
            let mut dumps = vec![dir.as_path()];
            if let Some(held) = args.get(2) {
                dumps.push(Path::new(held));
            }
            sweep::run(&dumps)
        }
        "requant" => {
            let captured = Path::new(arg(&args, 2, "the capture directory")?);
            let workspace = Path::new(arg(&args, 3, "the workspace")?);
            requant::run(&dir, captured, workspace)
        }
        "capture-diff" => {
            let new = Path::new(arg(&args, 2, "the second capture directory")?);
            let questions = Path::new(arg(&args, 3, "the questions file")?);
            capture_diff::run(&dir, new, questions)
        }
        "audit" => {
            let out = Path::new(arg(&args, 2, "the file for the broken files' paths")?);
            audit::run(&dir, out)
        }
        "inspect" => inspect::run(&dir, arg(&args, 2, "the file's path")?),
        "versions" => {
            let repos = Path::new(arg(&args, 2, "the folder holding the repositories")?);
            let rev = arg(&args, 3, "the ref to set the pool against")?;
            let out = Path::new(arg(&args, 4, "the file for the stale and gone sections")?);
            versions::run(&dir, repos, rev, out)
        }
        "q-stats" => q_stats::run(&dir),
        "sig-params" => sig_params::run(&dir),
        "attend" => {
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let workspace = Path::new(arg(&args, 3, "the workspace")?);
            let out = PathBuf::from(
                args.get(4)
                    .map(String::as_str)
                    .unwrap_or("target/provenance-sample/attend.csv"),
            );
            attend::run(workspace, &dir, questions, &out)
        }
        "hit-map" => {
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let workspace = Path::new(arg(&args, 3, "the workspace")?);
            let out = Path::new(arg(&args, 4, "the output directory")?);
            hit_map::run(workspace, &dir, questions, out, &args[5..])
        }
        "hit-grid" => {
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let workspace = Path::new(arg(&args, 3, "the workspace")?);
            let out = Path::new(arg(&args, 4, "the output directory")?);
            let id = arg(&args, 5, "the question id")?;
            let seed = args.get(6).map(|a| a.parse()).transpose()?.unwrap_or(1);
            hit_grid::run(workspace, &dir, questions, out, id, seed)
        }
        "reverse" => {
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let workspace = Path::new(arg(&args, 3, "the workspace")?);
            let out = PathBuf::from(
                args.get(4)
                    .map(String::as_str)
                    .unwrap_or("target/provenance-sample/reverse.csv"),
            );
            reverse::run(workspace, &dir, questions, &out)
        }
        "lock-score" => {
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let workspace = Path::new(arg(&args, 3, "the workspace")?);
            let out = PathBuf::from(
                args.get(4)
                    .map(String::as_str)
                    .unwrap_or("target/provenance-sample/lock_score.csv"),
            );
            let max_depth = args.get(5).map(|a| a.parse()).transpose()?;
            lock_score::run(workspace, &dir, questions, &out, max_depth)
        }
        "lock-reverse" => {
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let workspace = Path::new(arg(&args, 3, "the workspace")?);
            let shortlist = args.get(4).map(|a| a.parse()).transpose()?.unwrap_or(100);
            let max_depth = args.get(5).map(|a| a.parse()).transpose()?;
            let forward = args.get(6).map(String::as_str);
            lock_reverse::run(workspace, &dir, questions, shortlist, max_depth, forward)
        }
        "qk-bench" => {
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let workspace = Path::new(arg(&args, 3, "the workspace")?);
            let max_depth = args.get(4).map(|a| a.parse()).transpose()?;
            qk_bench::run(workspace, &dir, questions, max_depth)
        }
        "kstrip-bench" => {
            let sections = args.get(2).map(|a| a.parse()).transpose()?.unwrap_or(400);
            kstrip_bench::run(&dir, sections)
        }
        "lock-score-gpu" => {
            let questions = Path::new(arg(&args, 2, "the questions file")?);
            let workspace = Path::new(arg(&args, 3, "the workspace")?);
            let reps = args.get(4).map(|a| a.parse()).transpose()?.unwrap_or(20);
            let max_depth = args.get(5).map(|a| a.parse()).transpose()?;
            lock_score_gpu::run(workspace, &dir, questions, reps, max_depth)
        }
        other => {
            anyhow::bail!(
                "unknown command `{other}`: capture-q, capture-diff, q-stats, sig-params, attend, reverse, lock-score, lock-score-gpu, hit-map, hit-grid, audit or inspect"
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_daemon_flags_come_out_of_the_arguments_anywhere() {
        let args = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        let (rest, daemon) = split_daemon(args(
            "capture-q --daemon http://h:8081/ dir q.yaml --node 00ab \
             --admin-sub google:a@b.c --admin-email a@b.c",
        ))
        .unwrap();
        assert_eq!(rest, args("capture-q dir q.yaml"));
        let daemon = daemon.unwrap();
        assert_eq!(
            (daemon.url.as_str(), daemon.node.as_str()),
            ("http://h:8081", "00ab")
        );
        assert_eq!(
            daemon.admin_headers(),
            [
                ("x-tokera-user", "google:a@b.c"),
                ("x-tokera-provider", "google"),
                ("x-tokera-email", "a@b.c"),
            ]
        );
        assert!(split_daemon(args("q-stats")).unwrap().1.is_none());
        assert!(split_daemon(args("q-stats --node 00ab")).is_err());
        assert!(
            split_daemon(args("q-stats --daemon http://h --node 00ab")).is_err(),
            "no admin, no daemon"
        );
    }
}
