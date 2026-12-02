//! The provenance signature's offline measurements, from captured Q
//! (`docs/provenance_signature_v2.md`, `docs/provenance_selection_v2.md` §3.2).
//!
//! - **Capture Q** (`capture-q`): each battery question's raw Q and K from a
//!   running daemon's probe, written one file a question.
//! - **Q statistics** (`q-stats`): per-dim statistics of the captured Q and K
//!   at the signed layers — the level threshold's and the probe scale's data.
//! - **Signature parameters** (`sig-params`): a model's signature order and
//!   massive dims, derived from the captured Q, printed as the rows of its
//!   parameters file.
//!
//! Run, from the repository root:
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     capture-q [dir] [questions] --daemon <url> --node <hex>
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     q-stats [dir]
//!   cargo run -p candle-conversation --release --example provenance_gates -- \
//!     sig-params [dir]

mod battery;
mod capture_q;
mod captured;
mod daemon;
mod q_stats;
mod sig_params;

use std::path::{Path, PathBuf};

use daemon::Daemon;

/// Where the captures are kept, from the repository root.
const CAPTURED: &str = "target/provenance-sample/captured-q";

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
    let command = args.first().map(String::as_str).unwrap_or("q-stats");
    let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or(CAPTURED));
    match command {
        "capture-q" => {
            let daemon = daemon.ok_or_else(|| {
                anyhow::anyhow!(
                    "`capture-q` asks a running daemon: give --daemon <url> --node <hex>"
                )
            })?;
            let limit = args
                .get(2)
                .map(|a| a.parse())
                .transpose()?
                .unwrap_or(usize::MAX);
            let batteries = [
                Path::new("zend/examples/dependency_battery/battery.yaml"),
                Path::new("zend/examples/dependency_battery/battery_depth1.yaml"),
            ];
            capture_q::run(&batteries, limit, &dir, &daemon)
        }
        "q-stats" => q_stats::run(&dir),
        "sig-params" => sig_params::run(&dir),
        other => anyhow::bail!("unknown command `{other}`: capture-q, q-stats or sig-params"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_daemon_flags_come_out_of_the_arguments_anywhere() {
        let args = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        let (rest, daemon) =
            split_daemon(args("capture-q --daemon http://h:8081/ dir 1 --node 00ab")).unwrap();
        assert_eq!(rest, args("capture-q dir 1"));
        let daemon = daemon.unwrap();
        assert_eq!(
            (daemon.url.as_str(), daemon.node.as_str()),
            ("http://h:8081", "00ab")
        );
        assert!(split_daemon(args("q-stats")).unwrap().1.is_none());
        assert!(split_daemon(args("q-stats --node 00ab")).is_err());
    }
}
