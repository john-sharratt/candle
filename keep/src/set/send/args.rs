//! What `keep send` is told on the command line.

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context};
use clap::Parser;
use cluster::handshake::GroupKey;
use serde::Deserialize;

use crate::presence::ClusterJoin;

/// Send the files that go in with a service's binary to the machine that runs
/// it. Run again after a failure, it goes on from what arrived.
#[derive(Debug, Parser)]
#[command(name = "keep send")]
pub struct SendArgs {
    /// The machine the service runs on, as the cluster lists it.
    #[arg(long)]
    pub to: String,
    /// The service, as that machine's keep names it.
    #[arg(long)]
    pub service: String,
    /// The commit the files were built from: all 40 digits.
    #[arg(long)]
    pub commit: String,
    /// One file, `<name in the set>=<path>`; may be repeated.
    #[arg(long = "file", value_parser = named)]
    pub files: Vec<Named>,
    /// Every file directly in a folder, `<name in the set>=<path>`; may be
    /// repeated.
    #[arg(long = "folder", value_parser = named)]
    pub folders: Vec<Named>,
    /// Say what would be sent, and send nothing.
    #[arg(long)]
    pub plan: bool,
    /// A keep config whose `cluster` block names the gateway and the group key.
    #[arg(long, conflicts_with_all = ["cluster", "cluster_name", "group_key"])]
    config: Option<PathBuf>,
    /// The gateway, `https://<host>[:port]`; several ways to it, separated by
    /// spaces, best first.
    #[arg(long, requires = "group_key")]
    cluster: Option<String>,
    /// The name the gateway's certificate is checked against, when `--cluster`
    /// names an address or a name of the LAN.
    #[arg(long)]
    cluster_name: Option<String>,
    /// The file that holds the cluster's group key.
    #[arg(long)]
    group_key: Option<PathBuf>,
}

/// A file or folder, and what the set calls it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Named {
    pub name: String,
    pub path: PathBuf,
}

fn named(text: &str) -> Result<Named, String> {
    match text.split_once('=') {
        Some((name, path)) if !name.is_empty() && !path.is_empty() => Ok(Named {
            name: name.into(),
            path: path.into(),
        }),
        _ => Err("expected <name in the set>=<path>".into()),
    }
}

/// The gateway to join, and the key that is asked for there.
pub struct Join {
    pub url: String,
    pub name: Option<String>,
    pub key: GroupKey,
}

/// A keep config, for its `cluster` block alone.
#[derive(Deserialize)]
struct OfCluster {
    cluster: Option<ClusterJoin>,
}

impl SendArgs {
    /// The gateway these arguments name, its key read.
    pub fn join(&self) -> anyhow::Result<Join> {
        let (url, name, key) = match (&self.config, &self.cluster, &self.group_key) {
            (Some(config), _, _) => {
                let text = fs::read_to_string(config)
                    .with_context(|| format!("reading {}", config.display()))?;
                let of: OfCluster = serde_yaml::from_str(&text)
                    .with_context(|| format!("in {}", config.display()))?;
                let join = of.cluster.with_context(|| {
                    format!(
                        "{} has no `cluster` block: name --cluster, --cluster-name and \
                         --group-key",
                        config.display()
                    )
                })?;
                (join.url, Some(join.name), join.group_key)
            }
            (None, Some(url), Some(key)) => {
                (url.clone(), self.cluster_name.clone(), key.clone())
            }
            _ => bail!("name the cluster: --config, or --cluster with --group-key"),
        };
        let key = GroupKey::load(&key).map_err(|e| anyhow::anyhow!("group key: {e}"))?;
        Ok(Join { url, name, key })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: [&str; 7] = [
        "send",
        "--to",
        "blackworld",
        "--service",
        "game",
        "--commit",
        "c",
    ];

    fn parse(more: &[&str]) -> Result<SendArgs, clap::Error> {
        SendArgs::try_parse_from(BASE.iter().chain(more))
    }

    #[test]
    fn a_file_is_named_as_the_set_has_it() {
        let args = parse(&[
            "--config",
            "keep.yaml",
            "--file",
            r"client.exe=C:\out\x=1\client.exe",
            "--folder",
            "packed=D:/packed",
        ])
        .unwrap();
        assert_eq!(
            args.files,
            [Named {
                name: "client.exe".into(),
                path: r"C:\out\x=1\client.exe".into()
            }]
        );
        assert_eq!(args.folders[0].name, "packed");
        assert!(!args.plan);
        assert!(parse(&["--file", "client.exe"]).is_err());
    }

    /// The gateway is named by a config or by itself, never by both or by half.
    #[test]
    fn the_cluster_is_named_one_way() {
        assert!(parse(&["--config", "a", "--cluster", "https://gw"]).is_err());
        assert!(parse(&["--cluster", "https://gw"]).is_err());
        assert!(parse(&["--cluster", "https://gw", "--group-key", "k"]).is_ok());
        let none = parse(&[]).unwrap().join().err().unwrap();
        assert!(none.to_string().starts_with("name the cluster"));
    }
}
