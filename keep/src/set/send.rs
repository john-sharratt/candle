//! `keep send`: this binary on the machine that built a set, sending it to the
//! keep of the machine that runs the service (`docs/battlecities_app.md` §3.5).
//!
//! It declares the set, sends what is lacking and declares again, until it is
//! told that the set is whole. A connection that breaks is made again and the
//! sending goes on from what arrived; only a refusal by keep, or a long time in
//! which nothing arrives, ends it short. Run again, it goes on as well.
//!
//! - [`args`]: what it is told on the command line;
//! - [`files`]: the files it was given, read and named as the set has them;
//! - [`link`]: a member of the cluster for as long as it runs.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context};
use cluster_dial::{tls_connector, Dial, Target};
use cluster::gateway::KEEP;
use tokio::runtime::Builder;
use tokio::time::sleep;

pub use self::args::SendArgs;
use self::link::{Failed, Link};
use super::{Declared, Lacking, Told, PIECE_BYTES};

mod args;
pub mod files;
pub mod link;

/// The first argument that makes keep this command.
pub const SEND: &str = "send";

/// How long nothing may arrive before the sending is given up.
const PATIENCE: Duration = Duration::from_secs(10 * 60);

/// How long after a failure it is tried again.
const AGAIN: Duration = Duration::from_secs(3);

/// How often a file may arrive with other bytes than declared.
const WRONG_MAX: usize = 3;

/// What became of a sending.
#[derive(Debug, PartialEq, Eq)]
pub enum Sent {
    /// What would be sent.
    Plan(Vec<Lacking>),
    /// The set is whole there, and this deploy waited for it.
    Whole(Option<String>),
}

/// Do what `args` ask, to the end.
pub fn run(args: SendArgs) -> anyhow::Result<()> {
    let join = args.join()?;
    let target = Target::parse(&join.url, join.name.as_deref())?;
    eprintln!("keep send: reading the files");
    let (declared, sources) = files::declare(&args)?;
    let total: u64 = declared.files.iter().map(|f| f.size).sum();
    eprintln!(
        "keep send: {} files of {}, {} MB",
        declared.files.len(),
        declared.commit,
        total >> 20
    );
    let rt = Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async {
        let dial = Dial::new(Arc::new(target), KEEP, tls_connector()?);
        let link = Link::join(join.key, join.url, &args.to, dial);
        let sent = send(&link, &declared, &sources).await;
        link.leave();
        match sent? {
            Sent::Plan(files) => {
                let bytes: u64 = files.iter().map(|f| f.size - f.held.min(f.size)).sum();
                for f in &files {
                    println!("{:>7} MB  {}", f.size >> 20, f.path);
                }
                println!("{} files to send, {} MB", files.len(), bytes >> 20);
            }
            Sent::Whole(waited) => {
                println!("the set of {} is whole on {}", declared.commit, args.to);
                if let Some(deploy) = waited {
                    println!("{deploy} waited for it, and {} starts it now", args.to);
                }
            }
        }
        Ok(())
    })
}

/// Bring `declared` to the keep `link` leads to, its files read from `sources`,
/// by their SHA-256.
pub async fn send(
    link: &Link,
    declared: &Declared,
    sources: &BTreeMap<String, PathBuf>,
) -> anyhow::Result<Sent> {
    let mut gained = Instant::now();
    let mut least = u64::MAX;
    let mut wrong = 0;
    loop {
        let failed = match link.declare(declared).await {
            Ok(Told::Whole { waited }) => return Ok(Sent::Whole(waited)),
            Ok(Told::Reading { read, of }) => {
                eprintln!("keep send: it has read {read} of {of} files it has");
                gained = Instant::now();
                continue;
            }
            Ok(Told::Lacks { files, .. }) if declared.plan => return Ok(Sent::Plan(files)),
            Ok(Told::Lacks { files, dropped }) => {
                if !dropped.is_empty() {
                    wrong += 1;
                    eprintln!("keep send: arrived with other bytes: {}", dropped.join(", "));
                    if wrong >= WRONG_MAX {
                        bail!(
                            "{} arrived with other bytes than it was read with {wrong} times: \
                             is it being written?",
                            dropped.join(", ")
                        );
                    }
                }
                let left: u64 = files.iter().map(|f| f.size - f.held.min(f.size)).sum();
                if left < least || !dropped.is_empty() {
                    (least, gained) = (left, Instant::now());
                }
                match send_files(link, declared, &files, sources).await {
                    Ok(()) => continue,
                    Err(failed) => failed,
                }
            }
            Err(failed) => failed,
        };
        match failed {
            Failed::Refused(why) => bail!("refused: {why}"),
            Failed::Broken(why) if gained.elapsed() > PATIENCE => {
                bail!("nothing has arrived for {} s: {why}", PATIENCE.as_secs())
            }
            Failed::Broken(why) => eprintln!("keep send: {why}; going on from what arrived"),
        }
        sleep(AGAIN).await;
    }
}

/// Send each of `lacking` from where it ends.
async fn send_files(
    link: &Link,
    declared: &Declared,
    lacking: &[Lacking],
    sources: &BTreeMap<String, PathBuf>,
) -> Result<(), Failed> {
    for file in lacking {
        let source = sources
            .get(&file.sha256)
            .with_context(|| format!("{} was not declared", file.path))
            .map_err(|e| Failed::Refused(e.to_string()))?;
        let started = Instant::now();
        let mut held = file.held;
        loop {
            let bytes = PIECE_BYTES.min(file.size - held.min(file.size));
            held = link
                .piece(declared, &file.sha256, source, held, bytes)
                .await?;
            if held >= file.size {
                break;
            }
            eprintln!(
                "keep send: {}: {} of {} MB",
                file.path,
                held >> 20,
                file.size >> 20
            );
        }
        let secs = started.elapsed().as_secs_f64().max(0.001);
        eprintln!(
            "keep send: {}: {} MB at {:.0} MB/s",
            file.path,
            file.size >> 20,
            (file.size - file.held) as f64 / 1e6 / secs
        );
    }
    Ok(())
}
