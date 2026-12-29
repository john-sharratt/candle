//! `substrate_inspect maintain-check` — whether background maintenance keeps
//! everything but the cache it sheds, run on a **copy** of a store.
//!
//! Opens the store writable and notes all the substrate holds: every value with
//! the record behind it (`Substrate::replicated_state`), and a hash of each of
//! those records' bytes. It then runs maintenance until no op is left, opens the
//! store afresh and notes them again. The prompt branch checkpoints are counted
//! apart, since maintenance sheds the ones past its cap; any other line that
//! changed is printed.
//!
//! A copy of part of a store holds streams whose declaration is in a segment
//! left behind. They read as orphans, which maintenance drops by its own rule,
//! so what is lost of them is counted apart and is no fault.
//!
//! It rewrites the store it is given: point it at a copy, never at a live one.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use candle_conversation::persistence::content_hash::{hash_bytes, ContentHash};
use candle_conversation::persistence::record::{decode_header, RecordType};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::substrate::Substrate;

/// What a store holds, apart from where it lies.
struct Holding {
    /// Every value's line, under the stream or timeline it belongs to.
    values: Vec<String>,
    /// Each record a value names, `(origin, oseq)`, with its type and the hash of
    /// its bytes; `None` for one the log does not hold.
    records: BTreeMap<(u64, u64), Option<(RecordType, ContentHash)>>,
    checkpoints: usize,
    checkpoint_bytes: u64,
    /// Lines of streams with no declaration here.
    orphaned: usize,
}

/// The `(origin, oseq)` a line names as `origin/oseq@…`, when it names one.
fn record_named(line: &str) -> Option<(u64, u64)> {
    line.split_whitespace().find_map(|word| {
        let (record, _) = word.split_once('@')?;
        let (origin, oseq) = record.split_once('/')?;
        let origin = u64::from_str_radix(origin, 16).ok()?;
        let oseq = oseq.parse().ok()?;
        (origin != 0).then_some((origin, oseq))
    })
}

/// `state`'s value lines, each under its heading, less the checkpoints and the
/// streams with no declaration; and how many lines those streams had.
fn values_of(state: &str) -> (Vec<String>, usize) {
    let mut values = Vec::new();
    let mut orphaned = 0;
    let mut lines = state.lines().peekable();
    while let Some(head) = lines.next() {
        let mut block = Vec::new();
        while let Some(line) = lines.next_if(|l| l.starts_with("  ")) {
            block.push(line);
        }
        if head.starts_with("branch ") {
            continue;
        }
        let declared = block.iter().any(|l| l.starts_with("  decl "));
        if head.starts_with("stream ") && !declared {
            orphaned += block.len();
            continue;
        }
        values.push(head.to_string());
        values.extend(block.iter().map(|l| format!("{head} |{l}")));
    }
    (values, orphaned)
}

fn holding(persistence: &mut SubstratePersistence, substrate: &Substrate) -> Result<Holding> {
    let (values, orphaned) = values_of(&substrate.replicated_state());
    let mut records = BTreeMap::new();
    for (origin, oseq) in values.iter().filter_map(|l| record_named(l)) {
        if records.contains_key(&(origin, oseq)) {
            continue;
        }
        let bytes = persistence
            .read_event(origin, oseq)
            .with_context(|| format!("reading record {origin:x}/{oseq}"))?;
        let read = match bytes {
            Some(b) => {
                let (header, _) = decode_header(&b)
                    .with_context(|| format!("decoding record {origin:x}/{oseq}"))?;
                Some((header.record_type, hash_bytes(&b)))
            }
            None => None,
        };
        records.insert((origin, oseq), read);
    }
    let locs = substrate.branch_checkpoint_entries().map(|(_, loc)| loc);
    let (checkpoints, checkpoint_bytes) =
        locs.fold((0, 0), |(n, bytes), loc| (n + 1, bytes + loc.record_size));
    Ok(Holding {
        values,
        records,
        checkpoints,
        checkpoint_bytes,
        orphaned,
    })
}

fn show(when: &str, h: &Holding) {
    println!(
        "{when}: {} values, {} records behind them, {} checkpoints ({:.1} GiB), {} lines of \
         streams with no declaration",
        h.values.len(),
        h.records.len(),
        h.checkpoints,
        h.checkpoint_bytes as f64 / (1u64 << 30) as f64,
        h.orphaned,
    );
}

/// Run maintenance over the store at `substrate_dir` — a copy — until it has
/// nothing to do, and report whatever it did not keep.
pub fn maintain_check(substrate_dir: &Path) -> Result<()> {
    let workspace = substrate_dir
        .parent()
        .context("the substrate directory has no parent to open it from")?;
    let open = |substrate: &mut Substrate| {
        SubstratePersistence::open_in_with_substrate(workspace, substrate)
            .with_context(|| format!("opening {} writable", substrate_dir.display()))
    };
    let before = {
        let mut substrate = Substrate::new();
        let mut persistence = open(&mut substrate)?;
        let before = holding(&mut persistence, &substrate)?;
        show("before", &before);
        let mut ops = 0usize;
        while let Some(op) = persistence
            .run_maintenance(&mut substrate)
            .context("maintenance")?
        {
            ops += 1;
            println!("maintenance {ops}: {op:?}");
        }
        persistence.commit().context("committing maintenance")?;
        before
    };
    let mut substrate = Substrate::new();
    let mut persistence = open(&mut substrate)?;
    let after = holding(&mut persistence, &substrate)?;
    show("after, opened afresh", &after);

    let mut changed = 0usize;
    // A marker is written again from RAM, which holds what it ends and not the
    // reason it was given: its value is compared above, its bytes only counted.
    let mut rewritten: BTreeMap<String, usize> = BTreeMap::new();
    let kept: BTreeMap<&String, ()> = after.values.iter().map(|l| (l, ())).collect();
    for line in before.values.iter().filter(|l| !kept.contains_key(l)) {
        changed += 1;
        if changed <= 20 {
            println!("not held after: {line}");
        }
    }
    for (record, was) in &before.records {
        let now = after.records.get(record);
        if now == Some(was) {
            continue;
        }
        let kind = was.map_or("not found before".to_string(), |(rt, _)| format!("{rt:?}"));
        let marker = matches!(was, Some((RecordType::Tombstone, _)));
        if marker && now.is_some_and(|n| n.is_some()) {
            *rewritten.entry(kind).or_default() += 1;
            continue;
        }
        changed += 1;
        if changed <= 20 {
            println!("bytes differ: {kind} {:x}/{}: {now:?}", record.0, record.1);
        }
    }
    println!("markers written again without their reason: {rewritten:?}");
    println!("{changed} value(s) or record(s) not kept as they were");
    anyhow::ensure!(
        changed == 0,
        "maintenance lost or changed what it must keep"
    );
    Ok(())
}
