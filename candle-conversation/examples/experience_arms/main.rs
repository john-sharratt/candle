//! Phase 1.5's arms over a calibration set, offline
//! (`docs/conversation_experience.md` §8.5–§8.6, §9.2).
//!
//! `experience_arms <set.json> <windows folder> <dumps folder>`: the set as
//! `GET …/experience/sets/{set}` answered it, its windows as the daemon kept them
//! (`files::window_log`), and the dumps `POST …/experience/replay` made of them.
//! Each window is asked what it and the rest of its conversation went on to need
//! that was not standing already; every arm is scored by how much of that is
//! placed, no window reading its own conversation.

mod ceiling;
mod cut;
mod data;
mod likeness;
mod score;

use std::path::PathBuf;

use clap::Parser;

use candle_conversation::provenance::three_phase::recurse::Walk;
use data::Label;
use likeness::Reading;
use score::{Arm, Gains, Scored};

/// Files an arm may add.
const MOST: [usize; 4] = [3, 5, 10, 20];

#[derive(Parser)]
struct Args {
    set: PathBuf,
    windows: PathBuf,
    dumps: PathBuf,
    /// How two windows are read against each other.
    #[arg(long, value_enum, default_value = "tokens")]
    likeness: Reading,
    /// What a step teaches.
    #[arg(long, value_enum, default_value = "used")]
    taught: Label,
    /// What a question is scored by.
    #[arg(long, value_enum, default_value = "found")]
    needed: Label,
    /// Write every window's phase 1 pool here, and stop: what `cut`'s dumps are to
    /// have phase 3 read.
    #[arg(long)]
    pools: Option<PathBuf>,
    /// Dumps with the whole pool read forward: what a looser cut places, and stop.
    #[arg(long)]
    cut: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    if let Some(out) = &args.pools {
        return cut::write_pools(&args.dumps, out);
    }
    let set = data::load(
        &args.set,
        &args.windows,
        &args.dumps,
        args.taught,
        args.needed,
    )?;
    println!(
        "{} conversations, {} windows, {} asked, {} files",
        set.conversations,
        set.steps.len(),
        set.asked.len(),
        set.files.len()
    );
    if let Some(dumps) = &args.cut {
        return cut::print(&set, &data::attended(&args.set)?, dumps);
    }
    let alike = likeness::matrix(&set.windows, args.likeness);
    let mut arms = vec![Arm::floor()];
    for (name, by_words, by_files) in [
        ("words", true, false),
        ("files", false, true),
        ("both", true, true),
    ] {
        for rematch in [false, true] {
            for hops in 1..=3 {
                for decay in [0.5, 0.8] {
                    if hops == 1 && (rematch || decay > 0.5) {
                        continue;
                    }
                    for (damp, matches) in [(0.0, 8), (0.25, 8), (0.5, 8), (0.0, 24)] {
                        let walk = Walk {
                            hops,
                            decay,
                            floor: 0.1,
                            matches,
                            by_words,
                            by_files,
                            rematch,
                            damp,
                        };
                        for most in MOST {
                            arms.push(Arm::walk(name, walk, most));
                        }
                    }
                }
            }
        }
    }
    for most in MOST {
        arms.push(Arm::random(most));
        arms.push(Arm::popular(most));
        arms.push(Arm::wider(most));
    }
    let mut scored: Vec<Scored> = arms
        .iter()
        .map(|arm| score::score(&set, &alike, arm))
        .collect();
    let popular: Vec<(usize, Gains)> = MOST
        .into_iter()
        .map(|m| (m, score::score(&set, &alike, &Arm::popular(m)).gains))
        .collect();
    for s in &mut scored {
        if let Some((_, p)) = popular.iter().find(|(m, _)| *m == s.most) {
            s.against(p);
        }
    }
    scored.sort_by(|a, b| b.net().total_cmp(&a.net()));
    println!("{}", Scored::HEADER);
    for s in &scored {
        println!("{s}");
    }
    ceiling::print(&set, &args.dumps)
}
