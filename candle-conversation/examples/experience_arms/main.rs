//! Phase 1.5's arms over a calibration set, offline
//! (`docs/conversation_experience.md` §8.5–§8.6, §9.2).
//!
//! `experience_arms <set.json> <windows folder> <dumps folder>`: the set as
//! `GET …/experience/sets/{set}` answered it, its windows as the daemon kept them
//! (`files::window_log`), and the dumps `POST …/experience/replay` made of them.
//! Each window is asked what it and the rest of its conversation went on to need
//! that was not standing already; every arm is scored by what its pool holds of
//! that, no window reading its own conversation.

mod data;
mod likeness;
mod score;

use std::path::PathBuf;

use clap::Parser;

use candle_conversation::provenance::three_phase::recurse::Walk;
use likeness::Reading;
use score::{Arm, Scored};

#[derive(Parser)]
struct Args {
    set: PathBuf,
    windows: PathBuf,
    dumps: PathBuf,
    /// Files phase 1's pool holds.
    #[arg(long, default_value_t = 50)]
    pool: usize,
    /// How two windows are read against each other.
    #[arg(long, value_enum, default_value = "tokens")]
    likeness: Reading,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let set = data::load(&args.set, &args.windows, &args.dumps)?;
    println!(
        "{} conversations, {} windows, {} asked, {} files",
        set.conversations,
        set.steps.len(),
        set.asked.len(),
        set.files.len()
    );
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
                    let walk = Walk {
                        hops,
                        decay,
                        floor: 0.1,
                        matches: 8,
                        by_words,
                        by_files,
                        rematch,
                    };
                    for most in [5, 10, 20] {
                        arms.push(Arm::walk(name, walk, most));
                    }
                }
            }
        }
    }
    for most in [5, 10, 20] {
        arms.push(Arm::random(most));
        arms.push(Arm::popular(most));
        arms.push(Arm::wider(most));
    }
    let mut scored: Vec<Scored> = arms
        .iter()
        .map(|arm| score::score(&set, &alike, arm, args.pool))
        .collect();
    scored.sort_by(|a, b| b.net().total_cmp(&a.net()));
    println!("{}", Scored::HEADER);
    for s in &scored {
        println!("{s}");
    }
    Ok(())
}
