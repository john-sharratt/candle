//! The scenes that draw a thing one could name (`docs/zenj.md` §8), told from
//! the presets themselves and written to `kb/nye/figures.txt`, which the
//! screens lean to. Run by hand, with the packs' folder:
//!
//! `ZENJ_PRESETS=<folder> cargo test --release --test figures -- --ignored --nocapture`

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use zenj::screens::catalogue::{named, presets};
use zenj::screens::figure::figure;

#[test]
#[ignore = "wants the preset packs"]
fn the_figures_are_listed() {
    let dir = PathBuf::from(env::var("ZENJ_PRESETS").expect("ZENJ_PRESETS: the packs' folder"));
    let kb = Path::new(env!("CARGO_MANIFEST_DIR")).join("kb/nye");
    let shown = fs::read_to_string(kb.join("scenes.tsv")).unwrap();
    let mut names: Vec<String> = presets(&dir)
        .iter()
        .filter(|p| figure(&String::from_utf8_lossy(&fs::read(p).unwrap())))
        .map(|p| named(&dir, p))
        .filter(|n| shown.lines().any(|l| l.split('\t').next() == Some(n)))
        .collect();
    names.sort();
    println!("{} figures", names.len());
    assert!(names.iter().any(|n| n.ends_with("new life b.milk")));
    fs::write(kb.join("figures.txt"), names.join("\n") + "\n").unwrap();
}
