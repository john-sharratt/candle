//! Zen picking the scenes of every song of the ranking ahead of the night
//! (`docs/zenj.md` §8), into `kb/nye/picked.json`. It asks the real Zen and
//! wants the packs, so it is run by hand:
//!
//! `ZENJ_SCENES=<folder> ZENJ_GATEWAY=<url> cargo test --test picked -- --ignored --nocapture`
//!
//! A song picked for already, whose scenes are all still shown, is left as it
//! is; `ZENJ_SONGS` is the most to ask of in one run.

mod common;

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use common::{config, measured_tracks, ranking, root, zen};
use zenj::screens::asking::Question;
use zenj::screens::catalogue::scenes;
use zenj::visual::picked::{Picked, FILE};
use zenj::visual::playing::Playing;

const WITHIN: Duration = Duration::from_secs(90);

#[test]
#[ignore = "asks the real Zen, and wants the preset packs"]
fn zen_picks_every_songs_scenes() {
    let packs = PathBuf::from(env::var("ZENJ_SCENES").expect("ZENJ_SCENES: the packs' folder"));
    let most = env::var("ZENJ_SONGS").map_or(usize::MAX, |n| n.parse().unwrap());
    let kb = root().join(config().kb);
    let list = |name: &str| fs::read_to_string(kb.join(name)).unwrap();
    let (looks, dances) = (list("scenes.tsv"), list("dances.tsv"));
    let library = scenes(
        &packs.join("presets"),
        &looks,
        &dances,
        &list("figures.txt"),
    );
    let shown = |name: &String| library.iter().any(|s| s.name == *name);
    let at = kb.join(FILE);
    let mut picked: BTreeMap<String, Picked> = fs::read_to_string(&at)
        .map(|t| serde_json::from_str(&t).unwrap())
        .unwrap_or_default();
    picked.retain(|_, p| p.scenes.values().all(shown));
    let mut used: HashMap<String, u32> = HashMap::new();
    for name in picked.values().flat_map(|p| p.scenes.values()) {
        *used.entry(name.clone()).or_default() += 1;
    }
    let (r, z) = (ranking(), zen("scenes"));
    let (mut asked, mut failed) = (0, 0);
    let started = Instant::now();
    for t in measured_tracks() {
        let song = r.get(r.rank_of(&t).unwrap()).unwrap().song.clone();
        if picked.contains_key(&song) || asked == most {
            continue;
        }
        let by = song.split(" – ").next().unwrap_or_default();
        let p = Playing::of(t.clone());
        let Some(q) = Question::of(&t, by, &p, &library, &used) else {
            continue;
        };
        asked += 1;
        if asked == 1 {
            println!("{}\n", q.user);
        }
        let answer = z.scenes(&q, WITHIN);
        let got = answer.and_then(|a| q.read(&a).ok_or(a));
        let s = started.elapsed().as_secs();
        match got {
            Ok(x) => {
                println!("{asked} {s} s  {song}: {} black {}", x.why, x.black);
                for name in x.scenes.values() {
                    *used.entry(name.clone()).or_default() += 1;
                }
                picked.insert(song, x);
                fs::write(&at, serde_json::to_string_pretty(&picked).unwrap()).unwrap();
            }
            Err(e) => {
                failed += 1;
                println!("{asked} {s} s  {song}: none: {e}");
            }
        }
    }
    println!("{} songs picked for, {} scenes", picked.len(), used.len());
    assert!(failed * 20 <= asked, "{failed} of {asked} failed");
}
