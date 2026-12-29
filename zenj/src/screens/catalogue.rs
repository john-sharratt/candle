//! The scenes the screens choose from (§8): the presets of the packs on the
//! disk that are in the scenes' list, `kb/nye/scenes.tsv` — each found fit to
//! be shown and measured ([`super::look`]) — a line each, its path under the
//! packs' folder and its look. One not in the list is not shown: it is black,
//! or stands still, or is too slow, or nobody has looked. Nor is one that
//! flashes ([`Look::flashes`]), though it is in the list, nor one whose dance
//! ([`super::dance`]) is not in the dances'.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::config::ScreensCfg;

use super::dance::Dance;
use super::look::Look;

/// Every `.milk` file under `dir`, but not under a folder whose name begins
/// with `!`, where a pack keeps its fades to black; in order.
pub fn presets(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = fs::read_dir(&d) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                if !e.file_name().to_string_lossy().starts_with('!') {
                    stack.push(p);
                }
            } else if p
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("milk"))
            {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// How the list names the preset at `path` under `dir`: its path from there,
/// with forward slashes.
pub fn named(dir: &Path, path: &Path) -> String {
    path.strip_prefix(dir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// The list of `scenes`, a line each.
pub fn written(scenes: &BTreeMap<String, Look>) -> String {
    scenes
        .iter()
        .map(|(name, look)| format!("{name}\t{}\n", look.line()))
        .collect()
}

/// One scene to choose.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub path: PathBuf,
    /// Its name in the lists.
    pub name: String,
    /// The pack's own word for its look: the folder under the pack it is in,
    /// `Dancer` or `Hypnotic`.
    pub family: String,
    pub look: Look,
    pub dance: Dance,
    /// Whether it draws a thing one could name ([`super::figure`]).
    pub figure: bool,
    /// How lively it is among the others, `0..=1`: its place by its motion,
    /// its pulse and its light, the half that is motion.
    pub lively: f32,
}

/// Where each of `v` stands among them, `0..=1` from the least to the most.
fn places(v: &[f32]) -> Vec<f32> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let last = v.len().saturating_sub(1).max(1) as f32;
    let mut out = vec![0.0; v.len()];
    for (at, i) in order.into_iter().enumerate() {
        out[i] = at as f32 / last;
    }
    out
}

/// The scenes `cfg` names; a list that cannot be read is said, and empty.
pub fn library(cfg: &ScreensCfg) -> Vec<Scene> {
    let text = |of: &Path| {
        fs::read_to_string(of).unwrap_or_else(|e| {
            tracing::warn!("screens: {}: {e}", of.display());
            String::new()
        })
    };
    let (list, dances) = (text(&cfg.list), text(&cfg.dances));
    scenes(&cfg.presets, &list, &dances, &text(&cfg.figures))
}

/// The lines of `list`, a scene's name before each, as `read` reads them.
fn lines<T>(list: &str, read: fn(&str) -> Option<T>) -> BTreeMap<&str, T> {
    list.lines()
        .filter_map(|l| l.split_once('\t'))
        .filter_map(|(name, rest)| Some((name, read(rest)?)))
        .collect()
}

/// The scenes in `list`, the text of the scenes' list, and in `dances`, the
/// dances', that are under `dir` and do not flash;
/// `figures` the names of those that draw a thing, a line each.
pub fn scenes(dir: &Path, list: &str, dances: &str, figures: &str) -> Vec<Scene> {
    let figures: BTreeSet<&str> = figures.lines().collect();
    let (looks, dances) = (lines(list, Look::read), lines(dances, Dance::read));
    let mut out: Vec<Scene> = presets(dir)
        .into_iter()
        .filter_map(|path| {
            let name = named(dir, &path);
            let look = *looks.get(name.as_str()).filter(|l| !l.flashes())?;
            let family = name.split('/').nth(1).unwrap_or_default().to_string();
            Some(Scene {
                path,
                family,
                look,
                dance: *dances.get(name.as_str())?,
                figure: figures.contains(name.as_str()),
                name,
                lively: 0.0,
            })
        })
        .collect();
    let of = |f: fn(&Look) -> f32| places(&out.iter().map(|s| f(&s.look)).collect::<Vec<_>>());
    let (motion, pulse, light) = (of(|l| l.motion), of(|l| l.pulse), of(|l| l.light));
    let all: Vec<f32> = (0..out.len())
        .map(|i| 0.5 * motion[i] + 0.25 * pulse[i] + 0.25 * light[i])
        .collect();
    for (s, lively) in out.iter_mut().zip(places(&all)) {
        s.lively = lively;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(light: f32, motion: f32, pulse: f32) -> Look {
        Look {
            ms: 2.0,
            light,
            motion,
            pulse,
            hue: 210.0,
            colour: 0.25,
        }
    }

    fn danced(names: &[&str]) -> String {
        let line = Dance::default().line();
        names.iter().map(|n| format!("{n}\t{line}\n")).collect()
    }

    /// **The library is what is both on the disk and in the list**, at any
    /// depth, but a pack's fades.
    #[test]
    fn the_library_is_what_is_on_the_disk_and_in_the_list() {
        let dir = tempfile::tempdir().unwrap();
        for f in ["Dancer/a.milk", "Dancer/b.MILK", "! Fade/c.milk", "d.txt"] {
            let p = dir.path().join("pack").join(f);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, "").unwrap();
        }
        let all: Vec<String> = presets(dir.path())
            .iter()
            .map(|p| named(dir.path(), p))
            .collect();
        assert_eq!(all, ["pack/Dancer/a.milk", "pack/Dancer/b.MILK"]);
        let of = |names: &[&str]| {
            let l = names.iter().map(|n| (n.to_string(), look(0.3, 0.05, 0.4)));
            let figures = "pack/Dancer/b.MILK\n";
            scenes(dir.path(), &written(&l.collect()), &danced(names), figures)
        };
        let got = of(&["pack/Dancer/b.MILK", "pack/Dancer/gone.milk"]);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].family, "Dancer");
        assert!(got[0].figure);
        assert!(!of(&["pack/Dancer/a.milk"])[0].figure);
        assert_eq!(got[0].look, look(0.3, 0.05, 0.4));
        assert!(of(&[]).is_empty());
        let strobe = [("pack/Dancer/a.milk".to_string(), look(0.3, 0.2, 0.4))];
        let list = written(&strobe.into_iter().collect());
        let name = ["pack/Dancer/a.milk"];
        assert!(scenes(dir.path(), &list, &danced(&name), "").is_empty());
        let calm = written(&[(name[0].to_string(), look(0.3, 0.05, 0.4))].into());
        assert_eq!(scenes(dir.path(), &calm, &danced(&name), "").len(), 1);
        assert!(scenes(dir.path(), &calm, "", "").is_empty(), "no dance");
        assert!(scenes(&dir.path().join("none"), "", "", "").is_empty());
    }

    /// **The liveliest moves most, strikes hardest and shines brightest**, and
    /// each scene's liveliness is its place among the rest.
    #[test]
    fn liveliness_is_a_place_among_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("p/F")).unwrap();
        let mut list = BTreeMap::new();
        for (n, l) in [
            ("a", look(0.6, 0.07, 0.7)),
            ("b", look(0.1, 0.01, 0.1)),
            ("c", look(0.3, 0.05, 0.4)),
        ] {
            fs::write(dir.path().join(format!("p/F/{n}.milk")), "").unwrap();
            list.insert(format!("p/F/{n}.milk"), l);
        }
        let names = ["p/F/a.milk", "p/F/b.milk", "p/F/c.milk"];
        let got = scenes(dir.path(), &written(&list), &danced(&names), "");
        let lively: Vec<f32> = got.iter().map(|s| s.lively).collect();
        assert_eq!(lively, [1.0, 0.0, 0.5]);
    }
}
