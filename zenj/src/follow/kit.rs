//! What a follower draws with — the scenes the screens' list names, the
//! pictures they are made of — sent by the master as one archive, so a
//! machine that has only `zenj` itself draws all the master does. A follower
//! keeps it, and takes another only when the master's is no longer the same.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Cursor, Read, Seek, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use chrono::NaiveDateTime;
use reqwest::header::{ETAG, IF_NONE_MATCH};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zip::write::SimpleFileOptions;
use zip::{ZipArchive, ZipWriter};

use crate::config::{ScreenCfg, ScreensCfg};

/// Where a follower takes it from.
pub const KIT_PATH: &str = "/v1/zenj/kit";

const ABOUT: &str = "kit.json";
const LIST: &str = "scenes.tsv";
const FIGURES: &str = "figures.txt";
const DANCES: &str = "dances.tsv";
const PRESETS: &str = "presets";
const TEXTURES: &str = "textures";
/// Which kit a folder holds, written when the whole of it is there.
const MARK: &str = "mark";

/// What the night's file says that a follower's screens need.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct About {
    pub midnight: NaiveDateTime,
    /// The scene shown while nothing plays.
    pub idle: Option<String>,
}

/// A kit packed, and its mark.
#[derive(Debug, Clone)]
pub struct Packed {
    pub mark: String,
    pub bytes: Vec<u8>,
}

fn read(at: &Path) -> Result<Vec<u8>, String> {
    fs::read(at).map_err(|e| format!("{}: {e}", at.display()))
}

/// The files under `dir`, by their names from there with `/` between.
fn files(dir: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Ok(name) = p.strip_prefix(dir) {
                out.insert(name.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    out
}

/// What `cfg`'s screens draw with, packed.
pub fn pack(cfg: &ScreensCfg, midnight: NaiveDateTime) -> Result<Packed, String> {
    let about = About {
        midnight,
        idle: cfg.idle.clone(),
    };
    let list = read(&cfg.list)?;
    let mut entries = vec![
        (
            ABOUT.to_string(),
            serde_json::to_vec(&about).map_err(|e| e.to_string())?,
        ),
        (FIGURES.to_string(), read(&cfg.figures)?),
        (DANCES.to_string(), read(&cfg.dances)?),
    ];
    let listed = String::from_utf8_lossy(&list).into_owned();
    let names = listed.lines().filter_map(|l| l.split_once('\t'));
    for (name, _) in names {
        // One the list names and the packs have not is one the master's own
        // screens do without.
        if let Ok(bytes) = fs::read(cfg.presets.join(name)) {
            entries.push((format!("{PRESETS}/{name}"), bytes));
        }
    }
    entries.push((LIST.to_string(), list));
    for name in files(&cfg.textures) {
        let bytes = read(&cfg.textures.join(&name))?;
        entries.push((format!("{TEXTURES}/{name}"), bytes));
    }
    let mut mark = Sha256::new();
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    let how = SimpleFileOptions::default();
    for (name, bytes) in entries {
        mark.update((name.len() as u64).to_le_bytes());
        mark.update(name.as_bytes());
        mark.update((bytes.len() as u64).to_le_bytes());
        mark.update(&bytes);
        zip.start_file(name, how).map_err(|e| e.to_string())?;
        zip.write_all(&bytes).map_err(|e| e.to_string())?;
    }
    let bytes = zip.finish().map_err(|e| e.to_string())?.into_inner();
    let mark = mark.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Ok(Packed { mark, bytes })
}

/// Every file of the archive `from` under `dir`; one that names a place
/// outside it is refused.
fn unpack(from: impl Read + Seek, dir: &Path) -> Result<(), String> {
    let mut zip = ZipArchive::new(from).map_err(|e| e.to_string())?;
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|e| e.to_string())?;
        let name = f
            .enclosed_name()
            .ok_or_else(|| format!("`{}` is outside the kit", f.name()))?;
        let to = dir.join(name);
        let folder = to.parent().unwrap_or(dir);
        fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        fs::write(&to, bytes).map_err(|e| format!("{}: {e}", to.display()))?;
    }
    Ok(())
}

/// `packed` in `dir`, in place of what was there: whole, or not at all.
fn keep(dir: &Path, mark: &str, packed: &[u8]) -> Result<(), String> {
    let said = |at: &Path, e: std::io::Error| format!("{}: {e}", at.display());
    let new = dir.with_extension("new");
    if new.exists() {
        fs::remove_dir_all(&new).map_err(|e| said(&new, e))?;
    }
    unpack(Cursor::new(packed), &new)?;
    fs::write(new.join(MARK), mark).map_err(|e| said(&new, e))?;
    if dir.exists() {
        fs::remove_dir_all(dir).map_err(|e| said(dir, e))?;
    }
    fs::rename(&new, dir).map_err(|e| said(dir, e))
}

/// A kit kept on this machine.
pub struct Kit {
    dir: PathBuf,
}

impl Kit {
    /// The one kept in `dir`, or to be.
    pub fn at(dir: PathBuf) -> Kit {
        Kit { dir }
    }

    /// This machine's own, in its user's folder.
    pub fn here() -> Result<Kit, String> {
        let home = std::env::var_os("LOCALAPPDATA").ok_or("no folder to keep the scenes in")?;
        Ok(Kit::at(Path::new(&home).join("ZenJ").join("kit")))
    }

    /// The master's at `master`, taken when what is kept is another.
    pub async fn fetch(&self, http: &Client, master: SocketAddr) -> Result<(), String> {
        let kept = fs::read_to_string(self.dir.join(MARK)).unwrap_or_default();
        let res = http
            .get(format!("http://{master}{KIT_PATH}"))
            .header(IF_NONE_MATCH, &kept)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if res.status() == StatusCode::NOT_MODIFIED {
            return Ok(());
        }
        let res = res.error_for_status().map_err(|e| e.to_string())?;
        let mark = res.headers().get(ETAG).and_then(|v| v.to_str().ok());
        let mark = mark.ok_or("the kit has no mark")?.to_string();
        let bytes = res.bytes().await.map_err(|e| e.to_string())?;
        keep(&self.dir, &mark, &bytes)
    }

    /// The screens it draws, on `outputs`, and when midnight is.
    pub fn screens(&self, outputs: Vec<ScreenCfg>) -> Result<(ScreensCfg, NaiveDateTime), String> {
        let about = read(&self.dir.join(ABOUT))?;
        let about: About = serde_json::from_slice(&about).map_err(|e| e.to_string())?;
        let cfg = ScreensCfg {
            presets: self.dir.join(PRESETS),
            list: self.dir.join(LIST),
            figures: self.dir.join(FIGURES),
            dances: self.dir.join(DANCES),
            textures: self.dir.join(TEXTURES),
            idle: about.idle,
            outputs,
        };
        Ok((cfg, about.midnight))
    }
}

#[cfg(test)]
pub mod fixture {
    use super::*;

    /// A master's screens in `dir`: one scene listed, one not, a picture.
    pub fn screens(dir: &Path) -> ScreensCfg {
        let presets = dir.join("packs");
        fs::create_dir_all(presets.join("a")).unwrap();
        fs::create_dir_all(dir.join("pictures")).unwrap();
        fs::write(presets.join("a/one.milk"), "one").unwrap();
        fs::write(presets.join("a/two.milk"), "two").unwrap();
        fs::write(dir.join("list"), "a/one.milk\t1\na/gone.milk\t1\n").unwrap();
        fs::write(dir.join("figures"), "a/one.milk\n").unwrap();
        fs::write(dir.join("dances"), "").unwrap();
        fs::write(dir.join("pictures/clouds.png"), "png").unwrap();
        ScreensCfg {
            presets,
            list: dir.join("list"),
            figures: dir.join("figures"),
            dances: dir.join("dances"),
            textures: dir.join("pictures"),
            idle: Some("one".into()),
            outputs: Vec::new(),
        }
    }

    pub fn midnight() -> NaiveDateTime {
        "2027-01-01T00:00:00".parse().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::{midnight, screens};
    use super::*;

    /// **A follower draws with what the master does**: the scenes its list
    /// names and their pictures, and none it does not.
    #[test]
    fn a_kit_is_what_the_master_draws_with() {
        let (master, follower) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let cfg = screens(master.path());
        let packed = pack(&cfg, midnight()).unwrap();
        assert_eq!(packed.mark, pack(&cfg, midnight()).unwrap().mark);
        let dir = follower.path().join("kit");
        keep(&dir, "old", &packed.bytes).unwrap();
        keep(&dir, &packed.mark, &packed.bytes).unwrap();
        let names: Vec<String> = files(&dir).into_iter().collect();
        assert_eq!(
            names,
            [
                "dances.tsv",
                "figures.txt",
                "kit.json",
                "mark",
                "presets/a/one.milk",
                "scenes.tsv",
                "textures/clouds.png"
            ]
        );
        let (got, at) = Kit::at(dir.clone()).screens(Vec::new()).unwrap();
        assert_eq!((got.idle, at), (cfg.idle.clone(), midnight()));
        assert_eq!(fs::read(got.presets.join("a/one.milk")).unwrap(), b"one");
        fs::write(cfg.presets.join("a/one.milk"), "new").unwrap();
        assert_ne!(packed.mark, pack(&cfg, midnight()).unwrap().mark);
    }

    /// **An archive writes nowhere but in the kit's folder.**
    #[test]
    fn a_kit_stays_in_its_folder() {
        let dir = tempfile::tempdir().unwrap();
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file("../out", SimpleFileOptions::default())
            .unwrap();
        zip.write_all(b"x").unwrap();
        let bytes = zip.finish().unwrap().into_inner();
        let kit = dir.path().join("kit");
        assert!(keep(&kit, "m", &bytes).is_err());
        assert!(!dir.path().join("out").exists());
        assert!(!kit.exists());
    }
}
