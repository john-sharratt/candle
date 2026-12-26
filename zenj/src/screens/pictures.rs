//! The pictures scenes are made with (§8): many MilkDrop presets draw with
//! named textures, `clouds` or `cells`, that come beside a preset library and
//! not in it. They are found here by name in the folder of them, and read
//! when a scene first asks.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use lactea::{Image, TextureProvider};

/// The kinds of file a picture is read from.
const KINDS: [&str; 3] = ["jpg", "jpeg", "png"];

/// The pictures in a folder, each by its file's name in lower case without
/// its extension.
#[derive(Debug, Clone, Default)]
pub struct Pictures(BTreeMap<String, PathBuf>);

impl Pictures {
    /// Every picture under `dir`, at any depth.
    pub fn read(dir: &Path) -> Pictures {
        let mut found = BTreeMap::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            let entries = fs::read_dir(&d).into_iter().flatten().flatten();
            for path in entries.map(|e| e.path()) {
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                let lower = |s: Option<&std::ffi::OsStr>| {
                    s.map(|s| s.to_string_lossy().to_lowercase())
                        .unwrap_or_default()
                };
                if KINDS.contains(&lower(path.extension()).as_str()) {
                    found.insert(lower(path.file_stem()), path);
                }
            }
        }
        Pictures(found)
    }

    pub fn count(&self) -> usize {
        self.0.len()
    }
}

impl TextureProvider for Pictures {
    fn load(&mut self, name: &str) -> Option<Image> {
        let path = self.0.get(name)?;
        match image::open(path) {
            Ok(i) => {
                let i = i.to_rgba8();
                Some(Image {
                    width: i.width(),
                    height: i.height(),
                    rgba8: i.into_raw(),
                })
            }
            Err(e) => {
                tracing::debug!("screens: {}: {e}", path.display());
                None
            }
        }
    }

    fn random_pool(&self) -> Vec<String> {
        self.0.keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::*;

    /// **A picture is found by its name alone**, whatever its case, kind or
    /// folder, and given as its pixels; what is no picture is not.
    #[test]
    fn a_picture_is_found_by_its_name() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("textures")).unwrap();
        let mut two = RgbaImage::new(2, 1);
        two.put_pixel(0, 0, Rgba([255, 0, 0, 255]));
        two.put_pixel(1, 0, Rgba([0, 128, 255, 64]));
        two.save(dir.path().join("textures").join("Clouds2.PNG"))
            .unwrap();
        fs::write(dir.path().join("broken.jpg"), "no picture").unwrap();
        fs::write(dir.path().join("README.md"), "").unwrap();
        let mut p = Pictures::read(dir.path());
        assert_eq!(p.count(), 2);
        assert_eq!(p.random_pool(), ["broken", "clouds2"]);
        let got = p.load("clouds2").unwrap();
        assert_eq!((got.width, got.height), (2, 1));
        assert_eq!(got.rgba8, [255, 0, 0, 255, 0, 128, 255, 64]);
        assert!(p.load("broken").is_none());
        assert!(p.load("cells").is_none());
        assert_eq!(Pictures::read(&dir.path().join("none")).count(), 0);
    }
}
