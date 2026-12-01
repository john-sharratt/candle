//! rekordbox's mapping of the ZenJ port (§6.1): the MIDI LEARN file that
//! ties every control `zenj` sends to the rekordbox function it drives
//! (`zenj/maps/ZenJ.midi.csv`), put where rekordbox keeps learned mappings —
//! `MidiMappings` in its settings folder, named after the port — so the port
//! needs no learning by hand.
//!
//! rekordbox reads its mappings as it starts and writes them as it closes, so
//! the file is put in only while rekordbox is closed: when `zenj` starts and
//! finds it closed, and before `zenj` opens it.

use std::fs;
use std::path::{Path, PathBuf};

/// Where rekordbox keeps learned mappings, for its data folder `dir`
/// (`%APPDATA%/Pioneer/rekordbox`): `rekordbox6/MidiMappings` beside it,
/// rekordbox 7 included.
pub fn folder(dir: &Path) -> PathBuf {
    dir.parent()
        .unwrap_or(dir)
        .join("rekordbox6")
        .join("MidiMappings")
}

/// rekordbox's mapping of the port `port`: the file `source`, put in `folder`.
#[derive(Debug, Clone)]
pub struct Mapping {
    pub source: PathBuf,
    pub folder: PathBuf,
    pub port: String,
}

impl Mapping {
    /// The file rekordbox reads for the port.
    pub fn target(&self) -> PathBuf {
        self.folder.join(format!("{}.midi.csv", self.port))
    }

    /// Put the mapping in unless it is there already; whether it was put in.
    pub fn install(&self) -> Result<bool, String> {
        let want = fs::read(&self.source).map_err(|e| format!("{}: {e}", self.source.display()))?;
        let target = self.target();
        if fs::read(&target).is_ok_and(|have| have == want) {
            return Ok(false);
        }
        fs::create_dir_all(&self.folder).map_err(|e| format!("{}: {e}", self.folder.display()))?;
        let part = target.with_extension("csv.part");
        fs::write(&part, &want).map_err(|e| format!("{}: {e}", part.display()))?;
        fs::rename(&part, &target).map_err(|e| format!("{}: {e}", target.display()))?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::control::{Button, Control};
    use crate::midi::map::{Binding, Map};

    /// Every message a mapping row is bound to: a message in `input` sent on
    /// each deck's channel, or on its own, or each deck's message in full.
    fn messages(csv: &str) -> BTreeSet<(u8, u8)> {
        let hex = |s: &str| u16::from_str_radix(s, 16).unwrap();
        let mut out = BTreeSet::new();
        for line in csv.lines().filter(|l| !l.starts_with(['@', '#', ','])) {
            let cols: Vec<&str> = line.split(',').collect();
            let decks: Vec<&str> = cols[4..8]
                .iter()
                .copied()
                .filter(|c| !c.is_empty())
                .collect();
            let full = |m: u16| ((m >> 8) as u8, (m & 0xFF) as u8);
            match (cols[3], decks.is_empty()) {
                ("", _) => out.extend(decks.iter().map(|d| full(hex(d)))),
                (input, true) => {
                    out.insert(full(hex(input)));
                }
                (input, false) => {
                    let (status, data) = full(hex(input));
                    for d in decks {
                        out.insert((status | d.parse::<u8>().unwrap(), data));
                    }
                }
            }
        }
        out
    }

    /// **The shipped mapping drives every control the virtual controller
    /// sends**, but Automix, whose function rekordbox's own mappings never
    /// name.
    #[test]
    fn the_shipped_mapping_covers_the_map() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("maps");
        let csv = fs::read_to_string(root.join("ZenJ.midi.csv")).unwrap();
        assert!(csv.starts_with("@file,1,ZenJ,"));
        let mapped = messages(&csv);
        let map = Map::load(&root.join("rekordbox-7.yaml")).unwrap();
        let unmapped: Vec<String> = map
            .controls()
            .filter(|(c, _)| **c != Control::Button(Button::Automix))
            .filter(|(_, b)| {
                let m = match **b {
                    Binding::Note { channel, note } => (0x90 | channel, note),
                    Binding::Cc { channel, cc, .. } => (0xB0 | channel, cc),
                };
                !mapped.contains(&m)
            })
            .map(|(c, _)| c.to_string())
            .collect();
        assert_eq!(unmapped, Vec::<String>::new());
    }

    #[test]
    fn learned_mappings_live_beside_rekordboxs_folder() {
        assert_eq!(
            folder(Path::new("C:/Users/j/AppData/Roaming/Pioneer/rekordbox")),
            Path::new("C:/Users/j/AppData/Roaming/Pioneer/rekordbox6/MidiMappings")
        );
    }

    /// **The mapping is put in once, and again only when it changed**; what
    /// else the folder holds is left alone.
    #[test]
    fn the_mapping_is_put_in_when_it_differs() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("ZenJ.midi.csv");
        fs::write(&source, "@file,1,ZenJ\n").unwrap();
        let m = Mapping {
            source: source.clone(),
            folder: dir.path().join("MidiMappings"),
            port: "ZenJ".into(),
        };
        fs::create_dir_all(&m.folder).unwrap();
        fs::write(m.folder.join("DDJ-FLX4.midi.csv"), "@file,1,DDJ-FLX4\n").unwrap();
        assert_eq!(m.install(), Ok(true));
        assert_eq!(fs::read(m.target()).unwrap(), b"@file,1,ZenJ\n");
        assert_eq!(m.install(), Ok(false));
        fs::write(&source, "@file,1,ZenJ\nPlayPause\n").unwrap();
        assert_eq!(m.install(), Ok(true));
        assert_eq!(fs::read(m.target()).unwrap(), b"@file,1,ZenJ\nPlayPause\n");
        assert_eq!(
            fs::read(m.folder.join("DDJ-FLX4.midi.csv")).unwrap(),
            b"@file,1,DDJ-FLX4\n"
        );
    }
}
