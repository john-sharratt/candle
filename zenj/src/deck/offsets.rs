//! Where rekordbox keeps its live deck state (§4.2), as pointer chains from
//! its module's base — the `rkbx_link` offsets format, so offsets found for a
//! new release with that project's method drop straight in.
//!
//! ```text
//! 7.2.19                      a block: the version first
//! 05F19B48 20 0 280 124       the master deck's index
//!
//! 05E09790 0 2C0 1A0          per deck: its BPM,
//! 05E09790 0 2C0 130          its sample position,
//! 05F53DA8 8 3F0 0            its track's description,
//! 05F53DA8 8 3F0 0            its track's analysis file,
//! #uuid 05F53DA8 8 10 0       and optionally its track's uuid
//!
//! #browse 05F38738 238 240 5F8 E8     the browser's panes (`deck::browse`)
//! #sig 05F19B48 48 8B 05 ?? ?? ?? ?? 48 8B 48 20 @3:7
//! ```
//!
//! A chain is hex: every value but the last is added and dereferenced, the
//! last is added. Blocks are separated by two or more blank lines; `#` starts
//! a comment, except `#uuid`, `#browse` and `#sig`, which `rkbx_link` reads as
//! comments.
//!
//! A `#sig` line is a signature of the code reaching one of the block's
//! globals (`rekordbox::binary::signature`): a release with no block of its
//! own has its globals found by the newest block's signatures, and its
//! chains are that block's with the globals moved (`rekordbox::binary::locate`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use super::browse::BrowseChains;
use crate::rekordbox::binary::signature::Signature;

/// A pointer chain from the module's base.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chain {
    pub hops: Vec<usize>,
    pub last: usize,
}

impl Chain {
    pub fn parse(line: &str) -> Result<Chain, String> {
        let values = line
            .split_whitespace()
            .map(|v| {
                usize::from_str_radix(v, 16).map_err(|_| format!("`{v}` is not hex in `{line}`"))
            })
            .collect::<Result<Vec<usize>, String>>()?;
        let (last, hops) = values
            .split_last()
            .ok_or_else(|| format!("`{line}` is no chain"))?;
        Ok(Chain {
            hops: hops.to_vec(),
            last: *last,
        })
    }

    /// The global it starts from: its first hop, an RVA in the module.
    pub fn global(&self) -> Option<usize> {
        self.hops.first().copied()
    }

    /// The same chain from the global `moved` names for its own.
    fn moved(&self, moved: &BTreeMap<usize, usize>) -> Chain {
        let mut c = self.clone();
        if let Some(g) = c.hops.first_mut() {
            if let Some(to) = moved.get(g) {
                *g = *to;
            }
        }
        c
    }
}

impl fmt::Display for Chain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, h) in self.hops.iter().enumerate() {
            if i == 0 {
                write!(f, "{h:08X} ")?;
            } else {
                write!(f, "{h:X} ")?;
            }
        }
        if self.hops.is_empty() {
            write!(f, "{:08X}", self.last)
        } else {
            write!(f, "{:X}", self.last)
        }
    }
}

/// One deck's chains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeckChains {
    pub bpm: Chain,
    pub samples: Chain,
    pub info: Chain,
    pub anlz: Chain,
    pub uuid: Option<Chain>,
}

/// One release's chains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Offsets {
    pub version: String,
    pub master: Chain,
    pub decks: Vec<DeckChains>,
    /// Where its browser is, when the release's has been found.
    pub browse: Option<BrowseChains>,
    /// Signatures of the code reaching its globals, by global.
    pub sigs: Vec<(usize, Signature)>,
}

impl Offsets {
    /// Every chain, the master's first.
    fn chains(&self) -> impl Iterator<Item = &Chain> {
        std::iter::once(&self.master).chain(self.decks.iter().flat_map(|d| {
            [&d.bpm, &d.samples, &d.info, &d.anlz]
                .into_iter()
                .chain(d.uuid.as_ref())
        }))
    }

    /// The globals its decks' chains start from: what a release must have
    /// found to be read at all.
    pub fn deck_globals(&self) -> BTreeSet<usize> {
        self.chains().filter_map(Chain::global).collect()
    }

    /// The globals its chains and its browser start from.
    pub fn globals(&self) -> BTreeSet<usize> {
        let mut g = self.deck_globals();
        g.extend(self.browse.map(|b| b.view));
        g
    }

    /// These chains for release `version`, whose globals are where `moved`
    /// says, with that release's signatures `sigs`.
    pub fn moved(
        &self,
        version: &str,
        moved: &BTreeMap<usize, usize>,
        sigs: Vec<(usize, Signature)>,
    ) -> Offsets {
        Offsets {
            version: version.to_string(),
            master: self.master.moved(moved),
            decks: self
                .decks
                .iter()
                .map(|d| DeckChains {
                    bpm: d.bpm.moved(moved),
                    samples: d.samples.moved(moved),
                    info: d.info.moved(moved),
                    anlz: d.anlz.moved(moved),
                    uuid: d.uuid.as_ref().map(|u| u.moved(moved)),
                })
                .collect(),
            // A browser whose global was not found is not read at all.
            browse: self
                .browse
                .and_then(|b| moved.get(&b.view).map(|to| b.moved(*to))),
            sigs,
        }
    }
}

/// The block as the offsets file holds it.
impl fmt::Display for Offsets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.version)?;
        writeln!(f, "{}", self.master)?;
        for d in &self.decks {
            writeln!(f)?;
            for c in [&d.bpm, &d.samples, &d.info, &d.anlz] {
                writeln!(f, "{c}")?;
            }
            if let Some(u) = &d.uuid {
                writeln!(f, "#uuid {u}")?;
            }
        }
        if self.browse.is_some() || !self.sigs.is_empty() {
            writeln!(f)?;
        }
        if let Some(b) = &self.browse {
            writeln!(f, "#browse {b}")?;
        }
        if !self.sigs.is_empty() {
            for (g, s) in &self.sigs {
                writeln!(f, "#sig {g:08X} {s}")?;
            }
        }
        Ok(())
    }
}

fn sig_line(line: &str) -> Result<(usize, Signature), String> {
    let (global, sig) = line
        .split_once(' ')
        .ok_or_else(|| format!("`#sig {line}` names no global"))?;
    let g = usize::from_str_radix(global, 16)
        .map_err(|_| format!("`{global}` is not hex in `#sig {line}`"))?;
    Ok((g, Signature::parse(sig)?))
}

fn block(lines: &[String]) -> Result<Offsets, String> {
    let mut sigs = Vec::new();
    let mut browse = None;
    let mut chains = Vec::new();
    for l in lines {
        if let Some(s) = l.strip_prefix("sig ") {
            sigs.push(sig_line(s)?);
        } else if let Some(b) = l.strip_prefix("browse ") {
            browse = Some(BrowseChains::parse(b)?);
        } else {
            chains.push(l.clone());
        }
    }
    let mut rows = chains.iter().peekable();
    let version = rows.next().ok_or("an empty block")?.clone();
    let master = Chain::parse(
        rows.next()
            .ok_or_else(|| format!("{version}: no master chain"))?,
    )?;
    let mut decks = Vec::new();
    while rows.peek().is_some() {
        let mut next = |what: &str| {
            rows.next()
                .ok_or_else(|| format!("{version}: deck {} has no {what} chain", decks.len() + 1))
                .and_then(|l| Chain::parse(l))
        };
        let bpm = next("BPM")?;
        let samples = next("position")?;
        let info = next("track")?;
        let anlz = next("analysis")?;
        let uuid = match rows.peek().and_then(|r| r.strip_prefix("uuid ")) {
            Some(chain) => {
                let c = Chain::parse(chain)?;
                rows.next();
                Some(c)
            }
            None => None,
        };
        decks.push(DeckChains {
            bpm,
            samples,
            info,
            anlz,
            uuid,
        });
    }
    let o = Offsets {
        version,
        master,
        decks,
        browse,
        sigs,
    };
    let globals = o.globals();
    if let Some((g, _)) = o.sigs.iter().find(|(g, _)| !globals.contains(g)) {
        return Err(format!(
            "{}: #sig {g:08X} is no global of its chains",
            o.version
        ));
    }
    Ok(o)
}

/// Every release's chains in `text`, by version.
pub fn parse(text: &str) -> Result<BTreeMap<String, Offsets>, String> {
    let mut out = BTreeMap::new();
    let mut lines: Vec<String> = Vec::new();
    let mut blanks = 0;
    let mut flush = |lines: &mut Vec<String>| -> Result<(), String> {
        if !lines.is_empty() {
            let o = block(lines)?;
            out.insert(o.version.clone(), o);
            lines.clear();
        }
        Ok(())
    };
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            blanks += 1;
            if blanks >= 2 {
                flush(&mut lines)?;
            }
            continue;
        }
        blanks = 0;
        if let Some(uuid) = line.strip_prefix("#uuid ") {
            lines.push(format!("uuid {uuid}"));
        } else if let Some(sig) = line.strip_prefix("#sig ") {
            lines.push(format!("sig {sig}"));
        } else if let Some(browse) = line.strip_prefix("#browse ") {
            lines.push(format!("browse {browse}"));
        } else if !line.starts_with('#') {
            lines.push(line.to_string());
        }
    }
    flush(&mut lines)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHIPPED: &str = include_str!("../../offsets/rekordbox.txt");

    /// **The shipped offsets read**: 7.2.19's master chain and its decks
    /// exactly, each with its uuid; 7.2.2's with none; the last block read
    /// though the file ends without two blank lines.
    #[test]
    fn the_shipped_offsets_read() {
        let all = parse(SHIPPED).unwrap();
        let v = &all["7.2.19"];
        assert_eq!(
            v.master,
            Chain {
                hops: vec![0x05F19B48, 0x20, 0x0, 0x280],
                last: 0x124
            }
        );
        assert_eq!(v.decks.len(), 4);
        assert_eq!(
            v.decks[1].samples,
            Chain {
                hops: vec![0x05E09790, 0x8, 0x2C0],
                last: 0x130
            }
        );
        assert_eq!(
            v.decks[0].uuid,
            Some(Chain {
                hops: vec![0x05F53DA8, 0x8, 0x10],
                last: 0
            })
        );
        assert_eq!(all["7.2.2"].decks.len(), 4);
        assert!(all["7.2.2"].decks.iter().all(|d| d.uuid.is_none()));
    }

    const SIGNED: &str = "\
7.0.1
05F19B48 20 0 280 124

05E09790 0 2C0 1A0
05E09790 0 2C0 130
05F53DA8 8 3F0 0
05F53DA8 8 3F0 0
#uuid 05F53DA8 8 10 0

#sig 05E09790 48 8B 05 ?? ?? ?? ?? 48 8B 48 20 @3:7
";

    /// **A block with signatures reads, and writes back as it was read**;
    /// a signature for no global of its chains is refused.
    #[test]
    fn a_signed_block_reads_and_writes_back() {
        let all = parse(SIGNED).unwrap();
        let o = &all["7.0.1"];
        assert_eq!(o.sigs.len(), 1);
        assert_eq!(o.sigs[0].0, 0x05E09790);
        assert_eq!(
            o.globals().into_iter().collect::<Vec<_>>(),
            [0x05E09790, 0x05F19B48, 0x05F53DA8]
        );
        assert_eq!(o.to_string(), SIGNED);
        assert_eq!(
            parse(&SIGNED.replace("#sig 05E09790", "#sig 01234567")).unwrap_err(),
            "7.0.1: #sig 01234567 is no global of its chains"
        );
    }

    /// **A block's browser reads, is one of its globals, moves with it and
    /// writes back as it was read.**
    #[test]
    fn a_blocks_browser_reads_and_moves() {
        let text = SIGNED.replace("#sig", "#browse 05F38738 238 240 5F8 E8\n#sig");
        let o = &parse(&text).unwrap()["7.0.1"];
        let b = o.browse.unwrap();
        assert_eq!((b.view, b.tree, b.focus), (0x05F38738, 0x240, 0xE8));
        assert!(o.globals().contains(&0x05F38738));
        assert_eq!(o.to_string(), text);
        let moved = BTreeMap::from([(0x05F38738, 0x06200000)]);
        let n = o.moved("7.0.2", &moved, Vec::new());
        assert_eq!(n.browse.unwrap().view, 0x06200000);
        assert_eq!(n.browse.unwrap().source, 0x5F8);
        assert_eq!(
            parse(&SIGNED.replace("\n#sig", "#browse 1 2\n#sig")).unwrap_err(),
            "`#browse 1 2` is not five offsets"
        );
    }

    /// **A release's chains are the block's with its globals moved**: every
    /// chain's first hop, nothing after it.
    #[test]
    fn a_releases_chains_move_with_its_globals() {
        let o = &parse(SIGNED).unwrap()["7.0.1"];
        let moved = BTreeMap::from([(0x05E09790, 0x06000010), (0x05F19B48, 0x06100000)]);
        let n = o.moved("7.0.2", &moved, Vec::new());
        assert_eq!(n.version, "7.0.2");
        assert_eq!(n.master.hops, vec![0x06100000, 0x20, 0x0, 0x280]);
        assert_eq!(n.decks[0].bpm.hops, vec![0x06000010, 0x0, 0x2C0]);
        assert_eq!(n.decks[0].bpm.last, 0x1A0);
        assert_eq!(n.decks[0].anlz.hops, vec![0x05F53DA8, 0x8, 0x3F0]);
        assert!(n.sigs.is_empty());
    }

    #[test]
    fn a_broken_block_is_refused() {
        assert_eq!(
            parse("7.0\nZZ 1\n").unwrap_err(),
            "`ZZ` is not hex in `ZZ 1`"
        );
        assert_eq!(
            parse("7.0\n1 2\n3 4\n5 6\n").unwrap_err(),
            "7.0: deck 1 has no track chain"
        );
    }
}
