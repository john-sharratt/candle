//! The deck reader's chains for the rekordbox it reads: its release's own
//! block when the offsets file has one, else the newest signed block's
//! chains with each global moved to where its signatures find it in this
//! release's code.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use super::pe::Pe;
use super::version::version_of;
use crate::deck::offsets::Offsets;

/// Releases compared part by part as numbers: 7.2.19 is after 7.2.2.
fn newer(a: &str, b: &str) -> Ordering {
    let parts = |v: &str| -> Vec<u64> { v.split('.').map(|p| p.parse().unwrap_or(0)).collect() };
    parts(a).cmp(&parts(b))
}

/// Where each of `from`'s signed globals is in `pe`: every signature that
/// matches once must agree, and each global of the decks needs one that does
/// — the browser's, missing, leaves only the browser unread.
pub fn find_globals(from: &Offsets, pe: &Pe) -> Result<BTreeMap<usize, usize>, String> {
    let mut found: BTreeMap<usize, usize> = BTreeMap::new();
    for (global, sig) in &from.sigs {
        for s in pe.code() {
            let hits = sig.find(&s.bytes, 2);
            if hits.len() != 1 {
                continue;
            }
            let at = sig.target(&s.bytes, s.rva, hits[0]) as usize;
            if let Some(seen) = found.insert(*global, at).filter(|seen| *seen != at) {
                let v = &from.version;
                return Err(format!(
                    "{v}'s global {global:08X}: its signatures disagree, {seen:08X} and {at:08X}"
                ));
            }
        }
    }
    if let Some(lost) = from
        .deck_globals()
        .into_iter()
        .find(|g| !found.contains_key(g))
    {
        return Err(format!(
            "{}'s global {lost:08X} is not found in this release: its offsets must be found again \
             (`zenj offsets sign` on a release that reads)",
            from.version
        ));
    }
    Ok(found)
}

/// The chains for the release `pe` is, from the offsets file's blocks `all`.
pub fn offsets_for(all: &BTreeMap<String, Offsets>, pe: &Pe) -> Result<Offsets, String> {
    let version = version_of(pe)?;
    if let Some(o) = all.get(&version) {
        return Ok(o.clone());
    }
    let from = all
        .values()
        .filter(|o| !o.sigs.is_empty())
        .max_by(|a, b| newer(&a.version, &b.version))
        .ok_or_else(|| {
            format!("no offsets for rekordbox {version}, and no signed release to find them from")
        })?;
    let moved = find_globals(from, pe)?;
    let sigs = from
        .sigs
        .iter()
        .map(|(g, s)| (moved[g], s.clone()))
        .collect();
    Ok(from.moved(&version, &moved, sigs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::offsets::parse;
    use crate::rekordbox::binary::pe::build::{image, Part};

    const OFFSETS: &str = "\
7.0.9
00005000 20 124

00005000 0 1A0
00005000 0 130
00005000 8 0
00005000 8 0

#sig 00005000 48 8B 05 ?? ?? ?? ?? 48 8B 48 20 @3:7


7.0.10
00006000 20 124

00006000 0 1A0
00006000 0 130
00006000 8 0
00006000 8 0
";

    /// An executable of release `version` whose code loads the global at
    /// `global` with the signed instructions.
    fn release(version: (u32, u32), global: u32) -> Vec<u8> {
        let mut code = vec![0xCCu8; 0x10];
        let at = code.len() as u32;
        code.extend([0x48, 0x8B, 0x05]);
        code.extend(((global as i64 - (0x1000 + at as i64 + 7)) as i32).to_le_bytes());
        code.extend([0x48, 0x8B, 0x48, 0x20, 0xC3]);
        let mut rsrc = 0xFEEF_04BDu32.to_le_bytes().to_vec();
        rsrc.extend(0u32.to_le_bytes());
        rsrc.extend(version.0.to_le_bytes());
        rsrc.extend(version.1.to_le_bytes());
        image(
            0x1_4000_0000,
            &[
                Part {
                    name: ".text",
                    rva: 0x1000,
                    executable: true,
                    bytes: &code,
                },
                Part {
                    name: ".rsrc",
                    rva: 0x9000,
                    executable: false,
                    bytes: &rsrc,
                },
            ],
        )
    }

    /// **A release with its own block reads that block; a release without
    /// one reads the newest signed block's chains, moved to where its code
    /// says** — 7.0.9's signatures, as 7.0.10's block has none.
    #[test]
    fn a_new_release_is_found_by_its_code() {
        let all = parse(OFFSETS).unwrap();
        let own = Pe::parse(&release((0x0007_0000, 0x000A_0000), 0x6000)).unwrap();
        assert_eq!(offsets_for(&all, &own).unwrap(), all["7.0.10"]);

        let new = Pe::parse(&release((0x0007_0001, 0x0002_0000), 0x7340)).unwrap();
        let o = offsets_for(&all, &new).unwrap();
        assert_eq!(o.version, "7.1.2");
        assert_eq!(o.master.hops, vec![0x7340, 0x20]);
        assert_eq!(o.decks[0].samples.hops, vec![0x7340, 0x0]);
        assert_eq!(o.sigs[0].0, 0x7340);
        assert_eq!(
            o.to_string().lines().last(),
            Some("#sig 00007340 48 8B 05 ?? ?? ?? ?? 48 8B 48 20 @3:7")
        );
    }

    /// **A release whose code no signature finds is refused**, naming the
    /// global and what to do.
    #[test]
    fn a_release_no_signature_finds_is_refused() {
        let all = parse(OFFSETS).unwrap();
        let mut file = release((0x0007_0001, 0x0002_0000), 0x7340);
        let at = file
            .windows(4)
            .position(|w| w == [0x48, 0x8B, 0x48, 0x20])
            .unwrap();
        file[at + 3] = 0x28;
        let new = Pe::parse(&file).unwrap();
        assert_eq!(
            offsets_for(&all, &new).unwrap_err(),
            "7.0.9's global 00005000 is not found in this release: its offsets must be found \
             again (`zenj offsets sign` on a release that reads)"
        );
    }

    /// **A browser no signature finds leaves the browser unread, not the
    /// decks**: the new release reads, without a browser.
    #[test]
    fn an_unsigned_browser_is_left_unread() {
        let text = OFFSETS.replace(
            "\n#sig 00005000",
            "#browse 00008000 238 240 5F8 E8\n#sig 00005000",
        );
        let all = parse(&text).unwrap();
        assert!(all["7.0.9"].browse.is_some());
        let new = Pe::parse(&release((0x0007_0001, 0x0002_0000), 0x7340)).unwrap();
        let o = offsets_for(&all, &new).unwrap();
        assert_eq!(o.decks[0].bpm.hops, vec![0x7340, 0x0]);
        assert_eq!(o.browse, None);
    }

    #[test]
    fn releases_order_by_number() {
        assert_eq!(newer("7.2.19", "7.2.2"), Ordering::Greater);
        assert_eq!(newer("7.10.0", "7.9.9"), Ordering::Greater);
    }
}
