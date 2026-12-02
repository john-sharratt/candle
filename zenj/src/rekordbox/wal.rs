//! rekordbox's library as it stands, not as last checkpointed: SQLite in WAL
//! mode keeps every change in `master.db-wal` until a checkpoint copies it
//! into `master.db`, and rekordbox checkpoints rarely — on BlackWorld
//! (2026-12-03) `master.db` was a day old while the WAL held every row and
//! analysis added since. The WAL's committed frames are laid over the
//! database's pages here, still enciphered: a SQLCipher WAL frame carries a
//! page exactly as the database file would (`sqlcipher` deciphers the
//! result).
//!
//! The WAL is a 32-byte header — magic, version, page size, checkpoint
//! sequence, two salts, a checksum — and frames of a 24-byte header (page
//! number, the database's size in pages after a commit or 0, the salts, a
//! running checksum) and the page. A frame belongs to the WAL when its salts
//! are the header's and its checksum follows on; frames count once a commit
//! frame closes them, so a transaction rekordbox is half way through writing
//! is not read.

use std::collections::BTreeMap;

const HEADER: usize = 32;
const FRAME_HEADER: usize = 24;
/// The magic of a WAL whose checksums read its words little-endian, and the
/// one whose read them big-endian.
const MAGIC_LE: u32 = 0x377f_0682;
const MAGIC_BE: u32 = 0x377f_0683;

fn be(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().expect("four bytes"))
}

/// SQLite's WAL checksum of `data` (a multiple of 8 bytes), going on from
/// `s`, its words read `big`-endian or little.
pub fn checksum(data: &[u8], s: (u32, u32), big: bool) -> (u32, u32) {
    let word = |w: &[u8]| {
        let w: [u8; 4] = w.try_into().expect("four bytes");
        match big {
            true => u32::from_be_bytes(w),
            false => u32::from_le_bytes(w),
        }
    };
    let (mut s0, mut s1) = s;
    for pair in data.as_chunks::<8>().0 {
        s0 = s0.wrapping_add(word(&pair[..4])).wrapping_add(s1);
        s1 = s1.wrapping_add(word(&pair[4..])).wrapping_add(s0);
    }
    (s0, s1)
}

/// `db`, a database file of `page`-byte pages, with `wal`'s committed frames
/// laid over it, and sized as the last commit says. An empty WAL, or one
/// whose header does not check, changes nothing: it holds nothing committed.
pub fn apply(db: &[u8], wal: &[u8], page: usize) -> Result<Vec<u8>, String> {
    let mut out = db.to_vec();
    if wal.len() < HEADER {
        return Ok(out);
    }
    let big = match be(wal, 0) {
        MAGIC_BE => true,
        MAGIC_LE => false,
        _ => return Ok(out),
    };
    if be(wal, 8) as usize != page {
        return Err(format!(
            "the WAL's pages are {} bytes, the database's {page}",
            be(wal, 8)
        ));
    }
    let salts = (be(wal, 16), be(wal, 20));
    let mut sum = checksum(&wal[..24], (0, 0), big);
    if sum != (be(wal, 24), be(wal, 28)) {
        return Ok(out);
    }
    let mut pending: BTreeMap<u32, &[u8]> = BTreeMap::new();
    let mut committed: BTreeMap<u32, &[u8]> = BTreeMap::new();
    let mut size: Option<u32> = None;
    let mut at = HEADER;
    while at + FRAME_HEADER + page <= wal.len() {
        let head = &wal[at..at + FRAME_HEADER];
        let body = &wal[at + FRAME_HEADER..at + FRAME_HEADER + page];
        if (be(head, 8), be(head, 12)) != salts {
            break;
        }
        sum = checksum(&head[..8], sum, big);
        sum = checksum(body, sum, big);
        if sum != (be(head, 16), be(head, 20)) {
            break;
        }
        pending.insert(be(head, 0), body);
        let commit = be(head, 4);
        if commit != 0 {
            committed.append(&mut pending);
            size = Some(commit);
        }
        at += FRAME_HEADER + page;
    }
    if let Some(pages) = size {
        out.resize(pages as usize * page, 0);
    }
    for (pgno, body) in committed {
        let start = (pgno as usize - 1) * page;
        if start + page <= out.len() {
            out[start..start + page].copy_from_slice(body);
        }
    }
    Ok(out)
}

#[cfg(test)]
pub mod build {
    use super::*;

    /// A WAL of `page`-byte pages, its checksums `big`-endian or not, holding
    /// `frames` — each a page number, the commit size or 0, and the page —
    /// under `salts`.
    pub fn wal(
        page: usize,
        big: bool,
        salts: (u32, u32),
        frames: &[(u32, u32, Vec<u8>)],
    ) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend((if big { MAGIC_BE } else { MAGIC_LE }).to_be_bytes());
        w.extend(3_007_000u32.to_be_bytes());
        w.extend((page as u32).to_be_bytes());
        w.extend(0u32.to_be_bytes());
        w.extend(salts.0.to_be_bytes());
        w.extend(salts.1.to_be_bytes());
        let mut sum = checksum(&w, (0, 0), big);
        w.extend(sum.0.to_be_bytes());
        w.extend(sum.1.to_be_bytes());
        for (pgno, commit, body) in frames {
            let mut head = Vec::new();
            head.extend(pgno.to_be_bytes());
            head.extend(commit.to_be_bytes());
            sum = checksum(&head, sum, big);
            sum = checksum(body, sum, big);
            head.extend(salts.0.to_be_bytes());
            head.extend(salts.1.to_be_bytes());
            head.extend(sum.0.to_be_bytes());
            head.extend(sum.1.to_be_bytes());
            w.extend(head);
            w.extend(body);
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::build::wal;
    use super::*;

    const P: usize = 16;

    fn page(b: u8) -> Vec<u8> {
        vec![b; P]
    }

    fn db() -> Vec<u8> {
        [page(1), page(2)].concat()
    }

    /// **Committed frames are laid over their pages, and the last commit
    /// sizes the file**: page 2 changed, page 3 added; a later frame of the
    /// same page wins.
    #[test]
    fn committed_frames_are_laid_over_their_pages() {
        for big in [true, false] {
            let w = wal(
                P,
                big,
                (7, 9),
                &[(2, 0, page(0xA)), (2, 0, page(0xB)), (3, 3, page(0xC))],
            );
            let out = apply(&db(), &w, P).unwrap();
            assert_eq!(out, [page(1), page(0xB), page(0xC)].concat(), "big {big}");
        }
    }

    /// **A transaction not yet committed is not read**, nor a frame whose
    /// salts are an older WAL's, nor one whose checksum breaks the chain —
    /// a frame half written.
    #[test]
    fn what_is_not_committed_is_not_read() {
        let w = wal(P, true, (7, 9), &[(1, 2, page(0xA)), (2, 0, page(0xB))]);
        assert_eq!(apply(&db(), &w, P).unwrap(), [page(0xA), page(2)].concat());

        let mut stale = wal(P, true, (7, 9), &[(1, 2, page(0xA)), (2, 2, page(0xB))]);
        let second = HEADER + FRAME_HEADER + P;
        stale[second + 8..second + 12].copy_from_slice(&6u32.to_be_bytes());
        assert_eq!(
            apply(&db(), &stale, P).unwrap(),
            [page(0xA), page(2)].concat()
        );

        let mut torn = wal(P, true, (7, 9), &[(1, 2, page(0xA)), (2, 2, page(0xB))]);
        let last = torn.len() - 1;
        torn[last] ^= 1;
        assert_eq!(
            apply(&db(), &torn, P).unwrap(),
            [page(0xA), page(2)].concat()
        );
    }

    /// **An empty WAL, or one that is not a WAL, changes nothing**; one of
    /// another page size is refused.
    #[test]
    fn an_empty_or_foreign_wal_changes_nothing() {
        assert_eq!(apply(&db(), &[], P).unwrap(), db());
        assert_eq!(apply(&db(), &[0u8; 64], P).unwrap(), db());
        let w = wal(P * 2, true, (1, 1), &[]);
        assert_eq!(
            apply(&db(), &w, P).unwrap_err(),
            "the WAL's pages are 32 bytes, the database's 16"
        );
    }

    /// SQLite's checksum as its source computes it: the words added in
    /// pairs, each sum carried into the other.
    #[test]
    fn the_checksum_is_sqlites() {
        let data = [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4];
        // s0 = 0 + 1 + 0 = 1; s1 = 0 + 2 + 1 = 3;
        // s0 = 1 + 3 + 3 = 7; s1 = 3 + 4 + 7 = 14.
        assert_eq!(checksum(&data, (0, 0), true), (7, 14));
        let le = [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0];
        assert_eq!(checksum(&le, (0, 0), false), (7, 14));
    }
}
