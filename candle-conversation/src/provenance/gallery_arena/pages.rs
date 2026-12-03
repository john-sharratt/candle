//! The group-major page layout and the record → page transpose
//! (`docs/provenance_selection_v2.md` §9.7).
//!
//! A page holds [`PAGE_TOKENS`] tokens of the signed layers its turn keeps
//! resident, one region a layer, packed in layer order. A layer's region is
//! the 32 slots' signs, 64 bytes each, then their level bits, 16 bytes each —
//! what the scan kernel stages, a whole number of 16-byte loads. A layer
//! nothing weighs is not in the page at all (`docs/gallery_residency.md` §4).
//! After the regions comes the header strip: each slot's record header, 16
//! bytes — the token's scale, its heads' scales and its token id — which the
//! phase-lock kernel reads to scale its readings (§5.6). The buffer is `u64`
//! words: a region is [`GROUP_WORDS`] words a token, the strip
//! [`HEADER_WORDS`].

use super::super::sig_v2::record::{LEVELS_AT, SIGNS_AT};
use super::super::sig_v2::SIG_BYTES;
use super::dedup::KeepMask;
use super::groups::GroupSet;

/// Tokens per page. Mirrors the KV `CHUNK_SIZE`.
pub const PAGE_TOKENS: usize = 32;

/// Words of one token's signs at one layer.
pub const SIGN_WORDS: usize = 8;

/// Words of one token's level bits at one layer.
pub const LEVEL_WORDS: usize = 2;

/// Words a token holds in one layer's region.
pub const GROUP_WORDS: usize = SIGN_WORDS + LEVEL_WORDS;

/// Words of one token's header: the record's first [`LEVELS_AT`] bytes.
pub const HEADER_WORDS: usize = LEVELS_AT / 8;

/// Words of a page holding `groups` before its header strip: the regions.
#[inline]
pub fn header_at(groups: GroupSet) -> usize {
    PAGE_TOKENS * GROUP_WORDS * groups.len()
}

/// Words per page holding `groups`: its regions, then the header strip.
#[inline]
pub fn page_words(groups: GroupSet) -> usize {
    header_at(groups) + PAGE_TOKENS * HEADER_WORDS
}

/// Number of pages a turn of `n_tokens` occupies (last page partial).
#[inline]
pub fn pages_for(n_tokens: usize) -> usize {
    n_tokens.div_ceil(PAGE_TOKENS)
}

/// The little-endian word at `bytes[at..at + 8]`.
fn word(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

/// Transpose the tokens `mask` keeps of a turn's records (`records`,
/// [`SIG_BYTES`] a token, token-major) into pages of `groups`, laid end to
/// end in `out` with page `p` starting at word `p * stride_words` — the slot
/// stride, so a run of address-contiguous slots is one contiguous slice of
/// it. Kept token `t` sits at place `t % PAGE_TOKENS` of page `t /
/// PAGE_TOKENS`; within a page, layer `g`'s region starts at `rank(g) ×
/// PAGE_TOKENS × GROUP_WORDS`, `rank` its place in `groups`, and the header
/// strip at [`header_at`]`(groups)`, [`HEADER_WORDS`] a slot. `out` is exactly
/// [`pages_for`]`(mask.kept()) * stride_words` words, zeroed by the caller;
/// the unused tail of the last page, and any stride beyond a page's
/// [`page_words`], stay zero (never addressed by a scan).
pub fn transpose_into(
    records: &[u8],
    mask: &KeepMask,
    groups: GroupSet,
    stride_words: usize,
    out: &mut [u64],
) {
    assert!(
        stride_words >= page_words(groups),
        "a {stride_words}-word slot cannot hold a {}-word page",
        page_words(groups)
    );
    assert_eq!(
        out.len(),
        pages_for(mask.kept()) * stride_words,
        "a page buffer of another turn"
    );
    debug_assert_eq!(
        records.len(),
        mask.len() * SIG_BYTES,
        "records of another turn"
    );
    let kept = records
        .chunks_exact(SIG_BYTES)
        .enumerate()
        .filter(|&(t, _)| mask.keeps(t))
        .map(|(_, r)| r);
    let strip = header_at(groups);
    for (t, rec) in kept.enumerate() {
        let page = (t / PAGE_TOKENS) * stride_words;
        let slot = t % PAGE_TOKENS;
        let head = page + strip + slot * HEADER_WORDS;
        for w in 0..HEADER_WORDS {
            out[head + w] = word(rec, 8 * w);
        }
        for (rank, l) in groups.iter().enumerate() {
            let region = page + rank * PAGE_TOKENS * GROUP_WORDS;
            let signs = region + slot * SIGN_WORDS;
            for w in 0..SIGN_WORDS {
                out[signs + w] = word(rec, SIGNS_AT + 64 * l + 8 * w);
            }
            let levels = region + PAGE_TOKENS * SIGN_WORDS + slot * LEVEL_WORDS;
            for w in 0..LEVEL_WORDS {
                out[levels + w] = word(rec, LEVELS_AT + 16 * l + 8 * w);
            }
        }
    }
}

/// [`transpose_into`] into a buffer of its own.
pub fn transpose_to_pages(
    records: &[u8],
    mask: &KeepMask,
    groups: GroupSet,
    stride_words: usize,
) -> Vec<u64> {
    let mut pages = vec![0u64; pages_for(mask.kept()) * stride_words];
    transpose_into(records, mask, groups, stride_words, &mut pages);
    pages
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record whose every byte names its token and offset.
    fn record(t: usize) -> Vec<u8> {
        (0..SIG_BYTES).map(|b| (t * 7 + b) as u8).collect()
    }

    fn records(n: usize) -> Vec<u8> {
        (0..n).flat_map(record).collect()
    }

    /// The word a region holds for token `t`'s layer `l` at word `w` of its
    /// signs, or of its levels.
    fn sign_word(t: usize, l: usize, w: usize) -> u64 {
        word(&record(t), SIGNS_AT + 64 * l + 8 * w)
    }
    fn level_word(t: usize, l: usize, w: usize) -> u64 {
        word(&record(t), LEVELS_AT + 16 * l + 8 * w)
    }
    fn header_word(t: usize, w: usize) -> u64 {
        word(&record(t), 8 * w)
    }

    /// **One full page: each layer's region is its 32 tokens' signs, then
    /// their levels**, layers in order, and then every token's header.
    #[test]
    fn one_full_page_region_layout() {
        let pages = transpose_to_pages(&records(32), &KeepMask::all(32), GroupSet::all(3), 1024);
        assert_eq!(pages.len(), 1024);
        for t in 0..32 {
            for w in 0..2 {
                assert_eq!(pages[960 + t * 2 + w], header_word(t, w), "header t{t}");
            }
        }
        for l in 0..3 {
            let region = l * 320;
            for t in 0..32 {
                for w in 0..8 {
                    assert_eq!(
                        pages[region + t * 8 + w],
                        sign_word(t, l, w),
                        "signs t{t} l{l}"
                    );
                }
                for w in 0..2 {
                    assert_eq!(
                        pages[region + 256 + t * 2 + w],
                        level_word(t, l, w),
                        "levels t{t} l{l}"
                    );
                }
            }
        }
    }

    /// **A page holds only its layers, packed in order**: layers 1 and 2 are
    /// a 704-word page, layer 1's region first and the header strip last;
    /// layer 2 alone is layer 2's region and the same strip.
    #[test]
    fn a_page_packs_only_its_layers() {
        let recs = records(32);
        let groups = GroupSet::default().with(1).with(2);
        assert_eq!(page_words(groups), 704);
        let pages = transpose_to_pages(&recs, &KeepMask::all(32), groups, 704);
        for t in 0..32 {
            assert_eq!(pages[t * 8], sign_word(t, 1, 0), "layer 1, token {t}");
            assert_eq!(pages[320 + t * 8], sign_word(t, 2, 0), "layer 2, token {t}");
            assert_eq!(pages[640 + t * 2], header_word(t, 0), "header, token {t}");
        }
        let one = transpose_to_pages(&recs, &KeepMask::all(32), GroupSet::default().with(2), 384);
        assert_eq!(
            one,
            pages[320..].to_vec(),
            "layer 2 alone is its region and the strip"
        );
    }

    /// **A partial last page leaves its tail zero.**
    #[test]
    fn partial_last_page_zero_tail() {
        let pages = transpose_to_pages(&records(33), &KeepMask::all(33), GroupSet::all(3), 1024);
        assert_eq!(pages.len(), 2 * 1024);
        let page1 = &pages[1024..];
        for l in 0..3 {
            assert_eq!(page1[l * 320], sign_word(32, l, 0));
            assert_eq!(page1[l * 320 + 256], level_word(32, l, 0));
            assert!(page1[l * 320 + 8..l * 320 + 256].iter().all(|&w| w == 0));
            assert!(page1[l * 320 + 258..(l + 1) * 320].iter().all(|&w| w == 0));
        }
        assert_eq!(page1[960], header_word(32, 0));
        assert_eq!(page1[961], header_word(32, 1));
        assert!(page1[962..].iter().all(|&w| w == 0));
    }

    /// **Pages sit at the slot stride**, the words between them zero.
    #[test]
    fn pages_sit_at_the_slot_stride() {
        let recs = records(64);
        let all = GroupSet::all(3);
        let wide = transpose_to_pages(&recs, &KeepMask::all(64), all, 1100);
        let narrow = transpose_to_pages(&recs, &KeepMask::all(64), all, 1024);
        assert_eq!(&wide[..1024], &narrow[..1024]);
        assert_eq!(&wide[1100..2124], &narrow[1024..]);
        assert!(wide[1024..1100].iter().all(|&w| w == 0));
    }

    /// **A mask's kept tokens are packed in order**: of 40, the even ones,
    /// kept token `k` (source `2k`) at place `k`.
    #[test]
    fn kept_tokens_pack_in_order() {
        let keep: Vec<bool> = (0..40).map(|t| t % 2 == 0).collect();
        let pages = transpose_to_pages(
            &records(40),
            &KeepMask::from_bools(&keep),
            GroupSet::all(3),
            1024,
        );
        assert_eq!(pages.len(), 1024, "20 kept tokens are one page");
        for k in 0..20 {
            assert_eq!(pages[k * 8], sign_word(2 * k, 0, 0));
            assert_eq!(pages[2 * 320 + 256 + k * 2 + 1], level_word(2 * k, 2, 1));
            assert_eq!(pages[960 + k * 2], header_word(2 * k, 0));
        }
        assert!(
            pages[20 * 8..32 * 8].iter().all(|&w| w == 0),
            "the tail is zero"
        );
    }

    #[test]
    fn page_sizing_helpers() {
        assert_eq!(header_at(GroupSet::all(3)), 960);
        assert_eq!(page_words(GroupSet::all(3)), 1024, "8 KiB: 256 B a token");
        assert_eq!(page_words(GroupSet::default().with(2)), 384);
        assert_eq!(pages_for(0), 0);
        assert_eq!(pages_for(1), 1);
        assert_eq!(pages_for(32), 1);
        assert_eq!(pages_for(33), 2);
    }
}
