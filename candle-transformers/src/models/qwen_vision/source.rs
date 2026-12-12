//! Where a model's vision tower comes from: a [`PinnedPack`] built from the
//! model's pinned `mmproj` GGUF (`model_pack::pinned`), its tokenizer the text
//! model's — the one whose `<|image_pad|>`s the tower's rows stand for.
//!
//! The pack stores every projection as the KO twin the tower's matmuls read,
//! and the position table — which the tower gathers rows from — as its file's
//! F16.
//!
//! A model names its tower with a [`PinnedPack`] constant in its own file
//! (`docs/vision_models.md` §2.1), its `verbatim` [`VISION_VERBATIM`].
//!
//! [`PinnedPack`]: crate::models::model_pack::PinnedPack

use candle::quantized::Int8Mode;

use super::tower::POSITION_TABLE;

/// The int8 mode a tower's pack is built at: a tower's projections are F16,
/// whose twin is `Q8_KO` in either int8 mode, so one pack serves every card
/// with the int8 matmul.
pub const VISION_TOWER_MODE: Int8Mode = Int8Mode::Precision;

/// The tensors a tower's pack keeps as its `mmproj` has them: the position
/// table, which the tower gathers rows from, and an int8 twin is a layout only
/// the matmul reads.
pub const VISION_VERBATIM: &[&str] = &[POSITION_TABLE];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::model_pack::{PackFamily, PinnedFile, PinnedPack, PinnedTokenizer};

    const TEST_TOWER: PinnedPack = PinnedPack {
        name: "test-tower",
        checkpoint: PinnedFile {
            repo: "org/model-GGUF",
            rev: "0123456789abcdef0123456789abcdef01234567",
            file: ("mmproj-F16.gguf", 1, "00"),
        },
        tokenizer: PinnedTokenizer::Json {
            repo: "org/model",
            rev: "fedcba9876543210fedcba9876543210fedcba98",
            file: "tokenizer.json",
        },
        verbatim: VISION_VERBATIM,
    };

    /// A tower's pack is named for its `mmproj` and mode, records the text
    /// model's tokenizer, and keeps the position table out of its twins.
    #[test]
    fn a_towers_pack_is_named_for_its_mmproj() {
        let r = TEST_TOWER.request(VISION_TOWER_MODE);
        assert_eq!(
            r.file_name(VISION_TOWER_MODE, None),
            "mmproj-F16.precision.pack.gguf"
        );
        assert_eq!(r.family, PackFamily::Twinned(&["v.position_embd.weight"]));
        assert_eq!(
            (r.tokenizer_repo.as_str(), r.tokenizer_rev.as_str()),
            ("org/model", "fedcba9876543210fedcba9876543210fedcba98")
        );
    }
}
