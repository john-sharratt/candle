//! Qwen4-35B-A3B (sparse-attention MoE) model presets — the NPC cast's model.
//!
//! Qwen's first open-weight Qwen4 (released 2026-12-03, Apache 2.0): 35 B total,
//! ~3 B active, 40 layers at 3:1 (30 gated-DeltaNet, 10 full-attention QSA),
//! every layer MoE with 256 routed experts top-8 plus a shared expert,
//! hyper-connections in place of layer norms. It is **not** a new architecture —
//! its GGUF declares `general.architecture = "qwen4exp"` and loads through the
//! same [`ModelArch::Qwen4Exp`] engine as Qwen3.8-Flash-Next, at a smaller
//! geometry (40 layers vs 48, hidden 2048 vs 2560, PLE 128-wide vs 160-wide).
//! `docs/qwen4_35b_a3b.md` is authoritative for this work.
//!
//! # Packed from the published files, not prepared
//!
//! Unlike Flash-Next — whose engine GGUF is assembled locally with the experts
//! imported to `Q4_KO` — these are published Q8_0 GGUFs, built once into a
//! routed pack (`model_pack::routed_build`): the experts written in the KO
//! formats the card takes (`expert_twins::qwen4_35b_expert_twins`), every other
//! tensor carried over as stored, the draft head folded in. A substrate knows
//! them by the Q4_K_M files it was first written under
//! (`super::identity`'s conversions), so it opens at either width. The pack is the only file the engine reads afterwards;
//! the downloads are released once it is built. So
//! [`ModelSpec::prepared_from_source`] is `false` and the coordinates below name
//! files the hub actually publishes, revision-pinned.
//!
//! # The two models
//!
//! Both are the same ggml-org conversion (arch `qwen4exp`), so tensor layout,
//! PLE format and sidecars are identical. StyleTune *is* the uncensored base
//! with only `output.weight` (the LM head) retrained for prose — so it reuses
//! the base GGUF as its trunk and swaps the head in through
//! [`ModelSpec::tensor_overrides`], exactly as `npcd`'s Qwen3.6 hybrid grafts
//! StyleTune's head onto AntiLoop's trunk.
//!
//! # The draft head
//!
//! The base's repo publishes the release's NextN / MTP head as its own file
//! ([`QWEN4_35B_MTP`]), which both presets name as [`ModelSpec::draft_head`]:
//! the pack folds it in as the block past the trunk, so the engine speculates
//! through it exactly as it does through Flash-Next's prepared head.

use super::{ModelArch, ModelSpec, RopePreset, TensorOverrideSpec};
use crate::config::SamplingConfig;
use crate::models::DialectType;
use candle_transformers::models::model_pack::pinned::{PinnedFile, PinnedPack, PinnedTokenizer};
use candle_transformers::models::qwen_vision::VISION_VERBATIM;

const PROMPT: &str = "You are a helpful, accurate, and concise assistant.";

/// The uncensored base GGUF — an abliteration of stock Qwen4-35B-A3B. The trunk
/// of both presets, revision-pinned to the `-GGUF` repo's commit.
///
/// `(repo, rev, filename, bytes)`. Serving and any gate read this one constant,
/// so the daemon loads the bytes a gate measured.
pub const QWEN4_35B_A3B_UNCENSORED: (&str, &str, &str, u64) = (
    "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
    "81a0b3d826fcfb27cdc3a04ee91df94218a451d7",
    "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
    59_402_710_592,
);

/// The release's NextN / MTP draft head, as the uncensored base's own repo
/// publishes it at the pinned commit: one block (`blk.40`, a full-attention
/// block with its own 256 experts and indexer) stored like the trunk, at Q8_0,
/// beside copies of the trunk's embedding and LM head,
/// declaring `block_count 41`, `nextn_predict_layers 1`. The pack folds it in as
/// the block past the trunk (`model_pack::draft_head`), and its experts join the
/// trunk's grid at the trunk's slot geometry. `(repo, rev, filename)`.
pub const QWEN4_35B_MTP: (&str, &str, &str) = (
    QWEN4_35B_A3B_UNCENSORED.0,
    QWEN4_35B_A3B_UNCENSORED.1,
    "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
);

/// StyleTune's conversion, for its retrained `output.weight` head alone (the one
/// tensor that differs from the base). mradermacher's static Q8_0, pinned.
pub const QWEN4_35B_A3B_STYLETUNE: (&str, &str, &str) = (
    "mradermacher/Qwen4-35B-A3B-StyleTune-GGUF",
    "a89643225e47a77d13295aa3eb3ef0e1728c0cc3",
    "Qwen4-35B-A3B-StyleTune.Q8_0.gguf",
);

/// The GGUF tensor name of the LM head StyleTune retrains, and the only tensor a
/// StyleTune load reads from its own conversion.
pub const HEAD_TENSOR: &str = "output.weight";

/// The Qwen4-35B tokenizer. StyleTune retrains only the head, so base and
/// StyleTune share the released model's tokenizer; it is pinned to Gryphe's
/// upstream checkpoint, the full-precision release both GGUF conversions descend
/// from.
pub const TOKENIZER_REPO: &str = "Gryphe/Qwen4-35B-A3B-StyleTune";
pub const TOKENIZER_REV: &str = "3a8bbf9ab33349abb81b5717acd159d41557d23c";
/// Qwen4's native tokenizer is tiktoken (`tiktoken.model`, the Qwen3.5 BPE
/// vocabulary) behind a Python chat encoder, so the release keeps no
/// `tokenizer.json` at its root. Its `tokenizer-compat/` directory is the
/// vendor's `tokenizers` form of the same vocabulary, which is what this
/// engine reads. Per the release's `README-tokenizer.md`, it renders the same
/// strings, and the case it names where the token ids differ is
/// control-token-like text inside content (`<think>` typed in a user message is
/// ` <`,`think`,`>` natively and ` `,`<th`,`ink`,`>` here). Its vocabulary is
/// the checkpoint's own token table, id for id (`qwen4exp::tests_gate`).
pub const TOKENIZER_FILE: &str = "tokenizer-compat/tokenizer.json";

/// The release's vision tower (`docs/qwen4_35b_a3b.md` §4): the BF16 `mmproj` the
/// uncensored base's own GGUF repo publishes at the pinned commit — an
/// unmodified Qwen3-VL ViT (27 layers, hidden 1152, patch 16, merge 2) whose
/// merger writes the trunk's 2048-wide rows for the tokenizer's `<|image_pad|>`s.
pub const QWEN4_35B_VISION: PinnedPack = PinnedPack {
    name: "qwen4-35b-a3b",
    checkpoint: PinnedFile {
        repo: QWEN4_35B_A3B_UNCENSORED.0,
        rev: QWEN4_35B_A3B_UNCENSORED.1,
        file: (
            "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
            902_822_528,
            "b655d0bee61dd8c7832840d775fc184bf264d606412f1bf19967b5fd2416fead",
        ),
    },
    tokenizer: PinnedTokenizer::Json {
        repo: TOKENIZER_REPO,
        rev: TOKENIZER_REV,
        file: TOKENIZER_FILE,
    },
    verbatim: VISION_VERBATIM,
};

/// Qwen4-35B-A3B Uncensored — the base, packed from its published GGUF.
///
/// Resident footprint is the dense block plus the streaming expert working set,
/// the same shape that runs a 35B-A3B sub-24 GB through the three-tier expert
/// cache; a third of the 59 GB file is the PLE table, read through host RAM and
/// never on the card.
pub(super) fn qwen4_35b_a3b_uncensored() -> ModelSpec {
    // The lineage dialect, as Flash-Next and the Qwen3.6 hybrid use: ChatML's
    // turn markers, with thinking suppressed by an already-closed think block
    // rather than a `/no_think` soft switch the template does not carry.
    let chat_format = DialectType::Qwen35;
    let (repo, rev, file, bytes) = QWEN4_35B_A3B_UNCENSORED;
    let (mtp_repo, mtp_rev, mtp_file) = QWEN4_35B_MTP;
    ModelSpec {
        arch: ModelArch::Qwen4Exp,
        loras: Vec::new(),
        dialect: chat_format.dialect(),
        chat_format,
        model_repo: repo.into(),
        model_filename: file.into(),
        prepared_from_source: false,
        model_bytes: bytes,
        model_rev: rev.into(),
        gate_donor: None,
        tensor_overrides: Vec::new(),
        draft_head: Some((mtp_repo.into(), mtp_rev.into(), mtp_file.into())),
        tokenizer_repo: TOKENIZER_REPO.into(),
        tokenizer_rev: TOKENIZER_REV.into(),
        tokenizer_file: TOKENIZER_FILE.into(),
        default_system_prompt: PROMPT.into(),
        // The release's native context, `qwen4exp.context_length` in its GGUF
        // (`docs/qwen4_35b_a3b.md`, Geometry). The Qwen4Exp arm takes its RoPE
        // schedule from that metadata (`qwen4exp::rope`) and ignores this field
        // (`load_arch` takes `let _ = max_seq`); it is stated for the readers
        // that ask a spec its context.
        max_seq_len: 1_048_576,
        rope: RopePreset::Lineage,
        default_sampling: SamplingConfig::for_gguf_architecture("qwen2moe"),
        supports_thinking: true,
        non_thinking_sampling: SamplingConfig::non_thinking_for_gguf_architecture("qwen2moe"),
        vision: Some(&QWEN4_35B_VISION),
    }
}

/// Qwen4-35B-A3B StyleTune — the uncensored base's trunk under StyleTune's prose
/// head.
///
/// Every tensor is the uncensored base's except `output.weight`, which is read
/// from StyleTune's own GGUF through [`ModelSpec::tensor_overrides`] — the same
/// head-graft `npcd`'s Qwen3.6 hybrid uses, which also gives StyleTune the
/// base's sidecars (its own conversion carries
/// no MTP). The head has the trunk's shape, which is all a tensor override
/// requires; the pack build takes it in its own stored format.
pub(super) fn qwen4_35b_a3b_styletune() -> ModelSpec {
    let (head_repo, head_rev, head_file) = QWEN4_35B_A3B_STYLETUNE;
    ModelSpec {
        tensor_overrides: vec![TensorOverrideSpec {
            tensor: HEAD_TENSOR.into(),
            repo: head_repo.into(),
            revision: head_rev.into(),
            filename: head_file.into(),
        }],
        ..qwen4_35b_a3b_uncensored()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Both presets are the gate's pinned checkpoints, and nothing else** —
    /// serving reads the same constants a gate measures, so the daemon loads the
    /// bytes that were tuned.
    #[test]
    fn the_presets_are_the_pinned_checkpoints() {
        let base = qwen4_35b_a3b_uncensored();
        let (repo, rev, file, bytes) = QWEN4_35B_A3B_UNCENSORED;
        assert!(matches!(base.arch, ModelArch::Qwen4Exp), "{:?}", base.arch);
        assert!(
            !base.prepared_from_source,
            "the base is packed from the published GGUF, not prepared"
        );
        assert_eq!(
            (
                base.model_repo.as_str(),
                base.model_rev.as_str(),
                base.model_filename.as_str(),
                base.model_bytes
            ),
            (repo, rev, file, bytes)
        );
        assert!(
            base.tensor_overrides.is_empty(),
            "the base takes no tensor from another checkpoint"
        );
        assert_eq!(
            base.draft_head,
            Some((
                "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF".into(),
                "81a0b3d826fcfb27cdc3a04ee91df94218a451d7".into(),
                "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf".into()
            )),
            "the trunk's own repo publishes its draft head, at the trunk's commit"
        );

        assert_eq!(base.max_seq_len, 1_048_576, "the release's native context");

        let style = qwen4_35b_a3b_styletune();
        assert_eq!(style.max_seq_len, base.max_seq_len);
        // StyleTune is the base trunk: same repo/rev/file, and the same head.
        assert_eq!(style.model_repo, base.model_repo);
        assert_eq!(style.model_rev, base.model_rev);
        assert_eq!(style.model_filename, base.model_filename);
        assert_eq!(style.draft_head, base.draft_head);
        // …with only the head swapped in from StyleTune's own conversion.
        let (hr, hv, hf) = QWEN4_35B_A3B_STYLETUNE;
        assert_eq!(
            style.tensor_overrides,
            vec![TensorOverrideSpec {
                tensor: "output.weight".into(),
                repo: hr.into(),
                revision: hv.into(),
                filename: hf.into(),
            }],
            "the head, and only the head, is StyleTune's"
        );
    }

    /// **Every coordinate is revision-pinned.** A repo and filename alone name a
    /// moving target; an upstream re-upload has silently invalidated a tuning on
    /// this lineage before. Empty revisions are a gap on a published preset.
    #[test]
    fn every_coordinate_is_pinned() {
        let style = qwen4_35b_a3b_styletune();
        for pin in [
            &style.model_rev,
            &style.tokenizer_rev,
            &style.tensor_overrides[0].revision,
        ] {
            assert!(!pin.is_empty(), "a published preset pins every revision");
        }
        assert_eq!(QWEN4_35B_VISION.checkpoint.rev, QWEN4_35B_A3B_UNCENSORED.1);
        assert_eq!(QWEN4_35B_MTP.1, QWEN4_35B_A3B_UNCENSORED.1);
    }

    /// **The tokenizer is read from the file the release publishes.** The
    /// pinned revision has no root `tokenizer.json` — only tiktoken's native
    /// form and its `tokenizer-compat/` conversion — so the text model and the
    /// vision tower both name the compat file at that revision.
    #[test]
    fn the_tokenizer_is_the_releases_compat_file() {
        let base = qwen4_35b_a3b_uncensored();
        assert_eq!(
            (
                base.tokenizer_repo.as_str(),
                base.tokenizer_rev.as_str(),
                base.tokenizer_file.as_str()
            ),
            (
                "Gryphe/Qwen4-35B-A3B-StyleTune",
                "3a8bbf9ab33349abb81b5717acd159d41557d23c",
                "tokenizer-compat/tokenizer.json"
            )
        );
        assert_eq!(
            qwen4_35b_a3b_styletune().tokenizer_file,
            base.tokenizer_file
        );
        assert_eq!(QWEN4_35B_VISION.tokenizer.file(), TOKENIZER_FILE);
        assert_eq!(
            QWEN4_35B_VISION.tokenizer.source(),
            (TOKENIZER_REPO, TOKENIZER_REV)
        );
    }
}
