//! Qwen3 model family — 8B and 14B variants across multiple quantisations.
//!
//! All variants use [`ChatML`](super::ChatFormat::ChatML) format,
//! `<|im_end|>` as the EOS token, and sampling defaults from
//! [`SamplingConfig::for_gguf_architecture`].

use super::{ModelArch, ModelSpec, RopePreset};
use crate::{config::SamplingConfig, models::DialectType};
use candle_transformers::models::model_pack::TOKENIZER_FILE;

const PROMPT: &str = "You are a helpful, accurate, and concise assistant.";

// ────────────────────────────────────────────────────────────────────────────
// Qwen3-8B
// ────────────────────────────────────────────────────────────────────────────

/// Qwen3-8B Q4_K_M — strong general-purpose 8B model (~5 GB VRAM).
pub(super) fn qwen3_8b_q4() -> ModelSpec {
    let chat_format = DialectType::ChatML;
    ModelSpec {
        arch: ModelArch::Qwen3,
        loras: Vec::new(),
        dialect: chat_format.dialect(),
        chat_format,
        model_repo: "unsloth/Qwen3-8B-GGUF".into(),
        model_filename: "Qwen3-8B-Q4_K_M.gguf".into(),
        prepared_from_source: false,
        model_bytes: 5_027_784_512,
        // Unpinned: no verified commit has been recorded for this conversion. See
        // `ModelSpec::model_rev` — an empty revision resolves `main`, which moves.
        model_rev: String::new(),
        gate_donor: None,
        tensor_overrides: Vec::new(),
        draft_head: None,
        tokenizer_repo: "Qwen/Qwen3-8B".into(),
        // Unpinned: no revision has been verified against this checkpoint's
        // `tokenizer.ggml.tokens`. The load-time check against that table is
        // what guards this pairing until one is.
        tokenizer_rev: String::new(),
        tokenizer_file: TOKENIZER_FILE.into(),
        default_system_prompt: PROMPT.into(),
        max_seq_len: 8192,
        rope: RopePreset::qwen3(),
        default_sampling: SamplingConfig::for_gguf_architecture("qwen3"),
        supports_thinking: true,
        non_thinking_sampling: SamplingConfig::non_thinking_for_gguf_architecture("qwen3"),
        vision: None,
    }
}

/// Qwen3-8B Q6_K — higher-quality 8B quantisation (~7 GB VRAM).
pub(super) fn qwen3_8b_q6() -> ModelSpec {
    let chat_format = DialectType::ChatML;
    ModelSpec {
        arch: ModelArch::Qwen3,
        loras: Vec::new(),
        dialect: chat_format.dialect(),
        chat_format,
        model_repo: "unsloth/Qwen3-8B-GGUF".into(),
        model_filename: "Qwen3-8B-Q6_K.gguf".into(),
        prepared_from_source: false,
        model_bytes: 6_725_900_096,
        // Unpinned: no verified commit has been recorded for this conversion. See
        // `ModelSpec::model_rev` — an empty revision resolves `main`, which moves.
        model_rev: String::new(),
        gate_donor: None,
        tensor_overrides: Vec::new(),
        draft_head: None,
        tokenizer_repo: "Qwen/Qwen3-8B".into(),
        // Unpinned: no revision has been verified against this checkpoint's
        // `tokenizer.ggml.tokens`. The load-time check against that table is
        // what guards this pairing until one is.
        tokenizer_rev: String::new(),
        tokenizer_file: TOKENIZER_FILE.into(),
        default_system_prompt: PROMPT.into(),
        max_seq_len: 8192,
        rope: RopePreset::qwen3(),
        default_sampling: SamplingConfig::for_gguf_architecture("qwen3"),
        supports_thinking: true,
        non_thinking_sampling: SamplingConfig::non_thinking_for_gguf_architecture("qwen3"),
        vision: None,
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Qwen3-14B
// ────────────────────────────────────────────────────────────────────────────

/// Qwen3-14B Q4_K_M — strong 14B model (~8 GB VRAM).
pub(super) fn qwen3_14b_q4() -> ModelSpec {
    let chat_format = DialectType::ChatML;
    ModelSpec {
        arch: ModelArch::Qwen3,
        loras: Vec::new(),
        dialect: chat_format.dialect(),
        chat_format,
        model_repo: "unsloth/Qwen3-14B-GGUF".into(),
        model_filename: "Qwen3-14B-Q4_K_M.gguf".into(),
        prepared_from_source: false,
        model_bytes: 9_001_753_984,
        // Unpinned: no verified commit has been recorded for this conversion. See
        // `ModelSpec::model_rev` — an empty revision resolves `main`, which moves.
        model_rev: String::new(),
        gate_donor: None,
        tensor_overrides: Vec::new(),
        draft_head: None,
        tokenizer_repo: "Qwen/Qwen3-14B".into(),
        tokenizer_rev: String::new(),
        tokenizer_file: TOKENIZER_FILE.into(),
        default_system_prompt: PROMPT.into(),
        max_seq_len: 8192,
        rope: RopePreset::qwen3(),
        default_sampling: SamplingConfig::for_gguf_architecture("qwen3"),
        supports_thinking: true,
        non_thinking_sampling: SamplingConfig::non_thinking_for_gguf_architecture("qwen3"),
        vision: None,
    }
}

/// Qwen3-14B Q5_K_M — balanced quality/size (~10 GB VRAM).
pub(super) fn qwen3_14b_q5() -> ModelSpec {
    let chat_format = DialectType::ChatML;
    ModelSpec {
        arch: ModelArch::Qwen3,
        loras: Vec::new(),
        dialect: chat_format.dialect(),
        chat_format,
        model_repo: "unsloth/Qwen3-14B-GGUF".into(),
        model_filename: "Qwen3-14B-Q5_K_M.gguf".into(),
        prepared_from_source: false,
        model_bytes: 10_514_570_624,
        // Unpinned: no verified commit has been recorded for this conversion. See
        // `ModelSpec::model_rev` — an empty revision resolves `main`, which moves.
        model_rev: String::new(),
        gate_donor: None,
        tensor_overrides: Vec::new(),
        draft_head: None,
        tokenizer_repo: "Qwen/Qwen3-14B".into(),
        tokenizer_rev: String::new(),
        tokenizer_file: TOKENIZER_FILE.into(),
        default_system_prompt: PROMPT.into(),
        max_seq_len: 8192,
        rope: RopePreset::qwen3(),
        default_sampling: SamplingConfig::for_gguf_architecture("qwen3"),
        supports_thinking: true,
        non_thinking_sampling: SamplingConfig::non_thinking_for_gguf_architecture("qwen3"),
        vision: None,
    }
}

/// Qwen3-14B Q6_K — near-FP16 quality (~12 GB VRAM).
pub(super) fn qwen3_14b_q6() -> ModelSpec {
    let chat_format = DialectType::ChatML;
    ModelSpec {
        arch: ModelArch::Qwen3,
        loras: Vec::new(),
        dialect: chat_format.dialect(),
        chat_format,
        model_repo: "unsloth/Qwen3-14B-GGUF".into(),
        model_filename: "Qwen3-14B-Q6_K.gguf".into(),
        prepared_from_source: false,
        model_bytes: 12_121_938_304,
        // Unpinned: no verified commit has been recorded for this conversion. See
        // `ModelSpec::model_rev` — an empty revision resolves `main`, which moves.
        model_rev: String::new(),
        gate_donor: None,
        tensor_overrides: Vec::new(),
        draft_head: None,
        tokenizer_repo: "Qwen/Qwen3-14B".into(),
        tokenizer_rev: String::new(),
        tokenizer_file: TOKENIZER_FILE.into(),
        default_system_prompt: PROMPT.into(),
        max_seq_len: 8192,
        rope: RopePreset::qwen3(),
        default_sampling: SamplingConfig::for_gguf_architecture("qwen3"),
        supports_thinking: true,
        non_thinking_sampling: SamplingConfig::non_thinking_for_gguf_architecture("qwen3"),
        vision: None,
    }
}
