//! The model zend runs.
//!
//! zend names its own model (`docs/parasite_model.md` §4). Its substrate is
//! bound to its trunk (`docs/shared_model_host.md` §4): another head on it —
//! StyleTune's, which it ran before — keeps the substrate, and any other model
//! starts zend on a new one.

use candle_conversation::models::Model;

/// The model zend runs: Qwen4-35B-A3B Uncensored, npcd's own
/// (`npcd::model::MODEL`). In one motherd the two tenants share the one loaded
/// model.
pub const MODEL: Model = Model::Qwen4_35B_A3B_Uncensored;

#[cfg(test)]
mod tests {
    use super::*;

    use candle_conversation::models::{DialectType, ModelArch};

    /// zend runs Qwen4-35B-A3B, speaks the Qwen3.5 dialect its prompts are
    /// written in, declares the release's native 1,048,576-token context, and
    /// names it by its preset.
    #[test]
    fn zend_runs_qwen4_35b() {
        let spec = MODEL.spec();
        assert!(matches!(spec.arch, ModelArch::Qwen4Exp));
        assert!(matches!(spec.chat_format, DialectType::Qwen35));
        assert_eq!(spec.max_seq_len, 1_048_576);
        assert_eq!(
            MODEL.override_key().as_deref(),
            Some("Qwen4_35B_A3B_Uncensored")
        );
    }
}
