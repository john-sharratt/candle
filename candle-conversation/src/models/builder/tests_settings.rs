//! Tests for how the thinking and selection-budget settings combine.
//!
//! Only an explicit `false` suppresses thinking, so a tenant that sets nothing
//! leaves a shared engine's `true` in place. A selection budget is refused for a
//! model that does not select, before the checkpoint is opened. Every model is built
//! with the default stratified selection unless the caller replaces it whole.

#[cfg(test)]
pub(super) mod thinking_tests {
    use crate::models::Model;

    /// **The core's `thinking(true)` leaves a tenant that asked for nothing
    /// exactly where it was.** A shared core turns thinking on when any tenant
    /// does (`CoreRequests::merge`), so npcd — which sets nothing — runs under
    /// zend's `true`. That is only safe because the switch does one thing:
    /// `false` suppresses thinking for every turn; `true` and unset both leave
    /// each turn's own think mode to decide.
    #[test]
    fn only_an_explicit_false_suppresses_thinking() {
        let unset = Model::Qwen35_0_8B_Q8.builder();
        assert!(!unset.should_suppress_thinking());
        assert!(!unset.thinking(true).should_suppress_thinking());
        assert!(Model::Qwen35_0_8B_Q8
            .builder()
            .thinking(false)
            .should_suppress_thinking());
    }
}

#[cfg(test)]
pub(super) mod selection_budget_tests {
    use candle::Device;

    use crate::models::identity::WeightFiles;
    use crate::models::Model;

    /// **A selection budget is refused where nothing selects.** Accepted, it
    /// would load a model that ignores it and report a dense control that was
    /// never run. The refusal comes before the checkpoint is opened, so the path
    /// is never read.
    #[test]
    fn a_selection_budget_is_refused_for_a_model_without_qsa() {
        let err = Model::Qwen35_0_8B_Q8
            .builder()
            .qsa_selection_budget(Some(1 << 20))
            .load_model(&WeightFiles::single("never-read.gguf"), &Device::Cpu, None)
            .err()
            .expect("a model whose attention does not select must refuse a budget");
        assert_eq!(
            err.to_string(),
            "Qwen35Dense has no QSA selection, so a selection budget of 1048576 position(s) \
             would change nothing"
        );
    }

    /// **A draft head is refused where nothing drafts from one.** Accepted, it
    /// would be folded into the pack and never run. Like the budget, the
    /// refusal comes before the checkpoint is opened.
    #[test]
    fn a_draft_head_is_refused_for_a_model_that_drafts_from_none() {
        let mut spec = Model::Qwen3_30B_A3B_Q4.preset_spec();
        spec.draft_head = Some(("org/m".into(), "rev".into(), "mtp.gguf".into()));
        let err = Model::Custom(spec)
            .builder()
            .load_model(&WeightFiles::single("never-read.gguf"), &Device::Cpu, None)
            .err()
            .expect("a model that drafts from no head must refuse one");
        assert_eq!(
            err.to_string(),
            "Qwen3Moe drafts from no head, and this spec names org/m/mtp.gguf as one"
        );
    }

    /// **A prepared artifact takes neither a borrowed tensor nor a draft head.**
    /// Resolution reads it whole, so either would be ignored and the artifact's
    /// own served under this spec's name. Refused before anything is read.
    #[test]
    fn a_prepared_artifact_refuses_overrides_and_a_draft_head() {
        let refused = |spec| {
            Model::Custom(spec)
                .builder()
                .load_model(&WeightFiles::single("never-read.gguf"), &Device::Cpu, None)
                .err()
                .expect("a prepared artifact must refuse what it cannot read")
                .to_string()
        };
        let mut headed = Model::Qwen38_FlashNext.preset_spec();
        headed.draft_head = Some(("org/m".into(), "rev".into(), "mtp.gguf".into()));
        assert_eq!(
            refused(headed),
            "Qwen4Exp is read from a prepared artifact, which takes no tensor from another \
             checkpoint and no draft head, and this spec names 0 tensor(s) and a head"
        );
        let mut grafted = Model::Qwen38_FlashNext.preset_spec();
        grafted.tensor_overrides = Model::Qwen4_35B_A3B_StyleTune
            .preset_spec()
            .tensor_overrides;
        assert_eq!(
            refused(grafted),
            "Qwen4Exp is read from a prepared artifact, which takes no tensor from another \
             checkpoint and no draft head, and this spec names 1 tensor(s) and no head"
        );
    }

    /// **Every model is built with the stratified selection unless told
    /// otherwise** — the setting is the engine's, not one architecture's, and a
    /// caller replaces it whole.
    #[test]
    fn every_model_builds_with_the_default_strata_unless_told_otherwise() {
        use candle_transformers::models::selection_strata::{Recent, StrataTokens};
        for model in [Model::Qwen35_0_8B_Q8, Model::Qwen3_30B_A3B_Q4] {
            assert_eq!(
                model.builder().qsa_strata,
                StrataTokens {
                    window: 262_144,
                    recent: 8192,
                    mode: Recent::Candidate,
                    pinned: 0,
                }
            );
        }
        let whole = Model::Qwen35_0_8B_Q8
            .builder()
            .qsa_strata(StrataTokens::WHOLE);
        assert_eq!(whole.qsa_strata, StrataTokens::WHOLE);
    }
}
