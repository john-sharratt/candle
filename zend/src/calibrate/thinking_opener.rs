//! A calibration question's thinking turn opens inside its reasoning block.
//!
//! Each question is decoded to the spec's short `think` budget, so the block is
//! cut before the stencil closes it, and the question's thinking is read off
//! the reply by its opening tag ([`super::thinking::thinking_of`]). A tokenizer
//! that flags `<think>` special — Qwen4-35B's, unlike Qwen3.8-Flash-Next's —
//! keeps a sampled tag out of the reply's text, as it is meant to: a tag pasted
//! or quoted in a document must not read as one the model wrote. The question's
//! turn therefore writes the tag itself, as Qwen4's own chat template does
//! (`<|im_start|>assistant\n<think>`): the tag is the turn's prefill, which the
//! reply keeps as written markup, and the turn begins inside the tree the
//! trigger would have started ([`TurnOptions::turn_grammar`]), so the block is
//! steered and budgeted exactly as a sampled `<think>` would be. The trigger
//! is spent with it, so a `<think>` the reasoning quotes starts nothing.
//!
//! [`TurnOptions::turn_grammar`]: candle_conversation::TurnOptions

use std::sync::Arc;

use candle_conversation::stencil::{TokenId, TriggerRegistry, TurnGrammar};

/// The tag the opener writes.
pub const THINK_OPEN: &str = "<think>";

/// How a question's thinking turn opens: the tag it writes, the think tree it
/// begins inside, and the triggers left once that tree has fired.
pub struct ThinkingOpener {
    pub prefill: String,
    pub grammar: TurnGrammar,
    pub triggers: Arc<TriggerRegistry>,
}

impl ThinkingOpener {
    /// The opener for a turn under `triggers`, `think` being the `<think>`
    /// token's id. `None` when `<think>` starts no tree there — a dial with no
    /// reasoning to steer — and the turn decodes as `triggers` has it.
    pub fn of(triggers: &Arc<TriggerRegistry>, think: TokenId) -> Option<Self> {
        let tree = Arc::clone(triggers.tree_for(think)?);
        Some(ThinkingOpener {
            prefill: THINK_OPEN.to_string(),
            grammar: TurnGrammar::of(tree),
            triggers: Arc::new(
                triggers
                    .after_firing(think)
                    .unwrap_or_else(|| TriggerRegistry::clone(triggers)),
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use candle_conversation::stencil::{
        compile, compile_think_tree, StencilTree, TestVocab, ThinkMode, ThinkSteerEnvelope, Vocab,
    };

    use super::*;

    const OPEN: TokenId = 248068;
    const CLOSE: TokenId = 248069;

    fn think_tree() -> Arc<StencilTree> {
        let vocab = TestVocab::new()
            .with_special("<think>", OPEN)
            .with_special("</think>", CLOSE);
        let env = ThinkSteerEnvelope {
            think_open: OPEN,
            think_close: CLOSE,
            eos: vocab.eos(),
            after_close: "",
        };
        Arc::new(compile(&compile_think_tree(ThinkMode::Balanced, &env), &vocab).unwrap())
    }

    /// **A question's turn writes the tag, begins in the tree `<think>`
    /// starts, and leaves no `<think>` trigger behind.**
    #[test]
    fn the_turn_opens_inside_the_think_tree() {
        let tree = think_tree();
        let triggers = Arc::new(TriggerRegistry::new().with_once_trigger(OPEN, Arc::clone(&tree)));
        let opener = ThinkingOpener::of(&triggers, OPEN).expect("<think> starts a tree");
        assert_eq!(opener.prefill, "<think>");
        assert!(Arc::ptr_eq(&opener.grammar.tree, &tree));
        assert!(!opener.triggers.is_trigger(OPEN));
    }

    /// **A registry where `<think>` starts nothing opens nothing.**
    #[test]
    fn no_think_tree_opens_nothing() {
        let triggers = Arc::new(TriggerRegistry::new());
        assert!(ThinkingOpener::of(&triggers, OPEN).is_none());
    }
}
