//! A character's conversation makes no summaries of its old turns.

use super::without_summaries;
use crate::model::MODEL;

/// **No trigger is left that could read eight old turns again.** The model's own config has
/// them on.
#[test]
fn a_character_s_old_turns_are_never_summarized() {
    let shipped = MODEL.builder().conversation_config();
    assert!(shipped.tree.summarizes());
    assert!(!without_summaries(shipped).tree.summarizes());
}
