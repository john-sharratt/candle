//! Stencil tree — schema-guided constrained decoding.
//!
//! A *stencil tree* is a compiled grammar that alternates fixed **static** runs
//! (prefilled atomically — guaranteed-correct speculative decoding), **branch**
//! choice points (the sampler masked to a token frontier), and **free-text**
//! spans (the model decodes a value, watched by an escape- and nesting-aware
//! terminator) until a terminal.  Its primary use is forcing a tool call to a
//! catalog's exact names and JSON schema.
//!
//! This module is **standalone**: it builds, walks, and validates trees and
//! masks logits, but does not touch the scheduler or sampler.  The design is in
//! `docs/stencil_tree.md`.
//!
//! # Construction
//!
//! Three front-ends all produce a string-space [`TreeSpec`] that the single
//! [`compile`] backend tokenizes, folds, fuses, and verifies:
//!
//! - [`StencilTreeBuilder`] — programmatic.
//! - [`compile_tool_call_tree`] — from a JSON tool catalog.
//! - [`TreeSpec::from_yaml`] — a declarative YAML node spec.
//!
//! # Walking
//!
//! [`StencilSession`] walks a compiled [`StencilTree`]: [`next_action`] says what
//! to do (prefill / masked decode / free decode / exit) and [`observe`] consumes
//! a decoded token.  [`simulate`] drives a session with no model for testing.
//!
//! [`next_action`]: StencilSession::next_action
//! [`observe`]: StencilSession::observe

mod answer_steps;
mod blank;
mod builder;
mod call_so_far;
mod compile;
mod driver;
pub mod element_close;
mod encode_cache;
mod error;
mod field_order;
mod first_call;
mod function_block;
mod go_again;
mod held_arms;
mod held_values;
mod json_lexer;
mod mask;
mod named_arm;
mod never_twice;
mod opening_call;
mod session;
mod sim;
mod spec;
mod terminator;
mod think;
mod tool_call;
mod tree;
mod trie;
mod trigger;
mod turn_grammar;
mod value_rule;
mod value_set;
mod vocab;
mod yaml;

#[cfg(test)]
mod edge_tests;
#[cfg(test)]
mod held_tests;
#[cfg(test)]
mod held_values_tests;
#[cfg(test)]
mod invoke_body_tests;
#[cfg(test)]
mod shaped_params_tests;
#[cfg(test)]
mod spill_tests;
#[cfg(test)]
mod sub_stencil_tests;
#[cfg(test)]
mod tests;

pub use answer_steps::{compile_steps_tail, OUTCOMES, STEPS_TREE_LABEL};
pub use builder::StencilTreeBuilder;
pub use compile::compile;
pub use driver::{Healed, PathStats, StencilDriver, StepMask};
pub use error::{BuildError, WalkError};
pub use first_call::FirstCall;
pub use function_block::function_blocks_to_json;
pub use go_again::{GoAgain, Nudge};
pub use held_arms::{held_branches, held_branches_first, HeldBranches};
pub use held_values::{FieldHold, HeldRules, HeldValues, ValueHolds};
pub use mask::{ban, boost, AllowedSet};
pub use named_arm::{arm_name, named_arm};
pub use never_twice::NeverTwice;
pub use opening_call::OpeningCall;
pub use session::{Observe, StencilAction, StencilSession};
pub use sim::{lowest_arm_policy, simulate, Oracle, SimError, SimRun};
pub use spec::{LabeledNode, LabeledTree, NodeSpec, SpecId, TreeSpec};
pub use terminator::{Blank, Feed, Terminator, TerminatorState};
pub use think::{compile_think_tree, ThinkMode, ThinkSteerEnvelope};
pub use tool_call::{
    compile_action_loop, compile_action_loop_with_body, compile_invoke_body_tree,
    compile_json_answer, compile_tool_call_loop, compile_tool_call_tree, parse_tools, Param,
    ParamType, Pick, ToolCallEnvelope, ToolSpec, INVOKE_BODY_TREE_LABEL, JSON_ANSWER_TREE_LABEL,
    MAX_TOOL_CALLS_PER_TURN, TOOL_CALL_TREE_LABEL,
};
pub use turn_grammar::TurnGrammar;
pub use value_rule::ValueRule;
// `ToolCallEnvelope::style` is public, so a consumer has to be able to name its
// type to match on it — and `npcd` does, to describe the call format in a
// character's prompt. Re-exported here rather than making every such caller
// depend on `candle-transformers` for one enum.
pub use candle_transformers::models::dialect::CallStyle;
pub use tree::{
    FreeTextLimits, FreeTextSpan, NodeId, StencilNode, StencilTree, TreeMarks,
    MAX_STRING_VALUE_TOKENS,
};
pub use trie::{Spill, SpillId, Step, TokenTrie, TrieNodeId};
pub use trigger::TriggerRegistry;
pub use vocab::{HfVocab, TestVocab, TokenBytes, TokenId, Vocab};
