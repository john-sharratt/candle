//! A tool that a turn's first call must be once the turn has thought for long
//! (`docs/stencil_tree.md` §9.2.3).
//!
//! A turn armed by a trigger is held so by its registry
//! ([`TriggerRegistry::holding_after_reasoning`](super::TriggerRegistry::holding_after_reasoning)),
//! which reads how long the turn has reasoned as the call opens. A turn that begins
//! inside its grammar reasons within the same walk, so the walk itself counts.

use std::collections::HashSet;
use std::sync::Arc;

use super::held_arms::{continuation_after, HeldBranches};
use super::named_arm::arm_name;
use super::tree::{NodeId, StencilNode, StencilTree};
use super::vocab::TokenId;

/// The tool a turn's first call is held to once it has thought for `after` tokens, and
/// another call after it.
#[derive(Debug, Clone)]
pub struct FirstCall {
    after: u32,
    held: Arc<HeldBranches>,
}

impl FirstCall {
    /// `tree`'s first call held to `tool` after `after` tokens of thinking. `None` when
    /// no first call of the tree can be that tool.
    pub fn of(
        tree: &StencilTree,
        tool: &str,
        after: u32,
        decode: impl Fn(&[TokenId]) -> Option<String>,
    ) -> Option<Self> {
        let mut held = HeldBranches::default();
        for (node, arm) in openings(tree, tool, &decode) {
            held.add([(node, Arc::from(vec![arm]))]);
            held.add(continuation_after(tree, node, tool, &decode));
        }
        (!held.is_empty()).then(|| Self {
            after,
            held: Arc::new(held),
        })
    }

    /// Whether `node` is where this is decided: a branch it holds.
    pub(super) fn holds(&self, node: NodeId) -> bool {
        self.held.arms_at(node).is_some()
    }

    /// What the walk is held to, having thought `thought` tokens as it reached its first
    /// call.
    pub(super) fn decided(&self, thought: u32) -> Option<Arc<HeldBranches>> {
        (thought >= self.after).then(|| Arc::clone(&self.held))
    }
}

/// The name branches a walk of `tree` can meet first, each with the arm that names
/// `tool`: every way through what comes before the calls is followed, and none past
/// such a branch.
fn openings(
    tree: &StencilTree,
    tool: &str,
    decode: &impl Fn(&[TokenId]) -> Option<String>,
) -> Vec<(NodeId, Vec<TokenId>)> {
    let mut found = Vec::new();
    let mut todo = vec![tree.root()];
    let mut seen = HashSet::new();
    while let Some(node) = todo.pop() {
        if !seen.insert(node) {
            continue;
        }
        match tree.node(node) {
            StencilNode::Static { next, .. } => todo.push(*next),
            StencilNode::FreeText(span) => {
                todo.push(span.next);
                todo.extend(span.forks.iter().copied());
            }
            StencilNode::End => {}
            StencilNode::Branch { trie } => {
                let arms = trie.arms();
                let names =
                    |a: &Vec<TokenId>| decode(a).is_some_and(|t| arm_name(t.as_bytes()) == tool);
                match arms.iter().find(|a| names(a)) {
                    Some(arm) => found.push((node, arm.clone())),
                    None => todo.extend(arms.iter().filter_map(|a| trie.target_of(a))),
                }
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::super::compile::compile;
    use super::super::driver::{StencilDriver, StepMask};
    use super::super::think::{compile_think_tree, ThinkMode, ThinkSteerEnvelope};
    use super::super::tool_call::{compile_action_loop, parse_tools, ToolCallEnvelope};
    use super::super::turn_grammar::TurnGrammar;
    use super::super::vocab::{TestVocab, Vocab};
    use super::*;

    const CLOSE: TokenId = 301;

    const CATALOG: &str = r#"[
        {"name":"note","params":[{"name":"level","type":"string","enum":["low","high"],"required":true}]},
        {"name":"act","params":[{"name":"mode","type":"string","enum":["slow","fast"],"required":true}]}]"#;

    fn vocab() -> TestVocab {
        TestVocab::new()
            .with_special("<think>", 300)
            .with_special("</think>", CLOSE)
    }

    /// A turn that thinks and then makes at most three calls, the first held to `note`
    /// once it has thought for 200 tokens.
    fn turn(env: &ToolCallEnvelope) -> TurnGrammar {
        let v = vocab();
        let think = ThinkSteerEnvelope {
            think_open: 300,
            think_close: CLOSE,
            eos: v.eos(),
            after_close: "",
        };
        let prelude = compile_think_tree(ThinkMode::Balanced, &think);
        let tools = parse_tools(CATALOG).unwrap();
        let spec = compile_action_loop(&tools, env, 3, "<|im_end|>", Some(&prelude)).unwrap();
        let tree = Arc::new(compile(&spec, &v).unwrap());
        let first = FirstCall::of(&tree, "note", 200, |t| String::from_utf8(v.decode(t)).ok());
        TurnGrammar::of(tree).opening_on(first.expect("the loop offers `note`"))
    }

    /// Every text the turn can write after `thought` tokens of thinking, to its end or to
    /// its second call's name, whichever comes first.
    fn every_turn(turn: &TurnGrammar, thought: u32) -> Vec<String> {
        let v = vocab();
        let mut done = Vec::new();
        let mut stack: Vec<(StencilDriver, Vec<u8>, u32)> = vec![(turn.driver(), Vec::new(), 1)];
        while let Some((mut d, mut text, free)) = stack.pop() {
            let calls = String::from_utf8_lossy(&text).matches("level").count()
                + String::from_utf8_lossy(&text).matches("mode").count();
            if calls == 2 {
                done.push(String::from_utf8(text).unwrap());
                continue;
            }
            match d.step() {
                StepMask::Prefill(run) => {
                    text.extend(v.decode(&run));
                    stack.push((d, text, free));
                }
                StepMask::Branch(set) => {
                    for &t in set.tokens() {
                        let (mut next, mut written) = (d.clone(), text.clone());
                        written.extend(v.token_bytes(t));
                        next.accept(t, &v.token_bytes(t));
                        stack.push((next, written, free));
                    }
                }
                StepMask::Free { .. } => {
                    let t = if free < thought {
                        b'x' as TokenId
                    } else {
                        CLOSE
                    };
                    d.accept(t, &v.token_bytes(t));
                    stack.push((d, text, free + 1));
                }
                StepMask::Done => done.push(String::from_utf8(text).unwrap()),
            }
        }
        done
    }

    /// **A turn that thought for long notes what it came to, and then acts**: its first
    /// call is the note whatever is sampled, and it cannot end on it. One that thought
    /// less begins with any call, and may end there.
    #[test]
    fn a_long_thought_is_noted_before_it_is_acted_on() {
        let turn = turn(&ToolCallEnvelope::qwen3());
        let opens = |text: &String, tool: &str| {
            let at = text.find("\"name\": \"").unwrap() + 9;
            text[at..].starts_with(tool)
        };
        let calls = |text: &String| text.matches("\"name\": \"").count();

        let long = every_turn(&turn, 200);
        assert!(
            long.iter().all(|t| opens(t, "note") && calls(t) == 2),
            "{long:?}"
        );
        assert!(
            long.iter().any(|t| t.contains("mode")),
            "any call follows it"
        );

        let short = every_turn(&turn, 199);
        assert!(short.iter().any(|t| opens(t, "act")));
        assert!(short.iter().any(|t| opens(t, "note") && calls(t) == 1));
    }

    /// A tool that the turn is not given holds nothing.
    #[test]
    fn a_tool_that_is_not_there_holds_nothing() {
        let turn = turn(&ToolCallEnvelope::qwen35());
        let v = vocab();
        let decode = |t: &[TokenId]| String::from_utf8(v.decode(t)).ok();
        assert!(FirstCall::of(&turn.tree, "sing", 200, decode).is_none());
    }
}
