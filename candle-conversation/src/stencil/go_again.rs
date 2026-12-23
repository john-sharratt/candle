//! A nudge toward another call where a turn chooses between one and stopping
//! (`docs/stencil_tree.md` §9.4).
//!
//! After each call the loop offers two ways on: open another call, or end the
//! turn. A model that planned several reads can end on the first, and the
//! rounds after copy that first one, so a chat that opens on a single call
//! reads one file a round for the rest of it. [`GoAgain`] adds to the odds of
//! going on at that choice: most after the first call, less after each, none
//! from the fifth, so a short batch is easy to write and a long one is the
//! model's own.
//!
//! **It adds log-odds, and so tips a close choice and leaves a settled one.**
//! A nudge of 2 takes a 35% chance of stopping to 7%, and a 99.9% one to 99.3%.
//!
//! Only after a call that reads: a turn's calls are written before any of
//! their results is seen, so a call after an edit or a command would act on
//! something the model has not read. A tool every turn opens on without having
//! chosen it — a journal note — is not counted.

use std::collections::HashSet;
use std::sync::Arc;

use super::tree::{NodeId, StencilNode, StencilTree};
use super::vocab::TokenId;

/// The part of the full nudge given after each counted call, the first call's
/// first; none past the last.
const EASING: [f32; 4] = [1.0, 0.6, 0.3, 0.1];

/// Which calls a turn is nudged to follow with another, and how hard.
#[derive(Debug, Clone, PartialEq)]
pub struct GoAgain {
    log_odds: f32,
    reads: HashSet<Arc<str>>,
    uncounted: HashSet<Arc<str>>,
}

impl GoAgain {
    /// Add up to `log_odds` to going on after a call to one of `reads`; a call
    /// to one of `uncounted` neither counts toward the easing nor bars the
    /// nudge.
    pub fn new<S: AsRef<str>>(
        log_odds: f32,
        reads: impl IntoIterator<Item = S>,
        uncounted: impl IntoIterator<Item = S>,
    ) -> Self {
        let set = |names: Vec<S>| names.iter().map(|n| Arc::from(n.as_ref())).collect();
        GoAgain {
            log_odds,
            reads: set(reads.into_iter().collect()),
            uncounted: set(uncounted.into_iter().collect()),
        }
    }

    /// The calls of `named` that count, and the log-odds added after them.
    /// Nothing is added when a counted call does not read, or when none has
    /// been made.
    fn after(&self, named: &[Arc<str>]) -> (usize, f32) {
        let counted: Vec<&Arc<str>> = named
            .iter()
            .filter(|t| !self.uncounted.contains(*t))
            .collect();
        let n = counted.len();
        if n == 0 || counted.iter().any(|t| !self.reads.contains(*t)) {
            return (n, 0.0);
        }
        (n, self.log_odds * EASING.get(n - 1).copied().unwrap_or(0.0))
    }

    /// The nudge at the branch `node` of `tree`, the walk having named
    /// `named`: `None` where the branch is not a choice between going on and
    /// ending the turn. One of no log-odds is still a [`Nudge`], so that every
    /// such choice is recorded with the model's own odds.
    pub fn at(&self, tree: &StencilTree, node: NodeId, named: &[Arc<str>]) -> Option<Nudge> {
        if named.is_empty() || tree.is_name_branch(node) {
            return None;
        }
        let trie = tree.branch(node)?;
        let (mut on, mut stop) = (Vec::new(), Vec::new());
        for arm in trie.arms() {
            let first = *arm.first()?;
            match tree.node(trie.target_of(&arm)?) {
                StencilNode::End => stop.push(first),
                _ => on.push(first),
            }
        }
        // Arms that share a first token are told apart later in the branch.
        if on.is_empty() || stop.is_empty() || on.iter().any(|t| stop.contains(t)) {
            return None;
        }
        let (calls, log_odds) = self.after(named);
        Some(Nudge {
            on: on.into(),
            log_odds,
            calls,
            slot: 0,
        })
    }
}

/// One choice's nudge: the tokens that open another call, and the log-odds
/// added to them against the rest.
#[derive(Debug, Clone, PartialEq)]
pub struct Nudge {
    on: Arc<[TokenId]>,
    pub log_odds: f32,
    /// The counted calls the turn had made.
    pub calls: usize,
    /// The sequence deciding, for the record.
    pub slot: usize,
}

impl Nudge {
    /// A nudge of `log_odds` toward the tokens `on`, after one call.
    #[cfg(test)]
    pub(crate) fn toward(on: &[TokenId], log_odds: f32) -> Self {
        Nudge {
            on: on.into(),
            log_odds,
            calls: 1,
            slot: 0,
        }
    }

    /// This nudge as `slot`'s.
    #[must_use]
    pub fn for_slot(self, slot: usize) -> Self {
        Nudge { slot, ..self }
    }

    /// Whether `tokens` still offers both ways on: a hold may have left one.
    pub fn decides(&self, tokens: &[TokenId]) -> bool {
        tokens.iter().any(|t| self.on.contains(t)) && tokens.iter().any(|t| !self.on.contains(t))
    }

    /// Whether `token` opens another call.
    pub fn goes_on(&self, token: TokenId) -> bool {
        self.on.contains(&token)
    }

    /// Weigh `probs`, the probability of each of `tokens`, by the nudge,
    /// summing to what they summed to. The share that goes on, before and
    /// after.
    pub fn weigh(&self, tokens: &[TokenId], probs: &mut [f32]) -> (f32, f32) {
        let total: f32 = probs.iter().sum();
        let share = |probs: &[f32]| -> f32 {
            let on: f32 = tokens
                .iter()
                .zip(probs)
                .filter(|(t, _)| self.on.contains(t))
                .map(|(_, p)| p)
                .sum();
            on / total
        };
        let before = share(probs);
        if self.log_odds == 0.0 || total <= 0.0 {
            return (before, before);
        }
        let factor = self.log_odds.exp();
        for (token, p) in tokens.iter().zip(probs.iter_mut()) {
            if self.on.contains(token) {
                *p *= factor;
            }
        }
        let scale = total / probs.iter().sum::<f32>();
        for p in probs.iter_mut() {
            *p *= scale;
        }
        (before, share(probs))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::stencil::compile::compile;
    use crate::stencil::driver::{StencilDriver, StepMask};
    use crate::stencil::tool_call::{compile_tool_call_loop, parse_tools, ToolCallEnvelope};
    use crate::stencil::vocab::{TestVocab, Vocab};

    const CATALOG: &str = r#"[
        {"name":"note","params":[{"name":"text","type":"string","required":true}]},
        {"name":"read","params":[{"name":"path","type":"string","required":true}]},
        {"name":"write","params":[{"name":"path","type":"string","required":true}]}]"#;

    fn rule() -> GoAgain {
        GoAgain::new(2.0, ["read"], ["note"])
    }

    fn named(tools: &[&str]) -> Vec<Arc<str>> {
        tools.iter().map(|t| Arc::from(*t)).collect()
    }

    /// **Full after the first call, easing to nothing by the fifth, a note not
    /// counted.**
    #[test]
    fn the_nudge_eases_off_as_the_calls_build_up() {
        let r = rule();
        assert_eq!(r.after(&named(&["read"])), (1, 2.0));
        assert_eq!(r.after(&named(&["note", "read"])), (1, 2.0));
        assert_eq!(r.after(&named(&["note", "read", "read"])), (2, 2.0 * 0.6));
        assert_eq!(r.after(&named(&["read"; 3])), (3, 2.0 * 0.3));
        assert_eq!(r.after(&named(&["read"; 4])), (4, 2.0 * 0.1));
        assert_eq!(r.after(&named(&["read"; 5])), (5, 0.0));
        assert_eq!(r.after(&named(&["read"; 9])), (9, 0.0));
    }

    /// **No nudge once the turn has made a call that does not read**, nor for
    /// a note alone.
    #[test]
    fn a_call_that_changes_something_ends_the_nudge() {
        let r = rule();
        assert_eq!(r.after(&named(&["write"])), (1, 0.0));
        assert_eq!(r.after(&named(&["read", "write"])), (2, 0.0));
        assert_eq!(r.after(&named(&["write", "read"])), (2, 0.0));
        assert_eq!(r.after(&named(&["note"])), (0, 0.0));
    }

    /// **A close choice is tipped and a settled one stands**: a nudge of 2
    /// takes 65% going on to 93.2%, 10% to 45.1%, 0.1% to 0.7%; none leaves
    /// the odds as they were.
    #[test]
    fn a_nudge_tips_a_close_choice_and_leaves_a_settled_one() {
        let nudge = |log_odds| Nudge::toward(&[7], log_odds);
        for (go, want) in [(0.65f32, 0.932f32), (0.10, 0.451), (0.001, 0.0073)] {
            let mut p = [go, 1.0 - go];
            let (before, after) = nudge(2.0).weigh(&[7, 9], &mut p);
            assert!((before - go).abs() < 1e-6);
            assert!((after - want).abs() < 1e-3, "{go}: {after}");
            assert!((p[0] - after).abs() < 1e-6 && (p[0] + p[1] - 1.0).abs() < 1e-6);
        }
        let mut p = [0.25f32, 0.75];
        assert_eq!(nudge(0.0).weigh(&[7, 9], &mut p), (0.25, 0.25));
        assert_eq!(p, [0.25, 0.75]);
    }

    /// Walk a turn of `calls` through the call loop, and the nudge at the
    /// choice after the last.
    fn after_calls(calls: &[&str]) -> Option<Nudge> {
        let v = TestVocab::new();
        let spec = compile_tool_call_loop(
            &parse_tools(CATALOG).unwrap(),
            &ToolCallEnvelope::qwen3(),
            6,
            "<|im_end|>",
        )
        .unwrap();
        let mut d = StencilDriver::new(Arc::new(compile(&spec, &v).unwrap()));
        d.go_again(Arc::new(rule()));
        let mut names = calls.iter();
        // The tokens still to feed of the arm or value being written.
        let mut writing: VecDeque<TokenId> = VecDeque::new();
        let mut choices = 0;
        loop {
            match d.step() {
                StepMask::Prefill(_) => continue,
                StepMask::Done => return None,
                StepMask::Free { .. } if writing.is_empty() => {
                    writing.extend(v.encode(" \"a\""));
                }
                StepMask::Branch(_) if writing.is_empty() => {
                    let (node, _) = d.in_branch().unwrap();
                    let trie = d.tree().branch(node).unwrap();
                    let arm = if d.tree().is_name_branch(node) {
                        let name = names.next().unwrap();
                        trie.arms()
                            .into_iter()
                            .find(|a| v.decode(a).starts_with(name.as_bytes()))
                    } else {
                        let nudge = d.nudge().expect("the only other branch is the choice");
                        choices += 1;
                        if choices == calls.len() {
                            return Some(nudge.clone());
                        }
                        trie.arms().into_iter().find(|a| nudge.goes_on(a[0]))
                    };
                    writing.extend(arm.unwrap());
                }
                _ => assert!(
                    d.nudge().is_none(),
                    "a nudge only at the choice's first token"
                ),
            }
            let token = writing.pop_front().unwrap();
            d.accept(token, &v.decode(&[token]));
        }
    }

    /// **The walk finds each choice after a call, and only those**, with the
    /// calls it has made: a note then two reads is nudged as two calls, a
    /// write not at all.
    #[test]
    fn the_choice_after_each_call_is_nudged() {
        let at = |calls: &[&str]| after_calls(calls).map(|n| (n.calls, n.log_odds));
        assert_eq!(at(&["read"]), Some((1, 2.0)));
        assert_eq!(at(&["note", "read"]), Some((1, 2.0)));
        assert_eq!(at(&["note", "read", "read"]), Some((2, 2.0 * 0.6)));
        assert_eq!(at(&["read", "write"]), Some((2, 0.0)));
    }
}
