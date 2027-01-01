//! The sections of one collection a conversation holds, kept in line with what
//! it should be carrying.
//!
//! A collection of sections submitted to a conversation's own timeline — an npcd
//! character's mission and journal, a zend session's journal — is sealed and
//! persisted with the conversation, but submitted text cannot be read back, so
//! what was submitted is held here, beside the sequence, and
//! [`Carried::reconcile`] compares it with what the conversation should carry
//! now: a section is submitted when it is missing or its text changed,
//! resubmitted when it failed to seal, and removed when it is no longer wanted.
//! Text that has not changed costs nothing per turn.
//!
//! Streams an earlier run sealed for the conversation are invisible to a fresh
//! `Carried`, so the first reconcile of a rejoined conversation also removes the
//! names the caller says may be stale.
//!
//! # A chain
//!
//! A journal's entries are read one after another, so each is sealed as the
//! continuation of the ones before it ([`Sequence::submit_section`]'s
//! `after`): it attends to them and its recurrence runs on from them. Such a
//! collection is reconciled as a [`Linking::Chain`]: a section is current only
//! while what comes before it is too, so when an entry is resealed, or one
//! before it leaves, every section after it is resealed with it. And a turn
//! reads only the chain's sealed beginning — a section never shows without
//! the ones it was sealed after.
//!
//! # While a request runs
//!
//! A request's rounds read one layout of the chain
//! (`docs/placed_section_layout.md` §3.7): what it holds stays where it was
//! sealed, and only what joins its end is taken ([`Changes::Growing`]). A
//! change that would take a held section away, or seal one again ahead of the
//! chain's growing end — a fold, a forgotten entry, the oldest entry leaving,
//! an entry edited — waits for the next request's first round.

use std::collections::BTreeMap;
use std::future::Future;
use std::time::{Duration, Instant};

use super::{SectionRef, SectionState, Sequence, Sharing};

/// How often a wait for a seal looks at the section's state.
const SEAL_POLL: Duration = Duration::from_millis(20);

/// A section this conversation was given, the text it was given, and the
/// sections it was sealed after.
struct Held {
    text: String,
    after: Vec<String>,
    sharing: Sharing,
    section: SectionRef,
}

/// One section to be carried: its name, its text, and whose it is
/// (`docs/shared_journal_sections.md` §2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Want<'a> {
    pub name: &'a str,
    pub text: &'a str,
    pub sharing: Sharing,
}

/// How a collection's sections relate to one another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Linking {
    /// Each stands alone — read, or not, independently of the others.
    Apart,
    /// Each continues the ones before it, in the order they are wanted.
    Chain,
}

/// Which changes a reconcile may make.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Changes {
    /// Every change: between requests, or a collection read apart from one.
    Any,
    /// A request is running: sections join, and none held is taken away or
    /// sealed again ahead of `end` — the index in the wanted list where the
    /// chain's growing end begins (a journal's steps and close, which change
    /// as the request goes). A reconcile that would makes no change at all
    /// and answers with what is held, in the order it was sealed.
    Growing { end: usize },
}

/// What a reconcile has to do, decided before any of it is done.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Plan {
    /// Indices into the wanted list to submit.
    submit: Vec<usize>,
    /// Names to remove.
    remove: Vec<String>,
}

/// One section already held: its name, its text, the sections it was sealed
/// after, whose it was sealed as, and whether it can still be read (it has
/// neither failed to seal nor been removed).
struct Standing<'a> {
    name: &'a str,
    text: &'a str,
    after: &'a [String],
    sharing: Sharing,
    alive: bool,
}

/// The names a chained section at `i` of `wanted` continues.
fn before(wanted: &[Want<'_>], i: usize) -> Vec<String> {
    wanted[..i].iter().map(|w| w.name.to_string()).collect()
}

/// What must change to carry `wanted`, given what is `held`.
///
/// In a [`Linking::Chain`] a section is current only when it was sealed after
/// exactly the sections now wanted before it, and the first that is not makes
/// every section after it not current either: they continue it. A section
/// sealed as another [`Sharing`] is not current: it is addressed apart, and
/// only a shared run's end keeps the state it ends on.
///
/// `sweep` names are removed when `sweeping`, whether or not anything held
/// carries them, because a stream an earlier run left is not held.
fn plan(
    held: &[Standing<'_>],
    wanted: &[Want<'_>],
    kept: Linking,
    sweep: &[&str],
    sweeping: bool,
) -> Plan {
    let mut plan = Plan::default();
    let mut broken = false;
    for (i, want) in wanted.iter().enumerate() {
        let after = match kept {
            Linking::Apart => Vec::new(),
            Linking::Chain => before(wanted, i),
        };
        let current = !broken
            && held.iter().any(|h| {
                h.name == want.name
                    && h.alive
                    && h.text == want.text
                    && h.after == after
                    && h.sharing == want.sharing
            });
        if !current {
            plan.submit.push(i);
            broken = kept == Linking::Chain;
        }
    }
    for h in held {
        if !wanted.iter().any(|w| w.name == h.name) {
            plan.remove.push(h.name.to_string());
        }
    }
    if sweeping {
        for name in sweep {
            let carried = wanted.iter().any(|w| w.name == *name);
            if !carried && !plan.remove.iter().any(|r| r == name) {
                plan.remove.push((*name).to_string());
            }
        }
    }
    plan
}

/// Whether `plan` over `wanted` waits under `changes`: a request running, and
/// the plan takes away a section `held` holds, or seals one it holds again
/// ahead of the growing end. A swept name nothing holds is no held section.
fn waits(plan: &Plan, wanted: &[Want<'_>], changes: Changes, held: impl Fn(&str) -> bool) -> bool {
    let Changes::Growing { end } = changes else {
        return false;
    };
    plan.remove.iter().any(|n| held(n))
        || plan.submit.iter().any(|&i| i < end && held(wanted[i].name))
}

/// `held`'s names in the order they were sealed: a chain's by how many
/// sections each continues, sections apart by name.
fn sealed_order<'a>(held: impl Iterator<Item = (&'a str, usize)>) -> Vec<&'a str> {
    let mut out: Vec<(&str, usize)> = held.collect();
    out.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(b.0)));
    out.into_iter().map(|(n, _)| n).collect()
}

/// The sections of one collection a conversation holds.
pub struct Carried {
    held: BTreeMap<String, Held>,
    /// The members of earlier collections every section is sealed behind — see
    /// [`Self::behind`].
    standing: Vec<String>,
    /// Whether the streams an earlier run left for this conversation have been
    /// looked for. A rejoined conversation starts without having; a new one has
    /// none to find.
    swept: bool,
}

impl Carried {
    /// Nothing held. `swept` is true for a conversation just minted.
    pub fn new(swept: bool) -> Self {
        Self {
            held: BTreeMap::new(),
            standing: Vec::new(),
            swept,
        }
    }

    /// Nothing held, every section to be sealed behind `members`: the stand-ins
    /// for what earlier collections hold ([`Sequence::submit_section`]).
    pub fn behind(swept: bool, members: Vec<String>) -> Self {
        Self {
            standing: members,
            ..Self::new(swept)
        }
    }

    /// Whether no section has been submitted yet: a conversation whose state
    /// was just built, whose next reconcile submits everything it carries.
    pub fn holds_nothing(&self) -> bool {
        self.held.is_empty()
    }

    /// Bring the conversation's sections in line with `wanted`, related as
    /// `kept` says and as far as `changes` lets them change, and return the
    /// names that are sealed and selectable, in the order they were wanted —
    /// for a chain, only its sealed beginning. A reconcile that waits
    /// ([`Changes::Growing`]) changes nothing and answers with the sealed
    /// sections it holds, in the order they were sealed.
    ///
    /// With `wait`, a submitted section is given that long to seal, because its
    /// text is meant to be in the prompt of the turn that follows; past it the
    /// section is left out of the answer and the caller's stand-in is read
    /// instead. The crate runs on no async runtime of its own, so the wait
    /// sleeps through the caller's `sleep`.
    #[allow(clippy::too_many_arguments)]
    pub async fn reconcile<S, F>(
        &mut self,
        sequence: &mut Sequence,
        collection: &str,
        wanted: &[Want<'_>],
        kept: Linking,
        changes: Changes,
        sweep: &[&str],
        wait: Option<Duration>,
        sleep: S,
    ) -> Vec<String>
    where
        S: Fn(Duration) -> F,
        F: Future<Output = ()>,
    {
        let standing: Vec<Standing<'_>> = self
            .held
            .iter()
            .map(|(name, h)| Standing {
                name,
                text: &h.text,
                after: &h.after,
                sharing: h.sharing,
                alive: !matches!(
                    h.section.state(),
                    SectionState::Failed(_) | SectionState::Removed
                ),
            })
            .collect();
        let todo = plan(&standing, wanted, kept, sweep, !self.swept);
        drop(standing);
        // A held section that failed to seal or was removed is read by no
        // round, so taking it away takes nothing the request reads.
        let read_by_a_round = |n: &str| {
            self.held.get(n).is_some_and(|h| {
                !matches!(
                    h.section.state(),
                    SectionState::Failed(_) | SectionState::Removed
                )
            })
        };
        if waits(&todo, wanted, changes, read_by_a_round) {
            let order = sealed_order(self.held.iter().map(|(n, h)| (n.as_str(), h.after.len())));
            let mut sealed = Vec::new();
            for name in order {
                let ready = matches!(self.held[name].section.state(), SectionState::Ready { .. });
                if ready {
                    sealed.push(name.to_string());
                } else if kept == Linking::Chain {
                    break;
                }
            }
            return sealed;
        }
        self.swept = true;

        for name in &todo.remove {
            self.held.remove(name);
            sequence.remove_section_named(name);
        }
        for i in todo.submit {
            let want = &wanted[i];
            self.held.remove(want.name);
            let after = match kept {
                Linking::Apart => Vec::new(),
                Linking::Chain => before(wanted, i),
            };
            // Submitted in order, so what a section continues is already held.
            let continues: Vec<SectionRef> = after
                .iter()
                .filter_map(|name| self.held.get(name).map(|h| h.section.clone()))
                .collect();
            if continues.len() != after.len() {
                tracing::warn!(
                    "section {} is not submitted: a section it continues could not be",
                    want.name
                );
                continue;
            }
            match sequence.submit_section(
                collection,
                want.name,
                want.text,
                1.0,
                &self.standing,
                &continues,
                want.sharing,
            ) {
                Ok(section) => {
                    self.held.insert(
                        want.name.to_string(),
                        Held {
                            text: want.text.to_string(),
                            after,
                            sharing: want.sharing,
                            section,
                        },
                    );
                }
                Err(e) => tracing::warn!("section {} could not be submitted: {e}", want.name),
            }
        }

        let deadline = wait.map(|d| Instant::now() + d);
        let mut sealed = Vec::new();
        for want in wanted {
            let ready = match self.held.get(want.name) {
                None => false,
                Some(held) => loop {
                    match held.section.state() {
                        SectionState::Ready { .. } => break true,
                        SectionState::Failed(why) => {
                            tracing::warn!("section {} failed to seal: {why}", want.name);
                            break false;
                        }
                        SectionState::Removed => break false,
                        SectionState::Pending => match deadline {
                            Some(at) if Instant::now() < at => sleep(SEAL_POLL).await,
                            _ => break false,
                        },
                    }
                },
            };
            if ready {
                sealed.push(want.name.to_string());
            } else if kept == Linking::Chain {
                // What follows was sealed after this; without it, it is read
                // out of the context it was computed in.
                break;
            }
        }
        sealed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn want<'a>(name: &'a str, text: &'a str) -> Want<'a> {
        Want {
            name,
            text,
            sharing: Sharing::Owned,
        }
    }

    const NONE: &[String] = &[];

    fn standing<'a>(name: &'a str, text: &'a str, alive: bool) -> Standing<'a> {
        Standing {
            name,
            text,
            after: NONE,
            sharing: Sharing::Owned,
            alive,
        }
    }

    fn chained<'a>(name: &'a str, text: &'a str, after: &'a [String]) -> Standing<'a> {
        Standing {
            name,
            text,
            after,
            sharing: Sharing::Owned,
            alive: true,
        }
    }

    /// **A section sealed as another kind is sealed again**, and so is what
    /// continues it: the opening's close was the end of a shared run, and once
    /// an entry of the conversation's own follows the opening it is owned.
    #[test]
    fn a_section_whose_sharing_changed_is_sealed_again() {
        let one = names(&["journal/1"]);
        let mut close = chained("journal/close", "x", &one);
        close.sharing = Sharing::SharedEnd;
        let mut first = chained("journal/1", "a", NONE);
        first.sharing = Sharing::Shared;
        let held = [first, close];
        let wanted = [
            Want {
                sharing: Sharing::Shared,
                ..want("journal/1", "a")
            },
            want("journal/close", "x"),
        ];
        let p = plan(&held, &wanted, Linking::Chain, &[], false);
        assert_eq!(p.submit, vec![1]);
        assert!(p.remove.is_empty());
    }

    fn names(n: &[&str]) -> Vec<String> {
        n.iter().map(|s| s.to_string()).collect()
    }

    /// A conversation's carried sections start empty, whether it was just
    /// minted or taken up again: its first reconcile submits everything.
    #[test]
    fn a_new_carry_holds_nothing() {
        assert!(Carried::new(true).holds_nothing());
        assert!(Carried::new(false).holds_nothing());
    }

    #[test]
    fn a_section_that_is_already_held_unchanged_costs_nothing() {
        let held = [standing("journal/1", "a", true)];
        let p = plan(&held, &[want("journal/1", "a")], Linking::Apart, &[], false);
        assert_eq!(p, Plan::default());
    }

    #[test]
    fn a_missing_section_is_submitted() {
        let p = plan(&[], &[want("journal/1", "a")], Linking::Apart, &[], false);
        assert_eq!(p.submit, vec![0]);
        assert!(p.remove.is_empty());
    }

    #[test]
    fn a_section_whose_text_changed_is_submitted_again() {
        let held = [standing("journal/close", "old", true)];
        let p = plan(
            &held,
            &[want("journal/close", "new")],
            Linking::Apart,
            &[],
            false,
        );
        assert_eq!(p.submit, vec![0]);
        assert!(p.remove.is_empty());
    }

    #[test]
    fn a_section_that_failed_to_seal_is_submitted_again() {
        let held = [standing("journal/1", "a", false)];
        let p = plan(&held, &[want("journal/1", "a")], Linking::Apart, &[], false);
        assert_eq!(p.submit, vec![0]);
    }

    #[test]
    fn a_held_section_no_longer_wanted_is_removed() {
        let held = [
            standing("journal/1", "a", true),
            standing("journal/2", "b", true),
        ];
        let p = plan(&held, &[want("journal/2", "b")], Linking::Apart, &[], false);
        assert!(p.submit.is_empty());
        assert_eq!(p.remove, vec!["journal/1".to_string()]);
    }

    /// A new entry on the end of a chain reseals the entry and what follows
    /// it — the open items — and nothing before it.
    #[test]
    fn a_chain_grown_at_its_end_seals_only_the_new_link_and_what_follows() {
        let one = names(&["journal/1"]);
        let held = [
            chained("journal/1", "a", NONE),
            chained("journal/close", "x", &one),
        ];
        let wanted = [
            want("journal/1", "a"),
            want("journal/2", "b"),
            want("journal/close", "x"),
        ];
        let p = plan(&held, &wanted, Linking::Chain, &[], false);
        assert_eq!(p.submit, vec![1, 2], "the open items now follow entry 2");
        assert!(p.remove.is_empty());
    }

    /// The oldest entry ageing out changes what every later one continues,
    /// so all of them are sealed again, though not one of their texts moved.
    #[test]
    fn a_chain_that_loses_its_first_link_is_sealed_again_from_the_start() {
        let one = names(&["journal/1"]);
        let two = names(&["journal/1", "journal/2"]);
        let held = [
            chained("journal/1", "a", NONE),
            chained("journal/2", "b", &one),
            chained("journal/close", "x", &two),
        ];
        let wanted = [want("journal/2", "b"), want("journal/close", "x")];
        let p = plan(&held, &wanted, Linking::Chain, &[], false);
        assert_eq!(p.submit, vec![0, 1]);
        assert_eq!(p.remove, vec!["journal/1".to_string()]);
    }

    /// A link resealed in the middle takes every link after it along, even
    /// one whose text and predecessors are unchanged: what it continues is a
    /// new seal.
    #[test]
    fn a_link_resealed_mid_chain_takes_every_later_link_along() {
        let one = names(&["journal/1"]);
        let two = names(&["journal/1", "journal/2"]);
        let held = [
            chained("journal/1", "a", NONE),
            Standing {
                alive: false,
                ..chained("journal/2", "b", &one)
            },
            chained("journal/close", "x", &two),
        ];
        let wanted = [
            want("journal/1", "a"),
            want("journal/2", "b"),
            want("journal/close", "x"),
        ];
        let p = plan(&held, &wanted, Linking::Chain, &[], false);
        assert_eq!(p.submit, vec![1, 2]);
    }

    #[test]
    fn sections_kept_apart_never_reseal_for_one_another() {
        let held = [
            standing("journal/2", "b", true),
            standing("journal/close", "x", true),
        ];
        let wanted = [want("journal/2", "b"), want("journal/close", "x")];
        let p = plan(&held, &wanted, Linking::Apart, &[], false);
        assert!(p.submit.is_empty());
    }

    #[test]
    fn the_first_reconcile_removes_what_an_earlier_run_may_have_left() {
        let p = plan(&[], &[], Linking::Apart, &["mission/standing"], true);
        assert_eq!(p.remove, vec!["mission/standing".to_string()]);
    }

    #[test]
    fn a_swept_conversation_does_not_remove_the_sweep_names_again() {
        let p = plan(&[], &[], Linking::Apart, &["mission/standing"], false);
        assert!(p.remove.is_empty());
    }

    #[test]
    fn a_name_that_is_wanted_is_never_swept() {
        let p = plan(
            &[],
            &[want("mission/standing", "go")],
            Linking::Apart,
            &["mission/standing"],
            true,
        );
        assert_eq!(p.submit, vec![0]);
        assert!(p.remove.is_empty());
    }

    #[test]
    fn a_name_that_is_held_and_swept_is_removed_once() {
        let held = [standing("journal/1", "a", true)];
        let p = plan(&held, &[], Linking::Apart, &["journal/1"], true);
        assert_eq!(p.remove, vec!["journal/1".to_string()]);
    }

    /// **While a request runs, a plan that takes a held section away, or seals
    /// one again ahead of the growing end, waits; one that adds an entry and
    /// seals the end again goes ahead**, and a swept name nothing holds is no
    /// held section.
    #[test]
    fn a_running_request_waits_on_a_removal_or_an_edit_and_takes_a_growth() {
        let one = names(&["journal/1"]);
        let two = names(&["journal/1", "journal/2"]);
        let held = [
            chained("journal/1", "a", NONE),
            chained("journal/2", "b", &one),
            chained("journal/close", "x", &two),
        ];
        let is_held = |n: &str| ["journal/1", "journal/2", "journal/close"].contains(&n);
        // A fold: entries 1 and 2 become entry 3.
        let wanted = [want("journal/3", "ab"), want("journal/close", "x")];
        let folded = plan(&held, &wanted, Linking::Chain, &[], false);
        let growing = Changes::Growing { end: 1 };
        assert!(waits(&folded, &wanted, growing, is_held));
        assert!(!waits(&folded, &wanted, Changes::Any, is_held));
        // An edit of entry 1, which seals entry 2 again behind it.
        let wanted = [
            want("journal/1", "a, revised"),
            want("journal/2", "b"),
            want("journal/close", "x"),
        ];
        let edited = plan(&held, &wanted, Linking::Chain, &[], false);
        assert!(waits(
            &edited,
            &wanted,
            Changes::Growing { end: 2 },
            is_held
        ));
        // A new entry, and the close sealed again after it.
        let wanted = [
            want("journal/1", "a"),
            want("journal/2", "b"),
            want("journal/3", "c"),
            want("journal/close", "y"),
        ];
        let grown = plan(&held, &wanted, Linking::Chain, &[], false);
        assert_eq!(grown.submit, vec![2, 3]);
        assert!(!waits(
            &grown,
            &wanted,
            Changes::Growing { end: 3 },
            is_held
        ));
        let swept = plan(&[], &[], Linking::Chain, &["journal/old"], true);
        assert!(!waits(&swept, &[], Changes::Growing { end: 0 }, |_| false));
    }

    /// **What is held reads in the order it was sealed**: a chain by how many
    /// sections each continues.
    #[test]
    fn what_is_held_reads_in_the_order_it_was_sealed() {
        let order =
            sealed_order([("journal/close", 2), ("journal/7", 0), ("journal/9", 1)].into_iter());
        assert_eq!(order, vec!["journal/7", "journal/9", "journal/close"]);
    }
}
