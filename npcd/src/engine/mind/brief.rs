//! How long a character of a workspace thinks (`docs/world_workspace.md` §6.2).
//!
//! Every answer brings it a turn, and most of what a turn decodes is its thinking. Left
//! to itself it writes down again what it has just read. The system prompt asks for less,
//! tens of thousands of tokens before the place where it begins to think; so its turn
//! ends with one line that asks for it there ([`asks`]). A thought that runs on all the
//! same is closed ([`closes`]).

use candle_conversation::SamplingConfig;

use crate::engine::identity::Deliberation;

/// The line of a turn that is thought about a little.
const A_LITTLE: &str =
    "(Think in one to three short sentences, the decision first: what you do now, and why. Do not \
     go over what you have read.)";

/// The line of a turn that is thought about well.
const WELL: &str =
    "(Think in one short paragraph, the decision first: what you do now, why, and what speaks \
     against it. Do not go over what you have read.)";

/// The line that asks a turn of `thinking` to be brief.
pub(super) fn asks(thinking: Deliberation) -> Option<&'static str> {
    match thinking {
        Deliberation::Quick => Some(A_LITTLE),
        Deliberation::Balanced => Some(WELL),
        Deliberation::None | Deliberation::Deep | Deliberation::Exhaustive => None,
    }
}

/// What a turn reads, `read`, with the line that asks it to be brief under it.
pub(super) fn asked(read: &str, thinking: Deliberation) -> String {
    match asks(thinking) {
        Some(line) if read.trim().is_empty() => line.to_string(),
        Some(line) => format!("{}\n\n{line}", read.trim_end()),
        None => read.to_string(),
    }
}

/// What a turn read, `read`, without that line.
pub(super) fn unasked(read: &str) -> &str {
    let read = read.trim();
    [A_LITTLE, WELL]
        .iter()
        .find_map(|line| read.strip_suffix(line))
        .unwrap_or(read)
        .trim_end()
}

/// After how many tokens a thought of `thinking` ends at its next clause, and after how
/// many wherever it is.
fn room(thinking: Deliberation) -> Option<(i32, i32)> {
    match thinking {
        Deliberation::Quick => Some((384, 512)),
        Deliberation::Balanced => Some((768, 1024)),
        Deliberation::None | Deliberation::Deep | Deliberation::Exhaustive => None,
    }
}

/// `sampling` for a turn of `thinking`, with its thought closed where it runs on.
pub(super) fn closes(mut sampling: SamplingConfig, thinking: Deliberation) -> SamplingConfig {
    if let Some((clause, anywhere)) = room(thinking) {
        sampling.graceful_segment_close_after = clause;
        sampling.force_segment_close_after = anywhere;
        sampling.segment_close_ramp_start = clause;
        sampling.segment_close_ramp_len = anywhere;
    }
    sampling
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The line stands last, and is taken off again whole**, whatever stands before it.
    #[test]
    fn a_turn_that_thinks_is_asked_to_be_brief() {
        for thinking in [Deliberation::Quick, Deliberation::Balanced] {
            let asked_of = asked("Ann speaks.\n", thinking);
            assert!(
                asked_of.starts_with("Ann speaks.\n\n(Think in one"),
                "{asked_of}"
            );
            assert_eq!(unasked(&asked_of), "Ann speaks.");
            assert_eq!(unasked(&asked("", thinking)), "");
        }
        assert_eq!(asked("Ann speaks.", Deliberation::None), "Ann speaks.");
        assert_eq!(unasked("Ann speaks."), "Ann speaks.");
    }

    /// A thought is closed sooner than its dial alone would, and a turn that does not
    /// think is left as it is.
    #[test]
    fn a_thought_that_runs_on_is_closed() {
        let dial = |t: Deliberation| SamplingConfig::default().with_think_mode(t.mode(), 4096);
        for (thinking, clause) in [(Deliberation::Quick, 384), (Deliberation::Balanced, 768)] {
            let (had, has) = (dial(thinking), closes(dial(thinking), thinking));
            assert_eq!(has.graceful_segment_close_after, clause);
            assert!(has.force_segment_close_after < had.graceful_segment_close_after);
            assert_eq!(has.temperature, had.temperature);
        }
        let none = dial(Deliberation::None);
        let left = closes(none.clone(), Deliberation::None);
        assert_eq!(
            left.force_segment_close_after,
            none.force_segment_close_after
        );
    }
}
