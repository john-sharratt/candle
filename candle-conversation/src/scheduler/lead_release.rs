//! Releasing a calibration run's lead section (`docs/calibration_experience.md`
//! §2): held at the top beside the question while the turn's reasoning starts,
//! it is let go once the turn has decoded [`LEAD_HOLD_TOKENS`], and from then
//! on the range orders, unlocks and evicts it as any section.

use super::*;
use crate::files::LEAD_HOLD_TOKENS;

/// Whether a turn that has decoded `decoded` tokens is past the lead's hold.
fn past_hold(decoded: usize) -> bool {
    decoded >= LEAD_HOLD_TOKENS
}

impl Scheduler {
    /// Release `policy`'s target's held lead once `view`'s turn has decoded past
    /// the hold. Checked at each reprojection, so the release lands on the
    /// first boundary past it; a target with no lead held is untouched.
    pub(super) fn release_lead(&mut self, view: SequenceId, policy: &ReprojectionPolicy) {
        let target = policy.target.timeline;
        if policy
            .substrate
            .read()
            .files_set_of(target)
            .and_then(|s| s.held_lead())
            .is_none()
        {
            return;
        }
        let Some(decoded) = self
            .active_decodes
            .get(&view)
            .map(|d| d.generated_tokens.len())
        else {
            return;
        };
        if !past_hold(decoded) {
            return;
        }
        if policy.substrate.update(|s| s.files_release_lead(target)) {
            tracing::debug!(
                target: "candle_conversation::scheduler::reproject",
                view = view.0,
                decoded,
                "the run's lead section was released to the range's order",
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The hold ends at 128 decoded tokens**, not before.
    #[test]
    fn the_hold_ends_at_its_tokens() {
        assert!(!past_hold(0));
        assert!(!past_hold(127));
        assert!(past_hold(128));
        assert!(past_hold(500));
    }
}
