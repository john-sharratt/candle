//! A calibration run's conversation id (`docs/calibration_experience.md` §2):
//! the run's marker, hashed, and the attempt. A run's conversations are the
//! service's own, listed to nobody and resumed only as runs.
//!
//! The marker's hash finds a run's conversation from the marker alone, on any
//! member. The attempt sets a run started again apart from one ended for good:
//! a run whose turn failed is deleted, and a deleted conversation's id names
//! its tombstone for good.

use candle_conversation::persistence::content_hash::hash_bytes;

/// What every run's conversation id starts with.
pub const RUN_CONV_PREFIX: &str = "experience-";

/// What the conversation ids of `marker`'s run start with: the prefix and the
/// marker's hash.
pub fn run_conv_stem(marker: &str) -> String {
    format!(
        "{RUN_CONV_PREFIX}{:016x}-",
        hash_bytes(marker.as_bytes()).lo
    )
}

/// The conversation id of `marker`'s run, started at `attempt` (Unix ms).
pub fn run_conv_id(marker: &str, attempt: u64) -> String {
    format!("{}{attempt}", run_conv_stem(marker))
}

/// Whether `conv_id` is a calibration run's.
pub fn is_run(conv_id: &str) -> bool {
    conv_id.starts_with(RUN_CONV_PREFIX)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A run's conversation is found by its marker, whatever its attempt**,
    /// and no other marker's stem holds it.
    #[test]
    fn a_runs_conversation_is_found_by_its_marker() {
        let marker = "experience|1|6|0|code_reading|ab|v8:a.rs@01#1-40";
        let id = run_conv_id(marker, 1_765_700_000_000);
        let stem = run_conv_stem(marker);
        assert!(id.starts_with(&stem));
        assert_eq!(id.len(), stem.len() + 13);
        assert_eq!(stem.len(), RUN_CONV_PREFIX.len() + 17);
        assert!(stem.ends_with('-'));
        assert_eq!(run_conv_stem(marker), stem);
        assert!(!id.starts_with(&run_conv_stem(
            "experience|1|6|1|code_reading|ab|v8:a.rs@01#1-40"
        )));
        assert_ne!(run_conv_id(marker, 1), run_conv_id(marker, 2));
        assert!(is_run(&id));
        assert!(!is_run("passthrough-12"));
        assert!(!is_run("0f3a9c"));
    }
}
