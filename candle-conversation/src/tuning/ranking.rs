//! How much of each ranked section a scan of the knowledge base's sections
//! reads by default — the section-scores route's, when its request names no
//! count (`docs/calibration_ranking.md` §5). Live selection locks a question
//! over the sections' content alone and reads no calibration question (§8).
//!
//! A section whose calibration questions have been ranked is scanned with its
//! best `questions_per_section` of them; an unranked section, or one ranked
//! before it was calibrated again, is scanned whole whatever this says
//! (§2: the ranking only ever narrows a section that has one).

use super::Tunable;

/// Bytes in a gibibyte.
const GIB: usize = 1 << 30;

/// The calibration questions a ranked section is scanned with, best first;
/// 0 scans every one.
pub static QUESTIONS_PER_SECTION: Tunable = Tunable::single(
    "ranking.questions_per_section",
    "a ranked section's calibration questions the scan reads, best first; 0 reads every one",
    0.0,
    0.0,
    64.0,
);

/// The questions per ranked section a card of `total_bytes` scans by default
/// (§5.1): six on a card of more than 64 GiB, four on any smaller.
pub fn questions_for_card(total_bytes: usize) -> usize {
    if total_bytes > 64 * GIB {
        6
    } else {
        4
    }
}

/// Set [`QUESTIONS_PER_SECTION`] for a card of `total_bytes`, as the device
/// reports it. Called once, as the scheduler starts.
pub fn fit_to_card(total_bytes: usize) {
    let _ = QUESTIONS_PER_SECTION.set(None, questions_for_card(total_bytes) as f64);
}

/// Every ranking tunable, for the tuning API's listing.
pub static RANKING: [&Tunable; 1] = [&QUESTIONS_PER_SECTION];

#[cfg(test)]
mod tests {
    use super::*;

    /// **A card of more than 64 GiB scans six questions a ranked section, any
    /// smaller four** — BlackWorld's 71.2 GiB, the 3090's 24 and the 4090
    /// Mobile's 16.
    #[test]
    fn the_questions_follow_the_cards_size() {
        assert_eq!(questions_for_card(76_454_510_592), 6);
        assert_eq!(questions_for_card(64 * GIB + 1), 6);
        assert_eq!(questions_for_card(64 * GIB), 4);
        assert_eq!(questions_for_card(25_769_803_776), 4);
        assert_eq!(questions_for_card(17_171_480_576), 4);
    }
}
