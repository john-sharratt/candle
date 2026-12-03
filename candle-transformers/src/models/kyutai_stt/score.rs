//! A transcript scored against what was said: both in LibriSpeech's form,
//! and the word error rate between them.

/// LibriSpeech's form: upper case, letters and apostrophes, one space apart.
pub fn normalize(text: &str) -> Vec<String> {
    text.to_uppercase()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '\'' {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Word-level edit distance from `got` to `want`, over `want`'s length.
pub fn word_error_rate(got: &[String], want: &[String]) -> f64 {
    let mut row: Vec<usize> = (0..=got.len()).collect();
    for (i, w) in want.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, g) in got.iter().enumerate() {
            let here = row[j + 1];
            row[j + 1] = (prev + usize::from(w != g)).min(row[j] + 1).min(here + 1);
            prev = here;
        }
    }
    row[got.len()] as f64 / want.len().max(1) as f64
}

/// The word error rate of `want` heard somewhere inside `got`: the best over
/// every stretch of `got`, so words heard before and after it cost nothing.
pub fn word_error_rate_within(got: &[String], want: &[String]) -> f64 {
    let mut best = word_error_rate(&[], want);
    for start in 0..got.len() {
        for end in start + 1..=got.len() {
            best = best.min(word_error_rate(&got[start..end], want));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<String> {
        normalize(s)
    }

    /// The edit distance counts a substitution, an insertion and a deletion one
    /// word each.
    #[test]
    fn the_word_error_rate_counts_edits_per_reference_word() {
        assert_eq!(word_error_rate(&w("a b c d"), &w("a b c d")), 0.0);
        assert_eq!(word_error_rate(&w("a x c d"), &w("a b c d")), 0.25);
        assert_eq!(word_error_rate(&w("a b c"), &w("a b c d")), 0.25);
        assert_eq!(word_error_rate(&w("a b c d e"), &w("a b c d")), 0.25);
        assert_eq!(
            normalize("Mister Quilter's, apostle."),
            ["MISTER", "QUILTER'S", "APOSTLE"]
        );
    }

    /// **Within a longer transcript, only the best stretch counts**: words
    /// around the reference cost nothing, and an edit inside it costs one.
    #[test]
    fn the_rate_within_scores_the_best_stretch() {
        assert_eq!(
            word_error_rate_within(&w("x y a b c d z"), &w("a b c d")),
            0.0
        );
        assert_eq!(word_error_rate_within(&w("x a q c d"), &w("a b c d")), 0.25);
        assert_eq!(word_error_rate_within(&w(""), &w("a b")), 1.0);
    }
}
