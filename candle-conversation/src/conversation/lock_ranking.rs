//! From one question's lock scores over the pool's turns to its files: a file
//! takes its best section, and an answer ranks behind every file scoring
//! strictly higher (`docs/provenance_selection_v2.md` §5.4).

use std::collections::BTreeMap;

/// A knowledge-base section's file path, from its stream's debug name
/// (`shared/files/<path>@<digest>#<range>`); `None` for a stream that is not a
/// file's section.
pub fn kb_file_path(debug_name: &str) -> Option<&str> {
    let name = debug_name.strip_prefix("shared/files/")?;
    name.split(['@', '#']).next()
}

/// A knowledge-base path's depth below its repository, as the ingest's
/// `max_depth` counts it: a repository's root file is 1, a file one folder
/// below it 2.
pub fn kb_depth(path: &str) -> usize {
    path.split('/').count().saturating_sub(1)
}

/// Each file's best score among its sections: `paths[t]` is turn `t`'s file,
/// `scores[t]` its score.
pub fn file_scores<'a>(paths: &[&'a str], scores: &[u32]) -> BTreeMap<&'a str, u32> {
    let mut files: BTreeMap<&str, u32> = BTreeMap::new();
    for (&p, &s) in paths.iter().zip(scores) {
        let best = files.entry(p).or_insert(0);
        *best = (*best).max(s);
    }
    files
}

/// The best rank, from 1, of any of `answers` among `files` — every file
/// scoring strictly higher ranks above it; `None` when no answer is a file of
/// the pool with a run at θ. A score of 0 is no lock, so it is no rank: among
/// a pool that locks nothing, it would tie every file for first.
pub fn answer_rank(files: &BTreeMap<&str, u32>, answers: &[String]) -> Option<usize> {
    answers
        .iter()
        .filter_map(|a| files.get(a.as_str()))
        .filter(|&&s| s > 0)
        .map(|&s| 1 + files.values().filter(|&&o| o > s).count())
        .min()
}

/// The `n` best files, best first, a tie by path.
pub fn top_files<'a>(files: &BTreeMap<&'a str, u32>, n: usize) -> Vec<(&'a str, u32)> {
    let mut all: Vec<(&str, u32)> = files.iter().map(|(&p, &s)| (p, s)).collect();
    all.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    all.truncate(n);
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sections_debug_name_names_its_file() {
        assert_eq!(
            kb_file_path("shared/files/candle/docs/a.md@9f3c#0-512"),
            Some("candle/docs/a.md")
        );
        assert_eq!(
            kb_file_path("shared/files/yenbot/Cargo.toml"),
            Some("yenbot/Cargo.toml")
        );
        assert_eq!(kb_file_path("system/prompt"), None);
    }

    #[test]
    fn a_paths_depth_is_counted_below_its_repository() {
        assert_eq!(kb_depth("candle/Cargo.toml"), 1);
        assert_eq!(kb_depth("candle/docs/a.md"), 2);
        assert_eq!(kb_depth("battle-cities/crates/sim/src/lib.rs"), 4);
    }

    /// **A file takes its best section; an answer ranks behind the files
    /// strictly above it, the best of several answers counting.**
    #[test]
    fn a_file_takes_its_best_section_and_ties_do_not_push_an_answer_down() {
        let paths = ["a", "b", "a", "c", "d"];
        let files = file_scores(&paths, &[3, 9, 7, 7, 0]);
        assert_eq!(
            files.into_iter().collect::<Vec<_>>(),
            vec![("a", 7), ("b", 9), ("c", 7), ("d", 0)]
        );
        let files = file_scores(&paths, &[3, 9, 7, 7, 0]);
        assert_eq!(answer_rank(&files, &["a".to_string()]), Some(2), "c ties a");
        assert_eq!(
            answer_rank(&files, &["d".to_string(), "b".to_string()]),
            Some(1)
        );
        assert_eq!(
            answer_rank(&files, &["e".to_string()]),
            None,
            "not in the pool"
        );
        assert_eq!(
            answer_rank(&files, &["d".to_string()]),
            None,
            "in the pool, but no run at θ"
        );
        let unlocked = file_scores(&["a", "b"], &[0, 0]);
        assert_eq!(answer_rank(&unlocked, &["a".to_string()]), None);
        assert_eq!(top_files(&files, 3), vec![("b", 9), ("a", 7), ("c", 7)]);
    }
}
