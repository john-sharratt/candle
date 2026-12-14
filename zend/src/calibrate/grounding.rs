//! Whether a calibration's questions name what its section holds.
//!
//! A draft asks about the names its section shows — "where is `tier_fits`
//! defined?" — so every name a question puts in backticks is in the section's
//! text, or at least in its file's. A draft that did not see its section
//! names things the file never holds: `MetalBackend::zeros` and `WaveConfig`
//! asked of files with neither (BlackWorld, 2026-12-04). Checked against the
//! sealed text, a set's names tell a sound calibration from one guessed at,
//! without a model reading either.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// The shortest name checked: shorter spans (`a`, `x`, `0`) are found in any
/// text and tell nothing.
const MIN_NAME: usize = 3;

/// Metadata key a calibration carries: its set's [`Grounding`] as JSON, taken
/// at its seal against its section's sealed text. A calibration run starts
/// only from a set that is not invented (`docs/calibration_experience.md` §2).
pub const GROUNDING_KEY: &str = "calibration_grounding";

/// How many of a set's names its section and its file hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grounding {
    /// The distinct names the questions put in backticks, as checked.
    pub names: usize,
    pub in_section: usize,
    pub in_file: usize,
}

impl Grounding {
    /// Under half its names are anywhere in the file: the set was guessed.
    pub fn invented(&self) -> bool {
        self.names >= MIN_SET && self.in_file * 2 < self.names
    }

    /// Its names are the file's, but under half of them are in its own
    /// section: it asks about another section's content.
    pub fn elsewhere(&self) -> bool {
        self.names >= MIN_SET && !self.invented() && self.in_section * 2 < self.names
    }

    /// The grounding a calibration's [`GROUNDING_KEY`] value holds; `None` for
    /// one that does not parse.
    pub fn of_value(value: &str) -> Option<Self> {
        serde_json::from_str(value).ok()
    }

    /// The value [`GROUNDING_KEY`] keeps.
    pub fn value(&self) -> String {
        serde_json::to_string(self).expect("a grounding encodes")
    }
}

/// The fewest names a set is judged by: fewer could all be a purpose
/// question's path.
const MIN_SET: usize = 3;

/// The name a backticked span refers to, as a text holding it would spell it:
/// the last segment of a path (`Tensor::zeros` → `zeros`, `cfg.window` →
/// `window`), without a call's parentheses, generics or a macro's `!`. `None`
/// for a file path, a span with spaces, or one shorter than [`MIN_NAME`].
pub fn name_of(span: &str) -> Option<String> {
    let span = span.trim();
    if span.contains('/') || span.contains(char::is_whitespace) {
        return None;
    }
    let base = span
        .split(['(', '<', '['])
        .next()
        .unwrap_or(span)
        .trim_end_matches('!');
    let last = base
        .rsplit("::")
        .next()
        .unwrap_or(base)
        .rsplit('.')
        .find(|s| !s.is_empty())
        .unwrap_or(base);
    let is_ident = last.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    (is_ident && last.len() >= MIN_NAME && !last.chars().all(|c| c.is_ascii_digit()))
        .then(|| last.to_string())
}

/// Every name `questions` put in backticks, distinct, in order.
pub fn names_in(questions: &[String]) -> BTreeSet<String> {
    questions
        .iter()
        .flat_map(|q| q.split('`').skip(1).step_by(2))
        .filter_map(name_of)
        .collect()
}

/// How many of `questions`' names `section` and `file` hold.
pub fn grounding(questions: &[String], section: &str, file: &str) -> Grounding {
    let names = names_in(questions);
    Grounding {
        names: names.len(),
        in_section: names
            .iter()
            .filter(|n| section.contains(n.as_str()))
            .count(),
        in_file: names.iter().filter(|n| file.contains(n.as_str())).count(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qs(lines: &[&str]) -> Vec<String> {
        lines.iter().map(|s| s.to_string()).collect()
    }

    /// **A span names what a text would spell**: a path's last segment,
    /// without call, generics or macro marks; a file path, a phrase or a
    /// short span names nothing.
    #[test]
    fn a_span_names_what_a_text_would_spell() {
        assert_eq!(name_of("tier_fits").as_deref(), Some("tier_fits"));
        assert_eq!(name_of("Tensor::zeros()").as_deref(), Some("zeros"));
        assert_eq!(name_of("Vec<u8>").as_deref(), Some("Vec"));
        assert_eq!(name_of("cfg.window").as_deref(), Some("window"));
        assert_eq!(name_of("anyhow::bail!").as_deref(), Some("bail"));
        assert_eq!(name_of("CHUNK_SIZE").as_deref(), Some("CHUNK_SIZE"));
        assert_eq!(name_of("zend-vfs/src/read/mod.rs"), None);
        assert_eq!(name_of("a b"), None);
        assert_eq!(name_of("ab"), None);
        assert_eq!(name_of("1024"), None);
        assert_eq!(name_of("--port"), None);
    }

    /// **A grounding reads back from its metadata value as it was written**;
    /// a value that is not one reads as none.
    #[test]
    fn a_grounding_reads_back_from_its_value() {
        let g = Grounding {
            names: 4,
            in_section: 1,
            in_file: 4,
        };
        assert_eq!(g.value(), r#"{"names":4,"in_section":1,"in_file":4}"#);
        assert_eq!(Grounding::of_value(&g.value()), Some(g));
        assert_eq!(Grounding::of_value("invented"), None);
    }

    /// **A set's names are every backticked span, once each.**
    #[test]
    fn a_sets_names_are_its_backticked_spans_once_each() {
        let names = names_in(&qs(&[
            "Where is `tier_fits` defined, and what calls `Arena::new()`?",
            "What does `tier_fits` return?",
            "What is `zend/src/a.rs` for?",
        ]));
        assert_eq!(
            names.into_iter().collect::<Vec<_>>(),
            vec!["new".to_string(), "tier_fits".to_string()]
        );
    }

    /// **Names the section holds are grounded; names only the file holds ask
    /// about another section; names neither holds were guessed.**
    #[test]
    fn grounding_tells_sound_from_elsewhere_from_invented() {
        let section = "fn tier_fits() {}\nstruct Arena;\nconst SPAN: usize = 3;";
        let file =
            format!("{section}\nfn floor_guard() {{}}\nfn weight_zone() {{}}\nfn lower() {{}}");
        let sound = grounding(
            &qs(&[
                "What is `tier_fits`?",
                "What is `Arena`?",
                "What is `SPAN`?",
            ]),
            section,
            &file,
        );
        assert_eq!(
            sound,
            Grounding {
                names: 3,
                in_section: 3,
                in_file: 3
            }
        );
        assert!(!sound.invented() && !sound.elsewhere());
        let elsewhere = grounding(
            &qs(&["`floor_guard`?", "`weight_zone`?", "`lower`?", "`Arena`?"]),
            section,
            &file,
        );
        assert_eq!(
            elsewhere,
            Grounding {
                names: 4,
                in_section: 1,
                in_file: 4
            }
        );
        assert!(elsewhere.elsewhere() && !elsewhere.invented());
        let invented = grounding(
            &qs(&["`MetalBackend::zeros`?", "`WaveConfig`?", "`tier_fits`?"]),
            section,
            &file,
        );
        assert_eq!(
            invented,
            Grounding {
                names: 3,
                in_section: 1,
                in_file: 1
            }
        );
        assert!(invented.invented() && !invented.elsewhere());
        let few = grounding(&qs(&["`MetalBackend`?"]), section, &file);
        assert!(!few.invented() && !few.elsewhere());
    }
}
