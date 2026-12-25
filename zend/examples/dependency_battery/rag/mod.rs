//! Arm R1's retrieval: the retrieval-augmented baseline of
//! `docs/unbounded_agents.md` §9.12. The repository's text files
//! (`corpus.rs`) are indexed by BM25 (`bm25.rs`) over identifier terms
//! (`tokens.rs`); a question's ranking is read back from disk best first and
//! packed under the token budget (`context.rs`) into the prompt ahead of the
//! question. A document's terms are its path's and its text's, so a question
//! that names a file meets it by name too. Arm R2 is handed the same ranking
//! filled to the memory's budget in the model's tokens (`token_budget.rs`).

pub mod bm25;
pub mod context;
pub mod corpus;
pub mod token_budget;
pub mod tokens;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Context as _;

use bm25::Index;
use context::{pack, Packed, RetrievedFile, BUDGET_CHARS};
use corpus::{text_of, walk};
use token_budget::{pack_tokens, Count};
use tokens::terms;

/// The repository's index, and where its files are read back from.
pub struct Retriever {
    repo: PathBuf,
    index: Index,
}

impl Retriever {
    /// Index every admitted file of `repo` not under one of `exclude`.
    pub fn build(repo: &Path, exclude: &[PathBuf]) -> anyhow::Result<Self> {
        let repo = fs::canonicalize(repo).with_context(|| format!("finding {}", repo.display()))?;
        let exclude: Vec<PathBuf> = exclude
            .iter()
            .filter_map(|x| fs::canonicalize(x).ok())
            .collect();
        let mut index = Index::default();
        walk(&repo, &exclude, |rel, text| {
            let mut t = terms(&rel);
            t.extend(terms(text));
            index.add(rel, &t);
        })?;
        Ok(Self { repo, index })
    }

    /// The files indexed.
    pub fn files(&self) -> usize {
        self.index.len()
    }

    /// `question`'s BM25 ranking read back from disk, best first: each file's
    /// rank, path, score and text. A file that cannot be read as text keeps
    /// its rank and is left out.
    fn ranked<'a>(
        &'a self,
        question: &str,
    ) -> impl Iterator<Item = (u32, String, f64, String)> + 'a {
        let ranked = self.index.rank(&terms(question));
        ranked
            .into_iter()
            .enumerate()
            .filter_map(move |(i, (doc, score))| {
                let rel = self.index.path(doc);
                let raw = fs::read(self.repo.join(rel)).ok()?;
                let text = text_of(&raw)?.to_string();
                Some((i as u32 + 1, rel.to_string(), score, text))
            })
    }

    /// `question`'s files block: its BM25 ranking read back best first and
    /// packed under [`BUDGET_CHARS`].
    pub fn retrieve(&self, question: &str) -> Packed {
        pack(self.ranked(question), BUDGET_CHARS)
    }

    /// `question`'s files block for R2: the same ranking, packed under
    /// `budget` tokens as `count` counts them (`token_budget.rs`), and the
    /// tokens it came to.
    pub fn retrieve_tokens(
        &self,
        question: &str,
        budget: usize,
        count: &dyn Count,
    ) -> anyhow::Result<(Packed, usize)> {
        pack_tokens(self.ranked(question), budget, count)
    }
}

impl Retriever {
    /// `paths`, repository-relative and best first, read back and packed under
    /// [`BUDGET_CHARS`] as [`Retriever::retrieve`] packs its ranking. A path
    /// that cannot be read as text is left out.
    pub fn pack_paths(&self, paths: &[String]) -> Packed {
        self.pack_paths_under(paths, BUDGET_CHARS)
    }

    /// `paths` packed as [`Retriever::pack_paths`] packs them, under `budget`
    /// characters.
    pub fn pack_paths_under(&self, paths: &[String], budget: usize) -> Packed {
        let read = paths.iter().enumerate().filter_map(|(i, rel)| {
            let raw = fs::read(self.repo.join(rel)).ok()?;
            let text = text_of(&raw)?.to_string();
            Some((i as u32 + 1, rel.clone(), 0.0, text))
        });
        pack(read, budget)
    }
}

/// `files` with each answer file of `expected` marked; whether any was.
pub fn mark(files: &mut [RetrievedFile], expected: &[String]) -> bool {
    for f in files.iter_mut() {
        f.answer_file = expected.iter().any(|e| e.replace('\\', "/") == f.path);
    }
    files.iter().any(|f| f.answer_file)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A question retrieves the file that spells what it asks about**, by
    /// a compound word's parts, and the answer file is marked as the hit.
    #[test]
    fn a_question_retrieves_and_marks_its_answer_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/span.rs"),
            "/// Whether the tier fits below the weight floor.\nfn tier_fits() {}\n",
        )
        .unwrap();
        fs::write(root.join("src/other.rs"), "fn unrelated() {}\n").unwrap();
        fs::write(root.join("battery.yaml"), "expect: [tier_fits, span.rs]\n").unwrap();
        let r = Retriever::build(root, &[root.join("battery.yaml")]).unwrap();
        assert_eq!(r.files(), 2);
        let mut p = r.retrieve("Which function checks that the tier fits?");
        assert_eq!(p.files.len(), 1);
        assert_eq!(
            (p.files[0].path.as_str(), p.files[0].rank),
            ("src/span.rs", 1)
        );
        assert!(p
            .text
            .starts_with("=== src/span.rs ===\n/// Whether the tier fits"));
        assert!(mark(&mut p.files, &["src/span.rs".to_string()]));
        assert!(p.files[0].answer_file);
        assert!(!mark(&mut p.files, &["src/other.rs".to_string()]));
    }

    /// A count of one token a character.
    struct Chars;

    impl Count for Chars {
        fn tokens(&self, text: &str) -> anyhow::Result<usize> {
            Ok(text.chars().count())
        }

        fn prefix(&self, text: &str, tokens: usize) -> anyhow::Result<usize> {
            Ok(context::first_chars(text, tokens).len())
        }
    }

    /// **R2 is handed R1's ranking, as far as its own budget reaches**: under
    /// a budget of tokens that holds both files it carries both, in R1's
    /// order and under R1's headers; under one that holds the first and part
    /// of the second, the second is cut there.
    #[test]
    fn the_token_budget_fills_from_the_same_ranking() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/span.rs"), "fn tier_fits() {}\n").unwrap();
        fs::write(root.join("src/tier.rs"), "// the tier\n").unwrap();
        let r = Retriever::build(root, &[]).unwrap();
        let question = "Which function checks that the tier fits?";
        let r1 = r.retrieve(question);
        let (r2, tokens) = r.retrieve_tokens(question, 1_000, &Chars).unwrap();
        assert_eq!(r2, r1);
        assert_eq!(tokens, r1.text.chars().count());
        assert_eq!(r1.files.len(), 2);
        let first = context::header(&r1.files[0].path).chars().count() + r1.files[0].chars + 2;
        let head = context::header(&r1.files[1].path).chars().count() + 2;
        let (cut, tokens) = r
            .retrieve_tokens(question, first + head + 3, &Chars)
            .unwrap();
        assert_eq!(tokens, first + head + 3);
        assert_eq!(
            cut.files
                .iter()
                .map(|f| (f.path.as_str(), f.cut))
                .collect::<Vec<_>>(),
            vec![
                (r1.files[0].path.as_str(), false),
                (r1.files[1].path.as_str(), true)
            ]
        );
        assert_eq!(cut.files[1].chars, 3);
    }

    /// **Selected paths pack in the order given**, under the same budget and
    /// headers as a ranking; a path that is not there is left out and keeps
    /// its place in the numbering, as a ranking's unreadable file does.
    #[test]
    fn selected_paths_pack_in_their_order() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/a.rs"), "fn a() {}\n").unwrap();
        fs::write(root.join("src/b.rs"), "fn b() {}\n").unwrap();
        let r = Retriever::build(root, &[]).unwrap();
        let p = r.pack_paths(&[
            "src/b.rs".to_string(),
            "src/gone.rs".to_string(),
            "src/a.rs".to_string(),
        ]);
        assert_eq!(
            p.text,
            "=== src/b.rs ===\nfn b() {}\n\n\n=== src/a.rs ===\nfn a() {}\n\n\n"
        );
        assert_eq!(
            p.files
                .iter()
                .map(|f| (f.rank, f.path.as_str()))
                .collect::<Vec<_>>(),
            vec![(1, "src/b.rs"), (3, "src/a.rs")]
        );
    }
}
