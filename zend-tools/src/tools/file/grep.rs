//! file_grep tool — regular-expression search over file contents.

use std::collections::HashMap;
use std::sync::Arc;

use doc_units::render::scope;
use doc_units::Doc;
use regex::RegexBuilder;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use validator::Validate;
use zend_vfs::vfs::GrepOutcome;
use zend_vfs::VfsStore;

use super::{stores_for, FileError, Paging};
use crate::{RegisteredTool, Replay, Tool, ToolContext};

/// Matching lines per page.
pub const GREP_PAGE_HITS: usize = 40;

/// Hits taken from any one file before moving on. A generated file with a
/// thousand matches would otherwise fill the whole result and hide every other
/// file that matched — and "which files contain this" is usually the question.
pub const MAX_HITS_PER_FILE: usize = 20;

/// Hard ceiling on a single scan, across all files.
pub const MAX_TOTAL_HITS: usize = 600;

/// Longest line returned intact. A minified bundle is one 200 KB line, and a
/// single hit on it would otherwise be larger than the whole rest of the result.
/// `git_grep` clips with the same rule, so the two searches read alike.
pub(crate) const MAX_LINE_CHARS: usize = 400;

#[derive(Deserialize, JsonSchema, Validate)]
pub struct GrepRequest {
    /// Regular expression to search for (Rust `regex` syntax — `\b`, `[A-Z]`,
    /// `foo|bar`, `^fn `). A plain string works as itself. Required. An empty
    /// one is refused by [`FileGrep::run`] with the tools that do what it was
    /// reaching for, not by a length rule whose refusal names only the rule.
    // At most 2,048 characters, the bound `tool_constraints.yaml` gives the
    // grammar: a pattern that runs on past it has gone round in circles (one
    // went 107,862 characters, `host.*timer\|…\|host.*hurricane`), and the
    // prompt never sees the bound, so calibration does not move.
    #[validate(length(max = 2048))]
    pub pattern: String,
    /// The repository to search, or `*` to search every repository in the
    /// workspace. Required.
    #[validate(length(min = 1))]
    pub repo: String,
    /// Restrict the search to paths beginning with this prefix, relative to
    /// each repository searched (e.g. `candle-nn/src/`). Omit to search whole
    /// repositories.
    pub prefix: Option<String>,
    /// Match without regard to case. Defaults to false (case-sensitive), which
    /// is what searching for a Rust identifier wants.
    pub ignore_case: Option<bool>,
    /// Page of results, from 1 — 1 to start. When the response's
    /// `paging.next_page` is set, pass it here for the following page.
    /// Required, as on every paged tool (see `file_list`'s `page`).
    #[validate(range(min = 1))]
    #[schemars(range(min = 1))]
    pub page: u32,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct GrepMatch {
    /// Relative to the group's repository.
    pub path: String,
    /// 1-based line number.
    pub line: u32,
    /// The anchor of the part of the file the hit is in, as `file_read` names
    /// it (`KehT`), so the part can be read with `part` or edited by it.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub part: String,
    /// The hit's line in that part, from `+1`: what an edit of it names.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub at: String,
    /// The part's scope: its code path (`impl Act > fn summary`) or its first
    /// line.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub scope: String,
    /// The matching line, trimmed of trailing whitespace and truncated if very
    /// long.
    pub text: String,
    /// Present only when this session has edited the file, so the hit is in the
    /// session's copy rather than in what is on disk.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub modified: bool,
}

/// One repository's matching lines.
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct RepoMatches {
    pub repo: String,
    pub matches: Vec<GrepMatch>,
}

#[derive(Serialize)]
pub struct GrepResponse {
    /// Matching lines grouped by repository, in the workspace's order — the
    /// repository is what a `file_read` of a hit names, and with `*` the hits
    /// span several.
    pub repos: Vec<RepoMatches>,
    /// Paged across every group, in the order shown.
    pub paging: Paging,
    /// How many files were actually scanned. Distinguishes "searched 4,000
    /// files and this pattern is genuinely absent" from "the prefix matched
    /// nothing, so nothing was searched".
    pub files_searched: usize,
    /// `true` when the scan hit a ceiling and the workspace may hold more
    /// matches than are reported. Across every repository (`*`) each gets a
    /// share of the ceiling, so each is represented; narrow with one `repo`,
    /// `prefix` or a tighter pattern to see the rest.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
}

pub struct FileGrep;

impl Tool for FileGrep {
    const NAME: &'static str = "file_grep";
    const DESCRIPTION: &'static str =
        "Search the CONTENTS of every file in the workspace for a string or regular \
         expression, and return the matching lines grouped by repo, each with its \
         file path and line number. `repo` is required: name one repository, or pass `*` to \
         search them all. Use for: finding where a function, type, constant or error \
         message is defined or used; checking whether something exists in the \
         codebase at all; tracing callers of an API; locating a config key, a magic \
         string, or a TODO. Triggered by \"where is X defined\", \"who calls\", \
         \"find all uses of\", \"search the code for\", \"does the codebase \
         contain\", \"grep for\", \"which file has\", \"find the string\". Takes a \
         regex (`^pub fn `, `Error::\\w+`, `foo|bar`), an optional path prefix to \
         narrow the search, and optional ignore_case. Returns the matches grouped by \
         repo — path, line number, the matching line, the anchor of the part of the file it \
         is in (`part`), its line in that part (`at`, `+30`) and the part's scope — paged, \
         with files_searched so an empty result is unambiguous. `page` is required and \
         counts from 1 — pass 1 to start, and the response's `paging.next_page` for the next. \
         THIS IS THE TOOL FOR FINDING CODE BY CONTENT — reach for it before guessing at \
         directory names with file_list. Use file_search to find a file by its NAME; use \
         file_read with a hit's `part` to see the part whole, and file_edit with it to \
         change it.";

    type Request = GrepRequest;
    type Response = GrepResponse;
    type Error = FileError;

    /// Reads files; writes nothing.
    fn replay(_req: &Self::Request) -> Replay {
        Replay::Safe
    }

    fn run(ctx: &ToolContext, req: GrepRequest) -> Result<GrepResponse, FileError> {
        // Measured twice in one evening: a worker wanting every file under a
        // prefix sent an empty pattern, and was told only "pattern: length".
        if req.pattern.trim().is_empty() {
            return Err(FileError::InvalidArguments(
                "the pattern is empty, and an empty pattern matches no line worth showing; to \
                 see the files under a path, use file_list, and to find a file by its name, \
                 file_search"
                    .to_string(),
            ));
        }
        // A bad pattern is the caller's to fix, and the regex crate's message
        // names the offending position — far more useful than "invalid regex".
        let re = RegexBuilder::new(&req.pattern)
            .case_insensitive(req.ignore_case.unwrap_or(false))
            .size_limit(1 << 20)
            .build()
            .map_err(|e| FileError::InvalidArguments(format!("invalid regex: {e}")))?;

        let prefix = req.prefix.as_deref().unwrap_or("");
        // One ceiling across the whole call, shared fairly between the
        // repositories it covers: each store scans with an even share of what
        // is left, so a budget an earlier repository did not use flows on to
        // the later ones. Filled first-come instead, a repository early in the
        // manifest with many matches took the whole ceiling and every later
        // one went unsearched — a workspace grep reported a word as absent
        // from a repository that held it 2,413 times.
        let stores = stores_for(ctx, &req.repo)?;
        let mut hits: Vec<(String, GrepMatch)> = Vec::new();
        let mut files_searched = 0usize;
        let mut truncated = false;
        for (i, (repo, store)) in stores.iter().enumerate() {
            let left = MAX_TOTAL_HITS - hits.len();
            let share = left / (stores.len() - i);
            let GrepOutcome {
                hits: found,
                files_searched: searched,
                truncated: clipped,
            } = store.grep(&re, prefix, MAX_HITS_PER_FILE, share);
            files_searched += searched;
            truncated |= clipped;
            hits.extend(found.into_iter().map(|h| {
                (
                    repo.clone(),
                    GrepMatch {
                        path: h.path,
                        line: h.line_no,
                        part: String::new(),
                        at: String::new(),
                        scope: String::new(),
                        text: truncate(&h.line),
                        modified: h.modified,
                    },
                )
            }));
        }

        let paging = Paging::of(hits.len(), req.page, GREP_PAGE_HITS);
        let mut page: Vec<(String, GrepMatch)> = hits
            .into_iter()
            .skip(paging.skipped())
            .take(GREP_PAGE_HITS)
            .collect();
        // Only the hits shown are placed in their parts: a file is carved once
        // however many of its hits the page holds.
        let stores: HashMap<&str, &Arc<VfsStore>> =
            stores.iter().map(|(r, s)| (r.as_str(), s)).collect();
        let mut docs: HashMap<(String, String), Option<Doc>> = HashMap::new();
        for (repo, hit) in &mut page {
            let doc = docs
                .entry((repo.clone(), hit.path.clone()))
                .or_insert_with(|| {
                    let text = stores.get(repo.as_str())?.read(&hit.path).ok()??;
                    Some(Doc::new(&hit.path, &text))
                });
            let Some(doc) = doc else { continue };
            if let Some(i) = doc.unit_at(hit.line as usize - 1) {
                let unit = &doc.units()[i];
                hit.part = unit.anchor.clone();
                hit.at = format!("+{}", hit.line as usize - unit.start);
                hit.scope = scope(doc, i);
            }
        }

        Ok(GrepResponse {
            repos: grouped(page),
            paging,
            files_searched,
            truncated,
        })
    }
}

/// `(repo, match)` pairs, already in order, as one group per run of a
/// repository.
fn grouped(pairs: impl IntoIterator<Item = (String, GrepMatch)>) -> Vec<RepoMatches> {
    let mut out: Vec<RepoMatches> = Vec::new();
    for (repo, hit) in pairs {
        match out.last_mut() {
            Some(group) if group.repo == repo => group.matches.push(hit),
            _ => out.push(RepoMatches {
                repo,
                matches: vec![hit],
            }),
        }
    }
    out
}

/// Clip a very long line, marking that it was clipped.
///
/// Counts characters rather than bytes and cuts on a character boundary: a
/// byte-wise cut through a multi-byte character would panic on the slice.
pub(crate) fn truncate(line: &str) -> String {
    if line.chars().count() <= MAX_LINE_CHARS {
        return line.to_string();
    }
    let cut: String = line.chars().take(MAX_LINE_CHARS).collect();
    format!("{cut} … [line truncated]")
}

pub const FILE_GREP: RegisteredTool = RegisteredTool::new::<FileGrep>();

#[cfg(test)]
mod tests {
    use super::{grouped, truncate, GrepMatch, RepoMatches, MAX_LINE_CHARS};

    fn hit(path: &str, line: u32) -> GrepMatch {
        GrepMatch {
            path: path.into(),
            line,
            part: String::new(),
            at: String::new(),
            scope: String::new(),
            text: "x".into(),
            modified: false,
        }
    }

    /// Consecutive hits of one repository are one group, in the order given.
    #[test]
    fn hits_are_grouped_by_repository_in_order() {
        let pairs = vec![
            ("a".to_string(), hit("x.rs", 1)),
            ("a".to_string(), hit("x.rs", 9)),
            ("b".to_string(), hit("y.rs", 2)),
        ];
        assert_eq!(
            grouped(pairs),
            [
                RepoMatches {
                    repo: "a".into(),
                    matches: vec![hit("x.rs", 1), hit("x.rs", 9)],
                },
                RepoMatches {
                    repo: "b".into(),
                    matches: vec![hit("y.rs", 2)],
                },
            ]
        );
    }

    #[test]
    fn a_short_line_is_returned_intact() {
        assert_eq!(truncate("fn main() {}"), "fn main() {}");
    }

    #[test]
    fn a_long_line_is_clipped_and_says_so() {
        let long = "x".repeat(MAX_LINE_CHARS + 50);
        let out = truncate(&long);
        assert!(out.ends_with(" … [line truncated]"), "{out}");
        assert_eq!(
            out.chars().count(),
            MAX_LINE_CHARS + " … [line truncated]".chars().count()
        );
    }

    /// A multi-byte character at the cut point must not panic, which a
    /// byte-indexed slice would.
    #[test]
    fn a_multibyte_line_cuts_on_a_character_boundary() {
        let long = "→".repeat(MAX_LINE_CHARS + 10);
        let out = truncate(&long);
        assert!(out.starts_with('→'));
    }
}
