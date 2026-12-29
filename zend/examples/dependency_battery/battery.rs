//! A battery's questions as its file commits them, and the checks that hold
//! them to the design (`docs/unbounded_agents.md` §9.12): the category
//! proportions the file declares, ids unique, every answer file present in
//! the repository, no expected item spelled in its own question, each
//! question's `names_file` flag the one its text gives, and every expected
//! item still in one of its answer files.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use anyhow::{bail, Context};
use serde::Deserialize;

use crate::direct::without_tests;

#[derive(Deserialize)]
pub struct Battery {
    /// Each category and how many questions of it the battery holds, fixed
    /// before any run: `battery.yaml`'s 43 direct, 43 transitive and 42
    /// architectural, or a smaller battery's own.
    pub categories: BTreeMap<String, usize>,
    pub questions: Vec<Question>,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct Question {
    pub id: String,
    pub category: String,
    pub question: String,
    /// What a correct answer must name; `a|b` accepts either spelling.
    pub expect: Vec<String>,
    /// The repository files that answer it, relative to the repository root.
    pub files: Vec<String>,
    /// Whether the question names one of its answer files.
    pub names_file: bool,
    /// Why the question is no longer asked, when it is not: kept as the battery
    /// committed it, held to the design's counts, and left out of every run
    /// and every check of its own files and answers.
    #[serde(default)]
    pub retired: Option<String>,
}

impl Battery {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_yaml::from_str(&text).context("parsing the battery")
    }
}

/// Whether `question` names `file`: its file name, or its stem where the stem
/// is distinctive enough to be a name rather than a word (a `mod.rs` or a
/// `lib.rs` is named by nothing short of its path).
pub fn names(question: &str, file: &str) -> bool {
    let q = question.to_lowercase();
    let base = file.rsplit('/').next().unwrap_or(file).to_lowercase();
    let stem = base.split('.').next().unwrap_or(&base);
    let generic = matches!(stem, "mod" | "lib" | "main" | "build");
    q.contains(&base) || (!generic && stem.len() >= 6 && q.contains(stem))
}

/// Whether `question` names any of its answer files.
pub fn names_any(question: &str, files: &[String]) -> bool {
    files.iter().any(|f| names(question, f))
}

/// Every way `battery` breaks the design, one line each; empty when it holds.
pub fn violations(battery: &Battery, repo: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for (category, &want) in &battery.categories {
        let got = battery
            .questions
            .iter()
            .filter(|q| &q.category == category)
            .count();
        if got != want {
            out.push(format!("{got} {category} questions, not {want}"));
        }
    }
    let mut ids = HashSet::new();
    for q in &battery.questions {
        if !ids.insert(q.id.as_str()) {
            out.push(format!("{}: id repeated", q.id));
        }
        if !battery.categories.contains_key(&q.category) {
            out.push(format!("{}: no category `{}`", q.id, q.category));
        }
        if q.retired.is_some() {
            continue;
        }
        if q.expect.is_empty() {
            out.push(format!("{}: expects nothing", q.id));
        }
        if q.files.is_empty() {
            out.push(format!("{}: names no answer file", q.id));
        }
        let text = q.question.to_lowercase();
        for item in &q.expect {
            for spelling in item.split('|').map(|s| s.trim().to_lowercase()) {
                if spelling.is_empty() {
                    out.push(format!("{}: an empty spelling in `{item}`", q.id));
                } else if text.contains(&spelling) {
                    out.push(format!("{}: the question spells `{spelling}`", q.id));
                }
            }
        }
        for f in &q.files {
            if !repo.join(f).is_file() {
                out.push(format!("{}: no file {f}", q.id));
            }
        }
        if q.names_file != names_any(&q.question, &q.files) {
            out.push(format!(
                "{}: names_file is {}, the text says {}",
                q.id, q.names_file, !q.names_file
            ));
        }
    }
    out
}

/// Every answer of `battery` the repository at `repo` no longer holds, one
/// line each; empty when every question still has the answer it was written
/// against.
///
/// **A file can stay while its answer leaves it.** [`violations`] holds each
/// answer file to existing; this holds each expected item to being in one of
/// them — some spelling of it in a file's path or its text, case-insensitive,
/// as an answer is scored — and a direct question's function to standing, by
/// name, in every one of its answer files outside their tests: its definition
/// and each caller. A file the repository lacks is [`violations`]' to report.
pub fn stale(battery: &Battery, repo: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for q in battery.questions.iter().filter(|q| q.retired.is_none()) {
        let held: Vec<(String, String)> = q
            .files
            .iter()
            .filter_map(|f| {
                let text = std::fs::read_to_string(repo.join(f)).ok()?;
                Some((f.to_lowercase(), text))
            })
            .collect();
        // Compared with every run of whitespace as one space, on both sides: a
        // document rewrapped across a line break still holds the phrase.
        let flat: Vec<String> = held
            .iter()
            .map(|(_, text)| one_space(&text.to_lowercase()))
            .collect();
        for item in &q.expect {
            let found = item
                .split('|')
                .map(|s| one_space(&s.to_lowercase()))
                .any(|s| {
                    held.iter()
                        .zip(&flat)
                        .any(|((path, _), text)| path.contains(&s) || text.contains(&s))
                });
            if !found {
                out.push(format!("{}: `{item}` is in none of its answer files", q.id));
            }
        }
        // A question generated by rule names its function as `function
        // \`name\``; a battery's other direct questions ask after a file.
        let function = q
            .question
            .split_once("function `")
            .and_then(|(_, rest)| rest.split_once('`'))
            .map(|(name, _)| name);
        if let Some(name) = function {
            for (path, text) in &held {
                if !without_tests(text).contains(name) {
                    out.push(format!("{}: `{name}` is not in {path}", q.id));
                }
            }
        }
    }
    out
}

/// `text` with every run of whitespace — a line break and its indent included
/// — as one space, and none at either end.
fn one_space(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `lines` less those about a question not in `asked`: a line about a question
/// begins with its id and a colon. Empty `asked` keeps every line.
fn about_asked(lines: Vec<String>, battery: &Battery, asked: &[String]) -> Vec<String> {
    if asked.is_empty() {
        return lines;
    }
    let ids: HashSet<&str> = battery.questions.iter().map(|q| q.id.as_str()).collect();
    lines
        .into_iter()
        .filter(|l| match l.split_once(':') {
            Some((id, _)) if ids.contains(id) => asked.iter().any(|a| a == id),
            _ => true,
        })
        .collect()
}

/// `battery`, or every way it breaks the design or no longer has the answers
/// it was written against. The design's counts are the whole battery's; a
/// question's own checks — its files there, its answers in them — are made
/// only for the questions in `asked`, every one when it is empty, so a run of
/// the questions that still stand is not refused for one whose files are gone.
pub fn checked(battery: Battery, repo: &Path, asked: &[String]) -> anyhow::Result<Battery> {
    let v = about_asked(violations(&battery, repo), &battery, asked);
    if !v.is_empty() {
        bail!("the battery breaks its design:\n  {}", v.join("\n  "));
    }
    let s = about_asked(stale(&battery, repo), &battery, asked);
    if !s.is_empty() {
        bail!(
            "the battery's answers have left their files:\n  {}",
            s.join("\n  ")
        );
    }
    Ok(battery)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::names as names_item;

    fn repo() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
    }

    #[test]
    fn a_question_names_a_file_by_its_name_or_a_distinctive_stem() {
        assert!(names(
            "Where is `tier_fits` in span_geometry.rs?",
            "a/span_geometry.rs"
        ));
        assert!(names(
            "What does the span_geometry module check?",
            "a/span_geometry.rs"
        ));
        assert!(!names(
            "Where is the boundary checked?",
            "a/span_geometry.rs"
        ));
        assert!(
            !names("Which module holds it?", "a/mod.rs"),
            "`mod` is a word"
        );
        assert!(
            !names("Where does the scan run?", "a/scan.rs"),
            "a short stem is a word"
        );
    }

    /// **The committed battery holds to its design**: 43, 43 and 42 questions,
    /// every answer file in the repository, nothing it expects spelled in the
    /// question, each `names_file` as its text gives it.
    #[test]
    fn the_committed_battery_holds_to_its_design() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/dependency_battery/battery.yaml");
        let battery = Battery::load(&path).unwrap();
        let want: BTreeMap<String, usize> =
            [("architectural", 42), ("direct", 43), ("transitive", 43)]
                .into_iter()
                .map(|(c, n)| (c.to_string(), n))
                .collect();
        assert_eq!(battery.categories, want);
        let v = violations(&battery, &repo());
        assert!(v.is_empty(), "{}", v.join("\n"));
        // Every question is asked but the one whose function is gone.
        let retired = battery.questions.iter().filter(|q| q.retired.is_some());
        assert_eq!(retired.map(|q| q.id.as_str()).collect::<Vec<_>>(), ["d13"]);
    }

    /// **An item is named by its own name and not by a name that contains
    /// it**: a file of the same name in another folder, a file whose name
    /// ends with it, an identifier it is the tail or the head of, the
    /// question's own verb.
    #[test]
    fn a_committed_item_is_not_named_by_a_name_that_contains_it() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/dependency_battery/battery.yaml");
        let battery = Battery::load(&path).unwrap();
        // A question's id, the item's place in its `expect`, answers that
        // name the item, and answers that do not.
        type Case = (
            &'static str,
            usize,
            &'static [&'static str],
            &'static [&'static str],
        );
        let cases: [Case; 15] = [
            (
                "d13",
                0,
                &["candle-conversation/src/substrate/residence.rs"],
                &["candle-conversation/src/scheduler/gap_residence.rs"],
            ),
            (
                "d24",
                0,
                &["candle-core/src/display.rs"],
                &["zenj/src/deck/display.rs"],
            ),
            (
                "d28",
                0,
                &["zend/src/session/diag/splice.rs"],
                &[
                    "scheduler/own_layers/splice.rs",
                    "scheduler/piece_splice.rs",
                ],
            ),
            (
                "d30",
                0,
                &["kv_cache/chunked/sequence_ops/alloc.rs"],
                &[
                    "kv_cache/chunked/alloc/chunk_alloc.rs",
                    "gap/lease_alloc.rs",
                ],
            ),
            (
                "d33",
                1,
                &["scheduler/decode/failure.rs"],
                &[
                    "zenj/src/sim/judge/failure.rs",
                    "scheduler/decode/tests_failure.rs",
                ],
            ),
            (
                "d40",
                0,
                &["web/src/mock/npcd/data.rs"],
                &["projection/resolver/metadata.rs", "tests/test_data.rs"],
            ),
            (
                "t01",
                2,
                &[
                    "the `summed` function",
                    "`section_score`",
                    "sig_v2/lock_score.rs",
                ],
                &["the layers' locks are summed for the section"],
            ),
            (
                "t20",
                0,
                &[
                    "`WorkingSet::boundary` takes it",
                    "ws.boundary(placed)",
                    "the `opening_pending` flag",
                ],
                &["the resolver's `working_set_boundary()` reports it"],
            ),
            (
                "a08",
                0,
                &["substrate/seg-<id>.log", "`seg-0000000001.log`"],
                &["substrate/substrate.log"],
            ),
            (
                "a09",
                1,
                &[
                    "`__CUDA_ARCH__ >= 890`",
                    "quantized/math/type_conversion.cuh",
                ],
                &["candle-kernels/src/device_caps.cuh"],
            ),
            (
                "a13",
                0,
                &[
                    "`conv_id` mints it",
                    "`threads::conv_id(owner, thread, name)`",
                    "`conv_id()`",
                ],
                &[
                    "`owner_of(conv_id)` parses it",
                    "`run_conv_id`",
                    "its conv_id: &str",
                ],
            ),
            (
                "a17",
                1,
                &["`check` in names.rs", "`names::check`", "`check(name)`"],
                &["a precheck() of the name", "it checks the name"],
            ),
            (
                "a20",
                0,
                &[
                    "`PAGE_TOKENS = 32`",
                    "the host defines PAGE_TOKENS = 32",
                    "(PAGE_TOKENS)",
                    "pages::PAGE_TOKENS",
                    "on the host — PAGE_TOKENS",
                ],
                &[
                    "`V2_PAGE_TOKENS`",
                    "the kernels' V2_PAGE_TOKENS",
                    "`K_PAGE_TOKENS`",
                ],
            ),
            (
                "a21",
                0,
                &[
                    "`QUESTION_WINDOW`",
                    "QUESTION_WINDOW = 64",
                    "the constant QUESTION_WINDOW is shared",
                ],
                &[
                    "three_phase/question_window.rs",
                    "`question_window.rs`",
                    "question_window(user_half)",
                ],
            ),
            (
                "a41",
                2,
                &[
                    "the Rust `WorkHeader`",
                    "the header type WorkHeader",
                    "rings::WorkHeader",
                ],
                &["`CpuWorkHeader`", "struct CpuWorkHeader"],
            ),
        ];
        for (id, at, named, not_named) in cases {
            let q = battery.questions.iter().find(|q| q.id == id).unwrap();
            let item = &q.expect[at];
            for answer in named {
                assert!(names_item(answer, item), "{id}: {answer:?} names it");
            }
            for answer in not_named {
                assert!(
                    !names_item(answer, item),
                    "{id}: {answer:?} does not name it"
                );
            }
        }
    }

    /// **A question's own checks are the asked questions'**: a missing file
    /// of `b` is reported when every question is asked and when `b` is, and
    /// not when only `a` is; the design's counts are checked whole.
    #[test]
    fn a_questions_own_checks_are_made_only_when_it_is_asked() {
        let battery: Battery = serde_yaml::from_str(
            "categories: { direct: 3 }\nquestions:\n  - { id: a, category: direct, question: q, expect: [x], files: [Cargo.toml], names_file: false }\n  - { id: b, category: direct, question: q, expect: [y], files: [gone.rs], names_file: false }\n",
        )
        .unwrap();
        let v = violations(&battery, &repo());
        let all = about_asked(v.clone(), &battery, &[]);
        assert!(all.contains(&"b: no file gone.rs".to_string()), "{all:?}");
        let b = about_asked(v.clone(), &battery, &["b".to_string()]);
        assert!(b.contains(&"b: no file gone.rs".to_string()), "{b:?}");
        let a = about_asked(v, &battery, &["a".to_string()]);
        assert_eq!(a, vec!["2 direct questions, not 3".to_string()]);
    }

    /// **The depth-1 battery holds to its design**: 15, 3 and 6 questions over
    /// the workspace's root files, its other repositories' named from the
    /// candle checkout.
    #[test]
    fn the_depth1_battery_holds_to_its_design() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples/dependency_battery/battery_depth1.yaml");
        let battery = Battery::load(&path).unwrap();
        assert_eq!(battery.questions.len(), 24);
        let v = violations(&battery, &repo());
        assert!(v.is_empty(), "{}", v.join("\n"));
    }

    /// **The described battery asks for the direct questions' functions without
    /// naming one**: the same answer files and expected items under the same
    /// numbers, and no question spelling its function, or a word of an answer.
    #[test]
    fn the_described_battery_names_no_function() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/dependency_battery");
        let described = Battery::load(&dir.join("battery_described.yaml")).unwrap();
        let v = violations(&described, &repo());
        assert!(v.is_empty(), "{}", v.join("\n"));
        let named = Battery::load(&dir.join("battery.yaml")).unwrap();
        let direct: Vec<&Question> = named
            .questions
            .iter()
            .filter(|q| q.category == "direct")
            .collect();
        assert_eq!(direct.len(), described.questions.len());
        for (d, x) in direct.iter().zip(&described.questions) {
            assert_eq!(d.id[1..], x.id[1..]);
            assert_eq!((&d.expect, &d.files), (&x.expect, &x.files), "{}", x.id);
            let function = d
                .question
                .split_once("function `")
                .and_then(|(_, rest)| rest.split_once('`'))
                .map(|(name, _)| name)
                .unwrap();
            assert!(!x.question.contains(function), "{} names it", x.id);
        }
    }

    /// **Every committed question still has the answer it was written
    /// against**: each expected item in one of its answer files, each direct
    /// question's function in every one of them outside their tests.
    #[test]
    fn the_batteries_answers_are_still_in_their_files() {
        let mut v = Vec::new();
        for name in [
            "battery.yaml",
            "battery_depth1.yaml",
            "battery_described.yaml",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("examples/dependency_battery")
                .join(name);
            let battery = Battery::load(&path).unwrap();
            v.extend(
                stale(&battery, &repo())
                    .into_iter()
                    .map(|l| format!("{name}: {l}")),
            );
        }
        assert!(v.is_empty(), "{}", v.join("\n"));
    }

    /// **An answer that has left its files is stale**: an item the file no
    /// longer spells, and a direct question's function its caller no longer
    /// names outside its tests.
    #[test]
    fn an_answer_that_left_its_files_is_stale() {
        let battery: Battery = serde_yaml::from_str(
            "categories: { direct: 1, transitive: 1 }\nquestions:\n  - { id: a, category: direct, question: 'Where is the function `no_such_function_here` defined?', expect: [Cargo.toml], files: [Cargo.toml], names_file: false }\n  - { id: b, category: transitive, question: q, expect: ['workspace|members', 'not_a_word_in_it_anywhere'], files: [Cargo.toml], names_file: false }\n",
        )
        .unwrap();
        assert_eq!(
            stale(&battery, &repo()),
            [
                "a: `no_such_function_here` is not in cargo.toml",
                "b: `not_a_word_in_it_anywhere` is in none of its answer files",
            ]
        );
    }

    /// **A phrase wrapped across a line break is still the phrase.** A
    /// rewrapped document must not read as an answer that left its file.
    #[test]
    fn whitespace_runs_compare_as_one_space() {
        assert_eq!(
            one_space("the means of\n  prediction.\r\n"),
            "the means of prediction."
        );
        assert!(one_space("call it the means of\nprediction").contains("means of prediction"));
        assert_eq!(one_space("  \n\t "), "");
    }

    /// **A question in a category the battery does not declare, or a count
    /// off the declared one, breaks it.**
    #[test]
    fn a_category_off_its_declared_count_breaks_the_battery() {
        let battery: Battery = serde_yaml::from_str(
            "categories: { direct: 2 }\nquestions:\n  - { id: a, category: direct, question: q, expect: [x], files: [Cargo.toml], names_file: false }\n  - { id: b, category: odd, question: q, expect: [y], files: [Cargo.toml], names_file: false }\n",
        )
        .unwrap();
        let v = violations(&battery, &repo());
        assert!(
            v.contains(&"1 direct questions, not 2".to_string()),
            "{v:?}"
        );
        assert!(v.contains(&"b: no category `odd`".to_string()), "{v:?}");
    }
}
