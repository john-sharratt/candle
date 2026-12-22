//! A search's text is bounded, and the executor refuses past the bound the
//! grammar closes it at (`zend/src/prompts/tool_constraints.yaml`): 2,048
//! characters for `file_grep`'s and `git_grep`'s pattern, 512 for
//! `file_search`'s, `journal_grep`'s and `web_search`'s text.

mod harness;

use serde_json::{json, Value};
use zend_tools::Grants;

use harness::REPO;

/// Each search's tool, the field its text goes in, the most characters it
/// takes, and the rest of a call that otherwise passes validation.
fn searches() -> Vec<(&'static str, &'static str, usize, Value)> {
    vec![
        (
            "file_grep",
            "pattern",
            2048,
            json!({"repo": REPO, "page": 1}),
        ),
        (
            "git_grep",
            "pattern",
            2048,
            json!({"repo": REPO, "page": 1}),
        ),
        (
            "file_search",
            "query",
            512,
            json!({"repo": REPO, "page": 1}),
        ),
        ("journal_grep", "pattern", 512, json!({"journal": "self"})),
        ("web_search", "query", 512, json!({})),
    ]
}

/// **At the bound a search is taken; one character past it, refused for the
/// field.** At the bound a call may still fail — no such repository, no
/// journal, no search key — but never for its arguments.
#[test]
fn a_search_past_its_bound_is_refused_for_the_field() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = harness::workspace_ctx(dir.path()).granting(Grants::ALL);
    for (tool, field, max, rest) in searches() {
        let call = |len: usize| {
            let mut args = rest.clone();
            args[field] = json!("a".repeat(len));
            harness::invoke_with_ctx(tool, args, &ctx)
        };
        let at = call(max);
        assert_ne!(at["error"], "invalid_arguments", "{tool} at {max}: {at}");
        let past = harness::expect_error(&call(max + 1), "invalid_arguments");
        assert!(past.contains(field), "{tool} past {max}: {past}");
    }
}
