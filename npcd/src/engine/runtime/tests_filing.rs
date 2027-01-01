//! Tests of a character's files, against a small world of the tests' own over HTTP
//! (`docs/world_workspace.md` §6.1).

use super::*;

#[cfg(test)]
mod tests {
    use axum::extract::{Path as At, State};
    use axum::routing::post;
    use axum::{Json, Router};
    use candle_conversation::stencil::{ParamType, ToolSpec};
    use tokio::net::TcpListener;

    use super::super::tests_support::tests::{act, embody, vaulted, WORLD};
    use super::*;
    use crate::engine::act::parse;
    use crate::engine::tools::{specs_within, ACT_VALUE_TOKENS};

    const NPC: u64 = 7;

    type Asked = Arc<Mutex<Vec<(String, Value)>>>;

    async fn answer(
        State(asked): State<Asked>,
        At((of, what)): At<(String, String)>,
        Json(fields): Json<Value>,
    ) -> Json<Value> {
        let path = fields["path"].as_str().unwrap_or_default().to_string();
        asked.lock().unwrap().push((what.clone(), fields));
        Json(match (of.as_str(), what.as_str()) {
            ("jobs", _) => json!({"jobs": []}),
            _ if path.starts_with("std/")
                && ["write", "edit", "delete"].contains(&what.as_str()) =>
            {
                json!({"refused": "std is not yours to write."})
            }
            (_, "list") => {
                json!({"entries": [{"path": "std/count", "size": 10, "writable": false, "about": "counts"}]})
            }
            (_, "read") => json!({"text": "one\ntwo\n", "version": "4", "lines": 2}),
            (_, "grep") => json!({"lines": [{"path": "std/count", "line": 3, "text": "--shelf"}]}),
            (_, "search") => json!({"files": [{"path": "std/count", "about": "counts"}]}),
            (_, "write") => json!({"version": "5", "faults": [{"line": 2, "text": "no shelf 6"}]}),
            (_, "edit") => json!({"version": "6", "faults": []}),
            _ => json!({"version": "7"}),
        })
    }

    /// A character in a world that keeps files, and what that world was asked of them.
    async fn keeping() -> (Arc<Runtime>, Asked) {
        let asked = Asked::default();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = Router::new()
            .route("/workspace/:of/:what", post(answer))
            .with_state(asked.clone());
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let rt = vaulted();
        embody(&rt, NPC, "b", "green-room");
        rt.views
            .follow([(WORLD, &json!({"attached": base, "workspace": true}))]);
        rt.hear_of_jobs(NPC).await;
        asked.lock().unwrap().clear();
        (rt, asked)
    }

    async fn did(rt: &Runtime, tool: &'static str, args: Value) -> Recorded {
        rt.perform(NPC, &act(tool, args), None).await.recorded
    }

    /// **Each tool is one call to the world**, with the fields it takes, and its answer is
    /// what the character reads.
    #[tokio::test]
    async fn each_tool_asks_the_world_once() {
        let (rt, asked) = keeping().await;
        let last = || {
            let mut asked = asked.lock().unwrap();
            assert_eq!(asked.len(), 1, "{asked:?}");
            asked.pop().unwrap()
        };
        let me = NPC.to_string();
        let check = async |tool, args, answer: &str, what: &str, fields: Value| {
            let recorded = did(&rt, tool, args).await;
            assert!(recorded.landed, "{recorded:?}");
            assert_eq!(recorded.answer, answer);
            let mut wanted = fields;
            wanted["for"] = json!(me);
            assert_eq!(last(), (what.to_string(), wanted));
        };
        check(
            "file_list",
            json!({}),
            "- std/count (10 bytes, read only): counts",
            "list",
            json!({"path": ""}),
        )
        .await;
        check(
            "file_grep",
            json!({"pattern": " --shelf", "prefix": "std/"}),
            "std/count:3: --shelf",
            "grep",
            json!({"path": "std/", "pattern": " --shelf", "most": 100}),
        )
        .await;
        check(
            "file_search",
            json!({"query": "counting"}),
            "- std/count: counts",
            "search",
            json!({"path": "", "words": "counting", "most": 20}),
        )
        .await;
        check(
            "file_write",
            json!({"path": "mine/both", "content": "  count 4\n"}),
            "Saved mine/both. This is wrong with it:\n  line 2: no shelf 6",
            "write",
            json!({"path": "mine/both", "text": "  count 4\n"}),
        )
        .await;
        check(
            "file_edit",
            json!({"path": "mine/both", "old": "  count 4", "text": ""}),
            "Saved mine/both. No fault was found in it.",
            "edit",
            json!({"path": "mine/both", "old": "  count 4", "new": "", "all": false}),
        )
        .await;
        // What it last saw of a file goes with what it writes over it.
        check(
            "file_read",
            json!({"path": "mine/both", "lines": "1-2"}),
            "mine/both, lines 1 to 2 of 2:\none\ntwo",
            "read",
            json!({"path": "mine/both", "from": 1, "lines": 2}),
        )
        .await;
        check(
            "file_write",
            json!({"path": "mine/both", "content": "x"}),
            "Saved mine/both. This is wrong with it:\n  line 2: no shelf 6",
            "write",
            json!({"path": "mine/both", "text": "x", "version": "4"}),
        )
        .await;
        check(
            "file_delete",
            json!({"path": "mine/both"}),
            "mine/both is gone.",
            "delete",
            json!({"path": "mine/both"}),
        )
        .await;
    }

    /// A refusal is the world's own line, and what was written is not in the feed.
    #[tokio::test]
    async fn a_refusal_is_read() {
        let (rt, _asked) = keeping().await;
        let args = json!({"path": "std/count", "content": "mine now"});
        let refused = did(&rt, "file_write", args).await;
        assert!(!refused.landed);
        assert_eq!(refused.answer, "std is not yours to write.");
        assert!(
            refused.feed.starts_with("file_write — std/count "),
            "{}",
            refused.feed
        );
        assert!(!refused.feed.contains("mine now"));
    }

    /// **A workspace's tools are offered in place of the desk's of the same names**, with
    /// their own fields, and a call written by that grammar is read as it was written.
    #[tokio::test]
    async fn its_own_tools_are_offered_and_read_back() {
        let (rt, _asked) = keeping().await;
        let specs = specs_within(Mode::Physical, &rt.within(NPC));
        let fields = |name: &str| -> Vec<(String, bool)> {
            let named: Vec<&ToolSpec> = specs.iter().filter(|s| s.name == name).collect();
            assert_eq!(named.len(), 1, "`{name}` is offered {} times", named.len());
            let params = named[0].params.iter();
            params.map(|p| (p.name.clone(), p.required)).collect()
        };
        let own = |names: &[(&str, bool)]| -> Vec<(String, bool)> {
            names.iter().map(|(n, r)| (n.to_string(), *r)).collect()
        };
        assert_eq!(
            fields("file_edit"),
            own(&[
                ("path", true),
                ("old", true),
                ("text", true),
                ("all", false)
            ])
        );
        assert_eq!(fields("file_list"), own(&[("path", false)]));
        assert_eq!(
            fields("file_read"),
            own(&[("path", true), ("lines", false)])
        );
        let write = specs.iter().find(|s| s.name == "file_write").unwrap();
        let content = write.params.iter().find(|p| p.name == "content").unwrap();
        assert_eq!(content.ty, ParamType::String);
        assert!(content.max_tokens > Some(ACT_VALUE_TOKENS));

        let wrote = "<tool_call>\n{\"name\": \"file_list\", \"arguments\": {}}\n</tool_call>\n\
                     <tool_call>\n{\"name\": \"file_edit\", \"arguments\": {\"path\": \"mine/both\", \
                     \"old\": \"a\\n  b\", \"text\": \"\"}}\n</tool_call>";
        let parsed = parse(wrote, &specs);
        assert!(parsed.rejected.is_empty(), "{:?}", parsed.rejected);
        let tools: Vec<&str> = parsed.acts.iter().map(|a| a.tool).collect();
        assert_eq!(tools, ["file_list", "file_edit"]);
        assert_eq!(parsed.acts[1].args["old"], "a\n  b");
    }
}
