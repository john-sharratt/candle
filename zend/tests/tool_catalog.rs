//! Tool-catalog integration tests that don't need a GPU or model.
//!
//! These exercise the orchestrator pieces in isolation:
//!
//! - `install_tool_catalog` adds one section per registered tool to the
//!   dialogue layer's `system_prompt`, switches the layer's section
//!   selection to `TopK`, and returns the `(name, SectionId, json_line)`
//!   triples in registry order.
//!
//! - `extract_tool_calls` parses Hermes-format `<tool_call>` blocks
//!   from a model response and skips malformed ones.
//!
//! - `format_tool_responses` wraps each result in
//!   `<tool_response>...</tool_response>`.
//!
//! - `run_tool` dispatches via the registry and returns either the
//!   tool's typed response or the canonical error JSON shape.
//!
//! Running on CPU only is intentional: this layer should be tested
//! independently of the inference engine so failures localise to the
//! tool plumbing rather than the BDP scoring or model.

use serde_json::{json, Value};

use candle_conversation::projection::{self, SystemPromptItem};
use zend::tools::{
    extract_tool_calls, format_tool_responses, install_tool_catalog, run_tool, run_tool_calls,
    Dispatch, ToolCall, ToolResult,
};
use zend_tools::{registry, ToolContext};

const PROJECTION_YAML: &str = include_str!("../src/prompts/projection.yaml");

/// Parse the bundled projection.yaml the same way the daemon does.
fn build_test_projection() -> projection::Builder {
    // The bundled YAML uses `kind: template` items (system_open,
    // tools_open, etc.) so the parser needs a `Dialect`; ChatML is
    // the closest standard analogue to Qwen3's tokens for resolving
    // the template strings.
    let dialect = candle_conversation::models::Dialect::chat_ml();
    projection::Builder::from_yaml_with_vars_and_dialect(
        PROJECTION_YAML,
        &[("workspace", "test"), ("model", "test-model")],
        Some(&dialect),
    )
    .expect("projection.yaml must parse")
}

/// Find the dialogue layer's `tools` collection — top-level OR embedded as a
/// section-tree node (the catalog sits under the `no_think` selector, so it is
/// a prefix-transparent tree-collection node rather than a top-level item).
fn tools_collection(builder: &projection::Builder) -> Option<&projection::SectionCollection> {
    for it in &builder.schema().system_prompt.items {
        match it {
            SystemPromptItem::Collection(c) if c.name == "tools" => return Some(c),
            SystemPromptItem::SectionTree(t) => {
                for n in &t.nodes {
                    if let Some(tc) = &n.collection {
                        if tc.collection.name == "tools" {
                            return Some(&tc.collection);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Helper: count tool sections currently in the dialogue layer's
/// `tools` collection (the canonical default-branch members).
fn n_tools_in_collection(builder: &projection::Builder) -> usize {
    tools_collection(builder).map_or(0, |c| c.sections.len())
}

// ── install_tool_catalog ─────────────────────────────────────────────────────

#[test]
fn install_tool_catalog_adds_one_section_per_registered_tool() {
    let mut builder = build_test_projection();
    let _dialogue = builder.id_for_layer("dialogue").expect("dialogue layer");

    let n_before = n_tools_in_collection(&builder);
    let n_tools_in_registry = registry::all_tools().len();

    let installed = install_tool_catalog(&mut builder).unwrap();

    assert_eq!(
        installed.len(),
        n_tools_in_registry,
        "every registered tool must appear in the installed catalog",
    );

    let n_after = n_tools_in_collection(&builder);
    assert_eq!(n_after, n_before + n_tools_in_registry);
}

#[test]
fn install_tool_catalog_uses_existing_yaml_collection_topk() {
    // The YAML declares the tools collection with `selection: top_k k: 3`.
    // After install, that selection rule must be unchanged — the catalog
    // is appended to the existing collection rather than redefining it.
    let mut builder = build_test_projection();
    let _dialogue = builder.id_for_layer("dialogue").expect("dialogue layer");
    install_tool_catalog(&mut builder).unwrap();

    let coll = tools_collection(&builder).expect("tools collection must exist");
    match coll.selection {
        projection::SelectionRule::TopK { k } => {
            assert!(k >= 1, "top-k must keep at least one tool");
        }
        ref other => panic!("expected TopK selection on tools collection, got {other:?}"),
    }
}

#[test]
fn install_tool_catalog_returns_section_ids_in_registry_order() {
    let mut builder = build_test_projection();
    let _dialogue = builder.id_for_layer("dialogue").expect("dialogue layer");

    let installed = install_tool_catalog(&mut builder).unwrap();
    // `install_tool_catalog` walks the resolved tool-definition catalog
    // (`tool_def::all()`, sorted by name) and installs one section per tool in
    // that order, so the returned triples must match the catalog iteration order.
    let catalog_names: Vec<&str> = zend::tool_def::all()
        .iter()
        .map(|d| d.name.as_str())
        .collect();

    let installed_names: Vec<String> = installed.iter().map(|(n, _, _)| n.clone()).collect();

    assert_eq!(
        installed_names, catalog_names,
        "install order must match tool-definition catalog iteration order",
    );
}

/// The file tools — `file_search`, `file_grep`, `file_read`, `file_list`,
/// `file_edit` and `write` — the two web tools, the journal's two readers and
/// its note are marked mandatory on the `tools` collection, so they project on
/// every turn on top of the belief top-k. Finding is in the set alongside
/// reading because a turn holding only the read pair answers "where is this" by
/// guessing, editing because a coding turn's next call is so often an edit that
/// a projection leaving it out mid-reply left the model without it, `write`
/// because the edit tool cannot create a file, the web pair because a tool
/// shown only by name is one the model concludes it does not have, the journal
/// readers because the journal's entries point at them every round, and the
/// note because the grammar may hold a round's first call to it.
#[test]
fn install_tool_catalog_marks_the_mandatory_tools() {
    let mut builder = build_test_projection();
    let installed = install_tool_catalog(&mut builder).unwrap();
    let coll = tools_collection(&builder).expect("tools collection must exist");
    let mut names: Vec<&str> = installed
        .iter()
        .filter(|(_, id, _)| coll.mandatory.contains(id))
        .map(|(n, _, _)| n.as_str())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "file_edit",
            "file_grep",
            "file_list",
            "file_read",
            "file_search",
            "journal_grep",
            "journal_note",
            "journal_read",
            "web_fetch",
            "web_search",
            "write"
        ]
    );
}

#[test]
fn install_tool_catalog_emits_valid_hermes_json_lines() {
    let mut builder = build_test_projection();
    let _dialogue = builder.id_for_layer("dialogue").expect("dialogue layer");
    let installed = install_tool_catalog(&mut builder).unwrap();

    // The catalog deliberately emits a flat
    // `{"name", "description", "parameters"}` shape — see the doc on
    // `render_tool_json_line` in zend/src/tools.rs for the rationale
    // (Qwen3-A3B's "function" key echo + token-count savings).
    for (name, _, json_line) in &installed {
        let parsed: Value = serde_json::from_str(json_line.trim_end())
            .unwrap_or_else(|e| panic!("tool {name:?} produced invalid JSON: {e}"));
        assert_eq!(parsed["name"], *name, "tool {name:?} name mismatch");
        assert!(
            parsed["description"].is_string(),
            "tool {name:?} missing description",
        );
        assert!(
            parsed["parameters"].is_object(),
            "tool {name:?} parameters not an object",
        );
    }
}

#[test]
fn install_tool_catalog_leaves_static_sections_untouched() {
    // The framing sections (mode, frame, grounding, tools_intro,
    // tools_outro) must remain top-level always-emit sections — outside
    // the `tools` collection.
    let mut builder = build_test_projection();
    let _dialogue = builder.id_for_layer("dialogue").expect("dialogue layer");
    let n_top_before = builder
        .schema()
        .system_prompt
        .items
        .iter()
        .filter(|it| matches!(it, SystemPromptItem::Section(_)))
        .count();
    install_tool_catalog(&mut builder).unwrap();
    let n_top_after = builder
        .schema()
        .system_prompt
        .items
        .iter()
        .filter(|it| matches!(it, SystemPromptItem::Section(_)))
        .count();
    assert_eq!(
        n_top_before, n_top_after,
        "top-level static sections must not move when tools are installed",
    );
    // And the static content-section names are all still findable.
    // (`mode`, `system_open`/`system_close`, `tools_open`/`tools_close`
    // are `kind: template` items now and don't appear in the section
    // name map — see `projection.yaml`.)
    // (`grounding` / `grounding_no_tools` are commented out in projection.yaml.)
    // (`frame` is now the `assistant` option of the `persona` selector, not a
    // standalone section — see `projection.yaml`.)
    for name in ["history_stance", "tools_overview"] {
        assert!(
            builder.id_for_system_section(name).is_some(),
            "static section {name:?} must still resolve",
        );
    }
}

/// **A turn with no tools is told so where the tools would stand**: the section
/// emits only when the turn's catalog is empty, after `</tools>` and ahead of
/// the workspace map, and the two slots sum to 1,024 positions, so the
/// knowledge base behind them stands where it stood. It opens no call block,
/// which would teach the form it denies.
#[test]
fn a_turn_with_no_tools_is_told_so_where_the_tools_would_stand() {
    let builder = build_test_projection();
    let items = &builder.schema().system_prompt.items;
    let tools = items
        .iter()
        .find_map(|it| match it {
            SystemPromptItem::Collection(c) if c.name == "tools" => Some(c.id),
            _ => None,
        })
        .expect("a tools collection");
    let at = |name: &str| {
        items
            .iter()
            .position(|it| matches!(it, SystemPromptItem::Section(s) if s.name == name))
            .unwrap_or_else(|| panic!("no section {name:?}"))
    };
    let section = |name: &str| match &items[at(name)] {
        SystemPromptItem::Section(s) => s,
        _ => unreachable!("found as a section"),
    };
    let none = section("tools_none");
    assert_eq!(none.depends_on_unconfigured, Some(tools));
    assert_eq!(
        (none.depends_on, none.depends_on_configured),
        (None, None),
        "nothing else gates it"
    );
    assert_eq!(at("tools_none"), at("tools_close") + 1);
    assert_eq!(at("workspace_map"), at("tools_none") + 1);
    assert_eq!(
        none.min_tokens + section("workspace_map").min_tokens,
        1024,
        "the knowledge base does not move"
    );
    assert!(none
        .content
        .starts_with("# Tools\n\nYou have no tools for this answer:"));
    assert!(!none.content.contains("<tool") && !none.content.contains('`'));
}

/// Every turn — ingested or live — is sealed under the dialogue persona.
/// Ingested turns are borrowed into dialogue projections, and borrowed K/V
/// carries the framing it was computed under: turns sealed under a second,
/// summarizer persona made a dialogue answer the ingest's request instead of the
/// user's. Pin that the schema offers the dialogue frame and its no-tools
/// wording alone — no frame of another kind anything could select — and no
/// worked summarize examples to stuff.
#[test]
fn persona_offers_only_the_dialogue_frame() {
    let builder = build_test_projection();
    let nodes: Vec<_> = builder
        .schema()
        .system_prompt
        .section_trees()
        .flat_map(|t| t.nodes.iter())
        .collect();
    let persona = nodes
        .iter()
        .find(|n| n.name == "persona")
        .expect("section_tree has a `persona` node");
    let opt_ids: Vec<&str> = persona.options.iter().map(|o| o.id.as_str()).collect();
    assert_eq!(
        opt_ids,
        vec!["assistant", "assistant_no_tools"],
        "persona options: {opt_ids:?}"
    );
    assert!(
        nodes.iter().all(|n| n.name != "summarize_examples"),
        "no worked summarize examples — stuffed into an ingest prefix they teach \
         every borrowed turn to summarize",
    );
}

// ── extract_tool_calls ───────────────────────────────────────────────────────

#[test]
fn extract_recognises_single_call() {
    let text = r#"<tool_call>
{"name": "datetime", "arguments": {"timezone": "UTC"}}
</tool_call>"#;
    let calls = extract_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "datetime");
    assert_eq!(calls[0].arguments["timezone"], "UTC");
}

#[test]
fn extract_recognises_multiple_calls_across_one_response() {
    let text = r#"
The user wants two things:

<tool_call>
{"name": "datetime", "arguments": {}}
</tool_call>

then

<tool_call>
{"name": "calculator", "arguments": {"expression": "5 + 3"}}
</tool_call>
"#;
    let calls = extract_tool_calls(text);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "datetime");
    assert_eq!(calls[1].name, "calculator");
}

#[test]
fn extract_skips_malformed_blocks() {
    let text = r#"
<tool_call>not json</tool_call>
<tool_call>{}</tool_call>
<tool_call>{"name": "datetime", "arguments": {}}</tool_call>
<tool_call>{"arguments": {}}</tool_call>
"#;
    // Only the third block has both valid JSON and a non-empty name.
    let calls = extract_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "datetime");
}

#[test]
fn extract_handles_no_calls() {
    let text = "Just a normal model response with no tool blocks.";
    let calls = extract_tool_calls(text);
    assert!(calls.is_empty());
}

// ── run_tool ─────────────────────────────────────────────────────────────────

#[test]
fn run_tool_unknown_returns_error_shape() {
    let ctx = ToolContext::default();
    let call = ToolCall {
        name: "definitely_not_a_tool".to_string(),
        arguments: json!({}),
    };
    let resp = run_tool(&ctx, &call);
    assert_eq!(resp["error"], "unknown_tool");
    assert!(resp["detail"]
        .as_str()
        .unwrap()
        .contains("definitely_not_a_tool"));
}

#[test]
fn run_tool_datetime_succeeds_on_empty_args() {
    let ctx = ToolContext::default();
    let call = ToolCall {
        name: "datetime".to_string(),
        arguments: json!({}),
    };
    let resp = run_tool(&ctx, &call);
    assert!(resp.get("error").is_none(), "datetime errored: {resp:?}");
}

#[test]
fn run_tool_calculator_succeeds_on_simple_expression() {
    let ctx = ToolContext::default();
    let call = ToolCall {
        name: "calculator".to_string(),
        arguments: json!({"expression": "2 + 2"}),
    };
    let resp = run_tool(&ctx, &call);
    assert!(resp.get("error").is_none(), "calculator errored: {resp:?}",);
}

#[test]
fn run_tool_calculator_errors_on_invalid_expression() {
    let ctx = ToolContext::default();
    let call = ToolCall {
        name: "calculator".to_string(),
        arguments: json!({"expression": "💀💀💀"}),
    };
    let resp = run_tool(&ctx, &call);
    // Either tool-specific error or invalid_arguments — both are "error"
    // shapes and the model can react.
    assert!(
        resp.get("error").is_some(),
        "expected calculator to error on garbage, got: {resp:?}",
    );
}

#[test]
fn run_tool_validation_failure_returns_invalid_arguments() {
    let ctx = ToolContext::default();
    // calculator requires `expression`; passing the wrong field type
    // should trigger serde or validator failure → invalid_arguments.
    let call = ToolCall {
        name: "calculator".to_string(),
        arguments: json!({"expression": ""}),
    };
    let resp = run_tool(&ctx, &call);
    // Either invalid_arguments OR a tool-specific code that signals
    // empty input is unacceptable — both are "error" shapes.
    assert!(resp.get("error").is_some());
}

// ── run_tool_calls + format_tool_responses ───────────────────────────────────

#[test]
fn run_tool_calls_dispatches_each_in_order() {
    let ctx = ToolContext::default();
    let calls = vec![
        ToolCall {
            name: "datetime".to_string(),
            arguments: json!({}),
        },
        ToolCall {
            name: "calculator".to_string(),
            arguments: json!({"expression": "1 + 1"}),
        },
    ];
    let results = run_tool_calls(&ctx, calls, Dispatch::Live);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].call.name, "datetime");
    assert_eq!(results[1].call.name, "calculator");
}

#[test]
fn format_tool_responses_produces_one_block_per_result() {
    let results = vec![
        ToolResult {
            call: ToolCall {
                name: "datetime".to_string(),
                arguments: Value::Null,
            },
            response: json!({"iso": "2026-05-09"}),
        },
        ToolResult {
            call: ToolCall {
                name: "calculator".to_string(),
                arguments: Value::Null,
            },
            response: json!({"result": 4}),
        },
    ];
    let formatted = format_tool_responses(&results).text();
    let n_open = formatted.matches("<tool_response>").count();
    let n_close = formatted.matches("</tool_response>").count();
    assert_eq!(n_open, 2);
    assert_eq!(n_close, 2);
    assert!(formatted.contains("\"iso\":\"2026-05-09\""));
    assert!(formatted.contains("\"result\":4"));
}

/// Each block's bytes run from its `<tool_response>` to the end of its
/// `</tool_response>`, label included, newline excluded.
#[test]
fn each_tool_block_names_its_bytes() {
    let result = |name: &str, response: Value| ToolResult {
        call: ToolCall {
            name: name.to_string(),
            arguments: Value::Null,
        },
        response,
    };
    let results = vec![result("a", json!(1)), result("b", json!("two"))];
    let (text, blocks) = zend::tools::format_tool_blocks(&results);
    let text = text.text();
    assert_eq!(
        blocks.iter().map(|b| &text[b.clone()]).collect::<Vec<_>>(),
        [
            "<tool_response>[1/2 a]\n1</tool_response>",
            "<tool_response>[2/2 b]\ntwo</tool_response>",
        ]
    );
    let (one, blocks) = zend::tools::format_tool_blocks(&results[..1]);
    assert_eq!(
        &one.text()[blocks[0].clone()],
        "<tool_response>1</tool_response>"
    );
}

#[test]
fn format_tool_responses_escapes_nested_json_correctly() {
    let results = vec![ToolResult {
        call: ToolCall {
            name: "x".to_string(),
            arguments: Value::Null,
        },
        // Nested object, ensures serde_json::to_string handles it without
        // breaking the <tool_response> wrapping.
        response: json!({
            "nested": { "deep": { "value": "hello" } },
            "array": [1, 2, 3],
        }),
    }];
    let formatted = format_tool_responses(&results).text();
    assert!(formatted.starts_with("<tool_response>"));
    assert!(formatted.contains("</tool_response>"));
    assert!(formatted.contains("\"nested\""));
}

/// The bundled schema's belief gates, resolved the way projection does it, for
/// every belief-driven group. Each declares a `score_threshold` and must keep
/// it verbatim. `repo_map/structure` and `code_reading/scopes` are not among
/// them: they are filled from the dialogue's working set, not by belief.
#[test]
fn bundled_schema_belief_gates_resolve_from_the_right_source() {
    use candle_conversation::models::Dialect;
    use candle_conversation::projection::Builder;
    const YAML: &str = include_str!("../src/prompts/projection.yaml");
    let dialect = Dialect::chat_ml();
    let builder = Builder::from_yaml_with_vars_and_dialect(
        YAML,
        &[("workspace", "proj"), ("model", "test-model")],
        Some(&dialect),
    )
    .expect("bundled projection.yaml parses");
    let schema = builder.schema();
    let mut seen = std::collections::BTreeMap::new();
    for layer in &schema.layers {
        for group in layer.groups.iter().filter(|g| g.is_belief_driven()) {
            let cfg = group.belief_config(32);
            seen.insert(
                format!("{}/{}", layer.name, group.name),
                (cfg.min_score, cfg.evict_score),
            );
        }
    }
    for working_set_group in ["repo_map/structure", "code_reading/scopes"] {
        assert!(
            !seen.contains_key(working_set_group),
            "{working_set_group} is a working-set group, not belief-driven: {seen:?}",
        );
    }

    // The early band is a GRACE window: it must never sit above the steady one,
    // or the opening tokens of a turn are gated harder than the rest. Every
    // bundled group inherits `early_window_tokens: 0`, which makes its early
    // band inert — so this guards any group that turns one on.
    for layer in &schema.layers {
        for group in layer.groups.iter().filter(|g| g.is_belief_driven()) {
            let cfg = group.belief_config(32);
            if cfg.early_window_tokens == 0 {
                continue;
            }
            assert!(
                cfg.early_min_score <= cfg.min_score,
                "{}/{}: early_min_score {} > min_score {}",
                layer.name,
                group.name,
                cfg.early_min_score,
                cfg.min_score,
            );
        }
    }
}
