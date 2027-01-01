//! Tests of the missions of a character whose world has a workspace: they are the world's,
//! and npcd keeps none of them (`docs/world_workspace.md` §3). And of what such a
//! character looks up in its own journal.

use super::*;

#[cfg(test)]
mod tests {
    use candle_conversation::projection::FORCE_TOOL_SELECTOR;
    use candle_conversation::stencil::{compile, compile_action_loop, TestVocab, ToolCallEnvelope};
    use journal_core::transcript::{Filed, Part};
    use tempfile::TempDir;

    use super::super::tests_support::tests::{act, WORLD};
    use super::super::tests_working::tests::{playing, NPC};
    use super::*;
    use crate::authority::ops::OpReply;
    use crate::engine::journal::text;
    use crate::engine::mission::Origin as LodgedBy;
    use crate::engine::tools::{entry, member_of, show_within, specs_within, ACTS_PER_TURN};

    /// Words of the worlds with rooms, a table and its device.
    const OF_OTHER_WORLDS: [&str; 9] = [
        "report_done",
        "report_stuck",
        "report_rejected",
        "effector",
        "invoke",
        "scan",
        "table",
        "room",
        "rooms",
    ];

    async fn make(rt: &Runtime, tool: &'static str, args: Value) -> Recorded {
        rt.perform(NPC, &act(tool, args), None).await.recorded
    }

    /// **Nothing that it reads names a table, a room or a device of npcd's**: the tools it
    /// is shown and the line that calls it when all is quiet.
    #[tokio::test]
    async fn no_word_of_another_world_stands_in_its_prompt() {
        let (rt, _world) = playing().await;
        let mut selection = SelectionState::new();
        show_within(&mut selection, Mode::Physical, &rt.within(NPC));
        let shown = selection.get(FORCE_TOOL_SELECTOR).unwrap().to_string();
        let tools = WORKSPACE_ACTS.iter().chain(tools::CATALOG.iter());
        let mut read: Vec<String> = tools
            .filter(|t| shown.split(',').any(|m| m == member_of(t)))
            .map(entry)
            .collect();
        assert_eq!(read.len(), shown.split(',').count(), "{shown}");
        // No other act stands beside them: `tests_slot_sizes` counts these alone.
        let known = |m: &str| m.starts_with("tools/workspace/") || m == "tools/reflect";
        assert!(shown.split(',').all(known), "{shown}");
        for own in ["journal_grep", "journal_read", "mission_change"] {
            let member = format!("tools/workspace/{own}");
            assert!(shown.split(',').any(|m| m == member), "{shown}");
        }
        read.push(rt.nudge_for(NPC).unwrap());
        for text in read {
            let words = text.split(|c: char| !(c.is_alphanumeric() || c == '_'));
            for word in words.map(str::to_lowercase) {
                assert!(
                    !OF_OTHER_WORLDS.contains(&word.as_str()),
                    "`{word}` in: {text}"
                );
            }
        }
    }

    /// **All five can always be called**, in a grammar that compiles: whether there is a
    /// mission is the world's to know. In the quiet it has its idle thought.
    #[tokio::test]
    async fn every_mission_tool_is_offered_in_every_turn() {
        let (rt, _world) = playing().await;
        let specs = specs_within(Mode::Physical, &rt.within(NPC));
        let env = ToolCallEnvelope::qwen35();
        let spec = compile_action_loop(&specs, &env, ACTS_PER_TURN, "<|im_end|>", None).unwrap();
        compile(&spec, &TestVocab::new()).unwrap();
        let of_missions = specs.iter().filter(|s| s.name.starts_with("mission_"));
        // Which one is meant may be said of each that changes one, in words of its own.
        for spec in of_missions.clone().filter(|s| s.name != "mission_add") {
            let which = spec.params.iter().find(|p| p.name == "mission").unwrap();
            assert!(!which.required && which.enum_values.is_none(), "{}", spec.name);
        }
        let offered: Vec<&str> = of_missions.map(|s| s.name.as_str()).collect();
        assert_eq!(
            offered,
            [
                "mission_add",
                "mission_step",
                "mission_change",
                "mission_done",
                "mission_cancel"
            ]
        );
        rt.set_idle(NPC, Some("You would like to rest."));
        assert_eq!(
            rt.nudge_for(NPC).as_deref(),
            Some("You would like to rest.")
        );
    }

    /// **Each asks the world, with the fields it was called with**, and says what the world
    /// said of it; nothing of it stays in npcd, and a refusal is the world's own.
    #[tokio::test]
    async fn a_mission_is_changed_where_the_world_keeps_it() {
        let (rt, world) = playing().await;
        let add = json!({"name": "Count", "why": "to know", "steps": ["one", "two"]});
        let begun = make(&rt, "mission_add", add).await;
        assert!(begun.landed, "{begun:?}");
        assert_eq!(begun.answer, "add: taken");
        assert_eq!(
            begun.feed,
            format!("mission_add — Count; to know; one; two {LANDED} add: taken")
        );
        for (tool, args) in [
            ("mission_step", json!({"step": "one"})),
            (
                "mission_change",
                json!({"mission": "Count", "steps": ["two"]}),
            ),
            ("mission_done", json!({"found": "212"})),
        ] {
            assert!(make(&rt, tool, args).await.landed, "{tool}");
        }
        assert_eq!(
            world.asked("missions/add"),
            [json!({"for": "7", "name": "Count", "why": "to know", "steps": ["one", "two"]})]
        );
        assert_eq!(
            world.asked("missions/change"),
            [json!({"for": "7", "mission": "Count", "steps": ["two"]})]
        );
        let refused = make(&rt, "mission_cancel", json!({"why": "gone"})).await;
        assert!(!refused.landed);
        assert_eq!(refused.answer, "no mission is open");

        let (hosted, body) = rt.body_of(NPC).unwrap();
        assert!(!hosted.sim(|s| s.missions.is_on_mission(&body)));
        let who = OwnedPersona {
            world_id: WORLD.into(),
            ..OwnedPersona::default()
        };
        assert!(rt.place_persona(NPC, who).mission.is_none());
    }

    /// **npcd takes none for it, whoever asks**: what is lodged goes to the world.
    #[tokio::test]
    async fn npcd_lodges_no_mission_of_its_own_there() {
        let (rt, _world) = playing().await;
        let by = "u_op".to_string();
        let op = WorldOp::Lodge {
            npc: NPC,
            mission: Box::new(Mission::new("Hold it.", vec![], LodgedBy::Lodged { by })),
            start: true,
        };
        let reply = rt.world_write(WORLD, op).await.unwrap();
        assert!(
            matches!(reply, OpReply::Lodged { refused: true, .. }),
            "{reply:?}"
        );
    }

    /// **It finds its own words again**: what stands behind a line of its journal is found
    /// by a search and read whole, and the turn's row has the first line of it alone.
    #[tokio::test]
    async fn it_finds_its_own_words_again() {
        let (rt, _world) = playing().await;
        let grep = json!({"pattern": "NINTH shelf holds"});
        let early = make(&rt, "journal_grep", grep.clone()).await;
        assert!(!early.landed && early.answer.starts_with("Your journal is not open yet."));
        let dir = TempDir::new().unwrap();
        rt.set_substrate(Npcs::load(dir.path()).unwrap().substrate());
        let sorted = json!({"pattern": "sorted"});
        let none = make(&rt, "journal_grep", sorted.clone()).await;
        assert!(!none.landed);
        assert_eq!(
            none.answer,
            "Nothing is kept behind your journal's lines yet."
        );

        let whole = "We counted the shelves.\nThe ninth shelf holds 31.";
        let part = Part {
            id: 1,
            at_ms: 0,
            text: whole.into(),
        };
        let filed = Filed {
            entry: 4,
            parts: vec![part],
        };
        text::of(rt.substrate().unwrap(), NPC).file(&filed).unwrap();
        let hit = make(&rt, "journal_grep", grep).await;
        assert!(hit.landed);
        assert_eq!(
            hit.answer,
            "1 line holds it:\nEntry 4, line 2: The ninth shelf holds 31."
        );
        assert_eq!(
            hit.feed,
            format!("journal_grep — NINTH shelf holds {LANDED} 1 line holds it:")
        );
        let read = make(&rt, "journal_read", json!({"entry": "4"})).await;
        assert!(read.landed);
        let head = "Entry 4, lines 1 to 2 of 2:";
        assert!(read.answer.starts_with(head), "{}", read.answer);
        assert!(read.answer.ends_with(whole), "{}", read.answer);
        assert_eq!(read.feed, format!("journal_read — 4 {LANDED} {head}"));

        let none = make(&rt, "journal_grep", sorted).await;
        assert!(none.landed);
        assert_eq!(none.answer, "Nothing in your journal holds it.");
        let wrong = make(&rt, "journal_read", json!({"entry": 99})).await;
        assert!(!wrong.landed);
        assert_eq!(wrong.answer, "Nothing is kept behind an entry 99.");
    }
}
