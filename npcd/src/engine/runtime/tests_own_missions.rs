//! Tests of the mission a character of a world with a workspace carries: what it reads of
//! it, and that it changes and ends it itself (`docs/world_workspace.md` §3).

use super::*;

#[cfg(test)]
mod tests {
    use candle_conversation::projection::FORCE_TOOL_SELECTOR;
    use candle_conversation::stencil::{compile, compile_action_loop, TestVocab, ToolCallEnvelope};
    use journal_core::entry::Entry;
    use tempfile::TempDir;

    use super::super::tests_support::tests::{act, embody, WORLD};
    use super::super::tests_working::tests::{playing, NPC};
    use super::*;
    use crate::authority::ops::OpReply;
    use crate::engine::guardian::probe::{Probe, RuntimeProbe};
    use crate::engine::journal::state::JournalState;
    use crate::engine::mission::{Origin as LodgedBy, Todo, TO_THE_TABLE};
    use crate::engine::mission_api::lodged_steps;
    use crate::engine::tools::{entry, member_of, show_within, specs_within, ACTS_PER_TURN};

    const BRIEF: &str = "Hold the green room with Maker-08.";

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

    /// Lodge `brief` with `steps` for the character as its owner does, carried at once.
    async fn lodge(rt: &Runtime, brief: &str, steps: &[&str]) -> Option<String> {
        let (hosted, body) = rt.body_of(NPC).unwrap();
        let given: Vec<String> = steps.iter().map(|s| s.to_string()).collect();
        let todo = lodged_steps(rt, &hosted, &body, brief, &given);
        let by = "u_op".to_string();
        let op = WorldOp::Lodge {
            npc: NPC,
            mission: Box::new(Mission::new(brief, todo, LodgedBy::Lodged { by })),
            start: true,
        };
        match rt.world_write(WORLD, op).await.unwrap() {
            OpReply::Lodged {
                now_text,
                refused: false,
            } => now_text,
            other => panic!("{other:?}"),
        }
    }

    /// The mission's section of the character's prompt.
    fn section(rt: &Runtime) -> Option<String> {
        let who = OwnedPersona {
            world_id: WORLD.into(),
            ..OwnedPersona::default()
        };
        rt.place_persona(NPC, who).mission.map(|m| m.text)
    }

    /// The mission acts a turn's grammar offers, which compiles.
    fn offered(rt: &Runtime) -> Vec<String> {
        let specs = specs_within(Mode::Physical, &rt.within(NPC));
        let env = ToolCallEnvelope::qwen35();
        let spec = compile_action_loop(&specs, &env, ACTS_PER_TURN, "<|im_end|>", None).unwrap();
        compile(&spec, &TestVocab::new()).unwrap();
        let names = specs.into_iter().map(|s| s.name);
        names.filter(|n| n.starts_with("mission_")).collect()
    }

    async fn make(rt: &Runtime, tool: &'static str, args: Value) -> Recorded {
        rt.perform(NPC, &act(tool, args), None).await.recorded
    }

    /// The entries of its journal: the line its prompt has of each, and what is kept
    /// behind that line.
    fn journal(rt: &Runtime) -> Vec<(String, Vec<String>)> {
        let whole = |e: &Entry| {
            let kept = e.claims.iter().map(|c| c.text.clone()).collect();
            (e.summary.clone(), kept)
        };
        let entries = |j: &JournalState| j.journal().entries().map(whole).collect();
        rt.scheduler.journal_of(NPC, entries).unwrap()
    }

    /// **Nothing that it reads names a table, a room or a device of npcd's**: the tools it
    /// is shown, its mission, the line that rouses it with that, and the one that calls it
    /// when all is quiet. The same for a mission that was lodged with the table's step.
    #[tokio::test]
    async fn no_word_of_another_world_stands_in_its_prompt() {
        let (rt, _world) = playing().await;
        let steps = ["std/mission.py show", "std/hunt.py --level 6"];
        let roused = lodge(&rt, "Win the shelf back.", &steps).await.unwrap();
        let (hosted, body) = rt.body_of(NPC).unwrap();
        hosted.with_sim(|s| {
            let todo = &mut s.missions.active_mut(&body).unwrap().todo;
            todo.push(Todo::report(TO_THE_TABLE));
        });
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
        for own in ["journal_grep", "journal_read"] {
            let member = format!("tools/workspace/{own}");
            assert!(shown.split(',').any(|m| m == member), "{shown}");
        }
        let mission = section(&rt).unwrap();
        assert!(mission.contains("[ ] std/hunt.py --level 6"), "{mission}");
        assert!(mission.contains("`mission_done`") && mission.contains("`mission_cancel`"));
        read.extend([mission, roused, rt.nudge_for(NPC).unwrap()]);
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

    /// **The steps are the lodger's alone**, a brief that names a room and a person too, and
    /// where npcd has a table they are as ever.
    #[tokio::test]
    async fn a_lodged_mission_is_given_no_step() {
        let (rt, _world) = playing().await;
        embody(&rt, NPC + 1, "m2", "green-room");
        let (hosted, body) = rt.body_of(NPC).unwrap();
        let steps = |given: &[String]| lodged_steps(&rt, &hosted, &body, BRIEF, given);
        let given = ["std/hunt.py".to_string()];
        assert!(steps(&[]).is_empty());
        assert_eq!(steps(&given), [Todo::new("std/hunt.py")]);
        rt.views.follow([(WORLD, &json!({}))]);
        assert!(steps(&[]).len() > 1);
        assert_eq!(steps(&given)[1].text, TO_THE_TABLE);
    }

    /// **No room, person or word signs a step off, and nobody is asked about one**: the
    /// character stands where a step says and speaks to whom it names, and the step is
    /// still to do. Called in the quiet, it is to go on, and is not told its idle thought.
    #[tokio::test]
    async fn nothing_but_the_character_signs_a_step_off() {
        let (rt, _world) = playing().await;
        embody(&rt, NPC + 1, "m2", "green-room");
        rt.set_idle(NPC, Some("You would like to rest."));
        assert_eq!(
            rt.nudge_for(NPC).as_deref(),
            Some("You would like to rest.")
        );
        lodge(
            &rt,
            BRIEF,
            &["go to the green room", "find Maker-08", "tell Maker-08"],
        )
        .await;
        assert_eq!(rt.nudge_for(NPC).as_deref(), Some(GO_ON));
        let before = section(&rt);
        let opening = rt.begin_turn(NPC).await;
        assert_eq!(
            (opening.arrival, opening.compass, opening.summons),
            (None, None, None)
        );
        let told = act("tell", json!({"to": "Maker-08", "text": "hold on"}));
        assert_eq!(rt.mark_spoken(NPC, &told), None);
        assert_eq!(section(&rt), before);
        assert!(RuntimeProbe(Arc::clone(&rt)).mission(NPC).is_none());
        rt.views.follow([(WORLD, &json!({}))]);
        assert!(rt.mark_arrival(NPC).is_some(), "elsewhere they do");
        assert!(RuntimeProbe(Arc::clone(&rt)).mission(NPC).is_some());
    }

    /// **It ticks its steps off and ends the mission itself**: a program in a step is its
    /// text, the ended mission is out of the prompt at once, and its journal says what came
    /// of it with the next turn.
    #[tokio::test]
    async fn it_ends_its_mission_itself() {
        let (rt, world) = playing().await;
        rt.close_chapter(NPC, 0);
        assert_eq!(offered(&rt), ["mission_add"]);
        lodge(
            &rt,
            "Win the shelf back.",
            &["std/hunt.py --level 6", "hold it"],
        )
        .await;
        assert_eq!(
            offered(&rt),
            ["mission_done", "mission_step", "mission_cancel"]
        );
        assert_eq!(rt.within(NPC).steps, ["std/hunt.py --level 6", "hold it"]);

        let wrong = make(&rt, "mission_step", json!({"step": "sort it"})).await;
        assert!(!wrong.landed && wrong.answer.ends_with("std/hunt.py --level 6; hold it"));
        let step = json!({"step": "std/hunt.py --level 6"});
        let ticked = make(&rt, "mission_step", step).await;
        assert!(ticked.landed);
        assert_eq!(ticked.answer, "Ticked off. Next: hold it");
        assert!(section(&rt)
            .unwrap()
            .contains("[done] std/hunt.py --level 6\n[ ] hold it"));
        let last = make(&rt, "mission_step", json!({"step": "hold it"})).await;
        assert_eq!(last.answer, "Ticked off. It was the last step.");
        assert_eq!(offered(&rt), ["mission_done", "mission_cancel"]);

        let found = "The shelf is ours since noon.";
        let ended = make(&rt, "mission_done", json!({ "found": found })).await;
        assert_eq!(ended.answer, "Your mission has ended, as done.");
        assert_eq!(
            ended.feed,
            format!("mission_done — {found} {LANDED} {}", ended.answer)
        );
        assert_eq!(section(&rt), None);
        assert_eq!(offered(&rt), ["mission_add"]);
        rt.close_chapter(NPC, 0);
        let line = format!("Handed in Win the shelf back — reported done: {found}");
        let behind = vec![
            "Handed in: Win the shelf back.".to_string(),
            format!("Reported it done: {found}"),
        ];
        assert_eq!(journal(&rt), [(line, behind)]);
        assert_eq!(world.asked("start"), Vec::<Value>::new());

        let again = make(&rt, "mission_done", json!({ "found": found })).await;
        assert!(!again.landed);
        assert_eq!(again.answer, "You carry no mission.");
    }

    /// **It sets itself a mission, and gives one up with why**: no line rouses it with what
    /// it has just set itself, and it carries one at a time.
    #[tokio::test]
    async fn it_sets_itself_one_and_gives_it_up() {
        let (rt, _world) = playing().await;
        rt.close_chapter(NPC, 0);
        let had = rt.scheduler.inbox_depth(NPC);
        let brief = "Know what stands on every shelf.";
        let set = json!({"brief": brief, "steps": ["count each shelf", "write the sums down"]});
        let made = make(&rt, "mission_add", set.clone()).await;
        assert!(made.landed, "{made:?}");
        assert_eq!(rt.scheduler.inbox_depth(NPC), had);
        let read = section(&rt).unwrap();
        assert!(read.starts_with(brief) && read.contains("[ ] write the sums down"));
        let second = make(&rt, "mission_add", set).await;
        assert!(!second.landed);

        let why = "The shelves were taken down.";
        let ended = make(&rt, "mission_cancel", json!({ "why": why })).await;
        assert_eq!(ended.answer, "Your mission has ended, as not done.");
        assert_eq!(section(&rt), None);
        rt.close_chapter(NPC, 0);
        let line = format!("Handed in Know what stands on every shelf — reported not done: {why}");
        let behind = vec![
            format!("Handed in: {brief}"),
            format!("Reported it not done: {why}"),
        ];
        assert_eq!(journal(&rt), [(line, behind)]);
    }

    /// **It finds its own words again, turns after the mission ended**: the line in its
    /// prompt has the beginning of what it found, a search finds the rest, and the entry is
    /// read whole. What it looked up is not written into its feed a second time.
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

        rt.close_chapter(NPC, 0);
        lodge(&rt, "Win the shelf back.", &[]).await;
        let counted = "We counted and counted again. ".repeat(7);
        let found = format!("{counted}The ninth shelf holds 31.");
        let ended = make(&rt, "mission_done", json!({ "found": found })).await;
        assert!(ended.landed, "{ended:?}");
        rt.close_chapter(NPC, 0);
        for said in [
            "Ann wants the big shelf.",
            "I sweep.",
            "Nobody came by today.",
        ] {
            rt.scheduler.tick(NPC, 0, 0, |_, _| Vec::new());
            let note = make(&rt, "journal_note", json!({ "text": said })).await;
            assert!(note.landed, "{note:?}");
        }
        let (line, _) = journal(&rt).remove(0);
        assert!(line.ends_with("counted again. The ninth…"), "{line}");

        let hit = make(&rt, "journal_grep", grep).await;
        let first = |j: &JournalState| j.journal().entries().next().map(|e| e.id);
        let id = rt.scheduler.journal_of(NPC, first).unwrap().unwrap();
        assert!(hit.landed);
        assert_eq!(
            hit.answer,
            format!("1 line holds it:\nEntry {id}, line 2: Reported it done: {found}")
        );
        assert_eq!(
            hit.feed,
            format!("journal_grep — NINTH shelf holds {LANDED} 1 line holds it:")
        );
        let read = make(&rt, "journal_read", json!({"entry": id.to_string()})).await;
        assert!(read.landed);
        let head = format!("Entry {id}, lines 1 to 2 of 2:");
        assert!(read.answer.starts_with(&head), "{}", read.answer);
        let whole = format!("Handed in: Win the shelf back.\nReported it done: {found}");
        assert!(read.answer.ends_with(&whole), "{}", read.answer);
        assert_eq!(read.feed, format!("journal_read — {id} {LANDED} {head}"));

        let none = make(&rt, "journal_grep", sorted).await;
        assert!(none.landed);
        assert_eq!(none.answer, "Nothing in your journal holds it.");
        let wrong = make(&rt, "journal_read", json!({"entry": 99})).await;
        assert!(!wrong.landed);
        assert_eq!(wrong.answer, "Nothing is kept behind an entry 99.");
    }

    /// **A step that waits for an authorizer is not the character's to sign**, nor is the
    /// mission done before it.
    #[tokio::test]
    async fn a_critical_step_holds_the_mission() {
        let (rt, _world) = playing().await;
        lodge(&rt, "Clear the shelf.", &["count it"]).await;
        let (hosted, body) = rt.body_of(NPC).unwrap();
        hosted.with_sim(|s| {
            let todo = &mut s.missions.active_mut(&body).unwrap().todo;
            todo.push(Todo::critical("burn it"));
        });
        assert_eq!(rt.within(NPC).steps, ["count it"]);
        let done = make(&rt, "mission_done", json!({"found": "It is clear."})).await;
        assert!(!done.landed && done.answer.contains("burn it"), "{done:?}");
        assert!(section(&rt).is_some());
    }
}
