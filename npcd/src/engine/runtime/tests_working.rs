//! Tests of a character's programs, against a small world of the tests' own over HTTP
//! (`docs/world_workspace.md` §6.2).
//!
//! The world keeps jobs by name and ends one when the test says so. What is tested is
//! npcd's half: what it asks, what the character may name, and when it is called.

use super::*;

#[cfg(test)]
pub(super) mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicBool, Ordering};

    use axum::extract::{Path as At, State};
    use axum::routing::post;
    use axum::{Json, Router};
    use candle_conversation::stencil::{
        compile, compile_action_loop, compile_think_tree, StencilDriver, StencilTree, StepMask,
        TestVocab, ThinkMode, ThinkSteerEnvelope, ToolCallEnvelope, Vocab,
    };
    use serde_json::from_value;
    use tokio::net::TcpListener;
    use tokio::sync::watch;
    use tokio::time::timeout;

    use super::super::resting::{is_done, Front, Why};
    use super::super::tests_support::tests::{act, embody, vaulted, WORLD};
    use super::*;
    use crate::engine::event::Addressed;
    use crate::engine::identity::Deliberation;
    use crate::engine::mind::{past_marker, INTO_THE_CALL};
    use crate::engine::mission_gen::world::Draw;
    use crate::engine::tools::{specs_within, ACTS_PER_TURN};

    pub(in super::super) const NPC: u64 = 7;

    /// Long enough for the ends that are gathered, and short for a test.
    const SOON: Duration = Duration::from_secs(8);

    /// A world that keeps jobs: each runs until the test ends it.
    #[derive(Clone)]
    pub(in super::super) struct Jobs {
        /// By name: how each ended, `None` while it runs.
        jobs: watch::Sender<BTreeMap<String, Option<Value>>>,
        asked: Arc<Mutex<Vec<(String, Value)>>>,
        /// Whether it answers a waiting call at once, although nothing has ended.
        hasty: Arc<AtomicBool>,
    }

    impl Jobs {
        async fn start() -> (Jobs, Value) {
            let world = Jobs {
                jobs: watch::channel(BTreeMap::new()).0,
                asked: Arc::default(),
                hasty: Arc::default(),
            };
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let router = Router::new()
                .route("/workspace/jobs/:what", post(answer))
                .route("/workspace/missions/:what", post(missions))
                .with_state(world.clone());
            tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
            (world, json!({"attached": base, "workspace": true}))
        }

        fn end(&self, job: &str, how: &str, lines: &[&str]) {
            let ended = json!({"job": job, "how": how, "after_s": 5, "lines": lines});
            self.jobs.send_modify(|jobs| {
                jobs.insert(job.into(), Some(ended));
            });
        }

        pub(in super::super) fn asked(&self, what: &str) -> Vec<Value> {
            let asked = self.asked.lock().unwrap();
            let of = asked.iter().filter(|(w, _)| w == what);
            of.map(|(_, v)| v.clone()).collect()
        }
    }

    /// It takes every change of a mission but the giving up of one: none is open then.
    async fn missions(
        State(world): State<Jobs>,
        At(what): At<String>,
        Json(asked): Json<Value>,
    ) -> Json<Value> {
        let called = format!("missions/{what}");
        world.asked.lock().unwrap().push((called, asked));
        Json(match what.as_str() {
            "cancel" => json!({"refused": "no mission is open"}),
            _ => json!({ "said": format!("{what}: taken") }),
        })
    }

    async fn answer(
        State(world): State<Jobs>,
        At(what): At<String>,
        Json(asked): Json<Value>,
    ) -> Json<Value> {
        world
            .asked
            .lock()
            .unwrap()
            .push((what.clone(), asked.clone()));
        let job = asked["job"].as_str().unwrap_or_default().to_string();
        Json(match what.as_str() {
            "start" => {
                let name = asked["command"]
                    .as_str()
                    .unwrap()
                    .split(' ')
                    .next()
                    .unwrap();
                if name == "nothing" {
                    return Json(json!({"refused": "There is no program `nothing`."}));
                }
                world.jobs.send_modify(|jobs| {
                    jobs.insert(name.into(), None);
                });
                json!({"job": name, "waits": name == "wait"})
            }
            "wait" => {
                let names: Vec<&str> = asked["jobs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(Value::as_str)
                    .collect();
                let most = match world.hasty.load(Ordering::Relaxed) {
                    true => Duration::ZERO,
                    false => Duration::from_secs(asked["most_s"].as_u64().unwrap()),
                };
                let ends = |jobs: &BTreeMap<String, Option<Value>>| -> Vec<Value> {
                    names.iter().filter_map(|n| jobs.get(*n)?.clone()).collect()
                };
                let mut jobs = world.jobs.subscribe();
                let _ = timeout(most, jobs.wait_for(|j| !ends(j).is_empty())).await;
                let ended = ends(&world.jobs.borrow());
                json!({ "ended": ended })
            }
            "stop" => {
                world.end(&job, "stopped", &[]);
                world.jobs.borrow()[&job].clone().unwrap()
            }
            "output" => json!({"lines": ["one"], "from": 1, "total": 1}),
            _ => {
                let jobs = world.jobs.borrow();
                let jobs: Vec<Value> = jobs
                    .iter()
                    .map(|(name, end)| {
                        let state = end.as_ref().map_or(json!("running"), |e| e["how"].clone());
                        json!({"job": name, "command": name, "state": state})
                    })
                    .collect();
                json!({ "jobs": jobs })
            }
        })
    }

    /// A character in a world that is the test's.
    pub(in super::super) async fn playing() -> (Arc<Runtime>, Jobs) {
        let (world, file) = Jobs::start().await;
        let rt = vaulted();
        embody(&rt, NPC, "b", "green-room");
        rt.views.follow([(WORLD, &file)]);
        rt.hear_of_jobs(NPC).await;
        // What its waking left is not what these wait for.
        rt.scheduler.tick(NPC, 0, 0, |_, _| Vec::new());
        (rt, world)
    }

    async fn run(rt: &Runtime, command: &str, background: bool) -> Recorded {
        let run = act("run", json!({"command": command, "background": background}));
        rt.perform(NPC, &run, None).await.recorded
    }

    /// **Whose world has a workspace is said on the persona**, each time it is
    /// placed: a world file that says otherwise is heard at once.
    #[tokio::test]
    async fn the_persona_says_whether_its_world_has_a_workspace() {
        let (rt, _world) = playing().await;
        let works = |world: &str| {
            let who = OwnedPersona {
                world_id: world.into(),
                ..OwnedPersona::default()
            };
            rt.place_persona(NPC, who).as_persona().works
        };
        assert!(works(WORLD));
        assert!(!works("elsewhere"));
        rt.views.follow([(WORLD, &json!({}))]);
        assert!(!works(WORLD));
    }

    /// **A world with a workspace has no order table**: at an open one, in a world
    /// that draws nothing, its character is not at rest with no mission of npcd's,
    /// is given none, takes its turns, and is offered no act of the table's or the
    /// agenda's, in its own turns or in a conversation: in its own, the workspace's tool
    /// to keep its missions. The same character is at rest once its world has no
    /// workspace.
    #[tokio::test]
    async fn a_character_with_a_workspace_is_never_at_rest_for_want_of_a_mission() {
        let (rt, _world) = playing().await;
        rt.set_table_open(true);
        let (hosted, body) = rt.body_of(NPC).unwrap();
        hosted.with_sim(|s| s.missions.set_routines(Vec::new(), Draw::None));
        rt.follow_rest(&hosted);
        rt.settle_rest(NPC);
        assert_eq!(rt.rest_of(&hosted, &body), None);
        assert!(!rt.scheduler.is_resting(NPC));
        rt.assign_work(&hosted);
        assert!(!hosted.sim(|s| s.missions.is_on_mission(&body)));
        assert_eq!(rt.nudge_for(NPC).as_deref(), Some(GO_ON));
        rt.scheduler.deliver(
            NPC,
            0,
            Salience::NORMAL,
            EventKind::Nudge { text: GO_ON.into() },
        );
        assert!(rt.scheduler.begin_tick(NPC).is_some(), "it takes its turn");

        let talk = ActSource::Talk {
            party: "u_ann".into(),
        };
        for (source, its_own) in [(ActSource::Mind, true), (talk, false)] {
            let specs = specs_within(Mode::Physical, &rt.within_for(NPC, &source));
            let of_missions: Vec<(String, Vec<String>)> = specs
                .into_iter()
                .filter(|s| agenda::is_mine(&s.name) || mission_acts::is_mine(&s.name))
                .map(|s| (s.name, s.params.into_iter().map(|p| p.name).collect()))
                .collect();
            // `mission_add`, `mission_done` and `mission_cancel` are names of the agenda's
            // too, whose own have a title or a priority.
            let names = |one: &[&str]| one.iter().map(|n| n.to_string()).collect::<Vec<_>>();
            let own = [
                ("mission_add", names(&["name", "why", "steps"])),
                ("mission_done", names(&["found", "mission"])),
                ("mission_cancel", names(&["why", "mission"])),
            ];
            let own = own.map(|(name, params)| (name.to_string(), params));
            let wanted = own.into_iter().filter(|_| its_own).collect::<Vec<_>>();
            assert_eq!(of_missions, wanted, "{source:?}");
        }

        rt.views.follow([(WORLD, &json!({}))]);
        rt.follow_rest(&hosted);
        assert!(
            rt.scheduler.is_resting(NPC),
            "its work is the table's again"
        );
    }

    /// **The end of a job calls the character**, those that end close together as one,
    /// and it is told of each once.
    #[tokio::test]
    async fn a_jobs_end_is_a_wake() {
        let (rt, world) = playing().await;
        let started = run(&rt, "count --shelf 4", true).await;
        assert!(started.landed, "{started:?}");
        assert_eq!(started.answer, "Started in the background as `count`.");
        run(&rt, "sort", true).await;
        run(&rt, "watch", true).await;
        assert_eq!(
            world.asked("start")[0],
            json!({"for": "7", "command": "count --shelf 4"})
        );

        let waiting = tokio::spawn({
            let rt = Arc::clone(&rt);
            async move { rt.wait_due_or_ended(NPC).await }
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        world.end("count", "panic", &["the shelf is gone"]);
        tokio::time::sleep(Duration::from_millis(100)).await;
        world.end("sort", "done", &[]);
        assert!(timeout(SOON, waiting)
            .await
            .expect("it was called")
            .unwrap());
        assert_eq!(
            rt.take_ends(NPC).unwrap(),
            "count PANIC after 5s\n  the shelf is gone\nsort done after 5s\nstill running: watch"
        );
        assert_eq!(rt.take_ends(NPC), None);
    }

    /// **A world that answers a waiting call at once is not asked without pause**, and
    /// the end of a job still calls the character.
    #[tokio::test]
    async fn a_world_that_does_not_wait_is_asked_now_and_then() {
        let (rt, world) = playing().await;
        world.hasty.store(true, Ordering::Relaxed);
        run(&rt, "count", true).await;
        let waiting = tokio::spawn({
            let rt = Arc::clone(&rt);
            async move { rt.wait_due_or_ended(NPC).await }
        });
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(world.asked("wait").len(), 1);
        world.end("count", "done", &[]);
        assert!(timeout(SOON, waiting)
            .await
            .expect("it was called")
            .unwrap());
        assert_eq!(rt.take_ends(NPC).unwrap(), "count done after 5s");
    }

    /// **A program in front is waited for**, and its answer is how it ended.
    #[tokio::test]
    async fn a_program_in_front_answers_when_it_ends() {
        let (rt, world) = playing().await;
        run(&rt, "count", false).await;
        assert!(rt.waits_in_front(NPC));
        let second = run(&rt, "sort", false).await;
        assert!(!second.landed, "one is waited for at a time: {second:?}");
        world.end("count", "done", &["212"]);
        let line = timeout(SOON, rt.wait_in_front(NPC)).await.unwrap().unwrap();
        assert_eq!(line, "count done after 5s\n  212");
        assert!(!rt.waits_in_front(NPC));
    }

    /// **A program that does not end is not waited for without end**: it goes on in the
    /// background, is named, and its end calls the character. One that waits is waited
    /// for however long.
    #[tokio::test]
    async fn a_program_in_front_goes_on_behind_after_a_while() {
        let (rt, world) = playing().await;
        let most = Duration::from_millis(200);
        run(&rt, "guard", false).await;
        let line = timeout(SOON, rt.wait_in_front_for(NPC, most))
            .await
            .unwrap();
        assert_eq!(
            line.unwrap(),
            "guard has run for 0s and goes on in the background. You are called when it ends."
        );
        assert!(!rt.waits_in_front(NPC));
        assert_eq!(world.asked("stop"), Vec::<Value>::new());

        run(&rt, "wait", false).await;
        let long = timeout(most * 3, rt.wait_in_front_for(NPC, most)).await;
        assert!(long.is_err(), "what waits goes on waiting: {long:?}");
        world.end("wait", "done", &["the time is up"]);
        let line = timeout(SOON, rt.wait_in_front_for(NPC, most))
            .await
            .unwrap();
        assert!(line.unwrap().ends_with("still running: guard"));

        let waiting = tokio::spawn({
            let rt = Arc::clone(&rt);
            async move { rt.wait_due_or_ended(NPC).await }
        });
        world.end("guard", "panic", &[]);
        assert!(timeout(SOON, waiting)
            .await
            .expect("it was called")
            .unwrap());
        assert_eq!(rt.take_ends(NPC).unwrap(), "guard PANIC after 5s");
    }

    /// **Only the last call of a turn is waited for**: a program to be waited for with
    /// more calls behind it is started in the background, and every other call is made
    /// as it was written.
    #[tokio::test]
    async fn a_program_with_calls_behind_it_is_not_waited_for() {
        let (rt, world) = playing().await;
        let front = act("run", json!({"command": "count"}));
        let behind = rt.behind(NPC, &front, true).unwrap();
        let made = rt.perform(NPC, &behind, None).await.recorded;
        assert_eq!(made.answer, "Started in the background as `count`.");
        assert!(!rt.waits_in_front(NPC));
        for (act, follows) in [
            (front, false),
            (
                act("run", json!({"command": "count", "background": true})),
                true,
            ),
            (act("stop", json!({"job": "count"})), true),
        ] {
            assert_eq!(rt.behind(NPC, &act, follows), None, "{act:?}");
        }
        let stopped = rt
            .perform(NPC, &act("stop", json!({"job": "count"})), None)
            .await;
        assert!(stopped.recorded.landed);
        run(&rt, "wait", false).await;
        assert!(rt.waits_in_front(NPC));
        assert_eq!(world.asked("start").len(), 2);
    }

    /// **No clock calls a character whose programs run**; with none, it is asked after
    /// a quiet while how things stand.
    #[tokio::test]
    async fn the_clock_calls_it_only_when_nothing_runs() {
        let (rt, _world) = playing().await;
        rt.set_clock(Arc::new(|_| IDLE_AFTER_MS * 2));
        run(&rt, "wait", false).await;
        let had = rt.scheduler.inbox_depth(NPC).unwrap();
        rt.standing_task(NPC);
        assert_eq!(rt.scheduler.inbox_depth(NPC), Some(had));
        rt.perform(NPC, &act("stop", json!({"job": "wait"})), None)
            .await;
        rt.standing_task(NPC);
        assert_eq!(rt.scheduler.inbox_depth(NPC), Some(had + 1));
    }

    /// **A character that set nothing to run goes on soon**, and is told nothing while
    /// its turn lasts, however long that is.
    #[tokio::test]
    async fn a_character_with_nothing_running_goes_on_by_itself() {
        let (rt, _world) = playing().await;
        let asked_at = |ms: u64| {
            rt.set_clock(Arc::new(move |_| ms));
            rt.standing_task(NPC);
            rt.scheduler.inbox_depth(NPC).unwrap() > 0
        };
        let began = IDLE_AFTER_MS * 2;
        assert!(rt.standing.begin_turn(NPC));
        rt.scheduler
            .tick(NPC, 0, began, |_, _| vec!["write".into()]);
        let ended = began + IDLE_AFTER_MS * 2;
        assert!(!asked_at(ended), "it was in its turn");
        rt.standing.end_turn(NPC);
        rt.scheduler.acted_until(NPC, ended);
        assert!(!asked_at(ended + GOES_ON_AFTER_MS - 1));
        assert!(asked_at(ended + GOES_ON_AFTER_MS));
    }

    /// **A character that is done rests with the program its world names**, as if it had
    /// started that in front, and reads that it rested and what ended it. With none
    /// named it is left alone for a while.
    #[tokio::test]
    async fn a_character_that_is_done_rests() {
        let (rt, world) = playing().await;
        assert_eq!(rt.rest(NPC, Why::Done).await, None);
        assert!(!rt.waits_in_front(NPC));
        rt.leave_refused_alone(NPC);
        assert!(rt.is_left_alone(NPC));

        let base = rt.views.workspace(WORLD).unwrap().base().to_string();
        let file = json!({"attached": base, "workspace": true, "rest": "wait --most 2h"});
        rt.views.follow([(WORLD, &file)]);
        let said = rt.rest(NPC, Why::Done).await.unwrap();
        assert!(said.contains("rested with `wait --most 2h`"), "{said}");
        assert_eq!(
            world.asked("start")[0],
            json!({"for": "7", "command": "wait --most 2h"})
        );
        assert!(rt.rests_in_front(NPC));
        let front = Front {
            owed: Owed {
                answers: vec!["Noted.".into(), String::new()],
                slot: 1,
                row: "run — wait --most 2h".into(),
            },
            rest: Some(said),
            calls: None,
            news: false,
        };
        rt.scheduler.think_again(NPC);
        let turn = rt
            .scheduler
            .tick(NPC, 0, 0, |_, _| vec!["run — wait --most 2h".into()]);
        assert!(turn.is_some());
        world.end("wait", "done", &["the time is up"]);
        assert!(timeout(SOON, rt.answer_front(NPC, front)).await.unwrap());
        let told = rt
            .scheduler
            .window_of(NPC, |w| w.turns().last().unwrap().text.clone())
            .unwrap();
        assert!(told.contains("You had nothing more to do"), "{told}");
        assert!(
            told.ends_with("wait done after 5s\n  the time is up"),
            "{told}"
        );
    }

    /// **A note that stands in the journal is not written again**, and says so.
    #[tokio::test]
    async fn a_note_is_taken_once() {
        let (rt, _world) = playing().await;
        let note = act(
            "journal_note",
            json!({"text": "The shelf is won, and all runs by itself."}),
        );
        let first = rt.perform(NPC, &note, None).await.recorded;
        assert!(first.landed);
        let again = rt.perform(NPC, &note, None).await.recorded;
        assert!(!again.landed);
        assert!(again
            .answer
            .starts_with("That stands in your journal already"));
        assert!(!again.feed.contains("The shelf is won"), "{}", again.feed);
    }

    /// **A turn says that its character is done** when it made no call, or ended with a
    /// note and left no answer to be read.
    #[test]
    fn a_note_at_the_end_says_that_it_is_done() {
        let note = || act("journal_note", json!({"text": "All runs."}));
        let run = || act("run", json!({"command": "count"}));
        let read = || act("file_read", json!({"path": "a"}));
        let took = |_: usize| true;
        assert!(is_done(&[], took));
        assert!(is_done(&[note()], took));
        assert!(is_done(&[run(), note()], took));
        assert!(
            !is_done(&[run(), note()], |at| at != 0),
            "why it did not start is to be read"
        );
        assert!(!is_done(&[read(), note()], took));
        assert!(!is_done(&[note(), run()], took));
    }

    /// **No building speaks in a world with a workspace**, where the game's own things
    /// happen, and in every other it does as ever.
    #[tokio::test]
    async fn no_room_is_fitted_with_a_building() {
        let (rt, _world) = playing().await;
        let (hosted, _) = rt.body_of(NPC).unwrap();
        rt.moment(&hosted);
        assert_eq!(hosted.rooms_running(), 0);
        rt.views.follow([(WORLD, &json!({}))]);
        rt.moment(&hosted);
        assert_eq!(hosted.rooms_running(), 1);
    }

    /// **Somebody speaking cuts the wait short.** What only waited is stopped, and
    /// another program goes on.
    #[tokio::test]
    async fn being_spoken_to_ends_the_wait() {
        let (rt, world) = playing().await;
        let speak = |rt: &Runtime| {
            let speech = EventKind::Speech {
                speaker: "Ann".into(),
                text: "come here".into(),
                to: Addressed::You,
            };
            rt.scheduler.deliver(NPC, 0, Salience::NORMAL, speech);
        };
        run(&rt, "wait", false).await;
        speak(&rt);
        let line = timeout(SOON, rt.wait_in_front(NPC)).await.unwrap().unwrap();
        assert!(line.contains("wait was stopped"), "{line}");
        assert_eq!(world.asked("stop"), [json!({"for": "7", "job": "wait"})]);

        rt.scheduler.tick(NPC, 0, 0, |_, _| Vec::new());
        run(&rt, "count", false).await;
        speak(&rt);
        let line = timeout(SOON, rt.wait_in_front(NPC)).await.unwrap().unwrap();
        assert!(line.contains("count goes on in the background."), "{line}");
        assert!(
            line.ends_with("still running: count") || !line.contains("PANIC"),
            "{line}"
        );
        assert_eq!(rt.job_names(NPC).unwrap().running, ["count"]);
    }

    /// **The jobs outlive npcd**: begun anew it asks what there is, calls the character,
    /// whose wait was lost, and waits for them again.
    #[tokio::test]
    async fn jobs_are_found_again_after_a_restart() {
        let (rt, world) = playing().await;
        run(&rt, "count", true).await;
        rt.workspaces.forget(NPC);
        assert!(timeout(SOON, rt.wait_due_or_ended(NPC)).await.unwrap());
        rt.hear_of_jobs(NPC).await;
        let told = rt.take_ends(NPC).unwrap();
        assert!(told.ends_with("still running: count"), "{told}");
        // And after a restart of the world, which has lost them.
        world.jobs.send_modify(|jobs| jobs.clear());
        rt.hear_of_jobs(NPC).await;
        let told = rt.take_ends(NPC).unwrap();
        assert!(told.contains("It is no longer there."), "{told}");
    }

    /// Whether `tree` lets a turn write `text` and end there.
    fn may_write(tree: StencilTree, v: &TestVocab, text: &str) -> bool {
        let mut driver = StencilDriver::new(Arc::new(tree));
        let mut left = v.encode(text);
        left.reverse();
        loop {
            let allowed = match driver.step() {
                StepMask::Prefill(run) => {
                    if !run.iter().all(|t| left.pop() == Some(*t)) {
                        return false;
                    }
                    continue;
                }
                StepMask::Done => return left.is_empty(),
                StepMask::Branch(set) => left.last().is_some_and(|t| set.contains(*t)),
                StepMask::Free { .. } => !left.is_empty(),
            };
            let Some(next) = left.pop().filter(|_| allowed) else {
                return false;
            };
            driver.accept(next, &v.token_bytes(next));
        }
    }

    /// **A program in front does not end the turn's calls.** After a `run` the grammar
    /// lets another call follow, up to as many as a turn has, and no more; with thinking
    /// before them and without.
    #[tokio::test]
    async fn a_turn_may_start_several_programs() {
        const CLOSE: u32 = 301;
        let (rt, _world) = playing().await;
        let specs = specs_within(Mode::Physical, &rt.within(NPC));
        let v = TestVocab::new()
            .with_special("<think>", 300)
            .with_special("</think>", CLOSE);
        let think = ThinkSteerEnvelope {
            think_open: 300,
            think_close: CLOSE,
            eos: v.eos(),
            after_close: INTO_THE_CALL,
        };
        let prelude = compile_think_tree(ThinkMode::Balanced, &think);
        let env = past_marker(ToolCallEnvelope::qwen35());
        let call =
            "\n<function=run>\n<parameter=command>\ncount\n</parameter>\n</function>\n</tool_call>";
        // Without thinking, the turn's prefill ends on the first call's marker.
        // With it, the `</think>` it draws is dropped and the grammar writes its own.
        let thought = format!("\nTwo at once.</think></think>{INTO_THE_CALL}");
        for (before, prelude) in [("", None), (thought.as_str(), Some(&prelude))] {
            let spec =
                compile_action_loop(&specs, &env, ACTS_PER_TURN, "<|im_end|>", prelude).unwrap();
            let may = |calls: usize| {
                let text = format!(
                    "{before}{}<|im_end|>",
                    vec![call; calls].join("\n<tool_call>")
                );
                may_write(compile(&spec, &v).unwrap(), &v, &text)
            };
            for calls in 1..=ACTS_PER_TURN {
                assert!(may(calls), "{calls} calls after `{before}`");
            }
            assert!(!may(ACTS_PER_TURN + 1), "one more after `{before}`");
        }
    }

    /// **A rest that nothing ended is not thought about, one that somebody ended is**,
    /// and a row of them is one line.
    #[tokio::test]
    async fn what_woke_it_says_how_hard_it_thinks() {
        let (rt, _world) = playing().await;
        let rested = |said: &str| {
            let started = from_value(json!({"job": "w", "waits": true})).unwrap();
            let end = json!({"job": "w", "how": "done", "after_s": 60, "lines": [said]});
            rt.workspaces.with(NPC, |held| {
                held.started(&started, "std/wait.py", 0);
                held.end(vec![from_value(end).unwrap()], Instant::now());
            });
            rt.take_ends(NPC).unwrap()
        };
        let goes_on = "still running: count";
        let row = "You have only rested 2 times in a row, 2m00s in all.";
        rt.workspaces.with(NPC, |held| held.rests.turned(true));
        assert!(!rested(goes_on).contains("in a row"));
        assert_eq!(rt.thinks_about(NPC, &[], false), Deliberation::None);
        rt.workspaces.with(NPC, |held| held.rests.turned(true));
        assert!(rested("The door opened.").ends_with(row));
        assert_eq!(rt.rests_with(NPC).as_deref(), Some("std/wait.py"));
        assert_eq!(rt.thinks_about(NPC, &[], false), Deliberation::Balanced);
        // Nothing of it is weighed twice, and what presses is thought about.
        assert_eq!(rt.thinks_about(NPC, &[], false), Deliberation::Quick);
        assert_eq!(rt.thinks_about(NPC, &[], true), Deliberation::Balanced);
        // Who has no workspace acts as it always has.
        assert_eq!(rt.thinks_about(NPC + 7, &[], true), Deliberation::default());
    }

    /// **`stop` names only what runs, and `output` what there is**; with nothing there
    /// neither can be called, and the grammar still compiles.
    #[tokio::test]
    async fn the_grammar_names_the_jobs_there_are() {
        let (rt, world) = playing().await;
        let names = |rt: &Runtime| -> Vec<String> {
            let within = rt.within(NPC);
            let specs = specs_within(Mode::Physical, &within);
            let env = ToolCallEnvelope::qwen35();
            let spec =
                compile_action_loop(&specs, &env, ACTS_PER_TURN, "<|im_end|>", None).unwrap();
            compile(&spec, &TestVocab::new()).unwrap();
            specs.into_iter().map(|s| s.name).collect()
        };
        // Nothing of npcd's rooms, channels and devices, with somebody beside it or not:
        // files, programs, its journal, its missions, and `reflect` while a dream
        // may follow it.
        embody(&rt, NPC + 1, "m2", "green-room");
        assert!(!rt.within(NPC).company.is_empty());
        let files = ["list", "grep", "search", "read", "write", "edit", "delete"];
        let own = |rt: &Runtime| -> BTreeSet<String> {
            let mut named: BTreeSet<String> = names(rt).into_iter().collect();
            named.remove("reflect");
            for of_its_journal in ["journal_note", "journal_grep", "journal_read"] {
                assert!(named.remove(of_its_journal), "no {of_its_journal}");
            }
            for does in ["add", "step", "change", "done", "cancel"] {
                assert!(named.remove(&format!("mission_{does}")), "no mission_{does}");
            }
            for file in files {
                assert!(named.remove(&format!("file_{file}")), "no file_{file}");
            }
            named
        };
        assert_eq!(own(&rt), BTreeSet::from(["run".to_string()]));
        run(&rt, "count", true).await;
        run(&rt, "sort", true).await;
        world.end("sort", "done", &[]);
        rt.hear_of_jobs(NPC).await;
        let all = ["run", "stop", "output"].map(String::from);
        assert_eq!(own(&rt), BTreeSet::from(all));
        let jobs = rt.job_names(NPC).unwrap();
        assert_eq!(
            (jobs.running, jobs.known),
            (vec!["count".into()], vec!["count".into(), "sort".into()])
        );
        let listed = rt.jobs_listed(NPC).unwrap();
        assert!(listed.starts_with("- count: running"), "{listed}");

        let read = rt
            .perform(NPC, &act("output", json!({"job": "sort"})), None)
            .await;
        assert_eq!(read.recorded.answer, "sort, lines 1 to 1 of 1:\none");
        assert_eq!(world.asked("output")[0]["lines"], 40);
        let stopped = rt
            .perform(NPC, &act("stop", json!({"job": "count"})), None)
            .await;
        assert_eq!(stopped.recorded.answer, "count stopped after 5s");
        assert!(rt.job_names(NPC).unwrap().running.is_empty());
    }

    /// **A note stays in the turn's row, whole**, and asks nothing of the world.
    #[tokio::test]
    async fn a_note_is_kept_in_its_turn() {
        let (rt, world) = playing().await;
        let text = "The shelf was empty, since count starts at two. I mend that first.";
        let note = act("journal_note", json!({"text": text}));
        let noted = rt.perform(NPC, &note, None).await.recorded;
        assert!(noted.landed);
        assert_eq!(noted.feed, format!("journal_note — {text}"));
        assert_eq!(noted.answer, "Noted.");
        assert_eq!(world.asked("start"), Vec::<Value>::new());
    }

    /// **No turn is spent on a loop of refused calls**: the second refusal says that it
    /// is one, and after the third the character has no turn until something happens or
    /// a minute is over. Somebody who speaks to it has it at once.
    #[tokio::test]
    async fn a_call_refused_over_and_over_earns_no_turn() {
        let (rt, _world) = playing().await;
        for told in ["`nothing`.", "do something else."] {
            let refused = run(&rt, "nothing", true).await;
            assert!(refused.answer.ends_with(told), "{refused:?}");
            rt.scheduler.think_again(NPC);
            rt.leave_refused_alone(NPC);
            assert!(rt.scheduler.goes_on(NPC), "it reads the refusal");
        }
        let refused = run(&rt, "nothing", true).await;
        assert!(refused.answer.ends_with("or in 1m00s."), "{refused:?}");
        rt.scheduler.think_again(NPC);
        rt.leave_refused_alone(NPC);
        assert!(!rt.scheduler.goes_on(NPC));
        assert!(rt.is_left_alone(NPC));
        let speech = EventKind::Speech {
            speaker: "Ann".into(),
            text: "come here".into(),
            to: Addressed::You,
        };
        rt.scheduler.deliver(NPC, 0, Salience::NORMAL, speech);
        assert!(rt.scheduler.goes_on(NPC));
        // Refused again in a turn that something reached it in, it has the next one.
        run(&rt, "nothing", true).await;
        rt.leave_refused_alone(NPC);
        assert!(rt.scheduler.goes_on(NPC));
    }

    /// **One who calls it without end is read with the next turn**, and does not cut
    /// short what it waits for. Another person does.
    #[tokio::test]
    async fn somebody_who_calls_without_end_is_gathered() {
        let (rt, _world) = playing().await;
        let speak = |who: &str| {
            let speech = EventKind::Speech {
                speaker: who.into(),
                text: "come here".into(),
                to: Addressed::You,
            };
            rt.scheduler.deliver(NPC, 0, Salience::NORMAL, speech);
        };
        for _ in 0..3 {
            speak("Ann");
            assert!(rt.scheduler.goes_on(NPC));
            rt.scheduler.tick(NPC, 0, 0, |_, _| Vec::new());
        }
        speak("Ann");
        assert!(!rt.scheduler.goes_on(NPC));
        assert_eq!(rt.scheduler.inbox_depth(NPC), Some(1), "it is not lost");
        let soon = Duration::from_millis(200);
        assert!(timeout(soon, rt.scheduler.called(NPC)).await.is_err());
        speak("Ben");
        assert!(timeout(soon, rt.scheduler.called(NPC)).await.unwrap());
        assert!(rt.scheduler.goes_on(NPC));
    }

    /// A refusal is the world's own line, and another world's characters have none of it.
    #[tokio::test]
    async fn a_refusal_is_read_and_nobody_else_runs_anything() {
        let (rt, _world) = playing().await;
        let refused = run(&rt, "nothing", true).await;
        assert!(!refused.landed);
        assert_eq!(refused.answer, "There is no program `nothing`.");
        rt.views.follow([(WORLD, &json!({}))]);
        rt.hear_of_jobs(NPC).await;
        assert!(rt.job_names(NPC).is_none());
        let other = run(&rt, "count", true).await;
        assert!(!other.landed, "{other:?}");
    }
}
