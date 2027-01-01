//! Tests of a character's programs, against a small world of the tests' own over HTTP
//! (`docs/world_workspace.md` §6.2).
//!
//! The world keeps jobs by name and ends one when the test says so. What is tested is
//! npcd's half: what it asks, what the character may name, and when it is called.

use super::*;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use axum::extract::{Path as At, State};
    use axum::routing::post;
    use axum::{Json, Router};
    use candle_conversation::stencil::{compile, compile_action_loop, TestVocab, ToolCallEnvelope};
    use tokio::net::TcpListener;
    use tokio::sync::watch;
    use tokio::time::timeout;

    use super::super::tests_support::tests::{act, embody, vaulted, WORLD};
    use super::*;
    use crate::engine::event::Addressed;
    use crate::engine::tools::{specs_within, ACTS_PER_TURN};

    const NPC: u64 = 7;

    /// Long enough for the ends that are gathered, and short for a test.
    const SOON: Duration = Duration::from_secs(8);

    /// A world that keeps jobs: each runs until the test ends it.
    #[derive(Clone)]
    struct Jobs {
        /// By name: how each ended, `None` while it runs.
        jobs: watch::Sender<BTreeMap<String, Option<Value>>>,
        asked: Arc<Mutex<Vec<(String, Value)>>>,
    }

    impl Jobs {
        async fn start() -> (Jobs, Value) {
            let world = Jobs {
                jobs: watch::channel(BTreeMap::new()).0,
                asked: Arc::default(),
            };
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let router = Router::new()
                .route("/workspace/jobs/:what", post(answer))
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

        fn asked(&self, what: &str) -> Vec<Value> {
            let asked = self.asked.lock().unwrap();
            let of = asked.iter().filter(|(w, _)| w == what);
            of.map(|(_, v)| v.clone()).collect()
        }
    }

    async fn answer(
        State(world): State<Jobs>,
        At(what): At<String>,
        Json(asked): Json<Value>,
    ) -> Json<Value> {
        world.asked.lock().unwrap().push((what.clone(), asked.clone()));
        let job = asked["job"].as_str().unwrap_or_default().to_string();
        Json(match what.as_str() {
            "start" => {
                let name = asked["command"].as_str().unwrap().split(' ').next().unwrap();
                if name == "nothing" {
                    return Json(json!({"refused": "There is no program `nothing`."}));
                }
                world.jobs.send_modify(|jobs| {
                    jobs.insert(name.into(), None);
                });
                json!({"job": name, "waits": name == "wait"})
            }
            "wait" => {
                let names: Vec<&str> = asked["jobs"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
                let most = Duration::from_secs(asked["most_s"].as_u64().unwrap());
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
    async fn playing() -> (Arc<Runtime>, Jobs) {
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
        assert_eq!(world.asked("start")[0], json!({"for": "7", "command": "count --shelf 4"}));

        let waiting = tokio::spawn({
            let rt = Arc::clone(&rt);
            async move { rt.wait_due_or_ended(NPC).await }
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        world.end("count", "panic", &["the shelf is gone"]);
        tokio::time::sleep(Duration::from_millis(100)).await;
        world.end("sort", "done", &[]);
        assert!(timeout(SOON, waiting).await.expect("it was called").unwrap());
        assert_eq!(
            rt.take_ends(NPC).unwrap(),
            "count PANIC after 5s\n  the shelf is gone\nsort done after 5s\nstill running: watch"
        );
        assert_eq!(rt.take_ends(NPC), None);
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
        assert!(line.ends_with("still running: count") || !line.contains("PANIC"), "{line}");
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

    /// **`stop` names only what runs, and `output` what there is**; with nothing there
    /// neither can be called, and the grammar still compiles.
    #[tokio::test]
    async fn the_grammar_names_the_jobs_there_are() {
        let (rt, world) = playing().await;
        let names = |rt: &Runtime| -> Vec<String> {
            let within = rt.within(NPC);
            let specs = specs_within(Mode::Physical, &within);
            let env = ToolCallEnvelope::qwen35();
            let spec = compile_action_loop(&specs, &env, ACTS_PER_TURN, "<|im_end|>", None).unwrap();
            compile(&spec, &TestVocab::new()).unwrap();
            specs.into_iter().map(|s| s.name).collect()
        };
        let none = names(&rt);
        assert!(none.contains(&"run".to_string()) && !none.contains(&"stop".to_string()));
        assert!(!none.contains(&"move_to".to_string()) && !none.contains(&"scan".to_string()));
        run(&rt, "count", true).await;
        run(&rt, "sort", true).await;
        world.end("sort", "done", &[]);
        rt.hear_of_jobs(NPC).await;
        assert!(names(&rt).contains(&"stop".to_string()));
        let jobs = rt.job_names(NPC).unwrap();
        assert_eq!((jobs.running, jobs.known), (vec!["count".into()], vec!["count".into(), "sort".into()]));
        let listed = rt.jobs_listed(NPC).unwrap();
        assert!(listed.starts_with("- count: running"), "{listed}");

        let read = rt.perform(NPC, &act("output", json!({"job": "sort"})), None).await;
        assert_eq!(read.recorded.answer, "sort, lines 1 to 1 of 1:\none");
        assert_eq!(world.asked("output")[0]["lines"], 40);
        let stopped = rt.perform(NPC, &act("stop", json!({"job": "count"})), None).await;
        assert_eq!(stopped.recorded.answer, "count stopped after 5s");
        assert!(rt.job_names(NPC).unwrap().running.is_empty());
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
