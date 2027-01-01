//! A fork's life, end to end (`docs/fork_and_merge.md` §3): forked from the
//! trunk's last sealed turn as a request arrives, worked with every act the
//! character has, answered with its `reply`, merged behind the trunk's head,
//! and told to the trunk in a notice.
//!
//! **It runs on the character's lease holder**, counted as one of the
//! character's turns so a hand-back waits for it. Its acts go through the
//! ordinary act path as [`ActSource::Fork`], so the world's authority applies
//! them one at a time, each fork reads its own act's answer, and a terminal it
//! connects to is its own connection.

use std::sync::Arc;
use std::time::{Duration, Instant};

use journals::experience::ExperienceKind;
use serde_json::{Map, Value};

use crate::api::now_ms;
use crate::authority::ops::{ActSource, Voiced, WorldOp};
use crate::engine::act::Act;
use crate::engine::event::{EventKind, Salience, TalkLine};
use crate::engine::experience::line;
use crate::engine::fork::ending::{self, After};
use crate::engine::fork::notice::{self, Done};
use crate::engine::fork::opening::{self, Line};
use crate::engine::fork::record::Request;
use crate::engine::fork::registry::{Begun, Key};
use crate::engine::mind::{compose_narrated, ForkTurn};
use crate::engine::runtime::Runtime;
use crate::engine::talk::key::Party;
use crate::engine::talk::turn::{talk_band, THROUGH_YOUR_TERMINALS};

/// How often the runner looks for a request whose fork is due.
pub const TICK: Duration = Duration::from_millis(250);

/// What a fork did, as its notice and the character's journal tell it.
#[derive(Default)]
struct Worked {
    asked: Vec<String>,
    done: Vec<Done>,
    told: Vec<String>,
}

impl Runtime {
    /// Whether a line on a private thread to `npc_id` is a request for a fork
    /// of its trunk (`docs/fork_and_merge.md` §9): a mind that takes no orders
    /// works its requests on forks, and a character that takes them answers on
    /// its conversations.
    pub fn forks_requests(&self, npc_id: u64) -> bool {
        self.is_bodiless(npc_id)
    }

    /// Lines from `member` on `thread` arrived for `npc_id`'s requests.
    pub fn request_arrived(&self, npc_id: u64, member: &str, thread: &str, lines: Vec<TalkLine>) {
        self.forks.arrive(npc_id, member, thread, lines, now_ms());
    }

    /// Work every request held here, for the runtime's life: each [`TICK`],
    /// the due ones fork.
    pub fn start_forking(self: &Arc<Self>) {
        let Some(spawner) = self.spawner() else {
            return;
        };
        let back = Arc::downgrade(self);
        spawner.spawn(async move {
            loop {
                tokio::time::sleep(TICK).await;
                let Some(rt) = back.upgrade() else {
                    return;
                };
                // A held character — suspended, or at rest — works nobody's
                // request: its lines wait, and fork once it is let go.
                for begun in rt.forks.due(now_ms(), |npc| rt.scheduler.is_held(npc)) {
                    let key: Key = (begun.npc, begun.thread.clone());
                    let fork = tokio::spawn(Arc::clone(&rt).fork_life(begun));
                    rt.forks.running(key, fork.abort_handle());
                }
            }
        });
    }

    /// One request, from its fork to its merge.
    async fn fork_life(self: Arc<Self>, begun: Begun) {
        let key: Key = (begun.npc, begun.thread.clone());
        if !self.standing.begin_turn(begun.npc) {
            // Being handed back: whoever holds it next rescans the thread.
            self.forks.end(&key, now_ms());
            self.forks.ran(&key);
            return;
        }
        let _working = Working {
            rt: Arc::clone(&self),
            key: key.clone(),
        };
        let mut wrote = false;
        match self.work_request(&begun, &mut wrote).await {
            Ok(()) => self.forks.end(&key, now_ms()),
            // Nothing written: the same lines can begin another fork with
            // nothing said or done twice.
            Err(e) if !wrote => {
                let wait = self.forks.put_back(&key, begun.lines, now_ms());
                tracing::warn!(
                    npc = begun.npc,
                    thread = %begun.thread,
                    retry_in_ms = wait,
                    "a request's fork could not begin: {e:#} — its lines wait for the next"
                );
            }
            Err(e) => {
                tracing::warn!(
                    npc = begun.npc,
                    thread = %begun.thread,
                    "a request's fork failed: {e:#}"
                );
                self.forks.end(&key, now_ms());
            }
        }
    }

    /// Fork, work, merge and tell. `wrote` is set before anything is written —
    /// the fork's first turn, the world, the thread — so a fork that fails
    /// with it unset changed nothing and may begin again.
    async fn work_request(&self, begun: &Begun, wrote: &mut bool) -> anyhow::Result<()> {
        let npc = begun.npc;
        let minds = self
            .minds
            .read()
            .unwrap()
            .clone()
            .ok_or_else(|| anyhow::anyhow!("the engine is not loaded"))?;
        let persona = self
            .persona_of_async(npc)
            .await
            .ok_or_else(|| anyhow::anyhow!("npc {npc} has no persona"))?;
        let (hosted, body) = self
            .body_of(npc)
            .ok_or_else(|| anyhow::anyhow!("npc {npc} has no body"))?;
        let world = hosted.id().to_string();
        let party = Party::of_member(&begun.member, |b| self.bodies.mind_of(&world, b));
        let first = begun.lines.iter().map(|l| l.seq).min().unwrap_or(0);
        let (name, earlier) = hosted
            .sim(|s| {
                let t = s.threads.direct_between(&body, &begun.member)?;
                let earlier: Vec<Line> = t
                    .since_joined(&body)
                    .iter()
                    .filter(|m| m.seq < first)
                    .map(|m| Line {
                        by: (m.from != body)
                            .then(|| s.threads.name_of(&m.from).unwrap_or(&m.from).to_string()),
                        text: m.text.clone(),
                    })
                    .collect();
                Some((t.as_named_to(&body), earlier))
            })
            .ok_or_else(|| anyhow::anyhow!("npc {npc} has no thread with {}", begun.member))?;
        let request = Request {
            party: begun.member.clone(),
            name: name.clone(),
            thread: begun.thread.clone(),
            began_ms: now_ms(),
        };
        let mode = persona.mode;
        let mut fork = minds
            .open_fork(
                npc,
                &persona.as_persona(),
                mode,
                &request.to_record(),
                talk_band(&party),
            )
            .await?;
        let source = ActSource::Fork {
            party: begun.member.clone(),
            fork: fork.timeline().raw(),
        };
        let about = match &party {
            Party::Person(handle) => self.journals.person(&world, handle),
            Party::Npc(_) => self.journals.bot(&world, &begun.member),
        };
        let heard = |worked: &mut Worked, lines: &[TalkLine]| {
            for l in lines {
                worked.asked.push(l.text.trim().to_string());
                self.journals.note(
                    &world,
                    &body,
                    ExperienceKind::Heard,
                    &line::heard(&l.name, &line::on_thread(true, ""), &l.text),
                    about.clone(),
                );
            }
        };
        let said = |l: &TalkLine| Line {
            by: Some(l.name.clone()),
            text: l.text.clone(),
        };

        let started = Instant::now();
        let mut worked = Worked::default();
        let mut read_to = begun.lines.iter().map(|l| l.seq).max().unwrap_or(0);
        let mut text = opening::opening(
            &name,
            &earlier,
            &begun.lines.iter().map(said).collect::<Vec<_>>(),
            self.is_bodiless(npc).then_some(THROUGH_YOUR_TERMINALS),
        );
        let mut turns = 0u32;
        // Every turn's calls so far: a turn making again what any of them
        // made — the last, or a cycle back to an earlier one — is a repeat.
        let mut made: Vec<Vec<String>> = Vec::new();
        let mut told_repeat = false;
        // Whether the fork has been told to answer now (`opening::answer_now`).
        let mut pressed = false;
        let ran: anyhow::Result<()> = async {
            loop {
                let mut within = self.within_for(npc, &source);
                within.fork = true;
                within.cooling.extend(STRUCK.iter().map(|a| a.to_string()));
                let seen = self.look(&minds, npc, &world).await;
                let parsed = minds
                    .fork_turn(
                        &mut fork,
                        npc,
                        &persona.as_persona(),
                        ForkTurn {
                            text: &text,
                            within: &within,
                            seen: seen.as_ref(),
                        },
                    )
                    .await?;
                if turns == 0 {
                    *wrote = true;
                    heard(&mut worked, &begun.lines);
                }
                turns += 1;
                let names: Vec<&str> = parsed.acts.iter().map(|a| a.tool).collect();
                let calls: Vec<String> = parsed.acts.iter().map(|a| a.summary()).collect();
                let refused = parsed.rejected.len();
                // Calls an earlier turn made, made again, are not made twice:
                // they were answered. The fork is told so, with what to do
                // instead, and a second repeat in a row ends its request. A
                // fork on WhiteWorld connected to the lights and let go of
                // them in turn, sixteen times.
                let repeated = !calls.is_empty() && made.contains(&calls);
                if repeated
                    && told_repeat
                    && ending::after(&names, refused, true, turns, started.elapsed()) == After::Done
                {
                    // **A request nobody has been answered on is not ended by
                    // a repeat.** It is given one last turn, told nothing more
                    // will be made, to answer with what it has: asked which
                    // dehumidifier was bought, Zen's fork searched the web
                    // twice, held the answer in its household layer, and
                    // ended having said nothing to the one who asked.
                    if worked.told.is_empty() && !pressed {
                        pressed = true;
                        tracing::info!(
                            npc,
                            turns,
                            "a request's fork repeated itself before answering, and is told to \
                             answer now"
                        );
                        text = opening::answer_now(&name, &worked.asked);
                        made.push(calls);
                        continue;
                    }
                    tracing::info!(
                        npc,
                        turns,
                        "a request's fork repeated its last calls again, and ends where it stands"
                    );
                    return Ok(());
                }
                told_repeat = repeated;
                let mut answers: Vec<String> = parsed.rejected.iter().map(|r| r.line()).collect();
                if repeated {
                    answers.push(opening::repeated(&name));
                }
                // A reply that did not reach them is read like a refused call:
                // the request is not answered until one does.
                let mut unsent = 0usize;
                for act in parsed.acts.iter().filter(|_| !repeated) {
                    let answer = match act.tool {
                        "reply" => {
                            let words = arg(act, "text");
                            let answer = self
                                .fork_reply(npc, &name, &words, &source, &world, &body, &about)
                                .await;
                            match answer.0 {
                                true => worked.told.push(words),
                                false => unsent += 1,
                            }
                            answer.1
                        }
                        _ => {
                            let r = self
                                .perform_said(npc, act, None, None, &source)
                                .await
                                .recorded;
                            worked.done.push(Done {
                                act: act.summary(),
                                answer: r.answer.lines().next().unwrap_or("").to_string(),
                                landed: r.landed,
                            });
                            r.answer
                        }
                    };
                    answers.push(answer);
                }
                match ending::after(&names, refused + unsent, false, turns, started.elapsed()) {
                    After::Goes => {}
                    After::Done => return Ok(()),
                    After::Bounded => {
                        tracing::warn!(
                            npc,
                            turns,
                            secs = started.elapsed().as_secs(),
                            "a request's fork reached its bound and is merged where it stands"
                        );
                        return Ok(());
                    }
                }
                let more = self.forks.take(&(npc, begun.thread.clone()));
                heard(&mut worked, &more);
                read_to = read_to.max(more.iter().map(|l| l.seq).max().unwrap_or(0));
                let arrived = match more.is_empty() {
                    true => String::new(),
                    false => opening::more(&name, &more.iter().map(said).collect::<Vec<_>>()),
                };
                // The answers to its acts at the head, as a trunk's turn
                // reads them, and what arrived since after them.
                text = compose_narrated(&answers, &arrived);
                made.push(calls);
            }
        }
        .await;
        if let Err(e) = &ran {
            tracing::warn!(
                npc,
                "a request's fork stopped working: {e:#} — what it did is merged"
            );
        }

        // What it took in is read, so the party's typing indicator stops —
        // on the authority, which writes the thread and runs the indicator.
        if *wrote && worked.told.is_empty() && read_to > 0 {
            let op = WorldOp::ReadThrough {
                npc,
                thread: begun.thread.clone(),
                seq: read_to,
            };
            if let Err(e) = self.world_write(&world, op).await {
                tracing::warn!(npc, "a fork's read did not reach its world: {e:#}");
            }
        }
        let timeline = fork.timeline();
        hosted.with_sim(|s| s.terminals.disconnect(&source.holder(&body)));
        match minds.merge(npc, &persona.as_persona(), mode, fork).await {
            Ok(merged) => tracing::info!(
                npc,
                fork = %timeline,
                turns = ?merged.fork_turns,
                moved = merged.moved.len(),
                acts = worked.done.len(),
                replies = worked.told.len(),
                ms = started.elapsed().as_millis() as u64,
                "a request's fork was merged behind the trunk's head"
            ),
            Err(e) => tracing::warn!(
                npc,
                fork = %timeline,
                "a request's fork was not merged: {e:#} — the next restart merges it"
            ),
        }
        if *wrote {
            self.scheduler.deliver(
                npc,
                self.world_ms(npc),
                Salience::NORMAL,
                EventKind::Notice {
                    text: notice::notice(&name, &worked.asked, &worked.done, &worked.told),
                },
            );
        }
        ran
    }

    /// Post a fork's `reply` on the request's thread, exactly as written, and
    /// write it down as said. Whether it landed, and its answer.
    #[allow(clippy::too_many_arguments)]
    async fn fork_reply(
        &self,
        npc: u64,
        name: &str,
        words: &str,
        source: &ActSource,
        world: &str,
        body: &str,
        about: &Option<journals::path::JournalPath>,
    ) -> (bool, String) {
        if words.trim().is_empty() {
            return (false, "Nothing was sent: the reply had no words.".into());
        }
        // The words are what is meant as well as what is said: the world's
        // `reply` refuses one that means nothing.
        let mut args = Map::new();
        args.insert("to".into(), Value::from(name));
        args.insert("intent".into(), Value::from(words.trim()));
        let act = Act {
            tool: "reply",
            args,
        };
        let done = self
            .perform_said(npc, &act, None, Some(&Voiced::words(words)), source)
            .await
            .recorded;
        if !done.landed {
            return (false, done.answer);
        }
        self.journals.note(
            world,
            body,
            ExperienceKind::Said,
            &line::said(name, &line::on_thread(true, ""), words),
            about.clone(),
        );
        (true, format!("Sent to {name}: \"{}\"", words.trim()))
    }

    /// What waited for `npc_id`'s private threads while it ran nowhere, or
    /// elsewhere — a `Told` pulse is not kept — and the connections forks a
    /// restart ended held: what a character started or woken here picks up.
    pub fn rescan_requests(&self, npc_id: u64) {
        let Some((hosted, body)) = self.body_of(npc_id) else {
            return;
        };
        let freed = hosted.with_sim(|s| s.terminals.disconnect_forks_of(&body));
        if freed > 0 {
            tracing::info!(npc_id, freed, "terminal connections of ended forks let go");
        }
        let waiting: Vec<(String, String, Vec<TalkLine>)> = hosted.sim(|s| {
            s.threads
                .unanswered_for(&body)
                .into_iter()
                .map(|(thread, member, lines)| {
                    let lines = lines
                        .into_iter()
                        .map(|m| TalkLine {
                            name: s.threads.name_of(&m.from).unwrap_or(&m.from).to_string(),
                            seq: m.seq,
                            from: m.from,
                            text: m.text,
                            account: m.account,
                            at_ms: m.at_ms,
                        })
                        .collect();
                    (thread, member, lines)
                })
                .collect()
        });
        for (thread, member, lines) in waiting {
            self.request_arrived(npc_id, &member, &thread, lines);
        }
    }
}

/// The acts a fork's grammar is without.
///
/// - `rest`: a fork's request ends when it calls nothing more, so it has no
///   rest of its own to take.
/// - `message` and `reach_out`: what they carry is an intent, worded by the
///   character's conversation with whoever it names — the voicing decode
///   `reply {text}` replaces (`docs/fork_and_merge.md` §3.1). Offered them, a
///   fork on WhiteWorld told John through `message` that it had turned the
///   lounge lights on, a line its trunk's history held, without looking at a
///   light; its own words to the one who asked are `reply`'s.
const STRUCK: &[&str] = &["rest", "message", "reach_out"];

/// The string `key` of `act`, or nothing.
fn arg(act: &Act, key: &str) -> String {
    act.args
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string()
}

/// A request's fork, counted among the character's turns: ended when dropped.
struct Working {
    rt: Arc<Runtime>,
    key: Key,
}

impl Drop for Working {
    fn drop(&mut self) {
        self.rt.standing.end_turn(self.key.0);
        self.rt.forks.ran(&self.key);
    }
}
