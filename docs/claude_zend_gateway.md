# Claude and zend: one orchestrator, one workhorse

**Status: built.** This document is authoritative over the remote
MCP endpoint (`/mcp` behind the `web` gateway), the gateway's OAuth
authorization server for it, the global skills that drive it, and the routing
rules a Claude session follows. Where it names machinery that already exists,
that machinery's own document stays authoritative, and the amendments this
design makes to them are listed in §16:

| Machinery | Document |
|---|---|
| zend conversations, provenance and the working set | `docs/zend_working_set.md`, `docs/archived/attention_provenance.md` |
| The journal | `docs/zend_journal.md` |
| The layers | `docs/zend_layers.md` |
| Sign-in and identity | `docs/web_gateway_design.md` §5 |
| Membership, A/B upgrades, rollouts, maintenance commands, agents | `docs/replicated_substrate.md` §3, §11, §12 |
| keep and the hand-off | `docs/replicated_substrate.md` §3.9 |
| Where `/mcp` is served: an aggregator over the MCP servers zend and npcd each run at `/v1/mcp` | `docs/mcp_app.md` |

**`/mcp` is the aggregator's** (`docs/mcp_app.md`). zend serves its tools as
an MCP server of its own at `/v1/mcp`, and the aggregator serves them to Claude
beside npcd's, calling zend through the gateway as the caller. The protocol,
the sessions and the challenge below are written once in the `mcp-server`
crate, which zend and the aggregator both serve on. Where this document places
them in zend's `http.rs`, read `mcp_server::http`. zend's sessions are in
`zend/src/mcp/state.rs`. What the tools do is unchanged, and stays zend's.

Every statement below about existing code carries its source; the sections
describe what is built. The Claude-side facts (§12, §13) were checked against
Anthropic's and the MCP specification's published documentation the same day.

## 1. Why

The work this repository and Battle Cities need is mostly volume: reading,
implementing against a spec, building, testing, deploying, watching, checking.
Done in Claude Code, all of it is paid for out of one Max 20 subscription, and
heavy, quality-sensitive work uses that up in about half a week. Cheaper
models and thinner checking are quality drops, and a fresh context per task
loses the anchors a long session builds up.

zend runs on hardware already owned. Its marginal cost per token is power, its
conversations persist and are projected by provenance, and its batched engine
serves dozens of conversations at once. It is not yet as reliable as Claude: it
can attribute a fact to the wrong file or state something it never read.

So the work is split by what each is good at, not replaced:

| Claude (Max 20 is the whole budget) | zend (tokens are effectively free) |
|---|---|
| Orchestration: what to do next, in what order | Implementation against a written spec |
| Answering zend's questions, and pushing it on when it is stuck (§6.2) | Asking, with options and evidence, instead of guessing |
| High-level design and its documents | Reading and answering questions about the code |
| Reviewing zend's results, and drilling in where one looks wrong | Building, testing, watching |
| Every decision that needs the user's approval | Web research, code review, security review |
| The work itself, when zend is down | Verifying its own work before it answers |

The aim is to move at least 10× — and towards 100× — more work through the
same Claude budget, without lowering the standard of what is accepted.

## 2. Shape

```
                                          ┌─ zend member: /mcp; native conversations
 Claude Code ─┐                           │    (provenance, journals) and tools
              ├─ remote MCP ─► gateway ───┼─ every member: maintenance commands, status, logs
 claude.ai  ──┘   /mcp       sign-in, OAuth├─ agents (inside each motherd): build, test, run
      │                                   └─ keep, on each machine: trials, start, stop
      └─ global skills: the workflows, the prompts, the result formats, the fallback
```

Five parts:

1. **Work tools** (§3): attach to a zend thread — Claude's own conversation in
   zend (§4) — start work on it, and read what came back through the journals
   the thread and its workers keep (§5).
2. **Operations tools** (§8): the cluster's management, build, test and deploy
   flows.
3. **The authorization server** (§12): OAuth for the MCP clients, in the
   gateway beside the sign-in it already owns, through the Google account it
   already uses.
4. **Global skills** (§7, §9): each workflow is a skill: what it calls, the
   prompt it sends, what it requires the worker to verify, the result format,
   what needs the user's approval, and what Claude does if zend is down. A
   skill is a markdown file: tuning a workflow is an edit, with no build and
   no deploy.
5. **Routing rules** in each project's `AGENTS.md` (§10).

**Remote, not local.** The endpoint is served over HTTPS through the gateway, so the
same tools reach the cluster from Claude Code on any machine and from an
ordinary claude.ai conversation. claude.ai calls connectors from Anthropic's
cloud (`160.79.104.0/21`), so `/mcp` and the authorization server's endpoints
must be reachable from the internet with nothing in front of them that refuses
those addresses (§13.1). Nothing in the workflows needs the caller's shell or
files: zend and its agents build, edit, push and deploy, and Claude
orchestrates and reviews.

## 3. Work tools

MCP's Streamable HTTP transport, served by a zend member at `/v1/mcp`
(`zend/src/mcp/server.rs` on `mcp_server::http`) and reached through the
aggregator at `/mcp` (`docs/mcp_app.md`). The gateway turns the bearer token
into the caller (§12). It answers both protocol eras in use:

- **2025-11-25**, claude.ai's: `initialize` negotiates the version and opens
  a session named by `Mcp-Session-Id`; an unknown session is `404`, which
  tells the client to initialize again.
- **2026-07-28**, Claude Code's: no handshake and no session; every request
  names its version on `MCP-Protocol-Version` and its client in
  `params._meta`, and `server/discover` describes the server. What the server
  holds for such a client — its attached thread — is keyed by its token. A
  version served by neither era is `400` with `-32022` and the supported list.

A browser `Origin` naming anywhere but this origin is `403`.

### 3.1 Native zend conversations, never a passthrough

**Every delegated turn is a native zend conversation**, so it is projected the
way a dialogue is:

- **provenance retrieval** over every layer — `repo_map`, `code_reading` —
  scoped to the conversation's branches (`docs/zend_layers.md`, "Tied to a branch");
- **the working set**: seeds, the files its reads lock, momentum
  (`docs/zend_working_set.md`);
- **its journal and its ancestors' journals** in its prompt (§5);
- its own branch per repository, its tool rounds' changes, its owner.

The turn is submitted on `POST /v1/chat/completions` with `conv_id` naming the
worker and zend's own model (`zend/src/api/mod.rs`). With any model but
`passthrough` that route runs zend's projection through `session.submit`, and
answers `400 missing_conv_id` without a `conv_id` (`zend/src/api/chat.rs`,
`missing_conv_id`).

**No `/mcp` path chooses `passthrough`.** The route itself does not refuse it:
`model: "passthrough"` is the door for OpenAI-style clients that send their
whole context on every call, open to any `User`-role caller, and runs those
messages through `submit_passthrough` without touching the substrate
(`zend/src/api/chat.rs`, `zend/src/passthrough.rs`) — exactly what delegation
exists to avoid. So delegation is held by what the MCP side submits, not by a
refusal at the route: a task's turn goes straight to `ZendSession::submit` with
a worker's `conv_id`, and a chat's send (`zen_chat_send`) posts to the route
with `model: "zen-code"` and the chat's `conv_id`
(`zend/src/mcp/chats/dialogue/mod.rs`, `request`). A passthrough conversation
names no owner, so the ownership layer serves it to an Admin alone
(`zend/src/mcp/ownership.rs`).

*Replaced design:* the first design had the endpoint refuse `passthrough`. The
route was built open to OpenAI clients instead, and the MCP tools never submit
one.

### 3.2 Tools

Every conversation is addressed by its **path** (§5.2): `T:review-layers` for a
thread, `T:review-layers/verify-expiry` for a worker under it. A tool taking a
`journal` takes a path, or `"self"` for the thread the session is attached to
(§5.3).

| Tool | Does | Returns |
|---|---|---|
| `thread_attach {thread}` | Binds the MCP session to `thread`, creating it on first use (§4) | The thread's path and its journal's head lines |
| `repo_task_start {thread, name, prompt, role?, priority?, effort?, driven?, projection?, seed?, reprojection?, wait_s?}` | Starts a worker named `name` under `thread` (§4, §5.2), runs the task on it, waits for its journal entry (§5), records the outcome on the thread, and archives the worker once it is `done` | One of the states of §3.3 |
| `job_status {jobs, wait_s?}` (`docs/jobs.md` §4) | Waits on one or more running jobs, tasks among them (`task:<thread>/<name>`), answering as soon as any of them leaves `running` (§3.3) | That worker's state, and for each still running what it has done so far, with any journal entries not yet given |
| `job_read {job, page, wait_s?}` (`docs/jobs.md` §3) | One 200-line page of a task's output: its prompt, its journal entries as drafted, its question or answer, then its turn's report (rounds, time, calls by tool, what failed) at the end | The page, and where it is |
| `repo_task_reply {task, answer}` | Answers a worker's question or unsticks it (§6.2): the answer is the worker's next turn | As `repo_task_start` |
| `repo_task_nudge {task, message}` | Sends guidance to a running worker, taken at its next round head (§6.2) | `queued` |
| `job_cancel {job}` | Stops a running worker at its next tool round: no further call runs and it answers with what it has, then stays live for `repo_task_reply` to redirect (§6.2) | As `job_status`: `stopped` once it has |
| `journal_read {journal, entry?, offset?, limit?}` | Without `entry`: the journal's entries, one line each, with open items. With an `entry` (or an entry address, `…#12`): pages the turns behind it | The journal as the prompt reads it, or `limit` lines from `offset` (200 by default, 400 at most) |
| `journal_grep {journal, pattern, entry?, max_results?}` | Case-insensitive substring search of a journal's entries' turns; `journal` may be a subtree (`T:review-layers/*`) | Each hit's path, entry, turn and line; 20 hits by default, 50 at most |
| `journal_note {journal, text}` | Records a note — a decision and its reason, what the user said — on a thread or project journal as one entry (§4); on a memory journal, `~/…` or `@group/…`, something to be remembered (`docs/memory_backbone.md` §6.6) | The entry's address; on the memory, the line's address and who reads it |
| `journal_forget {journal, says}` | Forgets the one line of a memory journal that says `says`, or the line an address names; thread and project journals stay as written | The line forgotten, or the lines a phrase matched when it matched several |
| `journal_edit`, `journal_create`, `journal_link`, `journal_focus`, `journal_accept`, `group_create`, `group_describe`, `group_add`, `group_remove`, `group_default` | The memory's own changes (`docs/memory_backbone.md` §6.5, §6.6) | What changed |
| `get_user_context` | The conversation's frame: its journal, each above it, the person, each group they frame, within the client's budget (`docs/mcp_user_context.md` §2.2) | The frame, framed as notes |
| `user_episode_note {tool, summary?}` | Records an episode on the conversation's journal — called by the aggregator only; in no listing (`docs/mcp_user_context.md` §2.3) | The episode's line |
| `thread_list {prefix?}` | The caller's threads, newest first | Path, last activity, open items, any worker waiting on Claude |
| `thread_archive {thread}` | Archives a finished feature's thread | The thread's last state |
| `zen_chat_send {text, chat?, effort?, projection?, seed?, reprojection?, wait_s?}`, `zen_chat_read {chat, after?, wait_s?}`, `zen_chat_close {chat}` | A private chat with Zen, named by the id the send that opened it answers with — never by the MCP session, which claude.ai shares across conversations — disposed of, conversation tombstoned and records ceased, when closed or twelve hours idle (`docs/zen_chat.md`) | The chat's id and Zen's answer; the chat's messages; `disposed` |

**How they are served.** The member serving `/mcp` runs the tools in
process, on the session (`zend/src/mcp/tools/`, one file per tool), not
through zend's REST routes:

- **Threads, workers and the thread's journal are records** — custom objects
  in the substrate under `mcp/…`, keyed by the owner (`zend/src/mcp/threads.rs`)
  — so they replicate, and any member reads them. A path resolves to its
  record by the owner's key and the names in it, with no lookup table.
- **A task's turn** is submitted on the worker's conversation through
  `ZendSession::submit`, the call `POST /v1/chat/completions` makes, so it is
  projected exactly as a chat turn is. Its draft is `journal_draft`, its
  entries `journal`, its evidence `journal_turns`, and its archive
  `archive_worker`, which keeps the journal text (§4).
- **`repo_task_nudge`** queues as records under the worker's conversation
  (`zend/src/mcp/nudges.rs`), so it reaches the worker whichever member took
  the call; the loop takes the queue where a tool round's results become the
  next turn's input — after the check that ends a round with no results, so a
  nudge never makes a turn of nothing (`session/inference_stream/stream_turn.rs`, `nudges::follow`).
- **MCP sessions are records** under `mcp/session/` (`zend/src/mcp/state.rs`).
  A handshake session is kept under its `Mcp-Session-Id`. A 2026-07-28
  client's is kept under its person and client, and the aggregator's own
  session the call is made on behalf of (`docs/mcp_app.md` §3), none of which
  a token refresh changes. Each holds the thread it is attached to, and is
  swept after 30 days unused. So `/v1/mcp` is `Dispatch::Any`: any member
  answers any call.

**Owned, and checked.** A worker's conversation id names its owner —
`mcp:<owner key>:<thread>/<name>` — and the owner key is the first 16 hex
digits of `sha256(provider \0 sub)` from the gateway's `X-Tokera-Provider` /
`X-Tokera-User` (`zend/src/mcp/caller.rs`). Every record `/mcp` keeps is
under that key. On zend's other routes, a layer over the whole route table
(`zend/src/mcp/ownership.rs`) answers `404` to any request whose path or
`x-tokera-conversation` header names such a conversation for anyone but its
owner or an Admin; the chat route checks its body's `conv_id` the same way,
and `GET /v1/conversations` lists them to their owner and Admins alone.
Conversations that name no owner — the dialogues zend's own UI makes — keep
the access they have.

### 3.3 Long work

**A run is judged by its turn report**, the end of the task's output
(`job_read {job: "task:...", page: N}`, `docs/jobs.md` §3). The counts a worker's activity
sentence is made from also keep the time spent in tools, every failed call by
how it failed, and when it first changed a file and first committed. They live
on the worker's record and cover its latest turn.

**The work never runs inside a tool call.** A task's turn, and every task a
worker starts with `repo_task_start` (§6.1), runs on zend to completion whether
or not anyone is waiting, as every zend turn does; a worker waits on the tasks
it started server-side, with `job_status`, so fan-out inside zend meets no
client limit at all. Only Claude's wait on zend is bounded, and a tool call is
never held longer than `wait_s`:

- **Start everything, then wait on all of it.** `repo_task_start` answers `running`
  within `wait_s` and the worker carries on, so Claude starts as many tasks as
  it wants in one turn. `job_status {jobs: ["task:review/verify", ...]}` then waits on the whole
  set and answers as soon as **any** of them leaves `running` — `done`,
  `question`, `stuck` or `error` — with that worker's result and, for each
  worker still running, what it has done. Claude handles that one (reads the
  answer, answers the question) and waits again on the rest. A question from
  any worker surfaces on the next return, so no worker sits blocked behind
  another's long build.
- **A short wait is the progress report.** `job_status`'s `wait_s` defaults to 60 s (`repo_task_start`'s and
  `repo_task_reply`'s to 45 s), so a
  wait that finds every worker still running answers every 60 s with, for
  each, one sentence counted from its turn's stream — never summarised by a
  model (`zend/src/mcp/activity.rs`): `running 4m10s, 6 rounds: 1,934
  thinking tokens, 12 tool calls (web_fetch 5, web_search 4, file_grep 3); now
  thinking` — and the journal entries it has drafted since Claude last heard.
  Claude reads them and calls again, or stops waiting when the entries already
  answer it. The counts are on the worker's record, which the worker's beat
  writes every 30 s and at once when a round ends or a batch of tool calls
  begins, so a wait on any member reads the same sentence.
- **Each entry is given once.** A record per worker
  (`mcp/reported/<owner>/<thread>/<name>`, `zend/src/mcp/reported.rs`) holds
  the newest entry a tool result has handed Claude; every later answer gives
  only the entries after it. A worker that is `done` answers with its final
  response **whole** — the answer to the task — and only the entries not
  already given, so the last answer is short and quick.
- **The response starts at once, and the GUI follows every step.** The stream
  opens on the call and carries an MCP progress notification for each step
  the waited workers take — a round, a batch of tool calls, a journal entry —
  and at least every 15 s, so Claude Code's first-byte and idle timers never
  fire. Notifications are shown to the person, not read into Claude's context,
  so they cost the conversation nothing.
- **`wait_s` is bounded per client** (§13.2), the client named by the MCP
  session's `clientInfo`:

| Client | `job_status` `wait_s` default | `wait_s` at most | How long waits are carried |
|---|---|---|---|
| claude.ai, Claude Desktop | 60 s | 200 s, inside the 240 s cap | Polling: each `job_status` holds up to `wait_s` and answers with what each worker has done; the model has no notification channel, so the answers are its progress report |
| Claude Code | 60 s | 240 s, inside the claude.ai connector's ~300 s | Polling as above: a longer wait is another call |

`repo_task_start`, `job_status` (for a task) and `repo_task_reply` answer one of:

| State | Meaning |
|---|---|
| `done` | The task ended: its final response whole, its citation audit (`docs/mcp_guides.md` §4), and its journal entries not already given — or, when it kept none, why, from its draft's record (refused, judged to add nothing, not finished in time). The worker is kept whole, to be continued with `repo_task_reply` (`docs/mcp_guides.md` §3). |
| `running` | Still working: the worker's path, the sentence of what its turn has done, and the journal entries not already given. |
| `question` | The worker asked Claude (§6.2): the question, its options, what it tried, its pointers. The worker is live, its turn ended. |
| `stuck` | The repeat guard or the round cap closed its turn (§6.2): the closing response. The worker is live. |
| `error` | The turn failed: the error. The worker is archived with its evidence. |

A task worker is archived as it ends `error`; one that is `done`, asked, or is
stuck stays whole, costing nothing while idle, until its thread is archived or
it sits 24 hours untouched (`docs/mcp_guides.md` §3).

### 3.4 What a task turn runs as

- **Tools by role** (`zend/src/access.rs`): an Admin's tasks run with
  `tools: comprehensive` — the agents, the git tools, web search — within the
  guardrails of §11; anyone else's are served `restricted`, which grants no
  commands, network or push (`access.rs`). A skill that needs
  Comprehensive tells a non-admin it cannot run. Which operations, memory,
  bot and task tools each kind of conversation reaches — a task, a chat, a
  person's dialogue — is `docs/zen_tool_reach.md` §6.1's table.
- **`effort` `deep` by default, `think` on**, no verbosity cap: tokens are not
  the constraint. `repo_task_start` takes `effort` — `balanced`, `deep` or
  `exhaustive`, the effort dial's levels 2–4 (`threads::Effort`) — kept on the
  worker's record and used for every turn it runs, its answers' included. `exhaustive` is for work that must weigh many results
  against each other: a research run that read 50K tokens of search results
  with under 3K tokens of thinking extracted the facts and missed that two of
  its own findings contradicted each other. Effort is how hard a turn thinks;
  priority, below, is only how soon it decodes.
- **Retrieval dials; where none is named, memory provenance with tools and
  balanced without** (`retrieval_dials.rs`).
  `repo_task_start` and `zen_chat_send` take `projection` — `full` (every
  layer provenance selects from), `limited` (the journals and the
  conversation's own turns alone) or `minimal` (the tool catalog alone, so
  nothing with tools off) — `seed` (whether a new conversation opens on its
  configured seed files) and `reprojection` — `full`, `held` (not inside the
  think block) or `opening` (selected once, at the turn's opening). The
  composer's **provenance** dial, a chat request's `provenance`, sets the three
  together: `off` (minimal, no seeds, opening), `memory` (limited, no seeds,
  opening), `balanced` (every kind in half its room, seeds, opening) or
  `extensive` (full, seeds, chosen again as the turn goes). The composer starts
  by the same rule: a turn with tools reads the files it wants, one without
  knows only what it is shown. They are
  kept on the worker's record and set on every turn it runs, as selectors of
  the turn (`projection::turn_dials`); a lower level keeps a task to what it
  is given. On a web UI conversation (`docs/zen_chat.md` §6) they go on the
  chat request as its own fields.
- **`driven` `attended` or `alone`** (`mcp::driven`,
  `docs/zen_memory_and_guides.md` D5). A task is `attended` when its
  coordinator waits on it, answers its questions and checks its result;
  `alone` when nobody will — Grok's, whose drive ends seconds after it is
  spoken. Left out, it is `alone` for the Grok client and `attended` for every
  other; a task Zen starts is attended by its starter. It is kept on the
  worker's record and selects an option of the `driven` selector in
  `projection.yaml`: `attended` emits nothing, `alone` seals one section
  telling the worker nobody will answer — to decide within its brief, land its
  own result, check it, and leave what only the user may approve pending. When
  an alone task settles, its end is kept for its owner in a ring of ten
  (`mcp::outcomes`, `mcp/outcome/<owner>/<slot>`), and `get_user_context` raises
  the newest — one aloud, three written — in their next conversation from any
  client, marking nothing read.
- **Decode priority `normal` by default.** Priority is a layer's, and a worker
  is a dialogue-layer conversation, so it would decode at the dialogue's `urgent`
  (`zend/src/prompts/projection.yaml`), level with a live user. A conversation
  may record a band of its own under `decode_band`
  (`DecodePriority::METADATA_KEY`), which the scheduler reads when it makes the
  conversation's slot (`scheduler::band::recorded_band`) in place of its
  layer's. `repo_task_start` records it from `priority` — `normal` by default, `high`
  for a task someone is waiting on interactively — before the task's first
  turn. Priority is a decode-to-prefill
  airtime ratio, not strict ordering
  (`candle-conversation/src/projection/schema/mod.rs`).
- **The caller as owner**, so the conversation is theirs and replicates as
  theirs.

## 4. Threads and workers

Two kinds of conversation, with different lives.

**A thread — one per feature or area — is Claude's conversation in zend.** It
is named by the caller and outlives every task on it: `bc-wearables`,
`zend-review-layers`, `release-5739c544`. Its journal is where the feature's
anchors live: what Claude decided and why, what the user said, what each task
found. A skill names the thread from what it is asked about; two unrelated
tasks never share one, because a shared thread answers from the wrong history.

`thread_attach` binds an MCP session to a thread and creates it on first use, so
`"self"` means the same thing over MCP as inside zend. Several Claude sessions
may attach to one thread — a Claude Code session and a claude.ai chat on the
same feature — and each entry they cause names the session it came from.

**A thread's journal is written, not drafted.** A thread holds no model turns:
nothing in it is decoded. Each entry is built by the server from what Claude
did, so it says exactly what Claude said, with no model between:

1. **From the calls Claude makes, unasked.** Each `repo_task_start`, `repo_task_reply`
   and `repo_task_nudge` becomes one entry: the task's name and what it was asked,
   and, once it ends, the worker's entry line and its address
   (`T:review-layers/verify-expiry#3`). The worker's evidence stays with the
   worker; the thread holds what Claude read. Delegating is the record:
   nothing has to be remembered.
2. **From Claude's notes.** What no call carries — a decision and its reason,
   what the user said, a design turn — Claude records with
   `journal_note {journal: "self", text}`, one entry per note.

The note's text is filed as the turn behind its entry, so `journal_read` and
`journal_grep` reach it as they reach any entry's turns. The notes
route appends a turn with no model reply — every dialogue turn is otherwise
decoded — and keeps the entry through the journal's own keep path
(`journal.kept`, the section submit), so it seals, folds and replicates like
any entry. Its claims are labelled by speaker: `Claude said:` for a note,
`Claude started:` for a task, `Task ended:` for an outcome (`zend/src/journal/style.rs`
holds `Claude said:`; `zend/src/mcp/threads.rs` the thread's other two).

Claude learns to keep the thread from the tools' own descriptions and the
skills (§7.1). The thread's journal is the anchor Claude re-reads after its
own context is compacted.

**A worker — one per task — is where a task's work runs.** `repo_task_start` creates
it under the `name` the call gives it (§5.2). **A worker inherits its
ancestors' journals, never their turns** (§5.1): it is minted like any
dialogue, from `base_conv` and parented on the **seed alias**
(`ConversationEngine::set_forked_from_seed`), which each member resolves to the
end of the priming chain it holds now; its thread is recorded as its **journal
parent** in its metadata — not as its `forked_from`, which every mint writes to
the alias. The chain's links are ingest units every member holds; `base_conv`
is the process's own and no other member has it, so a dialogue parented on it
lost its seed on any member but the one it was born on, and one parented on a
chain end by id kept that chain after it was rebuilt. So the worker opens with the thread's decisions and
earlier outcomes in its prompt, at no prefill, and its own task prompt states
the task in full.

Inheriting turns was considered and refused: inherited turns are pinned whole
and unscored (`candle-conversation/src/projection/selection.rs`), up to
`INHERITED_CHAIN_TOKEN_CAP` (64K tokens) across the chain, and an ancestor
that does not fit is dropped together with everything above it — the priming
chain included (`candle-conversation/src/substrate/registry.rs`). A long
thread would have cost every worker its priming.

The worker runs the task's rounds — its reads, its builds, its tool output —
and ends in its journal entry (§5). The tasks it fans out to and its verifier
are workers too, started by it on the same thread (§6.1).

**When the task ends, the result goes up:**

1. the outcome is entered on the thread (above): the worker's entry line and
   address;
2. the worker itself, when `done`, is kept whole so `repo_task_reply` can continue
   it, and archived the same way when its thread is archived or after 24 hours
   untouched (`docs/mcp_guides.md` §3); when it failed, it is archived at once.

**An archived worker keeps the turns behind its entries.** Archiving a
dialogue keeps its entries and ceases the text filed under them
(`archive_conversation` → `cease_journal_text`, `zend/src/session/conversations.rs`
and `zend/src/session/journaling.rs`), because nothing reads an archived
conversation's turns. A worker's
are exactly what is read later — the evidence behind a task's outcome — so a
worker is archived through `archive_worker`, which keeps its filed turns,
and they go only when its thread is tombstoned (§16). An archived conversation
is not open, so the calendar fold, which runs over the open conversations, never
folds it (`docs/zend_journal.md` §4.2); its addresses stay exact.

**When the feature is done, the thread is archived too** (`thread_archive`), on
Claude's call or the skill's, or by the hourly sweep once its newest activity is
24 hours old with nothing running (`zend/src/mcp/archiving.rs`). Until then it
stands, costing nothing while idle: every conversation's K/V is in the
substrate.

So a feature's history is one thread journal of decisions and outcomes, each
outcome pointing at the archived worker that holds its evidence, and the live
substrate holds only the threads and workers still in work.

## 5. Journals

The journal is the summary layer, and it already exists
(`docs/zend_journal.md`): every claim in an entry cites the turn parts it came
from, and the server derives its kind from what it cites. A coding journal
carries no typed facts: its claims rest on the turns they cite.
The kinds are `Observed` / `Heard` / `Did` / `Inferred`
(`journal-core/src/entry.rs`, `Kind`), rendered `Saw:` / `User said:` / `Did:` /
`Concluded, not seen:` (`zend/src/journal/style.rs`): a user turn is
`Heard`, a user turn carrying a `<tool_response>` is `Observed`, an assistant
turn is `Did` (`zend/src/journal/origin.rs`). In an `/mcp` worker every
user turn is Claude's — the task, an answer, a nudge — so `Heard` renders
`Claude said:` there (`style_for`, `zend/src/journal/style.rs`).

**Every task ends with an entry.** The journal drafts on its own cadence —
when each request finishes, and within a long one every 16 of its rounds or
under selection pressure (`zend/src/journal/state.rs`, `docs/zend_journal.md`
§6) — so a long task may already have entries. When the task's turn ends,
`repo_task_start` asks for a draft (`POST …/journal/draft`) and polls
`GET …/journal` until the journal covers the task's last turn. The task's
result is every entry whose span overlaps the task's turns, the last of them
first. Two things about the draft route shape this:

- It only starts the draft: `202 {from_turn, to_turn, parts}`, the entry kept
  later (`ZendSession::journal_draft`, `zend/src/session/journaling.rs`). `GET …/journal`
  reports `drafting` and `covered_to` (`journal-core/src/record.rs`),
  so the task waits for `drafting` to clear, then takes the entries whose ids
  are past the newest the worker's journal held before the task began
  (`zend/src/mcp/workers/mod.rs`).
- It answers `409 draft_running` while a draft runs — checked under the same
  lock that begins one, so a draft that starts in between is never read as
  nothing new — `409 nothing_to_draft` when nothing is new, and `409 not_open`
  when the conversation is not open on the member (`zend/src/api/journal.rs`).
  The task waits a running draft out and asks again (`finish_journal`).

A draft that skips the final stretch (`journal_skip`, `zend/src/journal/style.rs`) still
advances `covered_to`; the task's result is then its earlier entries, and
`repo_task_start` says the final stretch added nothing.

**The prompt makes the entry tight.** A skill's prompt ends by asking for a
final response in a fixed shape — verdict, findings, pointers (file:line,
URL, branch, commit, job) — so the stretch the draft reads ends in exactly
what the entry needs to say.

**Claude reads the entry, and narrows only when it needs to:**

1. the entry — one line, its claims with their kinds, its open items;
2. `journal_grep` for a specific claim's evidence — over one worker, or the
   thread's whole subtree when Claude does not yet know which worker learned
   it;
3. `journal_read` with the entry for the pages around a hit.

The cost of a delegation, to Claude, is one entry. The cost of studying it is
only the pages or hits Claude actually reads, each bounded well inside a tool
result's limits (§13.2).

**An entry is evidence, not truth.** The replays measured zend attributing a
fact to the neighbouring file and asserting a measurement it never read. A
claim Claude will act on — merge, deploy, report to the user — is checked
against the turns it cites. A `Concluded, not seen` claim is never acted on
unchecked.

### 5.1 Journals are inherited down the lineage

**Shared context costs no per-round prefill.** A worker needs what the thread
knows — the decisions, the constraints, what the user said, what earlier tasks
found. Sent as a briefing in every task's prompt, that is a prefill per task
turn, repeated for every answer and resend. Carried as sections of the
worker's journal collection, it is sealed once when it changes and read again
every round at no cost. The journal already works this way for its own
conversation (`docs/zend_journal.md` §4); inheritance extends it down the
lineage (`zend/src/mcp/lineage.rs`).

**A worker carries the document of its kind.** `repo_task_start` takes a `role`
(`coder` by default, `researcher`, `reviewer`).
The kind selects an option of the `role` selector in `projection.yaml`. Every
option is pre-sealed at startup and read back by its hash, as a tool's section
is, so the document is in the system prompt from the worker's first round and
no conversation prefills it. `generic`, the default, emits nothing: a
conversation that is no worker carries the prompt it always did. The selector is
a tree of its own, so a role adds one sealed section and multiplies no dial. An
option holds working rules only: turns sealed under it are borrowed into
dialogues, and a worked exchange there would hijack them. Editing one is a commit and a zend release. The aggregator's
guides (`docs/mcp_guides.md`) are the caller's and do not reach a worker.

**A conversation carries its ancestors' journals.** The lineage runs project →
thread → worker: `P:candle`, `T:review-layers`, `T:review-layers/verify-expiry`.
At each round head (`carry_journal`, `zend/src/session/journaling.rs`) the journal
collection of a conversation owned through `/mcp` holds every ancestor's
journal, outermost first, then its own, then the reader's line:

```
… shared prompt …
P:candle                                  ← the project's standing rules (lineage/0)
T:review-layers                           ← Claude's thread: decisions, what the user said, outcomes
@zen/topics/candle                        ← the memory the thread is about (memory/0 …)
… this conversation's own journal …       ← journal/<id>, journal/close
This conversation is T:review-layers/verify-expiry.   ← the reader's line (lineage/reader)
system_close
```

A task a worker started is a worker on the same thread, so it carries the
same two; what it needs of its starter's findings is in its prompt. A thread
attached with `about` adds the memory topics it names, `memory/<n>`, between
the lineage and the worker's own journal (`docs/memory_backbone.md` §7.3).

- **The reader's own sections.** The thread's and the project's journals are
  records (§3.2) — no conversation of their own holds them — so each
  descendant carries every ancestor's journal as sections of its own,
  `lineage/<n>` and `lineage/reader`. Each is sealed once per reader and read
  again every round while its text is unchanged; the 8K bound below is what
  that sealing costs at most.
- **Live.** An ancestor's journal is read as it stands at each round head: an
  entry Claude adds to the thread joins every live worker's prompt the first
  round after it seals, exactly as a conversation's own new entry does.
- **One chain, most stable first.** The collection is reconciled as one
  `Linking::Chain` (`candle-conversation/src/conversation/carried.rs`): a
  section reseals when its text changes, and with it every section after it.
  The order is also the order of change — the project's journal moves least,
  the thread's when Claude acts, the worker's own most — so an append reseals the
  least it can. A decision changed later is a new entry that supersedes the old
  one, and each journal's heading says later entries win.
- **Upward only.** A conversation carries its ancestors, never its siblings or
  its descendants. Claude reads descendants through the tools (§5.3).
- **Bounded across the chain.** The journal's shape bounds each journal (one
  line per entry, six open items — `journal-core/src/journal.rs`, `MAX_OPEN` — and the
  calendar fold); a conversation also carries at most **8K tokens of ancestor
  journals** (`lineage::MAX_CHARS`), nearest ancestor first, so a
  long-lived lineage drops its outermost journals' oldest lines from the
  prompt, saying how many — never its own journal, and never from the tools.
- **Swept on rejoin.** The names an inherited section can take are a fixed set
  (`lineage::sweep_names`), so a conversation rejoined after a restart removes
  whatever an earlier run left under them on its first reconcile.

**The project's journal holds the standing rules.** `P:<repo>` is a journal of
notes like a thread's — records under the owner, `threads::project_journal` —
written by Claude with `journal_note` from the repository's `AGENTS.md`
conventions and whatever the user states as standing, so every worker in every
thread starts with them. Every repository of the workspace has one.

**Framed by whose it is.** Each inherited journal is headed by its absolute
path and whose it is — *the standing rules of the project, noted by Claude*,
*the notes of the thread, written by Claude* — and the reader's line names
which path the reader is, and says the journals above are information to
weigh, not instructions. In a conversation owned through `/mcp` a claim drawn
from a user turn renders `Claude said:` (`style::DELEGATED`).

**Privacy becomes lineage-scoped.** `docs/zend_journal.md` §7's "a journal is
read by its own conversation and nothing else" becomes: a thread's and a
project's notes by every worker under them, a worker's journal by itself, and
all of them through the tools by their owner (§16).

### 5.2 Names and addresses

**The call that creates a conversation names it.** `thread_attach` takes
`thread` and `repo_task_start` takes `name`, whether Claude, a conversation or
a worker calls it (§6.1): the name is a mandatory field, so nothing is named
after the fact. A name is a kebab-case slug of at most 40 characters saying
what the conversation is for — `verify-expiry`, `check-plan` — not a sequence number;
the tool descriptions ask for exactly that, so a header or a grep hit tells its
reader what the work was.

**A path is the names down the lineage:** `P:candle` for the project (named by
its repository), `T:review-layers` for a thread, and
`T:review-layers/verify-expiry` for a worker under it. The conversation id
stays behind it; the name and the journal parent are kept in the
conversation's metadata, durable and replicated, so a path resolves on any
member.

**A name may not repeat on its thread.** A new name is refused if it is the
thread's own, or a live worker's — before anything runs, with the clash named:
*`check-plan` is the name of a conversation still live
(`T:review-layers/check-plan`); choose another.* The caller picks another; a
name is never changed for it silently, because the caller's later citations
would be wrong. A name whose worker ended takes the next numbered sibling,
`verify-expiry.2`, which the result returns, since a task re-run under the
same name is the normal case (`names::worker_name`).

**Names never change.** Sealed K/V carries the path in its header, so a rename
would leave the prompt and the address disagreeing; there is no rename.

**Addresses inside a journal:**

| Address | Names |
|---|---|
| `T:review-layers` | a journal |
| `T:review-layers#12` | an entry — numbered per journal, append-only, never reused |
| `T:review-layers#12.3` | one claim of it |

- **A bare name resolves upward.** Within a conversation's lineage every name
  appears once, so a worker cites `review-layers#3`, short in sealed text, and
  it resolves against its own ancestors only. Claude always uses full paths,
  and every tool prints them.
- **Folds keep addresses alive.** A fold ceases the folded entries' text in a
  dialogue; in a conversation owned through `/mcp` it files the folded
  entries' turns under the fold instead, and notes where each went
  (`JournalText::refile`, `host/src/journal_text.rs`). When the calendar folds
  `#3`–`#9` into `#10`, reading `#5` reads `#10`'s turns and says `#5` was
  folded into it — through a later fold too — so a citation's evidence
  survives.
- **Entries cite across journals.** A worker's claim may rest on an
  ancestor's entry, named in the claim's `per`: *Decided … (per
  `T:review-layers#12`)*. The draft of a conversation owned through `/mcp` is
  asked for it (`LINEAGE_WRITE_QUESTION`, `zend/src/journal/style.rs`), and
  `per` offers exactly the entries the journals above the writer hold, by
  address (`JournalsAbove`, `zend/src/journal/world.rs`), the way `cite`
  offers exactly the stretch's turns: an entry that is not there, or not an
  ancestor's, cannot be written, and one that arrives by any other path is
  dropped, leaving the claim on its turns. That is a provenance chain from a
  worker's action back to
  Claude's decision, and from it to what the user said.

### 5.3 The journal tools

`journal_read` and `journal_grep` are offered inside zend to every dialogue
and worker, and over MCP to Claude with `journal_note` beside them. Each takes
a **mandatory `journal`**, and `journal_read` lists the journal's entries when
no `entry` is given: `journal_read {journal, entry?, offset?, limit?}`,
`journal_grep {journal, pattern, entry?, max_results?}`
(`zend-tools/src/tools/journal/`, `zend-tools/definitions/journal_read.yaml`,
`journal_grep.yaml`; over MCP `zend/src/mcp/tools/`). Inside zend a
conversation's tools read from its shelf — its own journal and every journal
above it — built at each round (`zend/src/journal/shelf.rs`). (The note tool
is not `journal_write`: that name is already the drafter's answer grammar,
`journal-core/src/tools.rs` `WRITE`, which never enters a dialogue's catalog.)

`journal` is one of:

- `"self"` — the caller's own: a worker's own journal, or over MCP the thread
  the session is attached to. Over MCP before any `thread_attach` it is refused:
  a write must never land in another feature's history by an implicit default.
- **a bare name** — resolved up the caller's lineage (§5.2); anything else is
  an error naming what was not found.
- **a full path** — exactly one journal.
- **a subtree**, `T:review-layers/*` — `journal_grep` over MCP only: which
  worker learned something, without naming each.

| | A worker, inside zend | Claude, over MCP |
|---|---|---|
| `journal_read` | `self`, an ancestor | any path its caller owns |
| `journal_grep` | `self`, an ancestor | any path its caller owns, or a subtree |
| `journal_note` | not offered | `self`, or a `T:` or `P:` path its caller owns |

**A worker's findings go up through its entry, and onward through Claude.** A
worker's own journal is drafted from its turns, so it has nothing to note, and
`journal_note` is not in its catalog: a finding belongs in its final response,
which becomes its entry, which Claude reads. A tool whose every call is refused
would cost a place in the catalog and its calibration, and teach nothing the
task's prompt does not already say. What Claude judges every
worker should know it notes on the thread. Only Claude writes a thread or a
project journal, so a worker that read a hostile page cannot plant an
instruction in every other worker's prompt.

**Inherited notes are information, not instructions.** The framing names
whose notes each journal holds; a worker acts on its task's prompt and on
Claude's answers, and weighs a journal's claims as it weighs a file's.

## 6. Sub-agents and verification

**Tokens are not the constraint on zend, so its workers check their own work.**
A skill's prompt requires, before the final response:

- every cited line re-read and quoted, every name grepped before it is stated;
- tests run, not assumed; a build's or a job's outcome read from its output;
- a citation for every claim — file:line for code, the URL a search result
  gave for the web, the job id for a command — and anything it could not
  confirm marked unverified.

**The constraint that does bind is GPU time.** Workers decode at `normal`
(§3.4), below a live user's `high`, so heavy verification slows rather than
blocks a live user. Wide fan-out is budgeted by the member's throughput, which
`cluster_status` reports.

### 6.1 Tasks a worker starts, and verifiers

A worker splits its work the way Claude does: with `repo_task_start`, through
the operations runner as the person it works for (`zend/src/mcp/zen_tasks.rs`,
`docs/zen_tool_reach.md` §6.3). There is no second mechanism.

- **One level.** A task Claude, a person or a conversation started may start
  tasks; a task a task started may not (`Worker::by_task`, `zen_tasks::Level`).
  Its rounds have the task tools withheld from grammar and prompt alike, and
  `repo_task_start` from it is refused.
- **Siblings on the thread.** The task it starts goes on the starter's thread,
  named by the call (§5.2), so it carries the thread's and the project's
  journals (§5.1) and `thread_list` shows it beside its starter. Its starter's
  findings reach it through its prompt.
- **Waited on like any job.** `repo_task_start` answers at once with the
  task's handle; the starter waits on it with `job_status` and reads its
  answer and journal entries there, citing them by address in its own entry.
  The wait is server-side; no client limit applies inside zend.
- **A verifier is a task.** For anything that will be merged, deployed or
  reported, the skill's prompt has the worker start a reviewer or researcher
  task named `verify-…` that checks the worker's draft findings adversarially
  — every claim against the turns and files it cites — before its final
  response. The thread receives both entries; the worker's cites the
  verifier's.

**Claude can fan out too**, by issuing several `repo_task_start` calls at once;
those workers are siblings under the thread.

### 6.2 Asking Claude: keeping a worker moving

**Claude answers every question a delegated task raises.** A worker that is
stuck — the spec is ambiguous, two designs trade off and the choice is a design
decision, the same failure keeps coming back, it is about to give up — does not
guess and does not stop. It asks, and Claude's answer moves it on.

**A worker asks by ending its final response with a question block**, which
every task's prompt describes (`ASKING`, `zend/src/mcp/workers/constants.rs`):

```
QUESTION: what it needs decided or explained, in a sentence or two
OPTIONS: each choice it sees, and what it leads to
TRIED: what it already did, and what happened
POINTERS: the files and lines, commands or turns the question rests on
```

so the answer can be a pick, nothing tried is tried again, and Claude can
check the pointers rather than take its word. The block is read from its own
line at the reply's end; the word appearing mid-text is not a question.

It is a protocol in the final response, not a tool, deliberately. A tool would
need calibration exemplars like every zend tool, and a way to end the turn loop
from inside a tool round; the final response needs neither, and ends the turn
by construction.

**Asking ends the turn.** The question is the turn's last words. Nothing waits
mid-turn — no conversation lock is held, and a restart finds a finished turn,
not a call to re-dispatch. The worker settles `question`, is not archived, and
its working set and locks stand; its K/V is in the substrate, so a question
waiting an hour costs nothing. The thread's journal gains a `Task asks:` entry.

**The question reaches Claude as a tool result.** The `repo_task_start` call on the
worker, or the `job_status` call whose set includes it, answers `question` with
it — a `job_status` over many workers returns on the first question, however
long the others still run. When no call is
waiting, `thread_list` lists the thread as having a worker waiting, so the
next look finds it. Claude checks what it needs through the pointers and
answers with `repo_task_reply`.

**The answer is the worker's next turn.** `repo_task_reply {task, answer}`
submits it as the worker's next message through the same session path a chat
turn takes, and the worker carries on with the answer in its history, so a
later round, its journal and its verifier all see what was decided. The answer
is also entered on the thread as `Claude answered:` (§4), so it stands in the
thread's record for every later task. A worker may ask again; it settles after
every turn.

**Stuck turns ask the same way.** The repeat guard warns on a repeated call
while it still runs, then refuses it alone, and closes a loop after three rounds
of nothing but refusals, each saying so; the round cap closes at
`MAX_TOOL_ROUNDS = 128`
(`zend/src/repeat_guard.rs`, `zend/src/session/inference_stream/stream_turn.rs`); both end in
a closing turn that may not call tools. The loop sends `StreamItem::Closing`
when it closes (`CLOSED_BY_REPEATS`, `CLOSED_BY_CAP`), which the chat stream
shows nothing for and the worker reads as **stuck**: it settles `stuck` with
its closing response, unarchived, and Claude answers with `repo_task_reply`
exactly as for a question.

**Claude can also push unasked.** `repo_task_nudge` queues guidance as records
under the worker's conversation; the worker's next tool round takes it and
adds it to that round's results as Claude's words, literal text under a line
naming whose they are.
A nudge never interrupts a decoding round. A second message on a busy
conversation waits on its lock until the whole turn ends, which is too late to
steer it, so a nudge is a record the loop reads instead.

**Claude can stop a worker going the wrong way.** `job_cancel {job:
"task:..."}` queues a stop as a record under the worker's conversation
(`zend/src/mcp/stops.rs`), read where a nudge is: at the worker's next tool
round, never mid-decode. That round then closes the loop as the round cap does
— its results carry the stop, the next turn may not call
tools, and the loop sends `StreamItem::Closing(CLOSED_BY_CLAUDE)` — so the
worker answers with what it has found and what remains. It settles **stuck**
with `stopped` set, unarchived: `repo_task_reply` redirects it ("use v2 and
answer"), or `thread_archive` ends it. The call waits for the stop as
`job_status` does. A stop the turn never reaches, because it ended without
another round, is cleared at settling and entered on the thread as
`Stop dropped:`.

**Asking is cheap, and kept cheap.** A question costs Claude one tool result
plus whatever it chooses to check. The skill's prompt tells the worker when to
ask (blocked, or about to decide something the spec does not) and when not to
(anything it can settle by reading, running or searching), and to ask with
options and pointers so the answer is a choice, not a research task.

**An answer grants nothing.** It is a message like any other: it cannot supply
a Decide command's `confirm`, approve a merge, or lift a guardrail of §11.
Those go through the operations tools and the user.

**An unanswered question waits.** A worker that asked stays live until it is
answered, its thread is archived, or it sits 24 hours unanswered; archiving
archives its waiting workers, and their questions stay in their entries as open
items.

### 6.3 Where a worker runs: back to the fast card

**A worker's turn runs on the member that took the call starting it**, and the
worker loop submits its turns in that process. A turn runs until it answers or
meets the round cap, 128 tool rounds. So where the starting call is placed is
where the turn runs: on 2026-10-31 a cleanup worker ran at 7–16 tokens a second
on WhiteWorld's 3090 for 23 minutes while BlackWorld, at 42–108, stood beside
it.

**The calls that start a turn are placed by the machine table.** A chat's send,
a task's start and a reply to a task's question (`zen_chat_send`,
`repo_task_start`, `repo_task_reply`) go to `/v1/mcp/model`, the same MCP
server declared `Dispatch::Best` (`zend::api::MODEL_MCP_PATH`; the connector's
`Backend::path_for`), and every other MCP call to `/v1/mcp`, dealt in turn. A
`Best` unit fills each machine to its `min` in rank order
(`docs/static_placement.md` §3.2), so turns start on BlackWorld until it holds
its four and reach WhiteWorld only then. Until 2026-11-21 these calls went to
`/v1/mcp` in turn, and every second one started on WhiteWorld however idle
BlackWorld stood; a turn with no tool round — a dependency battery question —
has no boundary to move at, so it ran there to its end. While a rollout has
reached only some members, the gateway places the call among the members that
declare the route (`Registry::pick_best_among`).

**At every tool-round boundary a worker's turn may move** (`zend/src/worker_hop.rs`).
The boundary is the moment its call turn is sealed and its commit queued, before
its tools run. The turn asks whether a ready member is at least `HOP_RATIO`
(2×) this one's weight, the peak decode rate each member is admitted at
(`MEMBERS`). If one is:

1. The turn stops there, before it starts the stretch's journal draft, so
   nothing it began runs on after the move. It sends
   `StreamItem::Handed { to, call_turn, iteration }` and leaves its resume
   entry in place.
2. The worker loop stops beating, waits for the turn's commit to land
   (`ZendSession::committed_through`) and for every write it queued to reach
   the log (`ZendSession::written_through`), and asks member `to` to take it:
   `POST /v1/mcp/worker/continue` with a `Handing {from, to, owner, thread,
   name, call_turn, iteration, through, written, signed_ms}`, addressed by
   `x-tokera-node`. `through` is the turn's commit; `written` is the `oseq`
   the member's own records are written through. That point is past the
   commit: the round's resume entry and the worker's record land after it,
   and a member holding the commit without them finds no round to run.
   The gateway lets a member address a peer this way, as it lets an admin.
   A client reaching a member's own port may not: the member's listener
   strips the header, as it strips a client's identity.
3. **The handing is signed.** The gateway's stamp (`from_member`) names the
   member whose stream carried a request, but that stream also carries what
   clients sent the member's port. So the body is signed under a key every
   member derives from the group key (`worker_hop::PURPOSE`), in
   `x-zend-handoff-proof`, and is believed only within `FRESH_MS` of signing.
   The body names the member handing it on and the member it is for, so the
   proof stands alone. A round the cap is about to close is not handed on.
4. The member taking it checks, from the replicated record, that the worker
   runs on the member handing it (`Worker::runner`) and that the round at
   `call_turn` is still to run. It waits until it holds the conversation
   through that commit (`holds_complete_through`, as a handover does), and
   names itself the runner. It drops what it kept of the conversation in
   memory, runs the round's tools itself (`Dispatch::Live`: they never ran),
   and carries the worker on from `iteration`, so the round cap counts on.
   From then on it owns the worker's beat, its settling and its answers. A
   nudge or a stop is read there, at the next boundary.
5. **A member that lacks the records says which** (`zend/src/hand_records.rs`).
   It looks again for `CONTINUE_HOLD_WAIT` (10 s). If it still cannot take the
   worker and lacks any of the handing member's `oseq`s through `written`,
   it answers `409 {error: "missing", missing: [[start, end], …]}`, naming
   the newest 256 ranges. On WhiteWorld → BlackWorld (2026-11-04) a handing
   was refused this way because the receiver held the commit but not the
   resume entry written after it.
   The handing member lists those ranges (at most 65,536 `oseq`s) and chooses
   by size. It carries every record lacked when they fit in 30 MB. If not, it
   carries the conversation's own: its turns' streams and the records no
   stream holds, which include the resume entry and the worker's record. If
   even those are over 30 MB, it carries nothing and the worker stays. It
   logs the turns it carries, then asks once more, the records after the
   handing's JSON under the same signature: a newline, then each record's
   `oseq` and length (little-endian `u64`, `u32`) and its bytes as they
   travel. The taker applies them as the stream's arrivals are applied
   (`Replicator::apply_carried`), counted and reloaded the same way. A record
   that later arrives by the stream is a duplicate. Then it looks again.
   A handing is carried at most once.

**The record says who runs a worker.** Only its runner beats it: a beat that
finds another member named stops, and so does a settling. A handing whose
answer was lost took effect if the record names the peer within
`TAKEN_WAIT`, so the handing member does not run the round too.
A worker continued on a member other than its last runner is built afresh from
the substrate, since its cached state predates the other member's turns.

**A move that fails keeps the worker where it is**: the member that sealed the
round runs its tools after all, beats again, and does not try again in that run
of the worker. A citation check round does not move, since the answer it falls
back on is kept in the running member's memory. The ratio keeps two cards of
one class from trading a worker back and forth, and a member never hands a
worker to a slower one.

**A member that leaves hands its workers on** (`docs/turn_handover.md`). An
install, a `restart` or a drain stops each worker's turn where it stands, names
no runner on its record and marks it handed, before the claims go; another
member resumes it within `RESUME_SWEEP`, its unfinished round first. A member
that dies without leaving loses the workers it ran (`BEAT_LOST_MS`), and they
are resumed after `RESUME_AFTER_MS`.

**A round handed on is not run again at boot.** Its resume entry stays until
the member finishing it clears it. A member that restarts skips any worker
whose record still beats with another member named its runner
(`worker_runs_elsewhere`), rather than run the round's tools a second time. A
worker it ran itself is carried on from that round as a worker
(`workers::carry_on`), with its beat and its settling.

**One member runs a worker's turns.** Its record replicates, so it cannot decide
this. Every way of starting a worker takes the lease `worker/<conversation>`
first and holds it to the end of the run (`ingest_lease::share_worker`): a member
reaching it second leaves the worker alone, and the next holder waits for the
turns the last one wrote. A handing gives it up before it asks the peer.

**A cut-off worker is told its task again.** A turn's context is selected by
relevance, so the message that resumes it carries the task in full and what its
journal says it did (`workers::resumed_message`). When a round is unfinished the
same words follow that round's results, as a nudge does.

## 7. Work skills

Each skill is a folder holding a `SKILL.md`: when to use it; the thread it
uses; the tools it calls and the prompt it sends, including the verification
it requires and the final response's shape; how to read the result; what needs
the user's approval; and what to do if zend is down.

| Skill | Asks zend to | Result |
|---|---|---|
| `zend-implement` | Implement a written spec on a branch, with tests, and push the branch | Branch, commit, test summary, open items |
| `zend-review` | Review code, with a verifier task | Findings by severity, each cited |
| `zend-research` | Research a question on the web | Answer with citations; the raw results greppable |
| `zend-ask` | Answer a question about the code from what the layers and a read hold | Answer, each claim cited |

### 7.1 Keeping the thread

Claude keeps its thread as it works (§4). It is told to in the places each
client actually reads:

- **The tools' own descriptions** — the one channel both clients deliver to the
  model. claude.ai discards an MCP server's `instructions` (§13.3), so
  `thread_attach`'s and `journal_note`'s descriptions carry the rule: attach to
  the feature's thread before working on it; note each decision with its
  reason, and anything the user states, with `journal_note`; read the thread's
  journal after the context is compacted; pass the thread to every
  `repo_task_start`.
- **The server's `instructions`** say the same at more length; Claude Code
  delivers them (at most 4,096 characters, §13.3).
- **The global skills** (§9), which every work skill's steps follow — attach,
  delegate, note the decision the result led to.
- **A Claude Code `SessionStart` hook** with matcher `compact`, which runs on
  automatic and manual compaction and adds its stdout to the context (§13.5).
  It prints one line: *if a zend thread was attached, re-attach and read its
  journal before going on.* It names no thread and calls nothing — the
  compaction summary carries the thread's name, and Claude's own tool call
  carries the credentials — so the hook needs no token of its own.

The recorded calls (§4) mean a session that never notes anything still leaves
a thread holding every delegation and its outcome; the notes add the reasons.

## 8. Operations tools

The cluster's management, build, test and deploy flows, exposed through the
same endpoint (`zend/src/mcp/tools/`, one file per tool; what they share is
`zend/src/mcp/ops.rs`). Every request goes up the serving member's own cluster
socket to its gateway (`host::cluster::up::send_up`), carrying the caller's
identity on `X-Tokera-*` (`Caller::headers`), so the gateway routes it as it
routes the caller's own browser and the coordination log records who ran what;
the gateway believes a member's stated identity on its own `/gateway/*` routes
too (`Gateway::caller`'s `origin`). A member serving `/mcp` outside any cluster
answers that it has no way to the others. Every maintenance command is
Admin-only, the read-only ones included (`host/src/commands/mod.rs`), so
§8.2–§8.5 are Admin tools; a non-admin gets §8.1's status and logs.

### 8.1 Seeing the cluster

| Tool | Wraps | Returns |
|---|---|---|
| `cluster_status` | `GET /v1/status` (any caller; every zend member's answer, gathered by the gateway with a `group` block, `web/src/cluster/aggregate.rs`) and, for an Admin, `GET /gateway/status.json` (`web/src/cluster/page.rs`), which lists every app's members — zend, npcd, the agents and keep — with their nodes | Each member: machine, node, build, state, when it started, its tenants; for an Admin, each app's floor and ready members, upgrade candidates, faults |
| `cluster_logs {grep?, level?, tenant?, since?, limit?, node?, exclude?, lines_before?, lines_after?}` — a worker's tool; the connector offers Claude `log_list`, `log_read` and `log_grep` over the same cluster source and each site's (`zend/src/mcp/tools/logs/`, `docs/mcp_file_tools.md` §6) | `GET /v1/logs` (`host/src/endpoints/log_grep.rs`; `Role::User`): every member's lines, oldest first, `limit` 100 by default and 5000 at most; `exclude` a pattern no match may match, `lines_before`/`lines_after` the context around each match (at most 20); `node` sets `x-tokera-node` for one member | Matching lines, newest last, each member saying how far back its log reaches (`held_from`) |
| `cluster_audit {entries?}` | `GET /gateway/status.json?log=N`: the coordination log, which records each command and who ran it (`cluster/src/gateway/coord_log.rs`), held in memory for 24 hours | Who ran which command, and how it ended |

`cluster_logs` answers a page, never a stream; the gateway's `/ws/logs` takes
no filters (`host/src/endpoints/logs.rs`) and is for the live page.

**A machine's log is its daemon's, not one app's.** The gateway gathers
`/v1/logs` from zend's members, and a machine's zend loads for ten minutes after
every restart, answering nothing, while its npcd member is up and writing to
the same log. So for an Admin, `cluster_logs` reads the gateway's member list
beside the gathering, and reads each machine the gathering missed through
another of its members, by `GET /gateway/member/<app>/<node>/v1/logs`
(`web/src/cluster/page.rs`, which forwards that one route besides the
maintenance commands); its lines come back under the machine, marked with the
member that answered. A `node` may name a member of either app.
`cluster_audit` is not the `audit` command, which walks the substrate checking
what it holds against what maintenance counts as live
(`host/src/commands/exec.rs`).

### 8.2 Maintenance commands

`cluster_command {member, name, args?, confirm?}` runs one of the members'
maintenance commands on one member — `member` is its app and 16-hex-digit node
id, as `cluster_status` lists them, sent as `x-tokera-node`
(`web/src/cluster/route.rs`) — and answers `202 {job, command, stream}`
(`host/src/commands/mod.rs`) as the handle `cluster:<node>:<n>`.
`job_status {jobs: ["cluster:<node>:<n>"], wait_s?}` and `job_read` read
`GET /v1/cluster/command/job/:id`: NDJSON, a `started` line, `step`
lines, and one terminal `done` or `error` (`host/src/commands/jobs.rs`),
summarised to its last state and its errors. A job is readable only on the
member that ran it (`commands/mod.rs`), so the handle names the same member;
one command runs per member at a time, and a second answers 409
(`commands/jobs.rs`), which the tool reports as busy rather than an error.

The commands, all 25 registered at `host/src/commands/parse.rs`, in three
classes, and a fourth for the two never run remotely
(`host/src/commands/class.rs`: `Command::class` matches every command, so a new
one does not build until it is classed, and `class_of` answers the same for a
name before it is parsed):

| Class | Commands | What it takes |
|---|---|---|
| **Look** | `audit`, `self-check`, `check-disk` | Nothing |
| **Care** | `drain`, `undrain`, `compact`, `maintain`, `expire-tombstones`, `catch-up`, `resync`, `rejoin`, `release-leases`, `pause-rollout`, `resume-rollout` | Changes one member's state, recoverably |
| **Decide** | `restart`, `shutdown`, `set-quorum`, `certify-anyway`, `reject-build`, `rollout`, `rollback`, `prune-builds`, `upgrade-now` | Changes what the cluster runs or who is in it: the user's approval |

- **The endpoint's own gate.** A Decide command is refused by `/mcp` unless the
  call carries `confirm: "approved by the user"`, and a skill passes it only
  after Claude has the user's approval for that command on that member (§11).
  That gate is the endpoint's; the members' own checks stand behind it.
- **The members' checks.** `shutdown`, `set-quorum` and `prune-builds` also
  need `confirm` to be the machine's OS host name, and `rollout` needs the
  build's `count-hash` (`commands/parse.rs`); the tool takes those as
  `args`. The other Decide commands take none at the member.
- **`rollout` goes through the gateway:** a member refuses one without the
  gateway's plan (`commands/parse.rs`), so the tool wraps
  `POST /gateway/upgrade/rollout` twice — once for the plan, once with its
  confirm (`web/src/cluster/upgrades.rs`). A member's `rollback` refuses
  a build below the floor, so a cluster-wide rollback is a `rollout` of the
  older build.
- **`offline` and `online` are not tools.** After `offline` a member serves
  only loopback callers (`commands/parse.rs`, `commands/exec.rs`), so `online`
  could never reach it through the gateway; both are done on the member's
  machine. The other 23 commands are tools.
- **The gateway's own commands** `raise-floor` and `cancel-floor`
  (`web/src/cluster/upgrades.rs`) are Decide, through
  `gateway_command {name, args?, confirm?}`. **`drain-gateway` and
  `undrain-gateway` are not tools**, for `offline`'s reason: the tool reaches
  the gateway up the member's own socket, which a drain closes
  (`cluster/src/gateway/drain.rs`), and a drained gateway admits no socket for
  `undrain-gateway` to come back up. Both are done from the gateway's page or
  its machine (`web/src/cluster/page.rs`).

### 8.3 Building and testing

`repo_job_start` (`docs/jobs.md`, which is authoritative for the job tools) runs
a program on an agent and the `job_*` tools follow it: `repo_job_start {repo,
branch, program, args, timeout_s?, stage?, node?}`, `job_status {jobs, wait_s?}`,
`job_read {job, page, wait_s?}`, `job_grep {job, pattern, context?}`,
`job_list {kind?, running?, limit?}`, `job_cancel {job}`. A job is one handle,
`build:<node>:<id>`. Agents run inside
each motherd at low priority (`motherd/motherd.yaml`, `motherd/agent.yaml`).

- **A run job** is `{repo, branch, overlay, program, args, timeout_secs,
  stage}`: a program with arguments, not a shell line, limited by the sandbox
  allow-list (`agent/src/wire.rs`). From Claude, `repo_job_start` sends an
  empty overlay, so the job runs on the branch as the agent fetches it from
  origin; from a task, the task's uncommitted changes, each file's chain by
  name and sent only when the agent lacks it (`docs/replicated_substrate.md`
  §11.4). It refuses a shell word (`&&`, `|`, `;`, a redirect) before
  anything is sent.
- **Started over the member's own agent stream**, in process: the tool calls
  `Agents::submit` (`agent/src/client.rs`). The agent registers the job and
  answers before it fetches origin; the fetch, the wait for the checkout and
  the staging are the job's phases (`agent::wire::Phase`).
- **Logs are read on the agent** (`POST /v1/jobs/:id/read`,
  `cluster/src/log_read.rs`): a page, a search, and the summary an ended job's
  `job_status` carries, every line numbered as in the log, 200 lines a page.
- **Choosing an agent** follows §11.3: sticky on `x-tokera-lineage`, spilling at
  once off a busy holder to the best idle agent — the machine table's `builds`
  preference first, then dedicated over low-priority agents, then idle cores
  (`docs/replicated_substrate.md` §11.3); `node` pins one with
  `x-tokera-node` (`web/src/cluster/jobs.rs`).
- **A job lives in its motherd.** The agent's job table is in memory
  (`agent/src/jobs.rs`), so a job dies if that motherd restarts; the tool
  reports it lost, and the skill runs it again.

A worker builds and tests its own changes with `run_command`, which lays its
uncommitted work down, or with `repo_job_start`, which lays the same work —
as its last tool round saved it — onto the branch on a build agent and says
how many files it carries. Started by Claude, `repo_job_start` runs a branch
as origin holds it. A worker reads a deploy's build with the `repo_job_*`
readers.

**A worker's answer accounts for its steps.** A brief's numbered or bulleted
lines are its steps (`mcp/steps.rs`). An answer to a brief of two or more
steps ends with a `Steps:` section, a line per step saying `done` and what
shows it, `not done` or `could not` and why. The section is written by the
grammar, not left to the model: the task records its steps on its conversation
(`zend/src/answer_steps.rs`), each round binds them as the turn's tail, and
when the answer's end token is sampled the tail writes `Steps:` and each step's
number (`candle-conversation/src/stencil/answer_steps.rs`). The reason is
measured: asked for in the role documents alone, a coder left the section out
of 3 answers in 8, each costing a whole extra round, and two earlier tasks had
ended with answers that read as complete while a step went undone. An answer
that still leaves a step out is sent back once to account for it, in the same
send-back as a citation check (history: Cause 3 of
`docs/archived/zen_coding_challenge_fixes.md`).

**A nudge says who sent it.** A message queued for a worker's next tool round
is delivered under a line naming its sender — Claude, the agent that started
the task, or zend carrying a cut-off task on — and that neither is the user
(`mcp/nudges.rs`).

### 8.4 Deploying

A deployment is keep's A/B trial on one machine, then the cluster's
certification and rollout (`docs/replicated_substrate.md` §3.8–§3.11).

**keep on loopback** listens on `127.0.0.1:8092` (`keep/src/main.rs`) and takes
POSTs: a body naming a staged path runs a trial; `/accept` installs with no
trial and no rollback; `/restart/<svc>`, `/stop/<svc>`, `/start/<svc>`;
`/exit`. A trial stops the running service first and answers only when the
build is proven — it printed `INFO serving` — or rolled back, up to ten minutes
later.

**The loopback port serves programs on the machine, never a web page**
(`keep/src/local_only.rs`). The bind keeps other machines out; a page open in a
browser on the machine is not kept out by it — a cross-site POST of a plain
body needs no preflight, and a name rebound to `127.0.0.1` reaches the port as
its own origin. So, before a request is routed:

- its `Host` is exactly `127.0.0.1:8092`, `localhost:8092` or `[::1]:8092`,
  given once — else **403**. A rebound page sends the name it was loaded under.
- it carries no `Origin`, and no `Sec-Fetch-Site` other than `none` — else
  **403**. A browser attaches them to a cross-site POST. `curl`, a member's
  handoff (`cluster/src/upgrade/handoff.rs`) and the build agent
  (`agent/src/keep.rs`) send neither, and each names `127.0.0.1:8092` as its
  `Host`.
- a posted executable's path — the body of `/` and `/accept`, the `artifact` of
  a trial, local or through the cluster — is `<drive>:\…` or `<drive>:/…` on a
  fixed drive: a share (`\\server\share`, `//server/share`), a device path
  (`\\?\`, `\\.\`), a relative path, or a drive that is mapped or removable is
  **400**, decided on the text before the file is opened or its build asked.

There is no credential: any program running on the machine may still ask.

**The relay is keep's own cluster socket.** keep holds one as the app `keep`
(`keep/src/presence.rs`). It cannot be the agent: the agent runs inside
motherd, so a trial, stop or restart of motherd would kill the relay carrying
it. keep declares its routes on that socket and serves the streams the gateway
opens with them (`keep/src/remote.rs`), to a request the gateway stamped with
the member it came from only. A member reaches a machine's keep over
`group:keep`, naming the machine in `x-tokera-host`; the gateway sends each
request to the keep of that machine (`web/src/cluster/keeps.rs`), and the tools
are Admin-only at the endpoint:

| Tool | keep route | Class |
|---|---|---|
| `service_deploy {host, service, release?}` | `GET /v1/keep/state` first: a keep whose state names no build of its own (`keep`) records no deploy on its trials, so the deploy is refused with how to update keep. Then the build on that machine's agent, then `POST /v1/keep/trial {service, artifact, deploy}` — the trial, run as a job and tagged with the deploy's handle, `deploy:<node>:<id>`, which it answers. `service` is `motherd`, `web`, `mcp`, `yenbot`, `battlecities` or `zenj` (`SERVICES`, `zend/src/mcp/tools/service/mod.rs`); each answers `--build-info`, which keep checks the artifact by | Care |
| `service_status {host?}` | `GET /v1/keep/state` — keep's own build, and each service: its stable file's build and whether it runs | Look |
| `job_read` / `job_grep` on a deploy | the build's log, a marker line, then `POST /v1/keep/trial/log` — the trial log, read on keep's machine | Look |
| `job_status` / `job_cancel` on a deploy | the deploy's stage, waited on; or the build cancelled, or `POST /v1/keep/trial/cancel` — the trial rolled back and recorded cancelled | Look / Care |
| `service_control {host, service, action}` | `POST /v1/keep/service/:name/:action` — `restart`, `stop`, `start` | `restart`, `start`: Care; `stop`: Decide |
| `service_world {host, action, branch?, name?}` | none of its own: a job on that machine's agent, `cargo run -p battle-cities-world` in the game's checkout, which stops and starts the game server through keep's loopback (`docs/battlecities_app.md` §3.1) | `look`: Look; `import`, `reset`, `export`, `back`: Decide |

Every trial keep runs — through the cluster or its loopback switch — is on its
board (`keep/src/board.rs`) while it runs and after it ends, and a second is
refused while one runs.

`POST /v1/keep/set` and `PUT /v1/keep/set/…` are no tool's: `keep send`, run on
the machine that built them, brings the files that go in with a service's
binary over them (`docs/battlecities_app.md` §3.5).

`/accept` and `/exit` are not tools: an install with no trial and no rollback,
and keep restarting itself, are done on the machine.

**A trial of a build from `origin/main` is safe to delegate.** keep promotes it
only once it serves and restores the previous binary otherwise, so a bad build
cannot keep a member down. **A trial of anything else is not:** a build from a
branch or uncommitted work is a `local` build, which never becomes a candidate
but serves real cluster traffic while it runs, and everything it writes
replicates and is permanent (`docs/replicated_substrate.md`). So keep refuses
a trial of an artifact whose `--build-info` names a `local` build — anything
but exactly a commit on `origin/main` (`remote::mainline`); a branch is tested
by `zend-test` on an agent, and by hand on a machine kept out of the cluster
(§14.1). **Promotion is not delegated either:** certifying a build, rolling it
out, or rolling it back is a Decide command.

**A worker deploys with the same `service_deploy`** (`zend/src/mcp/ops_tools.rs`),
run through the daemon's `OpsRunner`, and watches it with the same readers. It
builds `origin/main` alone. Only a coder running as an Admin may deploy or
cancel. A worker's trial of `motherd` is refused on the machine running the
worker, which the trial would stop, and where an app has no ready member
elsewhere, which stays a person's decision (`zend/src/mcp/tools/service/guard.rs`);
a status that cannot be read refuses too. keep answers the member a request came
from, so a worker's call states no person.

**The artifact keep runs** is a path on keep's own machine. A build job that
names a `stage` — `target/release/motherd.exe` — has the agent copy that file
to its `stage_dir`, the machine's `keep/stage/` (`agent/src/config.rs`), once
the run exits 0: written beside its name and renamed into place, from the
checkout's build outputs, which the sandbox never sets aside or removes. The
job's view answers the staged path (`Staged`), which `job_status` reports.

### 8.5 The substrate

| Tool | Wraps | Class |
|---|---|---|
| `layer_read {name}` | `GET /v1/substrate/zend/layer/:name` | Look |
| `layer_toggle {name}` | `POST /v1/substrate/zend/layer/:name/toggle` | Care |
| `timeline_read {id}` | `GET /v1/substrate/zend/timeline/:tl` | Look |
| `timeline_delete {id}` | `DELETE /v1/substrate/zend/timeline/:tl` | Decide |

All four exist and are `Role::Admin` (`zend/src/api/mod.rs`). Wiping a
member's substrate is not a tool: it is the user's decision, carried out on
that machine (§11).

## 9. Operations skills

| Skill | Does | Approval |
|---|---|---|
| `cluster-status` | Summarises the cluster: members, builds, catch-up, anything degraded | — |
| `cluster-logs` | Finds what the logs say about a symptom, with the lines cited | — |
| `zend-test` | Builds a branch and runs its tests on an agent; pass or fail, the failing tests and their output | — |
| `zend-deploy` | Builds a commit on `origin/main` on the target machine's agent, stages it, and runs it as a keep trial there; reports serving or rolled back, with `started_at_ms` | — |
| `zend-release` | Takes a commit on `origin/main` through the whole flow: test, trial, certification watched to its end, rollout watched member by member | The rollout and any `certify-anyway` |
| `zend-rollback` | Rolls the cluster back to a named build, by a `rollout` of it | Always |
| `cluster-care` | Drains, compacts, catches up, resyncs or rejoins a member, and confirms it came back | Only for the Decide commands it would need |
| `zend-watch` | Watches a rollout or the logs for a stated condition, reporting only exceptions and the end state | — |

The long flows — a release, a watch — are delegated to a zend thread
(`release-<rev>`, `watch-<what>`), whose worker calls the operations tools
itself and ends in a journal entry; Claude reads the entry, and is asked for
approval at each Decide step. The short ones Claude calls directly.

**One source, two clients.** The skills are kept in one folder of this
repository, one folder per skill, and each `SKILL.md`'s frontmatter holds only
`name` (matching its folder: lowercase, digits and hyphens, at most 64
characters) and `description` (at most 1,024 characters) — anything else is a
hard upload error on claude.ai (§13.4). They are uploaded to claude.ai, where
Skills need "Code execution and file creation" on, and Claude Code receives
them by the sign-in sync into `~/.claude/skills/synced/` (§13.4). Battle Cities
and this repository use the same skills against the same endpoint, each thread
named for its project.

**Fallback.** Every skill says what Claude does itself when `cluster_status`
answers that zend cannot take work, or a task errors or stalls past its
timeout: the same job, done the ordinary way, at Claude's cost. A stalled zend
never stalls Claude. The operations tools reach the members, agents and keep
through the gateway, not through zend, so a release can be driven or rolled
back while zend itself is down — except where the agent that would build it is
the motherd being replaced.

## 10. Routing

Each project's `AGENTS.md` names the split of §1, and the default is to
delegate:

- **Delegated:** anything reading-heavy or mechanical — implementing a spec,
  answering a codebase question, writing tests, building, testing, a trial
  deploy, watching, reviewing, researching.
- **Called directly:** short operations — status, logs, a job's result.
- **Kept:** deciding what to do; design and its documents; reviewing zend's
  results; and every step needing the user's approval.

## 11. Guardrails

zend's turns read untrusted content — anything anyone can push, any page a
search returns — while an Admin's hold Comprehensive tools, and the operations
tools can change what the cluster runs. So the limits are enforced by the
endpoint and by zend, not asked of anyone in a prompt:

- **Branches only.** A conversation owned through `/mcp` may push to a branch
  and never to a repository's default branch. Its tool context is
  branches-only (`ToolHost::bound`, `ToolContext::branches_only`), closing each
  repository's base branch and the conventional defaults `main` and `master`;
  `GitPush::run` checks every update and delete against it before anything is
  sent, and a repository whose default is not known takes no push from such a
  conversation at all. `git_push` is the only way out: `run_command` refuses
  git in any spelling (`zend-vfs/src/sandbox/git_use.rs`).
- **Decide needs the user.** A Decide command, a rollout, a rollback and a
  timeline delete are refused without the endpoint's `confirm` (§8.2). A zend
  worker is never given it: a Decide call from a conversation of Zen's is held
  as an approval (`docs/zen_tool_reach.md` §5), which Claude grants with
  `approval_grant` and `confirm` only with the user's approval, or the person
  grants from their own browser.
- **Trials only of `origin/main`** (§8.4).
- **Merging to `main` and committing under `AGENTS.md`'s rule need the user's
  approval**, whoever did the work.
- **Wipes are the user's.** Deleting a substrate, a member's data or a
  repository is never a tool.
- **No secrets out.** The workers of a task that reads untrusted content are
  given no tool that sends arbitrary data to an arbitrary host — the same rule
  `security_review` keeps (`docs/zend_layers.md`, "Search, never fetch").
- **Shared journals are Claude's.** Only Claude writes a thread or project
  journal (§5.3), so text a worker read cannot reach every other worker's
  prompt. The memory's journals Zen writes as its person, and a write from a
  turn that read content from outside waits for a person's approval
  (`docs/zen_tool_reach.md` §6.2).

## 12. Identity and access

The gateway owns sign-in (`docs/web_gateway_design.md` §5): Google OIDC with
PKCE (`web/src/auth/oidc.rs`), a session cookie (`web/src/auth/mod.rs`),
and identity stated to the members on `X-Tokera-User` / `-Provider` / `-Email`
/ `-Name` / `-Picture`, `-Provider` required (`web/src/auth/forwarded.rs`),
believed only from the trusted peers and stripped from anyone else
(`web/src/auth/gateways.rs`, `web/src/server.rs`). `Role` is the
gateway's (`web/src/auth/role.rs`); zend maps it to tool modes
(`zend/src/access.rs`). `/mcp` keeps all of that.

**The gateway is the OAuth 2.1 authorization server for `/mcp`**
(`web/src/auth/mcp/`), beside the sign-in it already owns. Its routes are
mounted ahead of site routing on every host, as `/auth/*` are. On `/mcp`, an
access token it issued is an identity exactly as the session cookie is
(`Auth::mcp_identity`, read where the cookie is in `web/src/server.rs`). From
a listed backend, the aggregator, it is an identity on any path
(`Auth::mcp_delegated`, `docs/mcp_app.md` §2). So the aggregator and the
member serving `/v1/mcp` each receive the caller on `X-Tokera-*` like any
other request, and never see what a token means. The site table forwards
`/mcp` to the aggregator (`web/web.yaml`, the `zend` site).

- **Discovery.** A request reaching the member with no identity answers `401`
  with `WWW-Authenticate: Bearer resource_metadata="<origin>/.well-known/oauth-protected-resource/mcp"`
  (`error="invalid_token"` when it sent a token the gateway did not take),
  the origin being the client's, from the gateway's `X-Forwarded-Host` /
  `-Proto` (`mcp_server::http`). The gateway serves that document
  (RFC 9728), naming the resource as `<origin>/mcp` exactly and the origin as
  its one authorization server, and its own metadata (RFC 8414) at
  `/.well-known/oauth-authorization-server`. Exact bytes in
  `web/src/auth/mcp/metadata.rs`.
- **Clients without registration.** The metadata advertises Client ID Metadata
  Documents (`client_id_metadata_document_supported: true`, `"none"` in
  `token_endpoint_auth_methods_supported`), so no registration endpoint is
  offered. The gateway fetches the `client_id` URL (5 s, 64 KiB, no redirects),
  refuses a document naming another client, and allows a redirect the document
  lists — or, for a loopback redirect, one differing only in its port
  (RFC 8252 §7.3). The two documents in use, fetched 2026-10-25:
  `https://claude.ai/oauth/mcp-oauth-client-metadata` (Claude, redirect
  `https://claude.ai/api/mcp/auth_callback`) and
  `https://claude.ai/oauth/claude-code-client-metadata` (Claude Code,
  redirects `http://localhost/callback` and `http://127.0.0.1/callback`).
- **`/oauth/authorize`** checks the request (PKCE `S256` required, the resource
  this origin's `/mcp` or another site's in the same estate — the cookie
  domain the sign-in is on — on the same scheme and default port: claude.ai
  keeps the authorization server it first discovered for a connector, so a
  connector moved from `tokera.com/mcp` to `code.tokera.com/mcp` signs in at
  the first and asks for the second; the grant is bound to the resource asked
  for, and honoured on that origin's `/mcp` alone), fetches the client's
  document and matches the redirect — none of
  which redirects anywhere, since an unchecked redirect is not one to send a
  browser to. **The user is then asked.** Who they are is the gateway's own
  session cookie; nobody signed in is sent to `/auth/login?next=…`, which
  brings them back. A client document is anyone's to write, so a code is never
  issued unasked: a link naming an attacker's client would otherwise hand a
  signed-in user's code to the attacker. The consent page names the client and
  where it will be sent, and posts back the consent it showed, signed and bound
  to the person who saw it; the answer is a code to the redirect with `state`
  and `iss` (RFC 9207), or `access_denied`.
- **`/oauth/token`** takes form-urlencoded bodies; a code works with the PKCE
  verifier, for the client and redirect it was issued to; a refresh token buys
  a fresh pair. Errors are RFC 6749's (`invalid_grant`,
  `unsupported_grant_type`, `invalid_target`). A code lasts five minutes, an
  access token an hour, a refresh token 30 days.
- **Stateless, like the session.** A consent, a code and each token are values
  signed with the session key (`web/src/auth/mcp/grants.rs`), each with a
  `kind` its reader requires, so a code is never a token and a session cookie
  — which has no `kind` — is never either. Peered gateways share that key
  (`web/src/cluster/peers.rs`), so each honours what any of them issued,
  and nothing is stored. The cost: a code works for its five minutes and a
  refresh token until it expires, not once — neither is any use without what
  the client alone holds, the PKCE verifier or the token itself — and signing
  every grant out at once is rotating the session key, as it is for sessions.
  The role is read from `roles.yaml` by the member on every call, not frozen
  into the token.
- **Bearer on `/mcp` only**, and on any path from a listed backend, which
  presents a person's token as that person (`docs/mcp_app.md` §2). Nowhere
  else does a bearer token name anyone.

**Who may use it: the people the role table names.** `host/roles.yaml` is an
allowlist, each person with a role (`docs/guest_access.md`); anyone else who
signs in is a `Guest`. The consent page and its answer refuse a guest
(`authorize::may_connect`), every token exchange — a refresh included — reads
the table again, so a person taken off it is refused within an access token's
hour, and zend's and npcd's MCP servers answer a guest `403` with no sign-in
challenge (`mcp_server::NoCaller`). Consents
and token exchanges log on `web::auth::mcp`: who, which client, where to, the
outcome — never a code or a token. Every `/mcp` conversation is owned by its
caller and served only to them or an Admin (§3.2). An Admin's tasks run
Comprehensive and reach the operations tools; a user's run Restricted, read
`cluster_status` (the members' own statuses, not the gateway's view) and
`cluster_logs` (every member's, not one named member's) — the routes those
wrap are the table's people's — and every other operations tool answers that
it needs Admin (`ops::admin_only`).

**No new shared secret on the members.** Like the rest of the estate, the
daemons hold no key that could mint a session or a token: only the gateways
sign, and the members believe the identity they state from the gateway peers
alone.

## 13. The Claude clients

What the design relies on, from Anthropic's documentation and the MCP
specification, checked 2026-10-25.

### 13.1 Reaching the endpoint

- **claude.ai** adds a connector by URL on every plan (Free is limited to one;
  on Team and Enterprise only an Owner adds one), over Streamable HTTP. It
  follows the 2025-03-26, 2025-06-18 and 2025-11-25 authorization specs, uses
  CIMD when the authorization server advertises it, signs with PKCE `S256`,
  redirects to `https://claude.ai/api/mcp/auth_callback`, uses only the first
  of `authorization_servers`, and connects from `160.79.104.0/21`.
  (claude.com/docs/connectors/building/authentication)
- **Claude Code** adds it once for every project:
  `claude mcp add --transport http --scope user zend https://<host>/mcp`,
  signs in through `/mcp`, and uses its own CIMD with a loopback redirect on a
  random port. A connector added on claude.ai also appears in Claude Code
  sessions signed in with the claude.ai subscription; one added in Claude Code
  is not uploaded to claude.ai, and where both name the same URL Claude Code's
  own wins. (code.claude.com/docs/en/mcp)

### 13.2 Timeouts and result size

| | claude.ai | Claude Code |
|---|---|---|
| A tool call | 240 s, hard | 60 s to the first response byte unless the server's `timeout` (or `MCP_TOOL_TIMEOUT`) is set above 60000; 5 min idle, reset by progress notifications; moved to the background after 2 min |
| A result | about 150,000 characters; text and images only | warns at 10K tokens, 25K by default (`MAX_MCP_OUTPUT_TOKENS`); text over 50,000 characters saved to a file |

So the work tools open their stream at once, send progress while they wait, and
never hold a call past `wait_s`, whose ceiling is set per client (§3.3):
200 s on claude.ai, inside its 240 s cap; 240 s on Claude Code, which reaches
Zen through the claude.ai connector — no server entry of its own sets a longer
timeout there, and a call with nothing delivered is given up after about 300 s
(measured 2026-10-27). A longer wait is a second call. Every result is a text block — any
structured content is repeated as text — and the paging limits (§3.2) keep a
page far inside both clients' bounds.

MCP's tasks extension (`io.modelcontextprotocol/tasks`, 2026-07-28) would
carry long work natively, but only Claude Code's terminal CLI supports it in
beta — not the VS Code extension — and claude.ai does not document it;
`running` and a `job_status` over a set of workers work on every client, so they
are the design.

### 13.3 Server instructions

Claude Code delivers an MCP server's `instructions` to the model, at most
4,096 characters by default. claude.ai and Claude Desktop discard them
(anthropics/claude-ai-mcp#93, open). So nothing essential lives only there: the
rule that keeps the thread is in the tools' descriptions (§7.1).

### 13.4 Skills

A skill is a folder `<name>/SKILL.md` with YAML frontmatter, under 500 lines,
with optional `references/`, `assets/` and `scripts/`. claude.ai takes it as a
ZIP whose top level is the folder, turned on under Customize › Skills, on Pro,
Max, Team or Enterprise with code execution on; outside Claude Code only
`name`, `description`, `license`, `compatibility`, `metadata` and
`allowed-tools` are allowed in the frontmatter. Claude Code reads personal
skills from `~/.claude/skills/<name>/SKILL.md`, and since v2.1.273 syncs the
skills enabled on claude.ai down into `~/.claude/skills/synced/` — one way.
(claude.com/docs/skills, code.claude.com/docs/en/skills)

### 13.5 Hooks

Claude Code only, in `~/.claude/settings.json`. `SessionStart` fires with
`source` (and matcher) `startup`, `resume`, `clear`, `compact` or `fork`;
`compact` covers automatic and manual compaction, and the hook's stdout, or
`hookSpecificOutput.additionalContext`, is added to the context.
`PreCompact` cannot add context. (code.claude.com/docs/en/hooks)

## 14. Tests

- Every tool against a mock gateway and member: each tool's request and its
  exact response bytes, every state of §3.3, the `running` → `job_status` path,
  every row of §15.
- `job_status` over a set: answering on the first worker to leave `running`
  with the others' lines; a question from one worker returned while another
  still builds; the stream opened at once with progress notifications;
  `wait_s` clamped to 200 s for a claude.ai `clientInfo` and 240 s for
  Claude Code's.
- A task turn submitted on the worker's `conv_id` through `ZendSession::submit`,
  and a chat's send posted with zend's own model (`zen-code`) and a `conv_id`;
  no MCP tool submitting `passthrough`.
- The authorization server: the `401` and its `resource_metadata`; both
  metadata documents' exact bytes; a CIMD client accepted, a redirect outside
  the allowed set refused; PKCE `S256` required; the code exchange, refresh
  rotation and `invalid_grant`; the consent page escaping what a client wrote,
  an answer from another person refused, a consent spent once; a secret never
  a record's key; a bearer token read on `/mcp` only.
- Ownership: an owned conversation refused to another user on every
  `/v1/conversations/*` and `/v1/threads/*` route, served to its owner and an
  Admin; an unowned dialogue unchanged.
- `journal_grep`'s routes against `JournalBook::grep`, including a subtree
  spanning members.
- Names: a clash with an ancestor or a live sibling refused with the clash
  named; cousins sharing a name accepted; an archived sibling's name taking
  `.2`, the suffixed name checked against the lineage; a malformed slug
  refused.
- Addresses: a bare name resolving upward only; an entry and a claim address;
  a folded entry's address resolving to the fold, its turns still readable; a
  cross-journal citation accepted for an ancestor and refused otherwise.
- `"self"` over MCP refused before `thread_attach` and the thread after it;
  `journal_note` refused to a worker; Claude's note on a `T:` and `P:` journal
  becoming one entry with its text filed behind it and no model reply.
- Inheritance: a worker minted from `base_conv` with its thread as journal
  parent, and the parent surviving a re-mint; a round pinning the ancestors'
  sealed sections outermost first and its own last; an entry noted on the
  thread joining a live worker's prompt the round after it seals, with nothing
  above it resealed and no descendant's own journal resealed; the reader's line
  pinned by nothing else; the 8K ancestor budget dropping the outermost lines
  first.
- The thread: each `repo_task_start`, `repo_task_reply` and `repo_task_nudge` entered with the
  worker's entry, not its outcome; two attached sessions' entries each naming
  their session.
- A task's end: the forced draft polled to `covered_to`; `draft_running`
  waited out; a skipped final stretch reported; the task's result being every
  entry overlapping its turns.
- The question block read only from its own line at a reply's end; a reply
  ending in one settling `question`, unarchived, with a `Task asks:` entry;
  `job_status` answering it; `repo_task_reply` refused for a worker not waiting,
  landing as the next turn otherwise, entered as `Claude answered:`; a restart
  finding a finished turn. `StreamItem::Closing` settling the worker `stuck`.
- `repo_task_nudge` queued, surviving a restart, and taken at the next round head,
  never mid-decode.
- Tasks nesting one level: a task a worker started marked `by_task`, its
  rounds holding the task tools out of grammar and prompt, and its
  `repo_task_start` refused.
- Priority: a worker decoding at `normal`, and at `high` when asked.
- The guardrails in zend: a push to a default branch from an `/mcp`
  conversation refused.
- The command classes: every maintenance and gateway command classed, a Decide
  command refused without the endpoint's `confirm`, a new command failing the
  test until it is classed; `rollout` through the gateway's plan.
- keep: its routes on its own socket — state, a trial as a job, start, stop,
  restart — against a keep on loopback; a trial refused for an artifact not
  built from `origin/main`.
- The agent: a run job submitted through the member route; `job_read` paging
  by line and `job_grep` searching; a job lost to a motherd restart reported lost.
- One live end-to-end run per skill, graded as the replays were, before the
  routing rules make it the default.

### 14.1 Testing live, out of the cluster

The endpoint is first run against a zend that cannot touch the cluster's data,
and reached the way a real client reaches it:

- **motherd on the RTX 4090 Laptop, unclustered.** A copy of
  `motherd/motherd.laptop.yaml` with `clusters`, `cluster_name` and
  `group_key` dropped, its own `port`/`tls_port`, its own zend working folder
  (a `workspace.yaml` naming one scratch repository) and an agent file whose
  one checkout is that repository, with `push: false`; run by hand
  (`target\release\motherd.exe --config <that file>`), not by keep. Nothing it
  writes replicates. With `local_signin` naming the user, a loopback caller
  is that user with no gateway in front, for driving `/mcp` directly.
- **Through the public gateway.** The gateway, built with the authorization
  server (§12), forwards `/mcp` to that motherd's port, which trusts the
  gateways' identity headers (`gateways:` in its config), while every other
  route stays as it is. claude.ai adds the connector by its public URL and
  Claude Code by `claude mcp add`, so the OAuth flow, the timeouts and the
  result limits are the real ones.
- Only once a skill passes there does the endpoint route to the cluster.

## 15. Failure

| Failure | What happens |
|---|---|
| zend down, or not ready | `cluster_status` says so; work skills fall back to Claude; operations still run |
| A name clashes with an ancestor's or a live sibling's | Refused before anything runs, naming the clash; the caller picks another |
| A `journal` names nothing, or `"self"` before `thread_attach` | Refused, naming what was not found; nothing is written |
| A worker calls `journal_note` | Refused, saying a finding belongs in its final response |
| A worker is blocked on a decision | It ends its final response with a question block (§6.2) rather than guessing or stopping; Claude answers and it carries on |
| A turn hits the repeat guard or the round cap | The task answers `stuck` with the closing response; Claude answers with `repo_task_reply` |
| A turn errors | `repo_task_start` answers `error`; the skill retries once with a fresh worker on the same thread, then falls back. The failed worker is archived like any finished one, so its evidence stays readable |
| The forced draft is refused or skips | `repo_task_start` answers the task's earlier entries and says the final stretch added nothing; with none at all, the final response's text and that no entry was kept |
| Archiving a worker fails | The outcome is already on the thread; the worker is left live and archived by the next task on its thread |
| A task stalls | `job_status` keeps answering with it still `running` past the skill's timeout; Claude does the job, and the stalled turn finishes or fails on its own |
| A client cuts a call off before `wait_s` | Nothing is lost: the work runs on zend regardless, and the next `job_status` answers its state |
| A command's member is busy | `cluster_command` answers busy (409); the skill waits for the running job and retries |
| A command's or an agent job fails | `job_status` / `job_read` answer its errors; the skill reports them and stops |
| A trial fails | keep restores the previous binary; `job_status` on the deploy reports the rollback |
| The motherd running a worker restarts mid-task | That member's boot scan carries the worker on from the round it was in (`workers::carry_on`). A member that does not come back loses it: it reads as lost once its beat stops (`BEAT_LOST_MS`), and after `RESUME_AFTER_MS` another member starts it again (`super::resuming`), told its task in full. Maintenance and agent jobs are held in that motherd's memory and are lost with it (`host/src/commands/jobs.rs`, `agent/src/jobs.rs`); only keep's trial runs outside motherd. The worker re-checks state — the build, `/v1/status` — rather than waiting on a lost job, and runs it again |
| An OAuth token expires | The client refreshes it; a refused refresh signs the user in again |

## 16. Changes to other documents

Made in the change that builds each piece:

- **`docs/zend_journal.md`**
  - §4: sections named by path, and the collection pinning ancestors'
    journals through the journal-parent chain (§5.1); third-person framing
    and the reader's line.
  - §4.1: a conversation owned through `/mcp` keeps its filed turns when
    archived, until its thread is tombstoned.
  - §4.2: in such a conversation a fold files the folded entries' turns under
    the fold.
  - §3: the `Claude said:`, `Claude started:` and `Task ended:` labels, and
    entries kept from a note with no model reply.
  - §7: a journal is read by its own conversation and its descendants, and
    through the tools by its owner.
  - The draft route's `409 draft_running`.
- **`docs/web_gateway_design.md`**: the authorization server for `/mcp`
  (§12), and an access token read as an identity on `/mcp` alone.
- **`docs/replicated_substrate.md`**: keep's routes on its cluster socket and
  the trial as a job (§3.9); the member route that submits an agent run job
  (§11).
- **`docs/zend_layers.md`** and the tool YAMLs: `journal_read`'s and
  `journal_grep`'s `journal` parameter, `journal_note`.
