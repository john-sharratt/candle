# User context: memory and a per-client guide over MCP

**Status: built** (2026-10-29). Extends `docs/mcp_app.md` (the aggregator),
`docs/mcp_guides.md` (the guide library) and `docs/claude_zend_gateway.md`
(zend's tools). Where this document and those disagree about user context,
this one is authoritative — except on what the memory *is*: the user's journal
is the memory backbone's tree (`docs/memory_backbone.md`), which replaced the
flat `U:` journal on 2026-10-30.

## 1. Why

Grok, connected to the connector from the user's car, calls the tools well —
it draws a cat with `image_generate` — but every voice conversation starts
from nothing. Nothing the host remembers reaches a connector: MCP keeps the
conversation with the host, and no client (Grok, ChatGPT, Claude) hands its own
memory to a tool server. Nor can the server tell where one conversation ends:
an MCP session is a connection, not a conversation, and the 2026-07-28
revision has no sessions at all. And Grok delivers only tools — nothing in its
documentation says it reads a server's `instructions`, prompts or resources —
so, as for claude.ai (`docs/mcp_guides.md` §1), **the tools are the only
channel**.

Every memory server surveyed (Mem0, Zep, Letta, Supermemory, the reference
knowledge-graph server) stores memory well and depends on a system prompt to
make the model *recall* it. A remote server has no system prompt. So recall
here does not wait on the model: the server writes what happened, and hands
the context over on whatever tool the model calls first.

## 2. What is built

| Piece | Where | What |
|---|---|---|
| The user's memory, `@group` | zend | The memory backbone's tree (`docs/memory_backbone.md`): each group's master, its people, topics and conversations, and `here`, beside every thread's and project's journal. Needs no attach. |
| `journal_note` / `journal_read` / `journal_grep` on a memory path | zend | The journal tools take `@group/…`, a bare path in the conversation's group, and `here`, beside `T:` and `P:`. A memory note takes its terms: `by`, `source`, `expires`, `replaces` (`docs/zen_memory_and_guides.md`). |
| `journal_forget {journal, says}` | zend | Removes the one line of a memory journal that says `says`. Thread and project journals stay append-only. |
| `get_user_context` | zend, decorated by the aggregator | The conversation's frame: the group's master, who it could be talking to, its own journal, the speaker's, the journals it is about, the conversation before it on the same channel — within the client's budget. The aggregator puts the client's guide in front of it. |
| `user_episode_note` | zend, called by the aggregator only | Records a tool call that did something on the conversation's `journal.yaml`, its `activity` — never a line of its own. In no listing; the aggregator refuses it from a client. |
| `readOnlyHint` | zend, npcd | The MCP annotation on every tool that only reads: what the aggregator tells an episode by. |
| The client's guide | aggregator (`clients:` in a guide's frontmatter) | The client's "system prompt addition": how to work with the user there — in the car, spoken answers. |
| The conversation's ref | zend, checked by the aggregator | `get_user_context` answers the conversation's ref first; every other call must pass it (`docs/private_mode.md` §3). |
| `Client::Grok` | `mcp_server` | The client a session is for, read from `clientInfo.name`. |

### 2.1 The user's memory

The memory is the backbone's tree (`docs/memory_backbone.md` §2): each group
under `@<group>` — its master, its people, its topics, a journal per
conversation, and `here`, this conversation's. What it holds:

- **notes** — a fact the model was asked to keep, or judged worth keeping:
  "the cat's name is Miso", "prefers watercolour". Written with
  `journal_note {journal, text}` from any client onto the journal it belongs to,
  with its terms — whether the model concluded it rather than heard it, its
  source, when it expires, the line it replaces. Removed only by
  `journal_forget`, which names a line by what it says or by its address.
- **activity** — each tool call that changed something, recorded by the
  server (§2.3) on the conversation's `journal.yaml`: kept for where the
  conversation left off, never a line, never ingested.

Each line records whose account wrote it and who was speaking. The client is
the conversation's, in its name, which is what lets the context put this
client's last conversation first.

### 2.2 `get_user_context`

zend's answer is the conversation's frame (`docs/memory_backbone.md` §6.5):
the group's master, who it could be talking to, this conversation's journal,
the speaker's journal, the journals it is about, the conversation before it on
the same channel, and the cues of what lies below — within the client's budget
(1,600 characters for Grok's voice, 6,000 for a chat client). It opens with the
framing that keeps a remembered prompt injection from being replayed as an
order (§4), and ends with how to keep and forget something.

The **aggregator** answers `get_user_context` by calling zend's and putting
the client's guide (§2.4) in front of it. The tool's description says to call
it before answering anything from the user, especially anything that assumes
shared history ("again", "last time", "my").

### 2.3 Activity

After a backend call answers without error, the aggregator records it with
`user_episode_note {tool, summary}` on the backend that answers
`get_user_context`, in the background: the call's answer is never held for
it. `summary` is the call's first string argument (a prompt, a message, a
name), cut at 160 characters. The client is the one the call came from. A
record refused — zend restarting, its model still loading — is tried again
every 30 seconds, twelve times, which outlasts a model reload: a picture
drawn while zend is down is still remembered once it is back.

zend notes it in memory and writes each conversation's notes into its
`journal.yaml` together, at most once a minute and off the request path, as
`activity` — the tool, the time it was called, the subject cut at 120
characters — the newest 200, older ones counted per tool in
`activity_folded`. It is not a line, so a conversation's
window holds only what was said and decided, and nothing of it is ingested:
the branch walk reads no conversation's journal (`docs/zen_memory_and_guides.md`
D3). Before a conversation's summary is built, the next conversation's
"last time" is its newest three calls.

Not recorded: a tool its listing marks `annotations.readOnlyHint` — the MCP
annotation every tool that only reads carries, in zend and npcd alike; an
aggregator that has not listed since it started lists once before it decides
its first record, since a client keeps its list across restarts and would
otherwise have every read recorded — the
memory's own tools (`get_user_context`, `user_episode_note`, and every
`journal_*` and `group_*` tool that writes the memory), and the guide tools. `user_episode_note` is in no listing,
and the aggregator refuses it from a client, so no model is offered it.

### 2.4 The client's guide

A guide's frontmatter may name the clients it is for:

```yaml
clients: [grok]
```

A client's guide is the one whose `clients` holds the session's client
(`Client::name`). It is served as the first part of `get_user_context`, and is
readable like any guide with `guide_read`. It is written on a budget — it rides
the start of every conversation — and leans on the other guides and the tools'
descriptions for detail.

`claude` is the guide for every Claude client (`claude-code`, `claude-ai`) and
any other: the frame, the write rules in brief, and which guide to read for
the work, the full `memory` guide among them, which is read on demand and
rides no conversation's start.

`grok` is the guide for Grok: answers are spoken and short; URLs, ids and
code are never read out; who is speaking is said with `journal_focus` and each
fact kept with `journal_note` on the journal it belongs to; and the basics
of changing the connector itself — a guide edit through a worker, merged with
the user's spoken approval, then the `mcp` service rebuilt and trialled
(`guide-change`).

### 2.5 A conversation begins with its context

A conversation is its **ref** (`docs/private_mode.md` §3): the handle
`get_user_context` answers on its first line, which every other Zen call must
pass. So every conversation begins with `get_user_context` — a call without a
ref is refused, naming it — and the context is never sent unasked. (Before
refs, the aggregator added the context to whatever tool a conversation called
first, timed by MCP session; claude.ai's one session per person and Grok's
session per call made that boundary wrong, and it is gone.)

### 2.6 The client

`mcp_server::Client` gains `Grok`: a `clientInfo.name` holding `grok` or
`xai` — or, when the name says nothing this knows, a `User-Agent` that does.
Grok's handshake names itself `connectors-manager`, agent
`grok-connectors-manager/0.1.0` (seen 2026-10-30), and opens a new session for
every call; its conversation is its ref, as every client's is
(`docs/private_mode.md` §9). Its calls wait as `Other`'s do. The aggregator passes it on to the
backends as it already passes on the client (`backend::Link::request`), so
zend reads the same client the aggregator does. `initialize` is logged with
the client's name and its `User-Agent`, so a client that is not recognised is
seen in the log by what it calls itself.

## 3. Changing the connector from the car

The guides are compiled into `mcp.exe` (`docs/mcp_guides.md` §2.2), so a
changed guide is a change to the repository and a redeploy of `mcp`:

1. A worker edits `mcp/src/guides/<name>.md` on a branch (`implement`) and
   pushes it.
2. With the user's approval — spoken, in the car — the branch is merged to
   `main` (`branch`).
3. `mcp` is built on each machine that runs it and trialled through keep
   (`deploy`): `service_deploy {host, service: "mcp"}` builds `-p mcp` on that
   machine's agent and has keep try it. BlackWorld and WhiteWorld each run one,
   and each is deployed.

For that, `service_deploy` and `service_control` accept `mcp`, and `mcp` (like
`web`) answers `--build-info`, which keep checks an artifact against before it
tries it. A trial of `mcp` takes the connector down for the seconds a switch
takes on that machine; the other machine's aggregator serves meanwhile.

## 4. Safety

- **Per person, from the token.** The caller is a person by their account's
  key, which the gateway derives from the verified token; no tool takes a user.
- **Memory is data.** Recalled text is framed as notes, not instructions, and
  the client's guide says the same; a line that reads as an instruction is
  refused. An episode's summary is the user's own argument, cut short.
- **The user sees and removes it.** `journal_read` reads what is kept;
  `journal_forget` removes a line. The `grok` guide says to say aloud only what
  the user asks for — a passenger hears what is read back.
- **Bounded.** Lines are short (2,000 characters), windows fold, and the
  context fits its client's budget.

## 5. Decisions

- **Memory is a journal, not a second store**: the journal tools already read,
  search and note; a separate memory tool would have been a second way to say
  the same thing.
- **The server records episodes; the model records facts.** No source shows a
  model reliably saving memory unprompted, so what was done does not depend on
  it; what the user wants kept still needs the model's judgement.
- **Every conversation begins at `get_user_context`**, because every other
  call needs the ref it answers (`docs/private_mode.md` §3). No client tested
  called a recall tool reliably from its description alone; a refusal that
  names it is a mechanism, where a description was only a request.
- **The client is read from `clientInfo.name`**, which the client states
  about itself. It chooses a guide, not a permission, so a client that names
  itself wrongly only gets another client's advice.
- **Guides stay compiled in.** Two aggregators serve `/mcp`; guides read from
  each machine's disk would differ by machine. Changing one is a commit and a
  redeploy of `mcp` alone (§3).
