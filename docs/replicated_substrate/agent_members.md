*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 11. Agents

### 11.1 What an agent is

A new binary, `tokera-agent` (crate `agent/`). It is CPU-only and links `cluster` and
`zend-vfs`, with no `candle`.

- **Joining.** It is started with one or more `--cluster` URLs and dials
  `/v1/cluster/agent` on each, with the same handshake, the same group key and its own
  build floor. It has no model and no substrate.
- **Checkouts.** It holds a checkout of every repository it advertises, and the
  credentials to push to their origins, laid out as
  `docs/zend_workspace_execution.md` §7.1 describes.
- **Serving.** It serves its job API over virtual connections like any member.

### 11.2 What it advertises

`HELLO.repos` lists each repository's name, origin URL and whether it can push.
`CAPACITY` adds the following:

- OS
- logical cores
- the one-minute load average
- free memory
- job slots in use
- toolchains: which of the programs on the allow-list (`PROGRAMS` in `zend-vfs/src/sandbox/programs.rs`)
  are found on its `PATH`
- its state: `ready`, or `disabled` while an admin has switched it off (§11.7)

### 11.3 Selection

Job routes are dispatched `Sticky(Header("x-tokera-lineage"))` with a spill rule. A
conversation's jobs go to the agent that last ran them, which keeps incremental builds
warm (`docs/zend_workspace_execution.md` §8.2) — while no free agent **outranks** it:
one on a machine the table prefers to build on (`builds`, lower first;
`docs/static_placement.md` §2), or, on a machine preferred as much, a dedicated agent
beside one at low priority. A free holder no free agent outranks takes the job; one
outranked does not, and the job goes elsewhere at once.

If the holder is busy, or a free agent outranks it, the job spills at once to the
**best idle agent**: the one on the machine the table prefers to build on, then a
dedicated agent before one at low priority, then the one with the most idle cores,
`cores × (1 − load/cores)`, among agents that hold the job's repositories and toolchain.
With every fit agent busy it queues on its holder, whose build is warm, or on the best of
them by the same order. **The gateway never holds a job back**: an agent accepts a run as
soon as it has checked it and answers with its id, then fetches origin, waits for its
checkout and runs it as phases of the job (`agent/src/jobs.rs`), so a job routed to a busy
agent is queued there and its caller has its id at once
(`docs/jobs.md` §2).

**An agent at low priority** — one sharing its host with a model member (§11.5), which
says so in its `CAPACITY` — is chosen only when no dedicated agent fit for the job, on a
machine the table prefers as much, has a free slot (`cluster/src/gateway/agents.rs`).
Among machines of one `builds` preference it is never the best idle agent beside a free
dedicated one, a lineage it holds moves to a free dedicated agent, and a job that must
queue queues on a dedicated agent. A machine the table prefers to build on comes first,
low priority or not: BlackWorld builds beside its model member rather than leave a build
to a weaker machine.

**A standby agent** is a spare. It runs on a machine the gateway's `cluster.standby_agents`
names (`web/web.yaml`), the laptop AlienWorld among them. It is given a job only when no
other ready agent can run it at all: when the others are down, switched off, or hold
neither the job's repository nor its toolchain (`choose_with_standby`). An agent that is
merely busy is queued on, never spilled past onto the spare, and a lineage
the spare held goes back to a regular agent as soon as one fits. The standing-by is the
gateway's to know, from the agent's host, so the agent's `CAPACITY` is the same as any
other's. `/v1/agents` lists it `standby: true`.

**A job may name its agent** with `x-tokera-node`: it runs there, standby or not, which
is how a thread does something on one particular machine. `repo_job_start` takes the
agent's node id or its machine's name, in any case, as `node` (`AlienWorld`). The
gateway matches `standby_agents` against an agent's host in any case too.

A fork's lineage header is its parent's.

### 11.4 Jobs

The agent's API (`agent/src/routes.rs`), served only over a stream a gateway opened for a
member:

| Route | |
|---|---|
| `POST /v1/jobs` | A run, `{ "job": "run", repo, branch, overlay, program, args, timeout_secs }`, a push, `{ "job": "push", repo, bundle, specs: [{ target, to, expect }] }`, a fetch, `{ "job": "fetch", repo, branch, have, refresh }`, or a listing of origin's refs that fetches nothing, `{ "job": "list", repo }` (`agent/src/wire.rs`). Answers the job's view: its id, its status, its log's size, and once it has ended a run's outcome, a push's refs, or a fetch's `fetched: { tips, bundle }`. |
| `GET /v1/jobs` | Whether the agent takes jobs, its slots, and its newest jobs (`?limit=<n>`, 40 by default), each with its kind, its command line, its branch, its status, its log's size, when it started and ended, and the files a run changed (§11.7). |
| `GET /v1/jobs/:id` | Status: queued, running, exited, timed out, cancelled, refused or failed. `?wait=<s>` holds the answer until the job ends, up to 30 s. |
| `GET /v1/jobs/:id/log` | The log from its first byte. |
| `GET /v1/jobs/:id/tail?from=<byte>` | Up to 256 KiB of the log from byte `from`, base64 — a chunk can end inside a character — with the log's length, and whether the job had ended before the read (§11.7). |
| `POST /v1/jobs/:id/read` | A question of the log — a summary, a tail, a range of lines, a search — answered on the agent. |
| `DELETE /v1/jobs/:id` | Cancel, killing the process tree. |
| `PUT /v1/agent` | `{ enabled }`: switch the agent on or off (§11.7). |
| `POST /v1/bridge` | Work a device on the house network. |
| `POST /v1/lights` | Play a world's light show, owning its lights (`agent/src/lights.rs`). |

`overlay` is the conversation's or operation's store `Snapshot` (`zend-vfs/src/vfs/snapshot.rs`),
its base included, which the 10 MiB store cap keeps small. That answers the open question
of sync granularity (`docs/zend_workspace_execution.md` §9.4) with a per-job overlay over a
fetched base.

The overlay goes by name (`agent/src/overlay.rs`): `{ base, chains: { path: digest } }`,
each changed path's chain named by the SHA-256 of its JSON. The agent keeps the chains it
has been sent in memory, least recently used out first, up to 256 MiB
(`agent/src/chains.rs`). A run naming a chain it holds neither in memory nor in the
request is answered `409 { "error": "missing", "missing": [digest, …] }` and kept as no
job; the member sends it again to that agent with `carried: { digest: chain }` holding
those chains alone (`Agents::submit`). A long session's unchanged files cross once, not on
every run. An agent in the member's own process is sent every chain.

**A run** goes through the existing sandbox cycle against the agent's own checkout:
fetch the base, then preserve → materialize → run → capture → restore
(`zend-vfs/src/sandbox/mod.rs`). It returns the exit code, the log, and the captured
deltas. The calling member applies the deltas to the store. They are then ordinary VFS
events and replicate.

**Setup at start.** A repository declares the tools its jobs need in `.agent/setup.yaml`,
so no machine's agent file names them (`agent/src/setup.rs`):
`commands: [{ program, args, timeout_s }]`, each a program and its arguments with no shell,
under the same command policy as a run, `timeout_s` an hour when absent. When an agent
starts — `tokera-agent`, or the agent in a `motherd`'s process — each checkout fetches
origin and reads the file on the branch it has checked out, then runs its commands in
order, each an ordinary run on that branch with no overlay (`Jobs::set_up`,
`agent/src/jobs/start_setup.rs`). They hold the checkout as any run does and are kept and
listed with their own ids and logs; a member's run on that checkout waits until the setup
has ended, in phase `waiting` behind the setup's run. A command that fails is logged at
`warn` with its job id and status, and the next one runs. A checkout without the file runs
nothing and holds nothing back; a machine under a reservation (`docs/house_modes.md` §4)
skips its setup and says so. The agent's log says, for each checkout, how many commands
it runs, and for each its job id, command line, end and seconds taken.

**A push** carries what the member built. Commits and merges are made in the member's
own clone with the existing `zend-vfs` machinery; only the write to `origin` needs the
credentials an agent holds. So the member bundles the objects `origin` lacks — a git
bundle, base64 on the wire, absent when it lacks none — and names each ref the push sets
with the lease it holds on what `origin` has, and the agent pushes them in one atomic push
(`agent/src/pusher.rs`). A lease `origin` no longer matches is refused exactly as it would
be from the member's own clone.

**A fetch** brings what `origin` holds to a member that cannot reach it — npcd's mind
repository (§10.3). The member names the commits its tracking refs hold as `have`, and the
branch it wants, or none for every branch. The agent fetches `origin` and answers with
each branch's commit and a git bundle of their objects that `have` does not reach —
absent when the member lacks none (`Repo::bundle_for_fetch`). The member takes the
bundle's objects and sets its tracking refs to the commits, removing those of branches
`origin` no longer has (`Repo::take_fetch`): the same refs, and the same report, as a
fetch from `origin` itself. The answer goes back with the submit only; the job keeps its
status. A fetch that brings the member nothing — no objects, every branch at a commit it
already holds — is answered and not kept: the import lease's holder asks every 15 s,
and kept, those polls filled the agent's job table and pushed the runs that did something
out of it (§11.7). A repository opened `fetching_through` an agent makes every fetch this way, as
one opened `pushing_through` one makes every push (`zend_vfs::Fetch`, `zend_vfs::Push`).

### 11.5 How zend calls it

With `--cluster`, `run_command`, `run_output` and the git writers dispatch to agents
through a stream the member opens to `group:agent` (§5.1). An Admin's operations tool
starts a run job the same way, without waiting for it (`Agents::submit`), and a run job
naming a `stage` has the agent copy what it built to the agent's `stage_dir` once it
exits 0, for that machine's keep (`docs/claude_zend_gateway.md` §8.3–§8.4). The in-process `Sandboxes`
(`zend-tools/src/sandboxes`) remain the executor of a daemon without `--cluster`. That is a
deployment configuration, not a fallback: with `--cluster`, an unreachable agent is the
tool error `no_agent`, never a quiet local run.

A machine with a GPU can also be an agent. `motherd --agent <agent file>` — the file
naming its checkouts, job slots and jobs folder (`agent/src/config.rs`) — opens a third
socket that serves the job API in-process at low priority, which is §8.1's "GPU nodes may
register as low-priority build agents". Low priority is two things: its commands, and
everything they start, run below normal OS priority (`zend_vfs::Priority::Below` — the
below-normal class held by the command's job object on Windows, a nice of ten on Unix),
so a build never takes the processor the decode needs; and the gateways choose it last
(§11.3).

**A member cut off from every cluster can still reach its own in-process agent.** Agents
dial out and have no listener, so a member cut off from the gateways reaches no other
agent. When it is cut off, a `motherd --agent` sends jobs straight to the agent in its
own process. That is how a disconnected npcd world publishes (§9.4, §10.3). A member with
no in-process agent fails the job with `no_agent`. A zend tool reports that to the
model; a publish waits 30 minutes and tries again; the mind's import, which the holder of
the `git/<repo>` lease runs, fetches again at its next `FETCH_EVERY` (15 s,
`substrate-git/src/member.rs`), and every member goes on reading the commit its own log
holds meanwhile.

**npcd** reaches its mind repository the same way: its fetches and pushes go to an agent
holding it (§10.3), chosen by the repository's name as any job is.

### 11.6 Safety

The rules of `docs/zend_workspace_execution.md` §7.3 apply, with what is built marked:

- Every job runs under a timeout that kills its whole process tree. Built.
- The programs a job may start are the allow-list, with no shell. Built.
- Pushes are made only by agents, which hold the credentials. Built.
- Not built: jobs running as a low-privilege user whose writes reach only the checkouts
  and caches, so that credentials are unreadable by a job; and output rewritten to
  repository-relative paths. They stay the plan of record for those two properties.
- There is no lease, so there is no lease expiry to reclaim a crashed holder's work: a
  job cut short by a restart is recovered by the next job on the checkout.

The push credentials live on the agent, never on a GPU member.

### 11.7 Watching and switching agents

An admin sees every agent a daemon's commands run on, what each is running, and its
output as it is written, and can take an agent out of service — zend's **Agents** page
(`zend/web/agents.html`, `docs/zend_ui_redesign.md` §2.8). Everything goes through the
member's own streams to `group:agent`, as its jobs do; nothing new listens anywhere.

- **The listing is the gateway's.** `GET /v1/agents` on a stream towards `group:agent`
  is answered by the gateway itself from its registry
  (`cluster/src/gateway/agent_row.rs`): each admitted agent's node, host, build, state,
  last `CAPACITY` and repositories, and when its socket connected. A member cut off from
  every cluster lists the agent in its own process instead (`Agents::listing`).
- **Each agent is then asked, by its node.** `GET /v1/jobs` gives its newest jobs, and
  `GET /v1/jobs/:id/tail?from=<byte>` its log from a byte, addressed with
  `x-tokera-node` like any read-back (§11.4). The command line a job shows is a run's
  program and arguments, or the git command a push or a fetch makes.
- **Output is read only while someone watches.** zend follows a log with its tail —
  straight on while a read comes back full, every 300 ms once caught up — and only while
  a browser holds the stream open (`zend/src/api/agents/tail.rs`). The page opens it when
  an agent is expanded and closes it when it is collapsed, so an agent nobody is looking
  at is asked for its jobs every few seconds and never for its output.
- **The switch.** `PUT /v1/agent { enabled }` switches an agent off or on, kept as a
  `DISABLED` file beside its job logs so it survives a restart (`agent/src/switch.rs`).
  Off, its `CAPACITY` reports `MemberState::Disabled`: it is not ready, so the gateway
  routes it no job (§11.3) — a job no other agent can take is `no_agent` — and the new
  `CAPACITY` goes out at once rather than at the next second. A job sent to it anyway, by
  a member cut off and reaching its own agent, is refused as `no_agent` too. The jobs it
  is running carry on to their end, and every job it kept can still be read and
  cancelled.

zend serves this at `GET /v1/agents`, `PUT /v1/agents/:node`,
`DELETE /v1/agents/:node/jobs/:id` and the SSE `GET /v1/agents/:node/jobs/:id/stream`
(`zend/src/api/agents/`) — an admin's only, since they show every conversation's commands
and switch the machines that run them. A daemon without `--cluster` lists no agents and
says why.

---

