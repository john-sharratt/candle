# Mission Templates

A mission template is a reusable, parameterised mission — a skill the world knows
how to carry out, written once and filled in with arguments each time it is
issued. Zen keeps a library of them; it issues one to a drone by naming the
template and its arguments, and the drone carries the concrete mission the
template produces. This document is the authoritative design; where the code
disagrees with it, the code is wrong unless this document is, and then this
document is fixed in the same change.

The point is to turn the drones from characters that *talk about* work into ones
that *do* real work — play a film on the family's television, patch the machines,
add a feature to zend, deploy a release — by naming the work Zen wants done and
letting the drone carry it out with the acts the world already has.

The design is **deliberately small**. A template is not a new kind of object: it
is the existing `Routine` with parameters. Everything that already reads, gates,
signs off and reports a mission works unchanged, and the grammar the drones decode
against is the safety net it already is.

---

## 1. What this is built on

- **`Mission`** (`npcd/src/engine/mission/mod.rs`) — the unit of work: a `prompt`
  (the brief the carrier reads as part of who it is), ordered `todo` steps,
  optional `work` (documents to read/write with `checks` gates), `grants` (the
  world-building acts the carrier is lent while it carries the mission), and the
  `report` that closes it. The engine signs steps off **from facts it observes**
  — the body is in the room, it scanned the machine, the document was committed —
  never on the carrier's word.
- **The order table** (`npcd/src/engine/order_table.rs`, `docs/zen_moon_mind.md`
  §8) — a character that takes no orders (Zen) `order_post`s work for a drone, as
  an ad-hoc `{brief, steps}` or a named standing `{job}`; reports come back
  through `order_results`.
- **Routines** (`npcd/src/engine/mission_gen/world.rs`, `sim/missions/draw.rs`) —
  authored missions a world hands out, `Routine { id, brief, steps }`, read from
  the world's repo and offered through `Choices::Jobs`. **A routine with
  parameters is a template** (§2).
- **The grammar gate** (`performable` and `stencil_param` in
  `npcd/src/engine/tools/compile.rs`) — a drone can only emit an act that is *performable
  here*, and only with argument values that are *live here*. A device act is
  dropped where no device stands; where one does, the emitted device is
  constrained to the real names. This is what ended the invented-device looping,
  and it holds **whatever a mission's prose says** — which is why template
  parameters need no validation machinery of their own (§4).
- **The handset threads** (`npcd/src/sim/phone/`) — the Discord messaging the
  drones already do, over which a coding mission drives zend (§7).

---

## 2. The template: a `Routine` with parameters

`Routine` (`npcd/src/engine/mission_gen/world.rs`) carries optional fields
beyond its id, brief and steps; a routine with none of them is a plain routine:

```
id:       kebab-case, unique within its world's library
brief:    "Put {title} on {device}."          # {param} substitution
steps:    [ "go to {room}", "put {title} on {device}" ]   # or { text, critical: true } (§6)
params:   [ title, device, room ]              # names that may appear in {…}
choices:  { room: [ the front room, the den ] } # the values a param may take
grants:   [ act, ... ]                         # lent while carried (Mission.grants)
work:     { writes, reads, checks } | null     # for doc/coding/deploy templates
task:     coder | ...                          # the role of the task it runs (§7)
```

- **`params`** are plain names. At issue time every `{name}` in `brief` and
  `steps` is replaced by the given argument. Substitution is total: a template
  that references a `{name}` it did not declare, or that is issued with a declared
  parameter left unfilled, is refused rather than carried with a hole in it. A
  template with no `params` is exactly a routine as it works today.
- **`choices`** names, for a parameter the world can list in full, every value
  it may take: the grammar offers them as the field's enum
  (`JobParam::choices`), and a post naming another is refused with the list.
  A parameter not in `choices` takes any words. Each key must be a declared
  parameter, and its values distinct and non-empty. The moon's `coding-task`
  names its repositories: free, `repository` came back as `candle_repository`
  and `candle-repo`, and Zen told the Creator it could find no "candle
  repository" at all.
- **`grants` / `work`** are the mission fields of the same name, carried through
  onto the produced `Mission` (`Mission::granting`, `Mission::with_work`), so a
  template can lend world-building acts or name a document to write with its
  completion checks — all existing machinery.

There is **no separate `MissionTemplate` type**, and **no `kind` field**. A
template produces an ordinary `Mission`; the kind of work it is lives only in
which folder it sits in (§5), because the engine never branches on it — the steps
carry the acts, and completion is gated by `work.checks` where a template needs a
gate.

---

## 3. Issuing a template

`order_post` posts a standing job by name (`{job}`) with its arguments, **each
its own field of the call**:

```
order_post { job: "play-a-film", title: "Dune", device: "the living room TV", room: "the front room" }
```

`job` is a choice among the world's standing jobs, and choosing one brings that
job's declared parameters as required fields after it (`tools::DECLARED`,
built from `Within::job_params`), the same way `message`'s `via` brings its
`to`: the call cannot close until each is written, and a required free string
cannot close blank (`FreeTextLimits::nonblank`). `job` is optional, since a post
is a job or a brief, and an optional enum brings its value's fields as a
required one does (`docs/stencil_tree.md`). Reached through the order table's
device, the post carries those fields beside the act's own
(`tools::declared_fields`, `effector/station.rs`): the route once kept only
`order_post`'s params, and a `coding-task` written with its `what` arrived
without it. `post` (`order_table.rs`)
fetches the routine by id, reads each parameter from its field, substitutes
them into its brief and steps, and posts the concrete mission. A missing or
blank argument is refused there, with the parameter named, the same way a post
with no step is refused today. A brief posted without steps is refused with the
world's standing jobs named, since its work may be one of theirs: told only to
give it steps, Zen posted a repository's research as a brief three times and
never named `coding-task`. No new post form and no new concept: a template
*is* a job, and this is the job path taking arguments.

**Not one `args` string.** The arguments were first one free field of
`name: value` lines. The grammar could not hold it to its format — a value rule
admits no escape, so the newline between two arguments could not be written
under one — and nothing told the model the parameter names: asked to post
`coding-task`, Zen wrote `args: ""` on nine trials of twelve.

---

## 4. Why parameters need no binding machinery

A template parameter is a placeholder in prose, nothing more. It does **not** need
to be bound to a live set, because the grammar already is: when the drone comes to
emit the act a step describes, `performable` has dropped the act if its device
isn't here, and `stencil_param` has constrained the device argument to the names
that *are* here. So even if a template is issued with a device that doesn't exist,
the drone cannot act on it — it either has no such act to emit or emits it against
a real device. The template's prose guides; the grammar binds.

So templates have **no shared live-set module**. A parameter the world can
list in full names its values in `choices` (§2), which the grammar offers as
the field's enum; every other parameter is free words. (An earlier draft
proposed lifting `Choices`/`Within` out of `engine/tools/` so templates could
validate arguments against the live world at issue and Zen could be offered
only the fillable templates. It is not built: a wrong argument is redirected
by the grammar when the drone acts, which is enough for correctness.)

---

## 5. Where the library lives

Templates are stored per world, in that world's repo, foldered for browsing, one
template to a file:

```
<world-repo>/missions/<world>/<group>/<template-id>.yaml
            /missions/<world>/devices/play-a-film.yaml
            /missions/<world>/coding/add-a-feature-to-zend.yaml
            /missions/<world>/ops/patch-our-machines.yaml
            /missions/README.md
```

The folder name is for people reading the library; it carries no behaviour. The
loader (`WorldMissions::load`) walks `missions/<world>/` with `MindFiles::walk`
and checks each file with `Routine::parse` — a template that would produce a
broken mission is refused at load, naming the file and the fault. It reads the
combined `missions/<world>.yaml` with them, and `missions/<world>/world.yaml`
holds the world's `draw` and its `authorizers` (§6).

**The library's folder holds templates and nothing else.** The world's other
mission files keep their own places, so no loader meets a file of another kind:
its standing missions under `standing/<world>/` (`docs/zen_moon_mind.md` §12)
and its round in `rounds/<world>.yaml` (§17.3).

The two worlds keep their templates in different repos, along the line the repos
already divide on:

- **Battle Cities** is lore and fiction — its templates live in the **mind repo**
  (`battle-mind`).
- **Zen and the moon** are the real-world mirror — their templates live in the
  **journals repo**, which this design **promotes to the unified moon-world repo**
  (the moon world's memory *and* its capabilities), with a top-level `README.md`
  describing what the repo now holds. The repo should be **renamed `journals` →
  `moon`** to match the world it serves (coordinated with the standing `life` →
  `moon` world rename; the rename is its own operation, not part of the first code
  landing).

Both repos are git and replicated across the cluster, so the library gets
versioning, replication and edit-via-thread for free.

---

## 6. Authoring, and the `critical` gate

**Authoring.** A template is a file in the world's repo
(`missions/<world>/<group>/<id>.yaml`), and writing one is code: a `coder` task on
a Drone's `coding-task` mission, or the Creator or Yen editing the repo directly
— the same files, the same history. The loader reads it next cycle, and it is
then `order_post`-able by name. **A world with its own missions runs no
workflows** (`docs/drone_hall.md` §8): npcd writes no repository itself.

**Autonomy is the default.** A drone carries a mission to completion on its own
and asks no one — plays the film, patches the machines, deploys the release. The
only brake is a step marked **`critical`**: one whose effect cannot be taken back
— deleting data, wiping a substrate, force-pushing or rewriting pushed history,
dropping a device's pairing or credentials, a factory reset, destroying a world or
room. The flag lives on the **step**, not the template, so an otherwise-autonomous
mission can have one guarded move (respond-to-intrusion runs free, but a step that
*wipes* a compromised machine is critical).

Reaching a critical step, the drone **messages an authorizer on Discord** — states
what it intends and why, holds the mission open, and proceeds only on an
affirmative. The authorizers are the world's configured list (`authorizers`,
`npcd/src/engine/authorize.rs`), currently the Creator and
**Yen**, each by the public handle of their account; either may clear it, whichever answers first. No
reply, or a refusal, leaves the step undone and the mission reported
blocked-on-authorization. A critical action fails **safe** (not done), never
**open**. The reach-out is an ordinary `message` act and the mission is gated on
the reply landing — no new channel plumbing, and the same muscle that makes the
drones actually *wait on* a Discord reply instead of ignoring it.

This mirrors the lines the system already draws: the irreversible and
outward-facing wants a human; the reversible does not; and it is the in-world twin
of the cluster's "Decide commands need approval" split. A deploy is reversible
(keep restores the last-good binary), so it runs free.

---

## 7. Coding and deploy — driving zend over a thread

A coding or deploy mission does not build anything itself. Its routine names its
task's role (`task: coder`), and **the engine starts the task** as the mission is
taken — the filled brief, word for word, as the prompt (`docs/drone_hall.md` §4).
The drone **directs it as a correspondent**: the task's news arrives on its
handset, and the drone answers its questions — with research, with what a person
said on the mission's group, or by telling it to decide — and nudges it across as
many ticks as it takes, until it reports done. The engine then hands the mission
in with the task's own answer, not on the drone's word, the same shape as the
doc-commit and publish gates in `npcd/src/engine/mission/`.

**The acts.** A mission that runs a task lends `research { question }`,
`task_reply { answer }` and `task_nudge { message }`
(`npcd/src/engine/zen_task/acts.rs`, `role::RUN_GRANTS`). Unlike the building
acts, which are lent in the mission's room, these are granted **wherever the
mission is carried**: a task is work in the house's repositories, not in a room
(`Within::with_task_grants`). The start becomes `repo_task_start` (named the
kebab-case slug of at most 40 characters zend names a task with, `request::slug`);
each act becomes `repo_task_start` as a researcher, `repo_task_reply` or
`repo_task_nudge` on zend's `/v1/mcp`, sent up the member's cluster socket as Zen
— `x-tokera-user: service:zen` from the service-key provider, no email
(`docs/zen_memory_and_guides.md` D8) — on the thread `mission-<npc>-<chapter>`,
so one mission's task never shares a thread with another's
(`npcd/src/authority/zen_task.rs`). The start's handle is kept on the mission
(`Mission::task`), each research task's beside it (`Mission::research`); a reply
or nudge before the start is refused.

**The tending.** Every 15 s, off the decode path, the world's authority asks
each carried mission's task how it stands (`job_status`, `wait_s: 0`), read from
the `{job}: {state}` line its block opens with — `running`, `question`, `stuck`,
`done` or `error`, and `there is no task` for one zend no longer holds
(`request::standing_of`). When its news changed — the state and what follows it,
never the elapsed time and tokens of a running turn, which change on every look
(`request::news_of`) — it is posted on the carrier's handset from **"Zen Code"**,
kept apart from the moon's character Zen, whose thread with the carrier is its
own, once per change: a digest of the news last posted is kept, and noted only
once the post succeeds, so a post that fails is tried again on the next look. A
task that reports done signs off the mission's step `see the task through`
(`zen_task::TASK_STEP`, which only the engine closes); one that fails, is stuck
or asks a question is noted on the mission, with the news, for its carrier to
act on.

**A suspended carrier is held still here too**: its task acts are refused, and
its task is neither asked after nor posted to until it is let go.

**A carrier rests while its task runs.** A task started is running
(`Task::running`), and every look sets it from the standing, news or none. A
drone whose mission waits on its work is held at rest as a drone with nothing
to carry is (`Sim::rests_on_work`, `Runtime::rest_of` → `Rest::OnItsTask`,
`docs/drone_hall.md` §5):
no turn, nothing resident on the card, and no "come to rest" told to anyone.
The look that finds the task asking, stuck, failed or done clears it, and the
next moment wakes the drone with the news on its handset. Awake through the
wait, Wick read every era of the record at a desk, wrote a guide of its own into
the mind, and nudged the running worker six times with a cause it had made up —
once to "commit the finding".

---

## 8. Build order

Each step is landable on its own, smallest first; steps 1–4 are world machinery
with no GPU and no live devices, fully unit-testable.

1. **Parameters — built.** `params`/`choices`/`grants`/`work` on `Routine`, `{name}`
   substitution (`Routine::fill`), and the foldered loader (`WorldMissions::load`).
   Tests assert raw produced briefs and step lists, refusal of an undeclared or
   unfilled parameter, and refusal of a malformed file.
2. **Issue — built.** `order_post { job, <its parameters> }` — substitute and post; refuse a bad
   argument at the table (`order_table.rs`, `tools::DECLARED`).
3. **Authoring.** A template written by a `coder` task on a `coding-task`
   mission, or by hand in the repo (§6).
4. **The `critical` gate — built.** Step flag (`Step::Flagged`), the authorizer
   list, the reach-out, the fail-safe hold (`npcd/src/engine/authorize.rs`).
5. **Coding/deploy — built.** The task acts, their zend calls as Zen, the
   tending and the completion gate (§7).
6. One template of each group proven end to end; then fill the library toward a
   hundred.

---

## 9. To settle at wiring time

- **The `journals` → `moon` repo rename and its `README.md`** — with the standing
  `life` → `moon` world rename, as its own operation.
- **Whether issuing-time argument validation is worth the `Choices` lift** (§4) —
  revisited once templates are in use, not before.
