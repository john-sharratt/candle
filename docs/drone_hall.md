# The work hall: Drones as directors, work as missions

**Status:** agreed 2026-11-29.

The moon's Drones stop walking a building to do their work. Every Drone lives
and works in one room, the **work hall**, at one terminal, and none of them does
the hard thinking itself: a Drone **directs**. It carries a mission whose real
work is a task on zend — research or code — and its own part is to keep that task
moving: answer what the task asks by starting research, take to Discord only
what a person must decide, and hand the mission in. Zen does the same with one
step less: it posts missions and wakes when they are reported.

This builds on `docs/zen_everywhere.md` (drones at rest, missions assigned) and
`docs/mission_templates.md` §7 (a drone driving a zend task), and replaces the
moon's map of levels and lifts.

## 1. Why

- **The model.** npcd runs Qwen3.6-35B. It is reliable at one call that answers a
  question, and at deciding who should answer one; it is not reliable at
  research — choosing queries, reading pages, weighing them — or at a coding
  task's design questions. zend's workers are. Everything that takes judgement
  across sources goes to a zend task; npcd chooses, routes and relays.
- **Travel is noise.** A mission given to a Drone in the warren was a walk to the
  watch room across three lifts: each step a decode, each arrival a percept in
  the next decision's prompt, and each lift a chance to stall. None of it was
  work.
- **Idle Drones are free.** A Drone at rest takes no turn and holds nothing on the
  card (`docs/zen_everywhere.md` §3). Three hands meant research queued behind
  coding; ten do not.

## 2. The work hall

The moon is a vast machine, almost all of it automated; the Drones need one room
of it. `the-moon` holds one level, `moon-hall`, with one room:

| Room | Parts |
|---|---|
| `moon-hall/hall` — the work hall | `order-table` (in the moon, *the work terminal*), `light-ring`, seats for every Drone |

- It is the building's arrival and every Drone's: a Drone is made here, rests
  here, is woken here, works here and hands its mission in here. Nothing it does
  needs it to move.
- The command, groups, ward and warren levels go, and with them the lifts and
  `lift_call` / `lift_use` for this world. The Sharratt home stays — it is the
  mirror Zen's house terminals stand for — but the door from the moon to its
  front room goes: no Drone goes into the house, whose devices are Zen's.
- **A body standing where the map no longer has a room is placed at its
  building's arrival** when the world loads, never dropped and never left
  nowhere. The live moon's Drones stand in the warren and the watch room; they
  wake in the hall.
- The world's lore (`layers/world/moon/the-moon.md`), the moon's announcements and
  `moon-drone`'s personality say it as it now is: the moon runs itself; its
  Drones work from the hall.

## 3. The work terminal

The moon's `order-table` part, named *the work terminal*: the command station
every world's order table already is (`engine/mission_acts.rs`), whose acts are
offered to a body standing at it — and every Drone stands at it. It gains
`research`. Each Drone's use of it is its own: its acts act on the mission that
Drone carries, and nothing one Drone does there reaches another's.

| Act | What it does |
|---|---|
| `research` | Start a `researcher` task on zend with a question stated in full. Its answer comes back to the Drone as an event. |
| `task_reply`, `task_nudge` | Answer the mission's own task, or steer it — granted by a mission that has one, as today. |
| `report_done`, `report_stuck`, `report_rejected` | Hand the mission in, as at the order table. |
| `message`, `reply` | Discord, through the mission's group: its channel under Missions (`docs/npcd_discord.md` §3.6). Unchanged acts; the group is where the Drone talks to people. |
| `rest` | Wait for what the mission waits on (§5). |

The Drone needs no Discord tools of its own: its mission's group *is* its
Discord channel, a line it says there is posted there, and a person's answer
there is said to it (the carrier) and wakes it.

## 4. A mission's work is a task

**A routine names its task's role.** A routine of the world's missions gains
`task: <role>` in place of granting the task acts by hand. A mission made from
such a routine:

1. **starts its task as it is taken**: the engine calls `repo_task_start` with the
   routine's role, the mission's brief as the prompt — word for word, never
   rewritten by the Drone — a name from the mission's title, and `effort:
   balanced`, the least zend offers. Every task npcd starts, research too, is
   kept short: it shares the cluster with what the house runs there — an
   ingest, a person's own conversation — and the routines' briefs ask for the
   least reading and the narrowest build or test that answers. The Drone is
   woken with its mission in hand and its task already running;
2. **rests on it** (`Rest::OnItsTask`): the Drone takes no turn while the task
   runs and asks nothing;
3. **is woken by what the task needs**: a question it asks, a failure, a long
   silence (§5);
4. **is reported when the task is done**, by the engine: `report_done` with the
   task's answer as the report, word for word. A Drone does not summarise a
   worker's findings for Zen.

**The Drone directs.** Woken by a question from its task, it decides who
answers:

- **a fact** — what something is, how something works, what the code or the web
  says — is a `research` task's, and most questions are this. Its answer is
  given back with `task_reply`;
- **a choice only a person can make** — what they want, whether to spend, a
  critical step — is asked on the mission's group, and the Drone rests until a
  person answers there;
- **anything else** — a choice between ways of doing it — is the coder's own:
  `task_reply` tells it to decide and say what it chose.

A mission holds its own task and any number of research tasks the Drone
started for it. All of them are tended (polled, their news posted to the
carrier) while the mission is carried; only the mission's own task signs its
step off.

The world's routines (`<mind>/missions/moon.yaml`):

| Routine | Task role | For |
|---|---|---|
| `research` | `researcher` | A question that takes more than one call to answer: several sources, reading pages, weighing them. |
| `coding-task` | `coder` | A change in one of the house's repositories. |
| `guide-upkeep` | `guide-keeper` | Keeping the guides true to how things work. |
| `journal-upkeep` | `journal-keeper` | Keeping the journals tidy: merging, linking, retiring what is stale. |

## 5. Waiting, with a deadline

A Drone never waits for ever. Each thing a mission waits on has a deadline, and
the deadline passing is an event that wakes the Drone with what to do next:

| Waiting on | Deadline | Woken with |
|---|---|---|
| its coder task | 60 min without news | look how it stands; nudge it once, or report the mission stuck |
| its researcher task, or a research task it started | 20 min without news | the same |
| a person, on the mission's group | 30 min | ask once more, saying what waits on the answer |
| a person, asked again | 30 min more | report the mission stuck, with the question still open |

Any news restarts the clock. A deadline is part of the mission's state, written
with the world's records, so a restart does not forget it.

## 6. Zen

Zen posts missions and wakes on their reports:

- one call that answers the question — the weather, the time, a sum, one search
  for one fact, a reading from a terminal — Zen makes itself, on the same turn;
- anything more — several sources, reading pages, a judgement across them — is a
  `research` mission (`order_post` with `job: research` and the question); code
  is `coding-task`;
- a report on the order table tells its poster (`Missions::take_notices`), which
  wakes Zen; it tells whoever asked, on the conversation they asked on.

Zen starts no task itself and holds none.

## 7. Roles carry their scope

A task's role (`WorkerKind`, `zend/src/mcp/roles.rs`) decides its system prompt
and what it may change. It also decides **where**:

| Role | May change | Lands |
|---|---|---|
| `researcher` | nothing | an answer |
| `reviewer` | nothing | findings |
| `coder` | the code repositories | commits |
| `guide-keeper` | the guides only: `battle-mind` under `layers/guides/` | commits |
| `journal-keeper` | no file: the journal tools only (`journal_edit`, `journal_link`, `journal_forget`) | journal edits through the store |

- The scope is enforced in zend, on the tools that change things: a write
  outside a task's scope is refused there. A stencil only bounds what npcd asks
  for; the worker is the one with write tools. The role today picks the
  worker's prompt section (`zend/src/mcp/roles.rs`) and whether its operations
  tools may change anything (`ops_tools::Acting::may_change`); the file and git
  tools take the scope from the worker's tool context (`zend_tools::ToolContext`,
  beside its `branches_only` push limit), built for its round in
  `session::inference_stream`.
- A guide keeper needs `battle-mind` in zend's workspace, where its tasks read
  and write; a repository a task cannot open is one no role can scope it to.
- A journal keeper writes nothing as a file. zend writes the journals itself and
  the store syncs with origin on its own; a task editing the repository's files
  would race that writer.
- npcd asks for a role only through a routine (`task:`), so the grammar offers no
  role a caller should not have.

## 8. What npcd no longer does

npcd keeps the acts that are one call to something real — the web, the weather,
the reckoning, the notebook, the guides and journals read, the house's and the
machines' terminals. It loses those that make it a programmer:

- the cluster's job acts — `cluster_job_start`, `cluster_job_stop`,
  `cluster_job_read`: a build or a test is part of a coder task;
- `mission_write`: a template is a `coder` task on the world's mission library.

## 9. Ten Drones

Seven Drones join Wick, Jitter and Umbra: **Nib, Tock, Skerrit, Lumen, Quill,
Thimble** and **Burr**, `moon-drone`s made in the hall. At rest they cost
nothing; at work, the table's hands go from three to ten, and research no longer
waits behind code.

## 10. Order of work

1. The map and its placement: one hall; a body standing nowhere placed at its
   building's arrival (tested); lore and personality.
2. The work terminal: the part, its acts offered at it, report acts there.
3. Tasks from routines: `task:` on a routine; the engine starts the task as the
   mission is taken, and reports it with the task's answer when it is done.
4. `research`: a Drone's research tasks on its mission, tended with the mission's
   own.
5. Deadlines: the mission's wait, its clock, and the events that wake.
6. Zen: `research` and `coding-task` as its way to anything beyond one call;
   personality and guides.
7. zend: the keeper roles and their scopes, enforced.
8. Stripping: the job acts and `mission_write`.
9. The seven Drones, then the scenarios again.
