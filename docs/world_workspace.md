# The workspace: programs a character writes, runs and is woken by

Status: **design, not built.** John's, 1 January 2027, for a Keeper that plays a tower
(`keeper_in_the_game.md`). With the perception view (`perception_view.md`) it is **all there is between a
character and the game**: it sees by the one and acts by the other. No act of the game has a tool of its own.

A model thinks for seconds and a fight turns in less. So a character does not steer its body move by move.
It starts **programs** that do, waits, and is woken when one of them ends or needs it. When none does quite
what it wants, it writes one.

**It is made to look like what a coding assistant has:** a tree of Python files, tools to read and edit
them, a tool that runs a command in front or in the background, and the program's output as what comes back.
Models are trained on that more than on anything else.

npcd knows nothing of what the programs do. It knows that a world may offer **files** and **jobs**.

## 1. What is decided

| Question | Decision |
|---|---|
| What a script is | A program: a Python file, run with arguments, that prints and ends |
| What the character reads of it | What it printed. Nothing else |
| How behaviour is made | Several programs at once in the background, each doing one thing, their arguments saying how |
| When the character is called | When a program **ends** or **panics**. It waits in between, with a program that waits |
| Who settles a quarrel over the body | The programs say how much they matter, the game keeps order (§5) |
| How programs are started and stopped | Tools. The command line is for the program and its arguments alone (§3) |
| Where its own programs are | In its tower's folder, which it alone writes |
| `std` | Ours. We improve it over time from what we see the bots do. No bot writes it |
| How the tools are shown | All of them, in full, in the system prompt. Not chosen by provenance (§3.1) |
| What touches the game | Programs, and nothing else. The files are for finding, reading and writing them |
| What npcd knows | Files and jobs, as addresses of a world. No game, no Python, no body (§6) |
| Against abuse | A limit on everything a character can make more of, kept where it is spent (§7) |

## 2. The files

The folder is the package and the file is the module, so a path and an import say the same:

```
README.md                     how this works: read first
std/                          ours, read-only
  hold_ground.py  hunt.py  guard_tower.py  wait.py  …
towers/larder/                the character's own
  ambush.py
  tests/test_ambush.py
alliances/iron/               the alliance's, for its members
houses/luna/                  the House's, for its members
towers/kestrel/               another tower's, if it has shared it
```

```python
from game import me, tower, world, body, Panic, FIGHT
from std.moving import come_home
from alliances.iron.gates import hold_gate
```

- **Paths are always from the top,** in a command, in a tool and in an import. There is no working folder to
  be wrong about.
- **An import says whose code it is.** That matters, for a program runs with the rights of whoever runs it and
  may rob them (battle-cities `docs/project/scripting.md`, Permission).
- **One name is one thing.** What an import brings cannot be given a new value, and no file may be named as a
  package of the game's or of Python's. So nothing shared can quietly take the place of something else.
- **Each save is a version,** with who made it and when. Any version can be read and brought back.
- **A save is checked at once.** A file that does not parse, or that names what does not exist, is kept, and the
  answer gives the line and what was meant. It cannot be run until it is right.
- **A program that is running keeps the files it began with.** An edit is for the next start.
- **A tower's folder is private** until its owner shares it. An alliance's and a House's are their members'.

### 2.1 `std` is a repository of its own

`std`, its README and its checks are kept in a git repository, `battle-scripts`, and **two readers follow its
`main`**:

| Reader | Takes it | For |
|---|---|---|
| **The world** | Looks every 15 seconds, and reads the new files without a restart | What runs |
| **npcd** | As it follows the mind's repository, into a layer `programs` of its own substrate, each file sealed once for all characters of that world | What is read: provenance brings a program, or the part of it that bears on the moment, into the prompt |

- **We change a program, and every character has it within a minute,** with no build and no restart of either.
- **It is not Zen's own file collection that is read.** Zen and npcd keep a substrate each, and a character
  attends to npcd's. It is the same way of taking files in. Zen can follow the repository too, to work on it.
- **Only what passes its checks is pushed.** The checks are played in the pretend game first. The world checks
  again as it reads: when any file of a commit breaks a rule, the whole commit is left, the one before goes on,
  and the log says why.
- **A program that runs keeps the files it began with,** and a job says which commit it started from.
- **The world's commit is the true one.** The two readers may differ for some seconds. `file_read` asks the
  world, so an edit is never made on what only npcd has.
- **A build of the game carries a commit of it** and starts from that when the repository cannot be reached.
- **Who can push there can change what every character does.** So the repository is private, only we push, and its
  programs have no more rights in the game than anybody's.
- **npcd is told by the world's file** which repository its programs are in, and knows no more than that there are
  documents for a layer.

### 2.2 Its own programs are read through the view's cache

What a character writes itself, and what its alliance or House shares, is not in that repository and **not in the
substrate**. The world keeps the files (§6.1), and the prompt has them as it has the map: a slot `programs` of
the perception view (`perception_view.md` §2 and §7), filled by the same call before a decision.

- **A spot is a file, under its own knot:** its path, the first line of what it says it is for, and its version.
  The branch is the text. Whether it runs or how it last ended stands in `now`, which is read again anyway: a
  knot is sealed with its branch, so what changes in it has the whole spot sealed again.
- **Kept by its hash,** in VRAM for as long as a character refers to it, and never on disk. An edit seals that
  one file again and no other. Two characters with the same alliance's file share one.
- **Eight spots, of 1,024 tokens each.** In them stand the files it has open: those it last read, wrote or ran,
  the newest first. A longer file shows its beginning, and says how to read the rest. The others are one line
  each in the list, and `file_read` opens one.
- **So it sees what it has written, as it stands now,** and not an old copy of it in the conversation. An answer
  to `file_write` and `file_edit` is a line and never the file again.

| Whose program | Kept | Read through |
|---|---|---|
| `std`, the same for all and seldom changed | In the repository and npcd's substrate | The layer `programs`, by provenance |
| A tower's, an alliance's, a House's | In the game | The view's slot, by hash, in VRAM alone |

## 3. The tools

| Tool | Does |
|---|---|
| `run(command, background)` | Starts a program. In front it answers when the program ends, with what it printed, or after two minutes that it goes on in the background (§6.2). In the background it answers at once with the job's name |
| `stop(job)` | Ends one. Its `finally` has three seconds |
| `output(job, lines)` | More of what a job printed, whether it runs or has ended |
| `file_list(path?)`, `file_grep(pattern, prefix?)`, `file_search(query, prefix?)` | Finding: what is there, where a text stands, and what is about a thing in words of one's own |
| `file_read(path, lines?)` | A file, 200 lines at the most, or those that `lines` names: `84`, or `120-180` |
| `file_write(path, content)`, `file_edit(path, old, text, all?)`, `file_delete(path)` | Writing. The answer to a save names each fault of the file by its line, or says that none was found |
| `journal_grep(pattern)` | Finds a text in what stands behind the lines of its journal: the entry and the line of each place, the first twenty of them |
| `journal_read(entry, offset?)` | What stands behind one entry, 200 lines at the most, from the line `offset` on |
| `mission_add(name, why, steps)` | Sets itself a mission (§6.3) |
| `mission_step(step, mission?)` | Ticks a step of one off |
| `mission_change(mission?, name?, why?, steps?)` | Says one anew. What is left out stays, and a step that keeps its words stays done |
| `mission_done(found, mission?)`, `mission_cancel(why, mission?)` | Ends one, as done or given up |

The file tools keep the names Zen's tools have for what both have (`path`, `lines`, `pattern`, `prefix`,
`query`, `content`, `old`, `text`), as it is the same model and they are tuned on it. Zen's name a repository and
a part of a file besides, and there is none here. npcd's story desk has tools of some of these names: a character
of such a world is offered these in their place, and nobody is offered both.

What a file holds may be 8,192 tokens in one call, where any other argument of an act is closed at 1,024. The
tool asks for 500 lines at the most, so that the value is not closed in the middle of a program.

```
run("std/hunt.py --level 6 --near '#4kz91' --home-at 40%", background=true)
```

- **The command is a program's path and its arguments,** or a line of code: `python -c "print(tower.stores)"`.
  Not every act deserves a file, and nor does a question nobody foresaw. `python` before a path is let pass. `pytest <path>` runs
  tests (§4.4). Everything else, a pipe, a `;`, `ls`, is refused in one line that names the tool for it.
- **A program describes itself.** `--help` prints what it is for and its arguments, and a wrong argument ends it
  with the usage, as `argparse` does.
- **Why tools and not a terminal.** A tool's fields can be held to what is true: `stop` is offered only the names
  of jobs that run. A terminal would have us imitate `ps`, `tail` and `kill`, or refuse them one at a time.
- **What can be done is found as in any codebase.** The README lists the main programs, `--help` tells of each,
  `file_grep` and `file_search` go through `std`, and provenance brings in the guide or the example that bears on
  the moment. The mind's pages of the game's acts already show them as calls in Python.
- **A turn makes up to six calls,** in their order, and reads all their answers together. So a change of plan is one
  turn: what is no longer wanted is stopped, what is wanted is started, and last comes the program to wait with.
  Only the last call is waited for. A `run` in front with calls behind it is started in the background, and its
  answer says so.
- **They are all the acts it has.** Nothing of npcd's rooms, channels and devices is offered: whoever is spoken to
  there is not in the game. It speaks to others by a program (`std/tell.py NAME "words"`). Beside the tools it has
  the acts of its own self, which npcd keeps and the world is not asked about: `journal_note`, `journal_grep` and
  `journal_read` (`keeper_in_the_game.md` §6), and `reflect`, while a dream may follow it. Somebody who opens
  a conversation with it through npcd is still answered there, in that conversation's own turns.
- **No clock calls it while a program runs,** one that only waits among them: what it does is being done, and an end
  calls it. With nothing running, a character that acted in its last turn goes on fifteen seconds after that turn
  ended, and one that did nothing when it was called so is called again after a minute and a half. None is called
  while it is in a turn.
- **A turn that fails is tried again after a wait,** which is longer each time it fails alike. Somebody who speaks to
  the character cuts one of these waits short.
- **There is no order table.** So a character of such a world is never at rest for want of a mission, and does not
  read that nothing has been asked of it. When all has been quiet it is called with its personality's `idle`
  thought, or, when it has none, to look at how things stand and go on.
- **Its missions are the world's.** There is one list of them, several at a time, which the world keeps and shows in
  its view (`keeper_in_the_game.md` §5). The character's tools and the world's programs change the same ones, and
  npcd keeps none for such a character.
  - All five tools can be called in each of its turns: whether there is a mission, and which steps it has, is the
    world's to know, and its refusal says it. In its conversations through npcd it has none of them.
  - Its owner gives it one by `POST /v1/npc/:nid/mission`. npcd asks the world to keep it, named by the first
    sentence of what is asked, with the steps the lodger wrote and no other. With `start` it stands before the
    others and the character is roused and told of it. What the world refuses is answered 409 in the world's
    words. npcd's routes that read, step or cancel a mission answer 409 too: that is done in the world.
  - When one ends, by whichever way, the world says so with its view (`ended`), and the character is asked for a
    `journal_note` of it. npcd writes no line of its own about it.
- **What it looks up in its journal is not journaled again.** The row of such a call has the first line of its answer
  alone, or each search would find the ones before it. Once a day's entries fold into one (`journal.md` §5.2), what
  stands behind that one is its summary, and the turns themselves are gone.
- **npcd's own building is silent there.** What its rooms and its tower do of themselves in the other worlds
  would only fill the turns of a character that plays another program's.
- **What runs is always in view.** The perception area has a line a job: its name, how long it has run, its last
  line, whether it waits for the body. Nobody has to ask. npcd writes it itself, from the list it keeps (§6.2): a
  view slot (`perception_view.md` §2) whose `from` is `http://local/workspace/jobs/list` is never asked of the
  world. The minutes are whole ones, and from ten on tens of them, so that the slot is seldom sealed anew while
  the same programs run. What runs stands first, then the newest four of what has ended, without the rests that are
  over: what came of the others was told when they ended, and a list of twenty is read again at every turn. A list
  longer than its slot is cut from its end, with "and N more".

### 3.1 In the prompt whole, and always

The tools are few and do not change. So they are not chosen by provenance: **every one stands in the system
prompt, each turn, with all that is to be said of it** — what it is for, its fields, when to use it and when
not, and an example of a call and of its answer.

- **The same for every character of such a world,** the few tools of its own self with them: its journal, its
  memory, its speech. So that part of the prompt is sealed once and read by all. Of its tokens `journal_grep`
  takes 104 and `journal_read` 126.
- **No tool competes for room.** A tool cannot be missed because something else ranked above it, and none has to
  be looked for.
- **The world's own guide stands below them:** the README, with the main programs and the functions of `game`, a
  line each. The world writes it and npcd fills it in as it fills in a view (`perception_view.md` §6), so it is
  kept by its hash and read again only when we change it. What is longer than a line is for `--help`, the files
  and provenance.

Provenance goes on choosing what there is much of: guides, skills, lore, memories and examples.

## 4. The programs

### 4.1 One evening

```
run("std/hold_ground.py", background=true)
run("std/guard_tower.py --panic-below 50%", background=true)
run("std/hunt.py --level 6 --near '#4kz91' --home-at 40%", background=true)
run("std/wait.py")
```

Minutes later the last of them answers:

```
std/hunt.py PANIC after 4m12s
  killed 9 zenlings, pack 80% full
  Kestrel and 3 others came from the north, 25 tiles, coming nearer
still running: std/hold_ground.py (has the body), std/guard_tower.py
```

The character thinks, starts something else, and waits again.

### 4.2 How a program ends

| It | By | The character reads |
|---|---|---|
| is done | coming to its end | `done after 12m`, and its last lines |
| **panics** | `raise Panic("Kestrel came …")`: something has changed that it is not made to decide | `PANIC after 4m12s`, the reason, its last lines |
| breaks | any other error | `ERROR`, the usual traceback, its last lines |
| is stopped | `stop`, or its time being up | `stopped` |

- **Quiet while it runs.** What a background program prints is kept and not told, until it ends or somebody asks.
- **The last lines only.** The rest is in `output`. A long print can therefore not fill a prompt.
- **What to panic about is an argument.** A program that panics at every drone has its character steering by hand
  again. So each says what makes it panic, and has sensible defaults.

### 4.3 Waiting

`std/wait.py` is a program like the others, run in front. It ends when any background job ends.

```
run("std/wait.py")                         until something ends
run("std/wait.py --most 10m")              or ten minutes have gone
run("std/wait.py --for 'tower shield below 50%'")
```

- **Jobs should call, not waits.** What needs the character is mostly a job that ends. `--for` is for the rest.
- **It refuses to wait for nothing.** With no other job running and nothing named, it says so at once.
- **Somebody speaking ends it too,** as does an event the game calls pressing. npcd then closes the call with
  what came. The background jobs go on.

### 4.4 Tests

`pytest towers/larder/tests` plays a program against the **pretend game** that our own 282 checks use, and never
against the real one. It lets a character try a change before its body does.

## 5. Who has the body

Programs that run at once want the same legs. A program asks for what it needs and says how much it matters:

```python
with body.control("legs", at=FIGHT):
    me.step_back(from_=enemy)
```

| Level | For |
|---|---|
| `IDLE` | Standing somewhere sensible. What is there when nothing else is |
| `TASK` | Gathering, hunting, carrying |
| `FIGHT` | A fight that has begun |
| `SURVIVE` | Getting away |

- **The highest has it.** One that is outranked is **paused** in its next act, and goes on when the body is free
  again. It is told that it was, and where the body now stands, so that it can look anew.
- **Equals take turns by who came first.** The second waits until the first lets go.
- **Legs and hands are two things.** One program can walk backwards while another shoots.
- **The game keeps order, and no program can go round it.** An act on a body without its control is refused.
  Levels are the program's to choose: they all belong to one owner, who gains nothing by lying to itself.
- **A body that dies ends what held it,** each with a panic that says so.

**This closes the gap in which the model thinks.** When `hunt.py` panics, the character needs seconds to answer.
`hold_ground.py` has run at `IDLE` all along, and has the body that same instant. So a character always keeps
one such program under the others, and the perception area says when it does not.

## 6. The abstraction

Three layers, and each knows only the next:

| Layer | Knows | Does not know |
|---|---|---|
| **npcd** | Files, versions, jobs, how a job ended, what it printed | Python, the game, bodies, levels, what a path means |
| **The world's workspace** | Whose files they are, what may be read and written, how a program is run | npcd, prompts, models |
| **The game** | Bodies, control, sight, panics' reasons | Who wrote a program, or that a model did |

A world that has one says so in its file, beside the address it is attached by:

```yaml
attached: http://127.0.0.1:9700
workspace: true
```

Its characters have these tools, and of npcd's own acts those that are no body's: speech, messages, the journal
and memory. What works the rooms of npcd's own worlds they have not. A character of a world that says nothing is
offered none of these tools. The next world may run another language on another machine, and npcd does not change.

**Every call is a `POST` of JSON** to a path under that address, and `for` is the character's id, in digits, as a
string. The answer is JSON with status 200. A refusal is one too: `{"refused": "one line for the character"}`.
Any other status, or no answer, means that the world is away: the character is told that nothing was done.

### 6.1 Files

| Address | In | Out |
|---|---|---|
| `/workspace/files/list` | `for`, `path` | `entries`: each `path`, `size?`, `writable`, `about?`; a folder's path ends in `/` |
| `/workspace/files/read` | `for`, `path`, `from`, `lines`, `version?` | `text`, `version`, `lines`: how many the file has |
| `/workspace/files/grep` | `for`, `path`, `pattern`, `most` | `lines`: each `path`, `line`, `text`; `more?`: how many were left out |
| `/workspace/files/search` | `for`, `path`, `words`, `most` | `files`: each `path`, `about`; `more?` |
| `/workspace/files/write` | `for`, `path`, `text`, `version?` | `version`, `faults`: each `line?`, `text` |
| `/workspace/files/edit` | `for`, `path`, `old`, `new`, `all` | `version`, `faults` |
| `/workspace/files/delete` | `for`, `path` | `version` |

Lines count from 1. A `version` is a string that only the world reads.

- **They are files in name only.** The world keeps them as it likes. A path is looked up in a table and never
  handed to a disk, so there is no path that leads out.
- **Whoever asks is named by npcd, and the rights are the world's.** npcd sends the character it runs, which no
  model can write, and judges nothing itself.
- **An edit is one act** in the world: the old text must be there exactly once, or `all` be said. `version` lets
  a writer say what it last read, and is refused when somebody has written since. npcd sends it with a write, for
  a file that the character has read or saved since npcd began, and keeps it nowhere else. An edit needs none: it
  names the words it replaces.

### 6.2 Jobs

| Address | In | Out |
|---|---|---|
| `/workspace/jobs/start` | `for`, `command` | `job`: its name; `waits?`: true for one that does nothing but wait |
| `/workspace/jobs/wait` | `for`, `jobs`: names, `most_s` | `ended`: those that have, at once when one had already, none when the time is up |
| `/workspace/jobs/output` | `for`, `job`, `from?`, `lines` | `lines`, `from`, `total`; without `from` the last ones |
| `/workspace/jobs/stop` | `for`, `job` | how it ended |
| `/workspace/jobs/list` | `for` | `jobs`: each `job`, `command`, `since_ms` (Unix), `state`, `last?` |

How one ended is `job`, `how` (`done`, `panic`, `error`, `stopped`), `after_s`, `reason?`, `lines`: its last, and
`pressing?`. A `state` is `running`, `paused` or one of the four.

- **One waiting call a character,** naming every job of its that runs, and none while it thinks. What ended
  meanwhile is told in the turn that begins, or has it called. Those that end within two seconds are told as one.
- **A call in front that is cut short** (§4.3) is answered with what came, and its program goes on in the
  background, one that only `waits` being stopped. Any other job's end answers it too.
- **A program in front is waited for two minutes.** One that has not ended by then goes on in the background, and
  the answer names it and says so; its end calls the character. One that `waits` is waited for as long as it runs.
- **An end is told once.** What the program it waited with has printed of another job's end, a line that begins
  with the job's name or its command and then says how it ended (`std/hunt.py PANIC after 4m12s`), is not told
  again, neither in the same answer nor as a wake when the world says it later.

- **How hard it thinks is said by what woke it,** the weightiest of it:

  | What woke it | It thinks |
  |---|---|
  | A rest that is over, and nothing else: it was stopped, or ended with nothing the matter | not at all |
  | The same, with a line more on how things stand; another program that came to its end, something that happened, or nothing new | a little |
  | `panic`, `error` or `pressing`; a rest that ended by saying what was the matter; somebody who speaks or writes to it; a task that is due; news that press | well |
  | A line with one of the world's `quick` words | a little, as it cannot wait |

  A rest is a program that `waits`. What was the matter stands before the line that begins with `still running:`,
  and a line with one of the world's `off` words says that nothing was. The world's file has the words beside
  `workspace: true`, and need not have any. Beside them stands the command npcd begins a character's rest with (§7);
  with none it is the one the character last rested by:

  ```yaml
  rest: "std/wait.py --most 2h"
  thinking:
    quick: ["FIRE:"]            # a line that holds one cannot wait for a long thought
    off: ["the time is up"]     # a line that holds one says that nothing was the matter
  ```

- **A turn ends with a line that asks for a short thought,** the decision first and nothing of what was read said
  again: a sentence or three where it thinks a little, a paragraph where it thinks well. The system prompt asks for
  the same, 30,000 tokens before. Of what eight such characters decoded on 2 January 2027 two thirds was thinking,
  and much of that an account of what had just been read. A thought that runs on all the same is closed at the
  next clause after 384 tokens, or after 768.
- **A job in front is a job as any other** that npcd waits for, in calls of a minute at the most. So it outlives
  a restart of either side: npcd asks `list` when it comes back, and waits again. The character is called once,
  since the answer it waited for was lost.
- **The jobs are the world's,** and go on while the character rests, talks or is moved to another machine.
- **Its output is somebody's words.** A name or a letter in it may have been written by another player to
  mislead. It comes back as a tool's answer and is never read as an instruction, and the game puts quotes round
  what people wrote.

### 6.3 Missions

What the mission tools ask. The world keeps the missions and shows them in a slot of its view (§3), and its
programs change the same ones.

| Address | Gets, beside `for` | Gives |
|---|---|---|
| `/workspace/missions/add` | `name`, `why`, `steps`, `first?`: whether it stands before the others, which it does when nobody says | `said`: how it stands then, in a line |
| `/workspace/missions/step` | `step`, `mission?`: its name, and without one the first is meant | `said` |
| `/workspace/missions/change` | `mission?`, `name?`, `why?`, `steps?`: what is left out stays | `said` |
| `/workspace/missions/done` | `found`, `mission?` | `said` |
| `/workspace/missions/cancel` | `why`, `mission?` | `said` |

What the world does not take is answered `{"refused": "a line for the character"}`, as everywhere (§6).

### 6.4 Where it is in the game

The engine, its libraries, `danger`, events and the limits are built, and ran for 128 towers on the last night
of 2026 (battle-cities `docs/project/scripting.md`).
What changes there:

| Today | Becomes |
|---|---|
| Functions in a library, called `mine.gather_ore()` | Files and packages, and `import` |
| Code sent as text | A file, started with arguments |
| A new run on a body ends the old one | Control by level, and pausing (§5) |
| 3 runs to a tower | 8 |
| The acts (`go`, `build`, `make`, `trade` …), called one at a time from outside or from a script | Functions of `game`, called from programs alone |
| No missions of a tower's own | `game.missions`: `add`, `find`, and a mission's `done`, `note`, `finish`, `drop` (`keeper_in_the_game.md` §5) |
| No way to move the view | `game.view`: `follow(me)`, `follow(tower)`, `look_at(place)` (`perception_view.md` §5) |
| `print` is news that waits for the next turn | Output, kept by the job |
| `Danger` ends a call in the program | The same, and `Panic` ends the program |
| No imports | Imports from the tree, `game`, and the modules that are safe today |

Our own scripts are turned over by a tool, and the 282 checks say whether they still do what they did.

## 7. Limits

Anybody may have such a character, and players may write programs themselves. So nothing a program or a model can
make more of is without an end. Each limit is kept **where the cost falls**: the game never trusts npcd to have
held anybody back.

**What holds already** in the game: time and memory for a step, two seconds of processor a minute for a program
and twelve for an account, calls a minute, the tick's share of 8 ms, turns between accounts, and a thread that is
the game's own. No program has a network, a disk, a clock of the machine or `eval`. A sleeping program costs
memory alone.

**What is new needs its own.** The numbers are to begin with, and stand in the world's `limits.yaml`:

| What could be flooded | Limit | Past it |
|---|---|---|
| Jobs at once | 8 a tower, 24 an account | refused, naming those that run |
| A program that starts programs | It cannot. Only the owner starts one | no such call |
| Starts | 20 a minute for a tower, 60 an account | refused, with the seconds to wait |
| Output | 400 signs a line, 200 lines a job kept, 40 lines told | the oldest go, and it says how many |
| Files | 200 files, 64 KB each, 2 MB in all for a folder | refused |
| Saves | 30 a minute for a folder, 500 versions kept | refused. The oldest version that is not the newest goes |
| Missions | 8 open, 12 steps each, 30 changes a minute | refused, naming those open |
| Searching, by text or in words | 20 a minute, patterns without backtracking, 100 lines | the rest is counted, not given |
| Tests | 1 at a time for an account, in its own share of processor time, 30 s | ended |
| Waiting calls | 1 a character, 60 s each, and it holds no thread | the older one is closed |
| Code read before it runs | counted in the account's processor time, as today | not read until the minute is over |
| All of it together | The workspace has its own share of the server. Players' files, tests and searches never run on the tick | they wait |

**A crash is no reason to wait.** A program that broke may be started again at once, as often as its owner likes: a
crash costs the server no more than any other end, and whoever mends a program has to be able to try it. What it
costs to start and to run is counted as for every program, and that is enough.

**The model is the dearest thing to flood,** since a second of it costs more than an hour of a program, and it is
shared with everybody. npcd keeps this one, for it is npcd's to spend:

| What could wake it too often | Limit |
|---|---|
| Programs that break, and panics | Those within 2 s are told as one. More than 6 in 5 minutes, and the next waits for the next wake, at least a minute later, unless the game calls it pressing |
| People who talk to it, or write | One person can call it at once 3 times in 5 minutes, and all together 12. What they say past that is gathered for the next wake, which comes at the latest when one of them may call again |
| A character that runs in circles | The second time running that a program breaks it is told that the next one will not wake it, and the third does not. A file changed, or one good end, and it does again. One it waited for is told after a minute |
| A call that is refused | The second refusal of the same call, word for word, says that it is one. After the third, or twelve refusals in a row of whatever calls, there is no turn until something reaches the character, a job ends, or a minute is over, then two, up to ten |
| A character that is done and does not rest | A turn with no call, or whose last call is a `journal_note` with no other answer to be read, ends in a rest that npcd begins in front, unless something waits for it or the note was asked for. It reads that it rested and what ended it. With no command for a rest, or when that does not start, it is left alone for ten minutes |
| The same note again | A note that says nearly what one of its last three said is not written, and the answer says so. Turns in a row that did nothing but write one note again are read as their first; nothing stored is deleted |
| The same file again | Lines that stand in what the character still reads, unchanged, are not given again: the answer is one line that says so, and that a program is used by `run` and not by reading it. npcd looks in the conversation itself, so lines that have changed or have left it are given |
| The same turn again | The same calls word for word, with the same answers but for how long each took, three times in a row with nothing new read: it is put to rest. Three turns in a row that only called for lines it had count as the same, whichever lines. Such turns are read once (`keeper_in_the_game.md` §6) |
| All characters together | They share what the card has free, behind the people who talk to Zen |

So neither a crowd of players nor a program that panics without end can make the model think faster than that, and
the body goes on with what runs beneath.

Each note or turn made again stands in the log as `looped: <call>` with how many times, and once a minute how many
turns a character took (`turns taken`).

**What is cut off is said,** to the character in the answer, and in the log with the account's id, so that an
attack is seen and not only borne.

## 8. What could be wrong

| Risk | What shows it |
|---|---|
| The model writes poor programs and spends the evening on them | How many of its own programs still run a day later, and do better than `std`'s |
| It writes while it should act | Turns spent on files with an enemy in view. The guides say: start and stop in danger, write at home |
| Programs that never panic, and a character that never hears | Deaths with no panic before them |
| A paused program goes on with what is no longer true | Checks in the pretend game that pause at each act |
| The tools and the guide take too much of the prompt | Their tokens, measured before the ranges are set |
| What a character reads of a program is older than what runs | The commit each side is on, both in the log |
| The engine's interpreter cannot give imports their meaning cheaply | The first step of §9 |

## 9. In what order

1. Game: packages and imports, and our scripts turned over, the 282 checks passing.
2. Game: control of the body by level, pausing, `Panic`, eight jobs, the limits of §7.
3. Game: files and jobs as addresses, arguments, output, tests for a player.
4. npcd: files and jobs of an attached world, the tools whole in the prompt, the world's guide, the jobs in view, the note
   after long thinking (`keeper_in_the_game.md` §6), and its own limits. Tested against a
   small world that a test owns.
5. `std` in its own repository (§2.1), followed by the game and by npcd. In it `hold_ground`, `guard_tower`, `hunt`, `gather`, `come_home`, `wait`, each with `--help` and checks. The
   `README.md`, and the mind's pages.
6. Larder, on a test server, with `std` alone. Then with its own folder.
7. Before anybody but us may write programs: the hostile tests again, with files, jobs and wakes in them.

## 10. Mine, and for John to overrule

- A paused program goes on by itself when the body is free.
- A tower's folder is private until it is shared.
- Every number in §7.
