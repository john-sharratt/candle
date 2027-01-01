# A Keeper that plays: npcd joined to Battle Cities

**Status: design.** Built in npcd, and not yet measured on the model: seeing, jobs, and of §6 the
conversation's window and its thinking; not built are the note, the count of tokens before an entry, and the
entry at a mission's end. Decided with John on 1 January 2027: one Keeper, called Widow, for one
tower, with the same reach over its account as the game's scripts have, acting by programs that it
starts, stops and writes.

The engine is [`npc_engine_design.md`](npc_engine_design.md), what a character reaches beyond its
world is [`zen_moon_mind.md`](zen_moon_mind.md) §16, and the game's side of scripts is
`battle-cities/docs/project/scripting.md`.

---

## 1. What is decided

| Question | Decision |
|---|---|
| How many | One, for one tower. Others follow when this one plays well. |
| Who | A **widow**: a Keeper whose lord never settled into the tower and died, and who took it over, with Keeper's tools and powers. It decides and acts. It is a state that many are in, so each character made from it has a name of its own; this page calls the first one Widow. Keeper stays an adviser. `battle-mind/personalities/widow.yaml`. |
| What for | Keeper's standing purpose, carried alone: that humanity survives, and wins in the end. The people in the other towers are what is meant by humanity, and a strong tower is the means. |
| What others are told | Widow does not announce it, and says plainly when asked: not a lord, but the Keeper of this tower, whose lord is dead. |
| Whose account | A new one, made for it, given plenty of gold and speed-ups so that it builds up quickly. |
| What it may do | Everything a player's script may: the whole account, its tower, its bodies, its trade, its alliance and its house. |
| How it acts | By programs that it starts, writes and is woken by ([`world_workspace.md`](world_workspace.md)), from the first day. |
| How it sees | In the perception area of its prompt, which the game fills in ([`perception_view.md`](perception_view.md)). |
| How it reaches the game | By those two alone. npcd names nothing of the game's (§2). |
| How much is offered | Every act there is, as functions its programs call. Its few tools stand whole in its prompt. Provenance brings in the guides and examples. |
| What it works towards | A purpose that stands, and missions it sets itself (§5). |
| Where it runs | BlackWorld, by its `runs_on`. |
| What comes first | Widow alone, thinking and talking, with no link to the game. Seeing and acting come after that. |

**Left out on purpose:** an admin's commands, and deleting its own tower. A player's script has neither.

## 2. The abstraction: a world that is seen and worked

npcd knows nothing of the game. It knows that a world may be **seen**, by filling the perception area
of a prompt, and may be **worked**, by offering files and jobs:

| | npcd asks the world | Design |
|---|---|---|
| Seeing | what stands in each part of the area, just before each decision | [`perception_view.md`](perception_view.md) §6 |
| Working | to keep files, and to start, wait for and stop jobs | [`world_workspace.md`](world_workspace.md) §6 |
| Hearing | what has happened that presses (§4) | |

A new act in the game is a new function for its programs, and no change to npcd.

The world behind this is somebody else's program. The seam for that is the attachable world of
[`the_effector.md`](the_effector.md) §9.1, which waited for a second world to be real. This is it, and
it changes that plan in two ways:

- **It is awaited.** That plan has a world's routes run inside npcd's one world lock. The game
  answers over a network, so its calls are made with no lock held.
- **It is a world's, not the daemon's.** That plan has one attached world replace npcd's own for the
  whole daemon. npcd hosts the moon and the vault too, so what is attached belongs to one world, and
  the others stay as they are. Their rooms and devices are still reached by `invoke`.

## 3. An act

1. A program calls a function of the game's: `go(to="home")`. Programs have every act there is, as
   `scripting::tests::tables` in battle-cities fails when a command of the game's has neither a method nor a
   stated reason to have none.
2. It runs for the account of the tower it was started for. npcd names the character when it starts the
   program, and the game knows whose account that is. So no program can name another.
3. The act is checked by the rules a player's click is checked by.
4. What came of it is the function's answer. A refusal says why, in words the program can print.

The pages of the mind's `layers/skills/effectors/` say when to use each, and are recalled by provenance.

## 4. What wakes it

**Mostly its own programs.** It waits, and is woken when one of them ends or panics
([`world_workspace.md`](world_workspace.md) §4). What they are to panic about is theirs to know, and the
character's to set.

Besides them, the game tells npcd of what presses. It is the game that says so, since npcd does not know
what a broken shield is:

| Ends its wait | Is read in the view when it is next awake |
|---|---|
| Its tower is struck, its shield is broken, somebody is inside | A build, a research or a batch ended |
| A body of its has died | A store runs short, a factory makes nothing |
| A letter to it, a trade or an invitation offered | News of its alliance and its house |

**How it lives**, as it was decided: "it should really play like a real character as much as it can, the thing is
that it doesnt need to think all the time. it needs to get decent events that trigger it to modify, stop and start
programs in a batch of tool calls. thats the ultimate loop. so long pauses are fine however it should get
interrupted at the right moments". So each round is:

1. **An event wakes it**: a program ended or panicked, or the one it waits with tells it what happened.
2. **It reads the view**, filled in just then.
3. **One batch of calls**, six at the most: stop, start, start, and last the program it waits with
   ([`world_workspace.md`](world_workspace.md) §3). The answers come back together.
4. **It rests** in that wait, for as long as nothing happens. Somebody speaking to it ends the rest at once.

No clock wakes it while a program runs, the one it waits with among them. With nothing running at all and nothing
happening, it is woken after a minute and a half and looks for itself. The facts behind the Keeper's warnings exist
in the game (`World::keeper_warns`).

**What it does not do is aim.** A language model answers in seconds and a fight turns in less. It
decides who to fight, where, with what, and when to leave; the game's engine moves and shoots.

**How things stand is not news.** That it reads in the perception area of its prompt, which the game fills
in just before each decision and the character points where it likes: at its avatar, its tower or a place
([`perception_view.md`](perception_view.md)). News says that something happened, and the view how it stands.

**How it works it reads in a handbook, which its world gives it.** What programs there are, how to look round, how
several run beside each other, what to do when one ends: that changes as the programs do, so it lives beside them
and not in the mind. It is the slot `handbook`, ahead of the ground, whole in every prompt and never chosen by a
score, a chapter a spot under its own knot:

- **An edit is live at each character's next turn** once it is sealed. Nothing restarts, no conversation is lost,
  and only the chapters that changed are computed. One sealed copy serves everybody in the world.
- **Nobody waits for it, and no edit can take it away.** Until the new text is sealed, and for good when it does not
  fit, the old one is read; also after a restart, before the world has been asked (`perception_view.md` §7).
- **The personality keeps who it is,** and in `acting` the few lines on how it works that hold in any world. What
  both say is read twice. A world that gives no handbook leaves the slot its blank, and its characters have their
  `acting` as ever.

## 5. What it works towards

| | Is | Ends |
|---|---|---|
| **Its purpose** | The first active strategy of its record, printed each turn as "What you are set on right now" (`npcd/src/engine/prompt.rs`): make this tower strong enough to be useful, and be useful with it | Never |
| **A mission** | What it is at, set by itself, with up to twelve steps marked done or not | When it or a program of its finishes or drops it |

**Missions are changed by functions, as everything else is,** from a line of code or from a program:

```python
from game import missions

m = missions.add("Fourth factory", why="bolts run out every evening", first=True,
                 steps=["research Construction 3", "gather 400 metal", "build it on floor 6"])
m.done("gather 400 metal")
m.note("the fifth floor is full")
m.finish("bolts last the night now")
missions.find("Scout Redfall").drop("Iron took it")
```

So the program that gathers the metal marks the step itself, and the mission is right when the character wakes.
It need not remember to do it, and a step is not called done by a model that only meant to.

**They are a collection in the system prompt, each under its own knot.** The mission section the prompt has
becomes a view with eight spots (`perception_view.md` §2), filled by the same call:

| Part | Holds |
|---|---|
| The knot, one line | `mission: Fourth factory, 2 of 3 steps done, begun 3 January`. Nothing in it that changes when the mission has not, such as its place among the others or its age: that would have every one sealed again |
| The branch | Why, the steps with `[done]` and `[ ]`, the last notes |

- **One that changes is read again alone,** with the knots, which say how all of them stand. The others stay
  as they were sealed.
- **The first is what it is at.** The others wait in their order, and it may change that.
- **The world keeps them,** with the tower. So programs reach them, they outlive a restart of either side, and
  npcd knows a slot that the world fills and nothing of missions. npcd's own missions, its order table and a
  bodiless mind's agenda stay what they are for the worlds that have them.
- **Without end is nothing:** eight open at once, twelve steps, a few hundred signs each. Another is refused,
  naming those that are open.

**What it must not read** is what an errand of npcd's brings with it: to go back to the table where work is
handed out, or that nothing has been asked of it and it should talk to somebody. A character whose world fills
the mission view reads neither. With no mission the blank says so, and its `idle` line tells it to find what
most needs doing and make that its next.

`takes_orders: false` is not the way to that: in npcd it means a mind with no body, which cannot walk or see.

## 6. Its memory

Its conversation goes on for as long as it lives, and slides. What slides out has been journaled, and what
was journaled can be looked up. That is what the bots of New Year's Eve had not: each of their turns began
from the same page.

| | Holds | Leaves |
|---|---|---|
| **The conversation** | The newest 32 exchanges or 16,000 tokens, whichever is less | The oldest whole wake, as the next one begins |
| **The journal** | An entry for each mission that ended, and one for every 16 turns between, in 4,096 tokens | A day's entries fold into one, then a week's (`docs/journal.md` §5.2) |
| **Recall** | The turns behind every entry, by `journal_read` and `journal_grep`, and what provenance brings in of guides and lore | |

- **The unit is a wake:** from what woke it to the next time it waits, which a program run in front is too. npcd
  couples each turn of a wake to the one before (`npcd/src/engine/mind/wake.rs`), so a wake is one exchange to
  the engine: it is read whole or has left whole, with its calls and their answers.
- **The wake it is in is always read,** whatever its length, beside a window that the older ones share. So
  nothing it is reasoning from goes from under it. As a wake's first turns seal, one older wake can still leave.
- **A wake past half the window is closed at its next turn,** which begins an exchange of its own. Otherwise one
  very long wake would push out every other, and then grow without end.
- **Rests in a row are one line.** A character that reads fifty of its own turns that only rested rests again. So
  a wake whose every turn made one call, a program in front that only waits, is folded once the next wake has
  begun: it is read no more, its room goes to an older wake, and its turns stay in the conversation and for the
  journal. From the second in a row on, the answer of the newest says it: "You have only rested 6 times in a row,
  14m00s in all." A rest that was cut short, or a turn that did anything else, begins the count anew. What is
  folded is held in RAM, and folded again after a restart once the character has rested for the first time.
- **What is done again is read once.** What its conversation shows it doing is what a character goes on with,
  whatever it thinks: one that reads thirty copies of a note writes the next, and one read a file eight times
  while it thought each time that it must stop. So these turns are folded as rests are, wherever in a wake they
  stand (`npcd/src/engine/mind/again.rs`). The first of a row is read, and the newest turn of all.
  - One that read nothing new and wrote nearly the same note as the turn before it or the first of its row.
  - One that read the same answers as the turn before it and made the same calls, word for word.
  - One that only called for lines of a file that stand further up (`world_workspace.md` §7). Its answer was one
    line and then stands nowhere but in the newest turn.
  - One that came out of a rest it was put to for such a row, from the second time on that the same brought it
    there. What ended that rest is then not read either.

  A turn that read anything else beside its answers stays.
- **No older turn comes back by its score.** What is past the window is reached by the journal, and a turn that
  returns from another hour says things of the world that are no longer so.
- **A turn's tokens count its thinking,** also once the thinking is no longer read. So the window holds somewhat
  less than it could, never more.
- **Nothing leaves unwritten.** A stretch is journaled before it can slide out, as today (`EVICTION_MARGIN`).
- **Tokens count as well as turns,** since one file it reads can be longer than twenty of its decisions.
- **What is true now is never looked for in old turns.** Its missions, what runs and how things stand are in the
  prompt, fresh. So the window can be short.

**All this is a layer of its own, `playing`,** in the mind's schema. A character whose world has a workspace keeps
its conversation there; everybody else stays on `interaction`, whose settings and reading are as they were.

```yaml
  - name: playing                 # the last of `layers:`
    window: 16000
    rank: 0                       # that of `interaction`
    score_threshold: 0.0
    gather_scope: conversation
    decode_priority: high
    on_corrupt_turn: drop_turn
    reasoning_turns: 8
    reasoning_tokens: 6000
    budget: { priority: 100 }    # no min_percent: those of all layers together are at most 100
    summary: …                    # as `interaction` has it: every layer must have one, and no character's is used
    groups:
      - id: playing_conversation
        selection: { kind: birth, window: 16000, most: 32 }
        budget: { priority: 100 }
```

- **It is declared last,** since a layer's identity on disk is its place in the list unless the schema pins them
  all, and **with the rank of `interaction`,** so that neither reads the other and both read the same lore.
- **The layer is chosen as the conversation opens.** A character whose world gains or loses its workspace moves at
  its next opening: its conversation goes on there as the next generation, with all its history.
- **A schema without the layer leaves everyone where they were,** and so does one whose `playing` does not select
  by `birth`, which is an error in the log.

**How hard it thinks is said by what woke it** (`world_workspace.md` §6.2): well where there is something to
decide, a little where it cannot wait, and not at all when only a rest was over. A character without a workspace
acts without thinking first.

**Its thinking stays for its newest eight turns.** Zen keeps the thinking of the newest eight rounds of the
request it is on, and none of it once the request is answered (`docs/thinking_span_projection.md` §6.3). A
request is told by the couplings between a call and its answer. npcd makes them on `playing` alone, so the
characters of `interaction` carry no thinking from one turn to the next. And a character that plays has no request
that ends: it acts, waits and is woken, for as long as it lives. So for it the rule is counted in turns:

- **The newest eight turns keep their thinking,** whatever woke it between them. It wakes from a fight still
  knowing what it meant to do. A setting of the layer in the schema says how many, `reasoning_turns: 8`; a layer
  without it keeps Zen's rule.
- **And 6,000 tokens of it at the most,** the newest first, whole turns only, since it stands in the same 16,000
  as the conversation, `reasoning_tokens: 6000`. Both numbers are first guesses, to be measured: Zen's rounds
  think about 2,000 tokens, and how long a character of a tower thinks is not known.
- **Of eight and not of all,** as old thinking is about a world that has moved on, and what it concluded is in its
  notes.

**A note when it has thought for long.** After those turns the thinking is gone, and it would know what it did
and not why. The cure is Zen's (`docs/zend_journal.md` §5.2), and a character that plays has it too: when a turn has reasoned for 400 tokens or more and then opens a call, the first call is a `journal_note`
(at 200, which Zen has, every second turn of eight that played wrote one, and of what they decoded beside their
thinking most was notes)
with what it concluded, and the call it meant to make follows. The note stays in its turn when the thinking has
gone, and the next entry is written from it. Zen's turns are held to it as they open a call
(`TriggerRegistry::holding_after_reasoning`), and npcd's, which begin inside their grammar, by that grammar
(`FirstCall`, `docs/stencil_tree.md` §9.2.3). `journal_note` is one of the tools of its own self,
and stands whole in its prompt with the others.

**An entry when a mission ends, done or not.** A mission of npcd's own closes with an entry that the engine writes
from its record: what was asked and how it was reported. A mission the world keeps has no record in npcd, and its
character is asked for a `journal_note` of what only it can say. The next entry is drafted then, from that note and
the turns before it, however few they are:

| | |
|---|---|
| What came of it | done, or dropped and why |
| What worked and what did not | with the program it used, by name and version |
| What it will do otherwise next time | one line, which the next mission of the kind is to find |

- **The character writes it at its next quiet wake,** and not in a fight: the first turn of a wake in which nobody
  speaks to it and nothing that ended or happened is called pressing. The world says that a chapter has ended, with
  its name and how (`perception_view.md` §6): npcd needs to know no more of missions than that.
- **A mission that failed is worth more than one that was done.** So the lesson is asked for most of all there,
  and a death or a tower lost in between is named in it.
- **It is how it gets better:** the entry says which program failed it, and a quiet hour is when it mends that.

Every trade and every gift it makes is logged with the other side's name, so that it can be seen
whether somebody talks it out of its gold. Nothing is blocked.

## 7. In what order

Each step is played on a test server before the live one, and ends with something that can be seen.

1. **It runs.** Widow is hosted on BlackWorld and answers in the console. No link.
2. **It sees.** The account is made and endowed, and the perception area is filled. Asked how its tower
   stands, it says so correctly.
3. **It acts.** `run` and `python -c`, and our programs of `std`. It builds, researches and makes. The
   tower's level rises without help.
4. **It waits and is woken.** Several programs at once, with one under them that holds the ground.
5. **It fights.** Its bodies, its companions, raids and sieges. It deals: letters, trade, alliance, house.
6. **It writes its own.**

**Is it better?** A second tower is given the same gold on the same day and is run by the scripts of New Year's
Eve alone. After a day, and after a week: the tower's level, fights won and lost, deaths, what it earned, and who
is allied with it.

**When somebody talks to it,** that wakes it, and the answer is its own, in its own voice, and is written by no
program. This is where a mind is worth most against a script, so it comes before its own business unless it is
being fought.

**To be measured on the way:** what one turn costs in time on the card, how many turns an hour it
takes, how often a program it writes or a line of code is refused, and what share of its wakes needed it.
None of these is known today.
