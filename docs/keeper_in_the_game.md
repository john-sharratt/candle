# A Keeper that plays: npcd joined to Battle Cities

**Status: design, nothing built.** Decided with John on 1 January 2027: one Keeper, called Widow, for one
tower, with the same reach over its account as the game's scripts have, acting by tool calls.
It writes and runs no scripts of its own.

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

With nothing running and nothing happening it is woken every few minutes and looks for itself. The facts
behind the Keeper's warnings exist in the game (`World::keeper_warns`).

**What it does not do is aim.** A language model answers in seconds and a fight turns in less. It
decides who to fight, where, with what, and when to leave; the game's engine moves and shoots.

**How things stand is not news.** That it reads in the perception area of its prompt, which the game fills
in just before each decision and the character points where it likes: at its avatar, its tower or a place
([`perception_view.md`](perception_view.md)). News says that something happened, and the view how it stands.

## 5. What it works towards

| | Is | Ends |
|---|---|---|
| **Its purpose** | The first active strategy of its record, printed each turn as "What you are set on right now" (`npcd/src/engine/prompt.rs`): make this tower strong enough to be useful, and be useful with it | Never |
| **A mission** | What it is at, set by itself, with up to twelve steps marked done or not. It stands in the prompt's mission section, as an errand does today | When its steps are seen done, or it drops it |

**It gives itself its missions.** A character with a body is handed its errands today: the text sends it back to
the table where work is given out, and with no errand it reads that nothing is asked of it and that it should
talk to somebody. Nobody hands work to the Keeper of a tower. A mind without a body keeps an **agenda** instead,
missions of its own by priority that it closes with `mission_done` or `mission_cancel`
(`npcd/src/engine/agenda/`). A personality may say that it keeps one while it has a body, and then reads
neither the table nor "nothing has been asked of you".

`takes_orders: false` is not the way to that: in npcd it means a mind with no body, which cannot walk or see.

With no mission it reads its `idle` line, which tells it to find what most needs doing and make that its next.

## 6. Its memory

What it did and what came of it is its own conversation and its journal, as for every character. That
is what the bots of New Year's Eve had not: each of their turns began from the same page. The
`guides` and `skills` layers of its mind are recalled when the moment calls for them
(`battle-mind/bearings.yaml`, `widow`, the same as `keeper`).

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

**To be measured on the way:** what one turn costs in time on the card, how many turns an hour it
takes, how often a program it writes or a line of code is refused, and what share of its wakes needed it.
None of these is known today.
