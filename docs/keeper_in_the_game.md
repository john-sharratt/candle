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
| How it acts | One tool call at a time. No scripts for now. |
| How it reaches the game | As addresses behind the one tool `invoke`. npcd names nothing of the game's (§2). |
| How much is offered | Every act there is. Provenance chooses which of them a turn is shown, so the list may be large. |
| Where it runs | BlackWorld, by its `runs_on`. |
| What comes first | Widow alone, thinking and talking, with no link to the game. The tools come after that. |

**Left out on purpose:** an admin's commands, deleting its own tower, and running scripts. A
player's script has none of the first two either.

## 2. The abstraction: the game is addresses

npcd knows nothing of the game. It holds to what [`the_effector.md`](the_effector.md) settled: the
body keeps its few acts, and everything a world offers is an **address** under `http://local/`,
reached with the one tool `invoke(url, body)`. `go(to="home")` is the address `http://local/go` with
the body `{"to": "home"}`, and the mind's own pages teach it so
(`battle-mind/layers/skills/effectors/how-to-call.md`). npcd knows three things of a game: where it is
reached, that it says what it offers, and that news arrives. A new act in the game is a new address
and no change to npcd.

What is **new** is that the world behind the device is somebody else's program. The seam for that is
the attachable world of `the_effector.md` §9.1, which waited for a second world to be real. This is
it, and it changes that plan in two ways:

- **It is awaited.** That plan has a world's routes run inside npcd's one world lock. The game
  answers over a network, so its calls are made with no lock held.
- **It is a world's, not the daemon's.** That plan has one attached world replace npcd's own for the
  whole daemon. npcd hosts the moon and the vault too, so what is attached belongs to one world, and
  the others stay as they are.

### 2.1 What the game offers

The game says it itself, from the tables its scripts are made from. Nothing of it is written out in
npcd.

| Source in `battle-cities/assets/scripts/` | Address |
|---|---|
| `effectors/*.py`: `go`, `look`, `status`, `build`, `make`, `trade` and the rest | `http://local/go` and so on. They carry know-how: `go` finds the way and gets round what is in it. |
| `things/*.yaml`, each method under `can` that is `for` a player or for all | `http://local/<thing>/<method>`, for what no effector does |
| `things/*.yaml`, `has` and `parts` | The same thing, read |

Each comes with what it is for, its fields and their types, and its examples. The pages of
`layers/skills/effectors/` say when to use it, and are recalled by provenance.

**Complete by a test the game has.** `scripting::tests::tables` fails when a command of the game's
has neither a method nor a stated reason to have none, so what is made from the tables reaches all a
script reaches.

**Chosen by provenance.** Every address is offered, and those that rank for the moment are described.
`look` and `status` are described on every turn, since narrow acts have lost to broad ones in that
ranking before (`ALWAYS_SHOWN` in `npcd/src/engine/beyond/mod.rs`).

**`run`, which sends a script, is not offered** for now. What comes of it later, programs that the
character starts, writes and is woken by, is in [`world_workspace.md`](world_workspace.md).

## 3. A call

1. The mind invokes an address. npcd hands the address and the body to the game for Widow's own
   account. The account is npcd's to fill in and is no field of the body, so it can name no other.
2. In the game an effector's address is `MessageCallEffector`, which exists. A method's is a message
   of the same kind, which is to be added beside it. Both answer at once with a number.
3. The act is checked by the rules a player's click is checked by.
4. What came of it is the `done` or `failed` news of that number.

**A long act holds nothing up.** An act that ends within a few seconds is answered in the same turn.
One that goes on, such as a walk or a building, is answered "under way", and its end reaches the mind
later as something perceived (`the_effector.md` §10).

**A refusal is an answer.** The game says in words why an act was refused, and the mind is given those
words.

## 4. What it is told

The game sends its news, and npcd gives it to the character as things perceived. It is the game that
says how pressing each is, since npcd does not know what a broken shield is. The character is woken by
what matters and not by everything:

| Wakes it | Waits for its next turn |
|---|---|
| Its tower is struck, its shield is broken, somebody is inside | A build, a research or a batch ended |
| A body of its is hurt, or has died | A store runs short, a factory makes nothing |
| A letter to it, a trade or an invitation offered | News of its alliance and its house |
| An act it waits for failed | An act it waits for ended |

With nothing happening it is woken every few minutes and looks for itself. The facts behind the
Keeper's warnings exist in the game (`World::keeper_warns`).

**What it does not do is aim.** A language model answers in seconds and a fight turns in less. It
decides who to fight, where, with what, and when to leave; the game's engine moves and shoots.

**How things stand is not news.** That it reads in the perception area of its prompt, which the game fills
in just before each decision and the character points where it likes: at its avatar, its tower or a place
([`perception_view.md`](perception_view.md)). News says that something happened, and the view how it stands.

## 5. Its memory

What it did and what came of it is its own conversation and its journal, as for every character. That
is what the bots of New Year's Eve had not: each of their turns began from the same page. The
`guides` and `skills` layers of its mind are recalled when the moment calls for them
(`battle-mind/bearings.yaml`, `widow`, the same as `keeper`).

Every trade and every gift it makes is logged with the other side's name, so that it can be seen
whether somebody talks it out of its gold. Nothing is blocked.

## 6. In what order

Each step is played on a test server before the live one, and ends with something that can be seen.

1. **It runs.** Widow is hosted on BlackWorld and answers in the console. No link.
2. **It sees.** The account is made and endowed; `look`, `status` and reading a thing. Asked how its
   tower stands, it says so correctly.
3. **It builds.** Building, research, making, its speed-ups. The tower's level rises without help.
4. **It deals.** Letters, trade, alliance and house.
5. **It fights.** Its bodies, its companions, raids and sieges.
6. **All the rest**: every remaining address, by provenance.

**To be measured on the way:** what one turn costs in time on the card, how many turns an hour it
takes, how often the right tool is among those described, and how often a call is refused. None of
these is known today.
