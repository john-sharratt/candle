# The perception view: what a character sees, filled in by its world

Status: **npcd's half is built** (§10, steps 1 to 3), and read by no character yet: no mind declares a slot and
no world is attached. The game's half is design. John's, 1 January 2027, for a Keeper that plays a tower
(`keeper_in_the_game.md`).

A character decides well only on what is true now. So its prompt has one **perception area**, and the
world fills it in just before each decision: the ground it looks at, and in words all that stands and
happens there. The character points that area where it likes, as a player moves a camera.

- **It can look at anything.** Its own body, its tower, or any place, before it decides to go there.
- **It always reads the present.** There is one view, and it is the latest. Old ones do not pile up.
- **Most of it costs nothing.** What has not changed is not read again, and the ground is shared by every
  character that looks at it.

npcd does not know that any of this is a map or a tower. Its prompt has **slots**, and the world fills
them through a callback.

## 1. What is decided

| Question | Decision |
|---|---|
| Where perception is read | One area of the system prompt, filled by the world, the same size and place for all |
| What the character can point it at | A place, its tower, or its avatar. The choice stays until it changes it |
| How it points it | A function of the game's that its programs call: `game.view` (`world_workspace.md`) |
| When it is filled | Just before each decode, by one call. The turn waits for it |
| How the ground is cut | Blocks of 64 × 64 tiles, the game's own map block, four at a time |
| The knot | One a block, one line: where the block lies. No prose |
| The seams between blocks | Lived with for now |
| Where it all lives | In VRAM, while a character reads it. Never in the redo log, never in the gallery. Only a slot that is kept is in the log (§7) |
| What fills a spot with nothing in it | A blank one that the mind declares, so that every character starts from one and the same prompt |

## 2. The perception area

It is laid out from what seldom changes to what always does:

| Slot | Holds | Changes | Shared |
|---|---|---|---|
| `missions`, eight spots | What the character has set itself, each under its own knot (`keeper_in_the_game.md` §5). It stands where the prompt's mission section is, above the tools | when a step is done | no |
| `programs`, eight spots | The files of its own, its alliance's and its House's that it has open, each under its own knot (`world_workspace.md` §2.2) | when one is edited, opened or ends | by those with the same file |
| `handbook`, twelve spots, kept | How one works in this world, a chapter a spot (`keeper_in_the_game.md` §4) | when somebody edits it | by everybody in the world |
| `ground`, four spots | The land and what is built on it (§3) | when the view crosses into another block | by all who look there |
| `world_chat`, four spots | The last lines of everybody's chat, ten a spot by their numbers, so a full spot never changes | the newest spot with every line | by all who hear the same people |
| `deaths`, three spots | Who was killed in the world, by whom and with what, laid out the same way | the newest spot with every death | by everybody |
| `alliance_chat`, four spots | The last lines of its alliance's chat, laid out the same way | the newest spot with every line | by its alliance |
| `tower` | What its tower does and lacks (§4) | every few minutes | no |
| `now` | Itself, what needs it, who is near, what has changed (§4) | nearly every turn | no |

```yaml
- kind: view
  name: handbook
  from: http://local/perceive
  spots: 12
  blank: views/blank_handbook.md
  range: { tokens: 12288 }     # 1,024 a spot
  kept: true                   # §7
- kind: view
  name: ground
  from: http://local/perceive
  spots: 4
  blank: views/blank_ground.md
  range: …                     # each range is measured, §9
- kind: view
  name: tower
  from: http://local/perceive
  blank: views/blank_tower.md
  range: …
- kind: view
  name: now
  from: http://local/perceive
  blank: views/blank_now.md
  range: …
```

- **Each slot has a reserved range** (`placed_section_layout.md` §3.1). Whatever fills it, what follows
  stands at the same positions, so a new view moves and recomputes nothing behind it.
- **The prompt is built around the blanks.** The blank ground is a block of the same size and rulers with
  no land on it. A spot the world does not fill, and every slot of a character whose world offers no
  view, reads its blank.
- **The area stands last, after the tools and before `system_close`.** Adding it moves nothing that is
  sealed already, and what is read oftenest stands nearest the conversation.
- **A slot may stand elsewhere.** `missions` is a slot like the others, filled by the same call, in the place
  of the mission section. Where a slot stands is the schema's to say.
- **It is always read.** A slot is placed by the layout and never by a score, as `npc_engine_design.md`
  Part V asks of a percept.

**This replaces the `situation` turn** for a character whose world fills the area. That document keeps the
percept out of the system prompt because a changed prompt would compute everything behind it again. With
a reserved range it does not. A world that fills nothing keeps its `situation`.

## 3. The ground

- **Four blocks, 2 × 2,** chosen by the quarter of its block the view's middle stands in, so that at least
  32 tiles are seen on every side.
- **In the world's own coordinates,** on the rulers and in the knot (`map 9792..9855 east, 3520..3583
  north`). Nothing in a block says "you", or every step would spoil it. `now` says where the view stands.
- **Only what stands still and what everybody may know:** land, road, water, mountain, walls, gates, fixed
  turrets, a city's buildings. A player's tower teleports, and is told in `now`.
- **A fight redraws nothing.** A gate that is down is told in `now`. A block is drawn again when the map
  itself is edited, and then has another hash.
- **Each block is sealed under its own knot.** When one of the four changes, the four knots are computed
  again in one run: four lines and no body (`unbounded_agents.md` §6.5). Each knot is read in whole chunks of
  32 tokens, so four short lines are 128 tokens. The knots of other slots are not read again.

## 4. The words

**Facts are words and shape is picture.** In November's measurement the model found an exact spot on a map
half of the time, and read written bearings and distances without a fault (battle-cities
`docs/project/perception-search.md`). `npc_engine_design.md` took pictures out of the window because columns
do not survive tokens. So no distance, count or threat is left to be read off the ground.

`now`, in this order, the most pressing first in each part:

| Part | Says | Whose |
|---|---|---|
| The view | What it follows or looks at, its tile, the time | |
| Yourself | Tile, health, shield, rounds, pack, weapon, what it is doing and for how long yet | always the character's own, wherever it looks |
| Needs you | Danger to its tower or a body, letters, offers with the time they have left, what stands idle | the same |
| Near | Each person, zenling, turret and heap of loot: a letter, its name, how far and which way, whose, how dangerous, whether it can reach you or you it | at the view |
| Otherwise than drawn | A gate that is down, a turret that is dead, a tower that stands here now | at the view |
| Since you last looked | `Kestrel was 30 north, is 12 north and comes nearer` | at the view |
| Your people | Companions, party, alliance: where, how they do, what they do | wherever they are |

`tower`: what is being built, researched and made, each with the time left; stores that run short; shield,
guns, and who is on its floors.

- **Looking away hides no danger.** "Yourself" and "Needs you" are told wherever the view is pointed.
- **The world works out what has changed.** It knows what it told this character last. A model that looks
  every few seconds cannot tell it from two lists.
- **A letter names a thing in the next call,** as in `look` today, until the view is filled again. A call
  may also name the thing itself, which stays true however long the character thought.
- **npcd adds whom the character knows.** The world sends the names of those near beside the text. npcd
  puts what the character remembers of them under `now`: `Kestrel: raided you on Tuesday`. The world has no
  part in that, and npcd needs only the names.

## 5. The view, and how it is moved

Each character has one view, and the world keeps it:

| The view | Its middle |
|---|---|
| `avatar` | The body, wherever it walks |
| `tower` | The tower, wherever it teleports |
| A place | A tile, a city, or any thing with a name, and it stays there |

```python
from game import me, tower, view

view.follow(me)
view.follow(tower)
view.look_at("the south gate of Redfall")
view.look_at((9830, 3540))
```

- **From a line of code or from a program.** `run("python -c 'view.follow(me)'")` moves it by hand. A program that
  is about to panic points it at the reason first, so that the character wakes already looking at it. Of two
  programs that move it, the later has it.
- **The answer is one line, and the view itself is the next turn's.** `You now look at the south gate of
  Redfall, 340 tiles north-west of your tower.` No map is printed, where it would stay in the conversation
  for good.
- **It starts on the tower.** It does not move by itself: a body that goes out does not drag it along. `now`
  says so while its avatar is outside and unseen: `Your avatar is outside. You are not looking at it.`
- **When what it follows is gone** — the body has died — it follows the tower, and says so.
- **It costs nothing in the world.** Nothing walks, and nobody is told of it.

### What may be seen

| | Seen |
|---|---|
| The ground | Anywhere |
| Who and what is on the surface | Anywhere, at any distance from its own |
| Who and what is underground or inside | Only from near: within 48 tiles of its tower or a body of its own, on the same level. Its own tower's floors always |
| A cloaked body | Only as a companion sees one: from close by, or by a body that wears what sees through a cloak |

So a place on the surface can be scouted without going there, and what lies below it cannot. Looked at from
too far, `now` says `Nobody of yours is near enough to see what is below.`

`look` keeps the same rule, so that the view and a look never disagree: today it refuses a place more than 48
tiles from all of one's own (`PLAYER_SEES`, battle-cities `crates/sim/src/scripting/natives/sight.rs`). How
wide one look reaches, 48 tiles about its middle, stays.

### What is still asked for

The view holds what bears on the next decision. The wider world is printed by a program when it is wanted: everything of one thing, the war and the cities, the Houses, the boards, the market, the paper,
the whole of a store. What has just happened comes as events and may wake the character
(`keeper_in_the_game.md` §4). An event says that something happened, and the view how it stands.

## 6. The callback

Just before each decode, a tool's round as well as a first one, npcd asks the world once for the whole area:

```
POST http://local/perceive
{ "for": "<character>",
  "have": { "ground": ["<hash>", "<hash>", null, null], "tower": ["<hash>"], "now": ["<hash>"] } }

{ "ground": [ { "hash": "<hash>" },
              { "hash": "<hash>", "knot": "map 9792..9855 east, 3520..3583 north", "text": "…" },
              null, null ],
  "tower":  [ { "hash": "<hash>" } ],
  "now":    [ { "hash": "<hash>", "text": "…", "names": ["Kestrel", "Sable"] } ] }
```

- **Where `http://local` is, the world's file says:** `attached: http://127.0.0.1:8095`. A world whose file names
  no address is npcd's own, and fills no view. The file is read again whenever the mind moves.
- **`for` is the character's id,** as a string of decimal digits. A world that speaks otherwise has an adapter at
  that address.
- **What npcd has already comes back as its hash alone.** `null` is a spot with nothing in it. A hash may come
  with a new `knot` or new `names` and no text.
- **The turn waits for it,** and for whatever must be prefilled. Nothing is fetched ahead. Only that
  character waits: the call is made with no lock held.
- **With the world away,** the character reads what it had, and is told how old it is. It is away when it refuses,
  answers something else, or takes longer than ten seconds. After three turns running without an answer the
  character is **blind**: an error in the log, and `blind: {times, why}` on its row of `GET /v1/pulse/census`, until
  its world answers again.
- **What the world tells once goes beside the slots,** so no slot is called `ended` or `heard`. Only the mind's own
  turn asks for it; its conversations and the forks of a request do not:

  ```
  { "for": "…", "have": {…}, "told": ["Fourth factory"], "heard_to": 7 }

  { "now": […],
    "ended": [ { "name": "Scout the pass", "how": "dropped: it is taken" } ],
    "heard": { "news": [ { "number": 8, "at_ms": 1767312000000, "kind": "letter", "text": "…", "pressing": false } ],
               "newest": 8, "missed": false } }
  ```

  `heard` is what happened to the character, and was written or said to it, after the number `heard_to`, and all that
  is kept with `null`. It is told in the turn that asked, the newest 20, each with how long ago it was once that is a
  minute. `ended` are the chapters of its life that have ended (`keeper_in_the_game.md` §6), told in the first quiet
  turn. The world repeats both until `told` names them and `heard_to` is their `newest`, which npcd says once a turn
  has read them. It keeps that in memory: after a restart of npcd what the world still keeps is told again. Neither
  wakes the character: a program it waits with does that.
- **What npcd does not know in an answer is let pass.** A slot that was asked for and is not as described makes the
  world away.
- **A question put beside a conversation** reads the view its last turn read, and asks the world nothing. A
  reflection and a dream read the blanks.
- **The world keeps the slack at a line.** It answers with the same four blocks until the view is some tiles
  past it. A block that nobody reads is dropped, and would be prefilled again at the next step. A block that
  stays is answered in the spot it had.
- **It is not offered to the model.** It is between npcd and the world.

## 7. The cache

A spot's key is the hash of **its tokens and what they are sealed behind**. The world's hash only says
whether the text must be sent, and is never trusted as the key.

| Event | What happens |
|---|---|
| The key is held | The character reads the sealed spot, and it has one more holder |
| It is not | It is prefilled once. Others who want it meanwhile wait for the same seal |
| A character swaps it out, rests or leaves | One holder less |
| The last holder goes | It is retired, and its VRAM is free |

**A spot is a transient section** (`ViewSpots`, `candle-conversation/src/conversation/view_spots/`, over
`PlainPromptFrames`, `projection/plain_prompt.rs`): an id from a hash of its address, holders counted,
nothing written to disk, and the id withheld until the substrate has let go.

- **This is no second kind of substrate.** A conversation stays persisted. A spot is the world's to keep and
  can be had from it again.
- **Sealed behind nobody.** A block sealed behind one character's identity could be read by no other. Each
  is sealed behind the prompt before its slot, with the stand-ins in it that a journal is sealed behind
  (`placed_section_layout.md` §3.5j) and blanks in the slots before. `tower` and `now` are sealed the same way.
- **Which spot of a slot it stands in is no part of its key.** Keys are rotated where a section is placed
  (`placed_section_layout.md` §3.1b), so a text that moves to another spot of its slot is not sealed again.
  The slot's knots are read again, in their new order.
- **Its knot is.** A text under a new knot is sealed anew, so a knot holds only what changes with its text.
- **One text stands once in a slot.** Said twice, the second spot reads its blank.
- **What does not fit its spot reads its blank,** and the log says so. The world cuts its text to the spot, the
  knot's line counted.
- **Held in VRAM.** A spot is not moved to RAM while it has a holder.
- **What is said stays said.** A turn of the conversation was computed over the view of its moment and is
  not computed again when the view changes. So what a character answered stays true to what it saw.

### A slot that is kept

`kept: true` is for a text that is everybody's and seldom changes, and that nobody should be without. What stands in
it is what was sealed last, and the turn reads that (`view_spots/standing.rs`):

| Event | What happens |
|---|---|
| The world gives another text | The spots that changed are prefilled in the background, and the others are taken as they are. Every turn until then reads the text before it |
| All of it is sealed | It stands, and each reader has it from its next turn. An old spot goes with the last who reads it |
| A spot of it does not fit, is empty or says what another says | All of it is left out, which is an error in the log, once. It is not tried again until the text is another |
| Its seal fails | The same, and it is tried again after a minute |
| The world gives nothing for the slot, or is away | What stands is read on |
| npcd starts | What stood is read back from the log with the first turn that wants it, which waits for that and for no prefill. Today's text then comes as an edit does |
| There is none yet | The blank is read until the first is sealed |

- **It is one for each world,** not for each character: npcd adds nothing to it that a character remembers, and the
  world must answer everybody in it with the same text.
- **It is in the log,** its spots as sections and what stands as a keyed object, `view_stands/<node>/<world>/<slot>`.
  Each member of a cluster seals and keeps a copy of its own. What is replaced leaves the log; what a process
  that was killed left behind goes at the next start.
- **A change to the prompt before it does not seal it again.** It is read as it was sealed until its own text
  changes, as the files of the knowledge base are (`placed_section_layout.md` §3.5g).
- **One text is sealed at a time.** An edit made while another is being sealed follows it.

## 8. What could be wrong

| Risk | What shows it |
|---|---|
| A long conversation stands between `now` and the decode, where a `situation` turn stood right before it. The model may read the older turns over the newer view | §9, asked at the end of a long conversation. If so, `now` goes back to the end of the window and the rest stays |
| The prompt's recurrent state does not hold what fills a range, so the view is read by attention alone | The same questions |
| The ground is not read across a seam | A wall, a road and a way in that cross one |
| A character follows its tower and forgets its body outside | The line in `now`, and how long it takes to look |

## 9. To measure

| What | Why |
|---|---|
| The tokens of a real block: open land, a city's gate, a citadel. And of `tower` and `now` | The ranges, and whether a sign is one tile or two |
| The wait before a decode: `now` alone, `tower` with it, one block, two, and the four knots | What each turn pays, and the most that one crossing does |
| The VRAM of a block, and the blocks held for a fight at one gate | What sharing saves |
| How often a spot comes back unchanged in an hour of play | Whether the caching is worth having |
| Answers with the ground and without it, on the model that runs | That the picture earns its place |

## 10. In what order

1. **Built.** The transient store holds view spots: acquire by tokens and frame, share, release, retire
   (`candle-conversation/src/conversation/view_spots/`).
2. **Built.** `kind: view` in the schema: range, spots, blanks, the knots computed in one run
   (`projection/schema/view_slot.rs`, `conversation/view_area.rs`, `scheduler/section_heads/knots.rs`).
3. **Built.** The callback, against a world that a test owns: unchanged, changed, slow and missing
   (`npcd/src/engine/view/`, `npcd/src/engine/mind/viewing.rs`).
4. The game answers `perceive`: `now` and `tower` first, then the ground from `sim::ascii_map`, fixed things
   only. And `game.view`, with its page for the model.
5. §9 on a test server, before Larder reads it.
