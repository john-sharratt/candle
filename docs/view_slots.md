# View slots: parts of the prompt the world fills in

Status: **design, not built.** John's, 1 January 2027, for a Keeper that plays a tower
(`keeper_in_the_game.md`).

A character that plays a game must see the ground it stands on. Ground is large, is the same for
everybody, and hardly ever changes. So it is kept as sealed blocks that the characters standing on it
share, and a character that walks swaps blocks rather than reading a new map.

npcd does not know that any of this is a map. Its prompt has **slots**, and the world fills them.

## 1. What is decided

| Question | Decision |
|---|---|
| What a block of ground is | 64 × 64 tiles, the game's own map block. Its regions are 16 tiles, whose header would be as long as their map |
| How many a character reads | Four, the 2 × 2 chosen by the quarter of its block it stands in, so at least 32 tiles lie on every side of it |
| The knot | One a block, one line: where the block lies. No prose |
| The seams | Lived with for now. Nothing is drawn twice, and no text describes what crosses |
| Where the blocks live | In VRAM, for as long as a character reads them. Never in the redo log, never in the gallery |
| How they are chosen | By the world, each turn, through a callback. Not by provenance |
| What a block may say | Only what everybody may know and what seldom changes |

## 2. A slot

A slot is a place in the system prompt that the mind's `projection.yaml` declares: a name, a reserved
range of positions (`placed_section_layout.md` §3.1), and the address that fills it, with arguments:

```yaml
- kind: view
  name: ground
  from: http://local/view/ground
  spots: 4
  range: …        # measured, §6
```

- **The range is always there, and is built around an empty map.** The mind declares one blank block:
  the same size and rulers, and no ground in it. The prompt every character starts from holds it in
  every spot, so that prompt is one and the same for all of them, and what follows the range stands at
  the same positions whatever fills it. A spot the world does not fill reads the blank block.
- **It stands last, after the tools and before `system_close`,** so that adding it moves nothing that
  is already sealed.
- **Each spot is a branch under its own knot**, and is sealed behind it, as the knot rule asks
  (`unbounded_agents.md` §6.5). Spots keep their order. When one changes, the knots of all four are
  computed again in one run: four lines, and no body.

## 3. The callback

Once a turn, before the turn is assembled, npcd asks the world once for the whole slot:

```
POST http://local/view/ground
{ "for": "<character>", "spots": 4, "have": ["<hash>", "<hash>", null, null] }

{ "spots": [ { "hash": "<hash>" },
             { "hash": "<hash>", "knot": "map 9792..9855 east, 3520..3583 north", "text": "…" },
             null, null ] }
```

- **The world chooses what belongs in each spot**, from where the character's body stands. A spot whose
  hash npcd already sent comes back as the hash alone.
- **The world keeps the slack.** It goes on answering with the same blocks until the body is some tiles
  past the line, since a block nobody reads is dropped and would be prefilled again at the next step.
- **A spot keeps its block while the block is wanted.** One that stays is answered in the spot it had.
- **The turn waits for it.** It is asked when a turn is about to be assembled and at no other time, and
  a block that is missing is prefilled then. Nothing is fetched ahead. Only that character waits: the
  call is made with no lock held. With the world away, the character reads the blocks it has.
- The address is one of the world's own, reached as `invoke` reaches it. It is not offered to the model.

## 4. The cache

A block's key is the hash of **its tokens and what they are sealed behind**. The world's own hash only
says whether to send the text, and is never trusted as the key.

| Event | What happens |
|---|---|
| The key is held | The character reads the sealed block, and it has one more holder |
| It is not | It is prefilled once. Others who want it meanwhile wait for the same seal |
| A character swaps it out, rests or leaves | One holder less |
| The last holder goes | It is retired, and its VRAM is free |

This is what a transient frame already does (`PlainPromptFrames::acquire` and `release`,
`candle-conversation/src/projection/plain_prompt.rs`): an id from a hash of the tokens, holders counted,
nothing written to disk, and the id withheld until the substrate has let go. View blocks take ids from
the same partition by the same code.

**This is no second kind of substrate.** A conversation stays persisted. A block is the world's to keep,
and can be had again from it, as a transient frame can be written again by the job that wrote it.

**Sealed behind nobody.** A block sealed behind one character's identity could be read by no other. Each
is sealed behind the stand-ins that a journal is sealed behind (`placed_section_layout.md` §3.5j), and
behind blank blocks in the spots before it.

**Held in VRAM.** A block is not moved to RAM while it has a holder.

## 5. What is drawn, and what is said

| In the block | In the live words at the end of the window |
|---|---|
| Land, road, water, mountain | Where you are, by tile |
| Walls, gates, fixed turrets, a city's buildings | Who and what is near: how far, which way, whose, how dangerous |
| | Player towers, which teleport |
| | What is otherwise than drawn: a gate that is down, a turret that is dead |

- **The block has the world's own coordinates**, on its rulers and in its knot. Nothing in it says "you",
  or every step would spoil it.
- **Facts are words and shape is picture.** In November's measurement the model found an exact spot on a
  map half of the time, and read bearings and distances that were written out without a fault
  (battle-cities `docs/project/perception-search.md`). `npc_engine_design.md` took pictures out of the
  window for that reason: columns do not survive tokens. So no distance, count or threat is left to be
  read off the map.
- **Nothing one character alone knows is ever in a block**, since whoever stands there reads it.
- A fight redraws no block. One is drawn again when the map itself is edited, and then has another hash.

The live words stay what they are today: the one `situation` of the window, which replaces the last.

## 6. To measure

| What | Why |
|---|---|
| The tokens of a real block: open land, a city's gate, a citadel | Sets the range, and whether a cell is one tile or two |
| The wait when two blocks have to be prefilled | The most one crossing brings in |
| The wait for four knots | Every crossing pays it |
| The VRAM of a block, and blocks held for a fight at one gate | What sharing saves |
| Answers with and without the blocks, on the model that runs | That the picture earns its place. The seams are judged here |

## 7. In what order

1. The transient store holds view blocks: acquire by tokens and frame, share, release, retire.
2. `kind: view` in the schema: the range, the spots, the knots computed in one run.
3. The callback, against a world of a test's own, with the slow and the missing world.
4. The game answers `view/ground` from `sim::ascii_map`, fixed things only.
5. §6, on a test server, before Larder reads it.
