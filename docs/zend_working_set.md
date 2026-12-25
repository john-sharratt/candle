# The working set — what a dialogue already knows about the code

**Status:** built. This document covers the dialogue layer's `working_set:`
block, the kinds the knowledge base's files are placed through, the momentum
state a dialogue keeps, what a turn's reads withhold, and the type shares.
How a file is stored and placed is in other documents, which hold where they
and this one differ:

| Subject | Document |
|---|---|
| A file as sections of the `files` collection, the seed as its mandatory files | `docs/provenance_system_collection.md`, `docs/placed_section_layout.md` §3.1–§3.5 |
| The header each section is sealed under and read live by | `docs/section_scaffold.md` |
| Choosing the sections for a question in three phases | `docs/provenance_selection_v2.md` §5–§9.10 |
| The slot, its room, hits and the shadow scan | `docs/hit_driven_projection.md` |

## 1. The idea

Every dialogue carries a **working set** of the knowledge base: the sections
of the workspace's files, folders, guides and journal notes that its question
and its reasoning reach for, placed in the `files` range at the end of the
system prompt (`zend/src/prompts/projection.yaml`, the `files` collection).

- **A file is sections, not a conversation.** `zend/src/code_read/` cuts each
  file where `file_read` pages it and seals each section as a member of the
  `files` collection, under its header, its text prefilled and never decoded;
  a folder is its listing, sealed the same way (`zend/src/files/ingest.rs`,
  `files/listing.rs`). There is no reading conversation, no folder summary
  conversation and no face.
- **The kinds.** The groups that declare `selection: { kind: working_set }` —
  `repo_map/structure` (folders), `code_reading/scopes` (readings),
  `code_reading/guidance` (guides), `code_reading/journals` and
  `code_reading/memories` (journals) — hold no conversations. They are the
  kinds of the collection: each kind's scan policy, its share and its path
  rule (`candle-conversation/src/projection/files_kinds.rs`).
- **Selection.** A question's first reading chooses the dialogue's sections
  through the three phases (`Conversation::choose_files`,
  `provenance/three_phase/chosen.rs`), each window of its reasoning joins the
  files it places (`Conversation::widen_files`), and the model's own index
  decides, step by step, what of the set stands in the range
  (`candle-conversation/src/files/set.rs`, `files/scope/`).
- **The seed.** Each repository's root listing and its anchor documents
  (README, ARCHITECTURE, AGENTS, CLAUDE) are the collection's mandatory files,
  placed whole in every knowledge base the seed dial leaves on, inside the
  range and outside the competition (`zend/src/files/seed.rs`). A dialogue
  forks from no priming chain.

**Every `file_read` runs for real** (§4.5). The page arrives as a tool result
in the dialogue, and a file the turn's loop has read is kept out of the
knowledge base until the next question, so it is never carried twice.

```
[system prompt … # Knowledge Base [ files range: seed, placed sections ]][ dialogue … question ]
```

## 2. What it replaced

The working set first held whole ingest conversations — one reading a file,
one summary a folder — projected as turns between the dialogue's inherited
priming chain and its own turns, each reached through a face, and before that
a fast path that answered a `file_read` with an `in_context` pointer and
locked the reading in. None of that is in the code. The model could not read
files presented as turns (`docs/provenance_system_collection.md` §2).

## 4. The design

### 4.1 Shape

For a target that declares a working set the prompt is:

```
system prompt           fixed sections, journal range, tools range, workspace map
# Knowledge Base        the `files` range: the seed's files, then the placed sections
system_close
dialogue                its own exchanges, by birth
```

- The `files` range is reserved at its full size (`range: { tokens: 360448 }`),
  so the question and the dialogue stand where they stand however much the
  knowledge base holds (`docs/placed_section_layout.md` §3.1, §3.7b).
- A section that enters goes last, beside the question, and nothing placed is
  reordered (`docs/placed_section_layout.md` §3.2).
- Inside the range the kinds compete on one band; the `shares:` of §4.2 do not
  cap them there (`docs/placed_section_layout.md` §3.5).
- The dialogue's own exchanges are placed by birth: the current exchange and
  the newest past exchanges its window holds
  (`candle-conversation/src/projection/dialogue_fill.rs`).

### 4.2 Configuration

On the dialogue layer (`zend/src/prompts/projection.yaml`):

```yaml
  - name: dialogue
    working_set:
      reserve_tokens: 16384      # what arrives between two projections; the slot is the engine's trained window less this
      shares: { readings: 0.12, folders: 0.01, guides: 0.03, journals: 0.06, dialogue: 0.78 }
      beta: 0.2                  # per-piece momentum leak (§4.3)
      min_momentum: 100          # below this a piece is not a pool candidate
      type_shares: …             # §4.10
```

- The block names no seeds. The seed is the `files` collection's mandatory
  files, installed at load (`files::seed::install`,
  `zend/src/session/load/startup.rs`).
- The slot is the model's native 1,048,576 positions
  (`zend/src/model.rs`, `docs/qwen4_35b_a3b.md`). The room the shares divide
  is about 646K: the dialogue's 0.78 is about 500K, the dialogue layer's
  `window: 500000`, and the `files` range holds 360,448 beside it.
- Each `kind: working_set` group names its share: `folders` on
  `repo_map/structure`, `readings` on `code_reading/scopes`, `guides` on
  `code_reading/guidance`, `journals` on `code_reading/journals` and
  `code_reading/memories`.

### 4.3 State and momentum

In zend no kind holds conversations, so this pool is built and places nothing:
the knowledge base is placed as sections (`docs/section_scaffold.md`).

Nothing throttles entry: the pool is chosen again at every observation, and the
strongest pieces that fit enter at once. The swap cap of
`docs/projection_swap_cap.md` binds belief-driven groups, not this pool.

The substrate keeps one `WorkingSet` per dialogue,
`HashMap<TimelineId, WorkingSet>`, in `candle-conversation/src/working_set/`.
Its core state is the members in emission order (`{ timeline, tokens, share,
kind }`) and the momentum of every member and candidate; it also carries the
withheld set, each conversation's last fresh score, the hit momentum
(`docs/hit_driven_projection.md` §7.1), and the slot's held turns.

Membership is chosen from momentum at each `observe`: each kind's strongest
pieces up to `PoolSize::per_kind` whatever they cost, then the strongest of
every kind while `PoolSize::tokens` has room, a typed piece only while its type
is under its share (§4.10). A member chosen again keeps its place; a newcomer
enters after every member already there, strongest first. The substrate knows
each group's share per kind (`Substrate::set_working_set_share`, set at setup
from each `working_set` rule's `share`). Every operation:

| Operation | What happens |
|---|---|
| `observe` | Momentum decays for everything and each scanned conversation adds its fresh score; a conversation whose strength (momentum lifted by its hit momentum) is under `min_momentum` leaves the map. The pool is then chosen again, so a member that ranks out leaves and the gap closes. |
| `remove` | A tombstoned conversation leaves; the gap closes. |
| `withhold` | See §4.5. |

**Momentum is per file and leaks by its own value**:
`m ← (1 − β)·m + fresh`, where `fresh` is the file's best exchange score this
reprojection (the scan already produces per-exchange normalised scores; a max
per timeline is one pass). A file hit steadily settles at `fresh/β`; one left
alone decays geometrically. Below `min_momentum` (config, default 100 — the
noise floor `code_reading/scopes` gates at in `projection.yaml`) a file
is dropped from the map, and only files at or above it are provenance
candidates, so an idle budget stays empty rather than filling with noise.

This is deliberately **not** the RelLeak belief (`belief.rs`). RelLeak leaks by
the group's leader, which is right for picking three tools and wrong here: a
file next to a strong leader is wiped in one step, and every non-leader sits at
its fresh score, so nothing accumulates. Keeping momentum in `WorkingSet` also
sidesteps two properties of the belief carry that would break it — the carry
records only emitted turns, and it is halved at every submit, which in an
agentic flow is every round.

`observe` runs once per reprojection, after the scan
(`observe_working_set`, `candle-conversation/src/scheduler/reproject_prepare.rs`),
and at a question's first reading (`scheduler/first_reading.rs`). Momentum
ranks only who is in the pool and who is out; it never places anyone.

**The knowledge base's sections keep a state of their own.** Beside the
`WorkingSet`, each dialogue has a `FilesSet`
(`candle-conversation/src/files/set.rs`): every scored section's standing, the
range as the last projection placed it, each section's hit momentum this
question (`MOMENTUM_KEEP` 0.75, `files/scope/momentum.rs`), and the files the
turn withheld (§4.5). A question's first reading sets its members
(`FilesSet::choose`), a reasoning window joins more (`FilesSet::widen`), and
the sections held resident are twice the range (`RESIDENT_RANGES`,
`files/scope/resident.rs`).

**Momentum need not survive a restart.** It is a ranking, not a promise; it
stays in-memory and rebuilds from the scan within a few reprojections.

### 4.4 Projection

The knowledge base is one range. The seed's files stand first, whole; the
sections the `FilesSet` holds follow in the order they were placed, and a
newcomer enters last (`candle-conversation/src/projection/project/pipeline/files_splice.rs`,
`docs/placed_section_layout.md` §3.2). Each section is its header and its
sealed text (`docs/section_scaffold.md`); nothing is carved, trimmed or
summarised to fit — a section that does not fit is not placed.

The dialogue follows `system_close`, by birth (§4.1).

### 4.5 Reads — every one runs, and the loop withholds what it read

**There is no screen.** A `file_read` runs and its page is prefilled as the
tool's response, like every other call. There is no `in_context` reply. No
system-prompt rule tells the model that placed content fades or to check an
anchor before stating a fact. `grounding` covers fetching what is not here and
never inventing a file's contents.

**The loop withholds what it read** (`zend::session::withhold_read_files`,
`zend::working_set::corpus::read_files`, `ConversationEngine::files_withhold`).
After a round, every successful `file_read`'s file, at the version the read
returned, is kept out of the dialogue's knowledge base for the rest of the
turn's loop:

1. **Entry is blocked; nothing is evicted.** A withheld file's sections cannot
   be placed, but keep their momentum. A section already placed when the model
   reads its file keeps its place (`FilesSet::withhold`).
2. **The whole file.** A read of any page withholds every section of the file.
3. **Until the next question.** A new user turn clears the set
   (`working_set_clear_withheld`, which clears the `FilesSet`'s too): the
   reads may be summarised away by then, and provenance may bring the file
   back. A resumed round keeps its loop's.
4. **A file the conversation changed withholds nothing**: its read returned
   its own copy, which no section holds.

**Tombstone removes.** `tombstone_timeline` drops the timeline from every
working set, momentum included.

### 4.6 Locks

There are none. Nothing promises the model a file stays placed.

### 4.7 Seeds

The seed is not a list in the `working_set:` block and not a set of pool
members. It is the `files` collection's mandatory files
(`zend/src/files/seed.rs`): each repository's root listing, and its
`ANCHOR_FILES` — `README.md`, `ARCHITECTURE.md` — and `AGENT_FILES` —
`AGENTS.md`, `CLAUDE.md`. They are placed whole, inside the range's budget and
outside its competition. A turn without tools is shown the anchors that
mention no tool and none of the agent files.

### 4.8 Restart

A working set is rebuilt at open: momentum starts empty, and the scan rebuilds
it within a few reprojections. The seed needs no rebuilding: it is the
collection's members.

**Marks are not gather scope.** Dialogue turns in older substrates
carry `working_set:` tags. A turn's tags also name the tag-scoped galleries it
belongs to, and a turn with no tags is what ordinary dialogue is: the untagged
belief gallery selects on it. Every such reader goes through
`marks::gather_tags` / `marks::is_dialogue`, so a turn carrying only those
marks stays dialogue.

### 4.9 Faces

There are none. A section is reached by its key, and what stands where a
reading's timeline stood is the section's `scan_id`
(`candle-conversation/src/files/key.rs`). Nothing writes the substrate's
`face` / `face_of` keys.

### 4.10 Type shares — no kind of document takes the whole budget

**Why.** The leak-free dependency battery (24 questions of the form "where is
`tier_fits` defined and who calls it?", BlackWorld, 2026-11-16) found the
answers drawn from the same few documents nearly every time — `README.md`,
`AGENTS.md`, `ARCHITECTURE.md`, `docs/*.md`, the MCP guides — and almost never
from the code file that answers the question. A hub document matches nearly any
question about the code it describes, so on momentum documents filled the
voluntary budget and the code that ranked below them never entered.

**What.** The dialogue's `working_set:` names types of document and the most of
`PoolSize::tokens` each may hold:

```yaml
      type_shares:
        - name: journals
          files: ['^journals/']
          max_share: 0.15
        - name: docs
          files: ['\.(md|markdown|mdx|txt|rst|adoc)$']
          max_share: 0.35
        - name: config
          files:
            - '\.(ya?ml|toml|json|jsonc|ini|cfg|conf|env|properties)$'
            - '(^|/)(Cargo\.toml|package\.json|pyproject\.toml|go\.mod)$'
          max_share: 0.15
```

`journals` comes first: the journal repository's groups' notes, its memories and
the conversations imported into it are `.yaml` and `.md`, which docs and config
would otherwise take. Measured 2026-12-13 on the battery's twelve architectural
questions whose answer selection never placed: of the 15 files phase 1 ranked
best for each, 36 of 180 were the journal repository's and 22 docs, and for one
question (a13) 11 of its 15.

A unit's type is the first type a pattern of which matches its subject — the
`path` a `code_reading` unit records, `<repo>/<path>`. A unit matching none —
code, tests, kernels, scripts, and every folder — is unbounded. Shares are in
`(0, 1]`, names unique, every pattern must compile; a declaration that breaks
any of those is refused at load (`working_set::TypeShares::new`).

**How it applies.** A share is a cap, not a reservation: it is checked as the
pool is chosen (`WorkingSet::choose`). A typed piece whose type would pass its
share is skipped and the next-best candidate by strength is considered, so a
burst of strong documents can never take the room the code would have.
Because the pool is chosen again at each observation,
a type back over its share loses its weakest members at the next one.
Provenance orders everything inside the caps.

The substrate types each candidate (`Substrate::working_set_candidate`) from the
classifier zend installs at setup beside the groups' shares
(`ConversationEngine::set_working_set_types`), and every member carries its type
and cap.

**Selection holds to the same types.** A question's first reading chooses the
knowledge base through the three phases (`docs/provenance_selection_v2.md`
§9.10), and the types bind its placing fill: a typed file gives a section only
while its type holds no more than `max_share` of the 57,344-token budget
(`formulas::TypeCaps`). Its shortlist is one ranking of every file — a lane
per type placed fewer answers (§9.10). The pool reads each file's type from the same
installed classifier (`Substrate::working_set_type_shares`), and the selection
probe's dump carries it, so an offline evaluation places as production does.

## 5. Constraints and cost

- **The slot.** Qwen4-35B-A3B reads 1,048,576 positions natively
  (`docs/qwen4_35b_a3b.md`); `WorkingSetConfig::slot_window`
  (`candle-conversation/src/working_set/config.rs`) fills the trained window
  less `reserve_tokens`.
- **The pool is the card's** (`PoolSize::for_card`,
  `candle-conversation/src/working_set/pool_size.rs`): 2,000,000 tokens and
  six pieces a kind at 48 GiB and over, 500,000 and four at 20 GiB and over,
  256,000 and four below.
- **The knowledge base is stored at `kv_level: 5`** and its sections are
  sealed once, so placing one costs no decode
  (`zend/src/prompts/projection.yaml`, the `files` collection).

## 6. Code map

| Piece | Where |
|---|---|
| `WorkingSet`: observe / remove / withhold, per-piece momentum | `candle-conversation/src/working_set/state.rs` |
| `WorkingSetConfig` (the `working_set:` block) | `candle-conversation/src/working_set/config.rs` |
| `is_mark`, `is_dialogue` / `gather_tags` | `candle-conversation/src/working_set/marks.rs` |
| Per-dialogue sets on the substrate; `tombstone_timeline` drops from every set | `candle-conversation/src/substrate/registry.rs` (`working_set_*`) |
| `observe` after the scan | `scheduler/reproject_prepare.rs` (`reproject_view_prepare`), `projection/resolver/belief_scoring.rs` (`Conversation::observe_working_set`), `projection/working_set_observe.rs` |
| `working_set` selection rule, `WorkingSetShare` | `projection/schema/selection.rs`, `projection/yaml/parse_groups.rs` |
| Pool size by card; per-kind fill shares; type shares | `candle-conversation/src/working_set/pool_size.rs`, `fill_shares.rs`, `type_shares.rs` |
| Filling the groups; off the flexbox, emitted verbatim | `projection/project/pipeline/sink.rs` (Step 4b), `projection/working_set_pick.rs` |
| The dialogue group holds lineage + its own turns; members per group | `projection/resolver/targeted_read.rs` (`TargetedRead::group_turns`, `working_set_members`) |
| Withheld files: the set of files a turn's loop read for real, kept out of its knowledge base | `candle-conversation/src/substrate/files_sets.rs` (`files_withhold`, `files_clear_withheld`), `substrate/registry.rs` / `engine/retrieval.rs` (`files_withhold`, `working_set_clear_withheld`) |
| Which of the knowledge base's files a turn's reads name, and the bodies its tool responses carry | `zend/src/working_set/corpus.rs` (`read_files`), `zend/src/working_set/coverage.rs` (`response_bodies`) |
| The dialogue layer's `working_set:` block | `zend/src/working_set.rs` (`dialogue_config`) |
| The seed: the collection's mandatory files | `zend/src/files/seed.rs` |
| The knowledge base's sections: standing, range, hit momentum, withheld files | `candle-conversation/src/files/set.rs`, `files/scope/` |
| Choosing the sections: first reading, reasoning windows | `candle-conversation/src/provenance/three_phase/chosen.rs` (`choose_files`, `widen_files`), `scheduler/first_reading.rs`, `scheduler/reasoning_widen.rs` |
| The kinds: each `kind: working_set` group as a kind of the collection | `candle-conversation/src/projection/files_kinds.rs` |
| Cutting and sealing a file's sections | `zend/src/code_read/`, `zend/src/files/` |
| Open, the read files withheld after each round, cleared at a new question | `zend/src/session/inference_stream/stream_turn.rs` (`run_inference_stream`), `zend/src/session/working_reads.rs` (`withhold_read_files`) |
| Layer config | `zend/src/prompts/projection.yaml` |
| `face_of` / `unit_of`, read only | `candle-conversation/src/substrate/faces.rs` |

## 7. Tests (CPU unless marked)

- `WorkingSet` (`working_set/state.rs`): the strongest candidates enter at once
  while the pool has room and a newcomer enters at the end; each kind holds
  its `per_kind` minimum; a member ranked out or faded leaves and the gap
  closes; hit momentum leaks and leaves; a
  withheld file keeps its momentum but does not enter; a tombstoned timeline
  leaves the set.
- Shares: the caps are the shares of the room, and shares that do not make the
  room are refused (`working_set/fill_shares.rs`); a subject is the first type
  it matches, and a bad declaration is refused (`working_set/type_shares.rs`).
- Selection (`projection/working_set_tests.rs`): members emit whole, in the
  set's order, at their momentum.
- Marks: a dialogue turn carrying only `working_set:` marks is still dialogue.

## 8. Decisions

| # | Question | Decided |
|---|---|---|
| D1 | The slot | The model's native window less the reserve (`WorkingSetConfig::slot_window`); on Qwen4-35B-A3B that is 1,048,576 less 16,384. |
| D2–D4 | Locks | There are none (§4.6). |
| D5 | Where the knowledge base sits | The `files` range, last in the system prompt, ahead of the dialogue. |
| D6 | Tool rounds | `in_tool_rounds: true`; ingestion unchanged. |
| D7 | Provenance unit | A section: a file cut where `file_read` pages it, placed whole or not at all (`docs/placed_section_layout.md` §3.5). |
| D8 | Seed | The `files` collection's mandatory files (`zend/src/files/seed.rs`). |
| D9 | Fade rate | Per-piece momentum at β 0.2, leaking by its own value; a section's hit momentum keeps 0.75 a step. |
| D10 | Default budget | The pool is the card's (`PoolSize`); the `shares:` are readings 12%, folders 1%, guides 3%, journals 6%, dialogue 78% of the room. |
| D11 | Momentum store | In `WorkingSet` and `FilesSet`, not the belief carry; in-memory. |
| D12 | Restart | Nothing is restored: momentum rebuilds from the scan. |
| D13 | Folder vs file budget | Each kind holds its `per_kind` minimum in the pool. |
| D14 | A file decaying out under an `in_context` reply | No reply says `in_context`: every read runs (§4.5). |
| D16 | A selected section that cannot be made hot | Not placed; nothing placed is a promise. |
| D17 | Provenance floor | `min_momentum: 100`. |

## 9. Deliberately not done

- **No persistence of momentum.** It is a ranking, and rebuilds from the scan
  within a few reprojections.
- **No rewriting of old replies.** An `in_context` sealed while the screen
  existed stays as it was.
