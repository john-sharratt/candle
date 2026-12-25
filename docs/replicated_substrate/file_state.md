*An appendix of [Replicated substrate: zend, npcd and agents as members of the gateway](../replicated_substrate.md).*

## 10. File state as VFS, published through git

### 10.1 zend repositories

zend already holds a conversation's edits as `VfsEvent` and `VfsTombstone` records
(§1.4), so they replicate with no further change. A conversation that moves carries its
uncommitted work to the new member.

Reads fall through to a lower layer: the branch read through git at the pinned base
(`zend-vfs/src/vfs/mod.rs`). The member serving the conversation therefore needs
that base commit. A commit is always pushed to `origin` when it lands
(`zend-vfs/src/work/commit.rs`), and a repository's packs and branches replicate as
substrate records, so each member reads the commits it needs from its log
(`docs/substrate_git.md`, which replaced the per-member origin watch that fetched every
branch on a change).

A member whose manifest lacks one of the conversation's repositories cannot serve it.
`HELLO.repos` lists the manifest's repositories and their origin URLs, and `Sticky` and
`Best` consider only members that hold every repository the conversation names.

### 10.2 zend uploads

Uploads are not files in `substrate/conv-files/`: a folder an older daemon left is
taken in once at startup and removed (`zend/src/legacy_uploads.rs`).
Each one is a `ReplaceBinary` delta (`zend-vfs/src/file_delta.rs`) in the
conversation's `uploads` store, the folder repository that already exists
(`docs/zend_workspace_execution.md` §3.2), and so it replicates as a `VfsEvent`. The
store's 10 MiB cap (`MAX_BYTES` in `zend-vfs/src/vfs/limits.rs`) applies, and an upload past it is
refused with the cap named.

### 10.3 npcd: an operation-scoped store over the mind repository

The mind folder is a git repository (`docs/the_effector.md`). npcd holds a `zend-vfs`
store over it.

**The mind is a repository the agents hold** (`npcd/src/mind/mod.rs`), named the way
zend names a repository in its workspace: `--mind-repo <name>` (`mind_repo:` in
`motherd.yaml`), its record the branch `--mind-branch` (default `main`). So the machine
that runs inference needs neither the repository nor a way to its origin; an agent
anywhere in the cluster — or, with no cluster, the one in the process — holds the
checkout and the credentials (§11). The design of how a member holds it is
`docs/substrate_git.md` (§8, §9), which supersedes the working-tree mirror this section
first described:

- **From the substrate.** The repository's packs and branches are records in the
  substrate, which replicate (§6), and the mind's files are read at a commit from the
  in-process object database (`MindRepo::Substrate`). No folder and no `git` program is
  involved on a member, and every reader of the mind moves to the new commit when the
  branch does (`Mind::replace`).
- **Through agents.** Its fetches go through an agent holding `<name>`
  (`agent::fetcher::AgentFetch`: the fetch job of §11.4), its pushes through one with
  push rights (`AgentPush`), both set when the member loads (`npcd/src/engine/runtime/loader.rs`).
  While no agent answers, a publish waits as §10.3 already describes.
- **First start.** A member whose log holds no such repository pulls it once through an
  agent at load and takes it in there, in process, before the schema and the libraries
  are built from it.

**The work belongs to the operation, not to the mission.** An operation is one piece of
work carried through a workflow (`docs/npcd_workflows.md`): a story written, read,
reviewed, fixed and checked. The table offers its steps one at a time, and each step on
offer is a mission of its own (`Operation::offered`, `npcd/src/sim/operations.rs`;
`offer_step`, `npcd/src/engine/mission_gen/run.rs`). A store per mission would
lose the draft between the writer's mission and the reviewer's. So the store is the
operation's, and every mission that carries one of its steps works in it.

**The store.**

- Each **operation** owns one store. Its `TimelineId` is
  `hash("operation" ‖ world id ‖ operation id)`, so every member names it the same way.
  Operation ids are allocated by the world's authority alone (`Operations::open`,
  `npcd/src/sim/operations.rs`), so they are unique within a world.
- The store's lower layer is the mind repository at the commit pinned when the operation
  **opened**. Its upper layer holds every edit any step has made, in order.
- The store lives as long as the operation. Its `VfsEvent`s replicate like any record,
  so a step taken on another machine, by a character leased there, sees the edits of the
  steps before it.

**What a character reads.**

- A character carrying a mission reads and writes the mind **through the store of the
  operation that mission is a step of** (`Mission::operation`,
  `npcd/src/engine/mission/lifecycle.rs`). The bench's file acts
  (`npcd/src/engine/bench.rs`) and every mind read under `Within` are routed
  through it.
- The table's own steps read the same store. The `reading` decode, and the `committed`
  and `changed` checks, judge the operation's document as the store holds it, and
  `Operation::found` is taken from the store.
- A character with no mission reads the published mind at the current `origin` tip.
- **Changing mission changes what a character sees** only when the new mission is a step
  of a different operation. A writer's draft is in front of the reviewer, the fixer and
  the checker of the same operation, and of no one else.

**The bench.** `Bench::commit` writes nothing to disk
(`Bench::commit`, `npcd/src/sim/bench.rs`). It records the change into the operation's store, so
it replicates as a `VfsEvent`. Its collision check (in `bench.rs`) compares against
the store, where the operation's earlier steps are what moved the document.

**Nothing unverified reaches the record.** Every step commits into the operation's
store, never into the mind folder, so the three mechanisms that kept half-finished work
out of the way there are gone:

- **`held_drafts`** kept unsettled operations'
  documents out of memory ingest. The mind now holds only published work, so the
  ingest has nothing to hold back.
- **`on-failed: set-aside`** moved a failed draft out of the record, and **`restore`**
  wrote back what a corrected document said before (`Sim::set_aside_failed`).
  A failed operation never reaches the record, so both
  become *discard the store*. The workflow format's `on-failed` therefore takes
  `discard` or `keep`:
  - `discard`, the default, drops the store when the run fails;
  - `keep` leaves it, unpublished, for an operator to reopen from the operations tab.

  `reopen` resumes on a kept store. On a discarded one, it starts a fresh store at the
  current tip.
- **`Operation::before`** existed only to restore, and is gone.

**Publishing is the workflow's last step, after verification.**

The archive floor is where a verified piece enters the record. Publishing is an
operation step like any other, so it runs only once the workflow's verification has
passed:

- **The step.** Each workflow that changes the record ends in a `publish` step taken at
  the merge table:

  ```yaml
      canon:
        by: another
        next:
          pass: publish
          reject: fix
      publish:
        by: maker
        desk: merge-table
        edits: optional          # only to resolve a conflict
        tools: [merge_status, merge_sync, merge_publish]
        checks: [published]      # the step stands once the store has landed on main
        next: done
  ```

  In today's pipeline (`docs/npcd_workflows_current.yaml`), `story` and `life-event`
  publish after `canon: pass`, and `correction`, which has no canon check, publishes
  after its last check passes.
- **Only a publish step leads to `done`.** That is a load error otherwise
  (`npcd/src/engine/workflow/validate.rs`). It is what makes "after verification" a rule
  of the format rather than a habit of whoever writes the YAML.
- **A step may name its own `desk`.** The workflow format has `desk` as a step key,
  overriding the workflow's desk for that step. `offer_step` builds each step's mission
  at the workflow's desk by default (`mission_gen/run.rs`), so a step at the merge
  table needs the key. The story is written at the story desk; its publish step sends a
  Maker down to the archive floor.
- **The Maker solves a conflict at the publish bench.** A conflict means the record
  moved under the operation at lines it changed: another operation published there
  first, or the same operation was published from the other side of a partition (§9.4).
  The merge table is a bench like the story desk:
  1. `merge_publish` is refused, naming the conflicting paths.
  2. `merge_sync` brings the record's newer commit into the store, with the overlapping
     hunks marked in the document.
  3. The Maker reads them, edits the document at the bench until no marker is left,
     and commits it into the store.
  4. It publishes again.

  The step's `published` check holds it open until the store lands. A Maker that cannot
  resolve it reports `stuck`, and the step goes to another Maker, as every actor step
  does. Nothing goes back through verification: the operation's own verified text is
  what is being merged, and a record that moved only at other lines merges with no
  conflict at all.

**The archive floor and its acts.**

- A new level, `vault-archive` (ordinal 8), joins the building through its `contains:`
  list and a lift portal (`npc-map/maps/creators-vault.yaml`).
- Its archive room holds a station part, `merge-table`.
- Its acts, with the namespace `archive` (`npcd/src/effector/namespace.rs`), are:
  - `merge_status`: what the operation's store changes against its base, and whether it
    merges cleanly with the record as it stands;
  - `merge_publish`: publish the operation's store, or refuse with the conflicting
    paths;
  - `merge_sync`: bring the record's newer commit into the store, with each overlapping
    hunk marked in the document for the Maker to resolve at the bench. The bench's own
    file acts edit and commit the result.

  There is no abandon act. A failed or cancelled operation's store is discarded by the
  engine, as `on-failed` says.
- Their handlers are in `npcd/src/engine/archive.rs`, reached from `work::perform`
  (`npcd/src/engine/work/dispatch.rs`), over the git work of `npcd/src/opstore/merge/`
  (`status.rs`, `sync.rs`, `publish.rs`). The level and the part are YAML under the
  world's map directory (`npc-map/maps/vault-archive.yaml`,
  `npc-map/maps/parts/merge-table.yaml`).
- `merge_publish` lands the operation's store on the record as **one commit on the
  store's base**, pushed under a lease on what the record held when the commit began
  (`npcd/src/opstore/merge/publish.rs`). A record that moved since the base is merged into
  the store first when it merges cleanly, and the commit lands on top of it; one that
  moved at the lines the store changes is refused with the paths. There is no operation
  branch: the record is the mind's branch on `origin`, as it is for zend's `land`. The
  member builds the commit in its in-process object database of the mind; only the push
  needs credentials, and it goes through an agent holding the mind with push rights
  (§11.4, `AgentPush`), or, for a mind folder given with `--mind` and no cluster, through
  that folder's own checkout. The commit message
  names the operation, its document and every step's taker, from its run history.
- **On success** the store's base moves to the merged commit and its published paths are
  tombstoned, which is zend's `land` behaviour (`zend-vfs/src/work/commit.rs`).
  The run reaches `done`, and the store is dropped with the operation's settlement.
- **Every member's mind follows the record** (`docs/substrate_git.md` §8.2). The
  published commit reaches every member as records in the substrate, so each reads the
  same tip at the same point in its log; when the branch moves, every reader of the mind
  moves with it. Each time it does, the watcher ingests what changed
  (`npcd/src/engine/watcher.rs`) and the worlds and personalities are read again.

**When git cannot be reached, the step waits and is tried again.** A publish needs
`origin` and an agent to push with (§11.4). Either can be unreachable: `origin` is down,
no agent is connected, or the world runs in disconnected mode on a member with no
in-process agent (§9.4).

- **The attempt fails without settling anything.** `merge_publish` answers with the
  reason, and the run stays on `publish`. It is neither an outcome nor a stuck report,
  so it routes nowhere and counts toward neither `send-backs` nor `stuck-limit`.
- **The step is offered again 30 minutes later** (`RETRY_AFTER_MS`). The operation records a
  `retry` with the time it is due (`Retry::at_ms`), and
  the table does not offer its step before then. The operations tab shows the wait and
  the last reason, and an operator can offer the step at once.
- **The store keeps the work meanwhile.** Nothing about the operation changes but the
  time, so a publish that fails for an hour is published intact once git is back.
- **The wait is fixed at 30 minutes**, the same on every world and member, so a
  disconnected world needs nothing from a gateway to keep it.

**Duplicates are git's to handle.** In a partition, the same operation can be carried
to `publish` on both sides: by the authoritative world, and by a disconnected one with
its own copy (§9.4). Nothing tracks that.
- If both wrote the same text, the second publish merges as a no-op.
- If they differ, the second publisher meets a conflict and solves it at the bench like
  any other.

**Other npcd content.**

- **Admin writes are drafts** (`npcd/src/drafts/`). Everything an admin writes to the
  mind through the console — a world or personality (`PUT /v1/world/:wid`,
  `/v1/personality/:aid`, the world's clock), a corpus entry or its fields
  (`/v1/mind/entry`, `/v1/mind/fields`), a life (every `/v1/life/:who` write and the
  generation ladder) and a reshaped map (`/reshape/:world`) — becomes `VfsEvent`s on the
  admin's own **authoring store**:
  - One store per account, owned by the account's public id (`u_…`, what its characters
    are owned by). Its `TimelineId` is `hash("author" ‖ id)`. A reshape asked for
    through a character's token is a write of that character's owner.
  - The admin reads the published mind as it stands, with their own drafts laid over it,
    in every listing and document read; everyone else reads the published mind. The
    drafts are made on the commit the store held when the first of them was written, and
    an empty store takes the record as it stands again.
  - A world or personality is rendered against the text the author sees, so its comments
    survive (`npcd/src/registry/authored.rs`). A life's plan and every document it
    writes are one commit.
  - The console's **Publish** (`POST /v1/mind/publish`) runs the same merge as
    `merge_publish`, with the commit message naming the account and every drafted path.
    A conflict is refused with its paths (`409`); **Sync** (`POST /v1/mind/sync`) brings
    the record's newer text in with each overlap marked, and the author settles the marks
    in the editor and publishes again. **Discard** (`DELETE /v1/mind/drafts`) drops them;
    `GET /v1/mind/drafts` lists them.
  - Over a mind folder that is not a git repository there is no record to land on, and
    an admin's write is the file itself, read again at once.
- **Accounts** become `CustomObject account/<key>` records, `<key>` the first 128 bits of
  `SHA-256(issuer ‖ 0 ‖ subject)`. A daemon's old `accounts/` folder is taken in once at
  startup and removed.
- **Images** become a new content-addressed `Blob` record (tag 29): its payload the
  SHA-256 and then the bytes, its header key the hash's first sixteen bytes. An image's id
  is `<sha256-hex>.<ext>`, and `portrait_image_id` names it. A daemon's old `images/`
  folder is taken in once at startup, and every character's portrait pointing at an old
  id is pointed at the blob it became.

  Of two records of one hash — the same bytes written again, or by another member — the
  greater stamp is the live one, as for any key (§6.5); the blob index
  (`persistence/blob/index.rs`) holds it, and the accounting counts the other dead.

  **A blob is retired by a tombstone**: the custom object `blob/<32 hex>` — the key's
  first 128 bits, as the header names the blob — marked ceased
  (`SharedSubstrate::retire_blob`). It is a keyed tombstone like any other: it replicates,
  wins by stamp, and expires by §6.8's two conditions. It kills every record of its blob
  that it outranks, and only those, so the order a blob and its tombstone arrive in does
  not matter (§6.9), and the same bytes written after it — a portrait uploaded from a
  picture that was retired — are a newer record and live. A killed blob leaves the index
  and is counted dead, so it reads as absent at once, and the next compaction, or
  maintenance pass over its segment, does not carry it. npcd retires the pictures drawn
  for a conversation 24 hours after they are drawn (`mcp_app.md` §4).
- **Device tokens** stay local. They authenticate a device to the one machine it was
  issued on.

### 10.4 Ingest happens once

Each zend ingests its own workspace (D10). Branch ingest keys a unit by content —
repository, path and blob id (`zend/src/branch_ingest/mod.rs`). It plans each layer
against what that layer already holds (`branch_ingest::plan`), and what a layer holds
is its ingested units, which are substrate records and replicate. So a member skips any
unit another member has already ingested, with no ledger of its own: the replicated
units are the ledger.

A unit nobody has finished is leased before it is read (`zend/src/ingest_lease.rs`),
under the key `ingest/<content key>`. The member the vote names reads it. Every other
member that found the same unit leaves it and takes the next unread one, and the
conversation arrives with replication. Each lease is only that one file or folder, so
the members that are up read different units at the same time: a startup splits the
unread backlog across them, and each unit is still read once.
The holder renews the lease until the reading finishes or is abandoned, then hands
it back with how far its own writes reach. The next member to take the unit waits
for those writes and reads it only when the content key is still absent — a holder
that died mid-reading leaves the unit for someone else, and a holder that finished
leaves nothing to read. A member that is not joined cannot propose, so it reads the
unit itself.

A unit's **calibration** is leased the same way, under `calibrate/<marker>`
(`ingest_lease::share_calibration`). A calibration replicates like the reading, so a
member's catch-up pass (`zend/src/calibrate/run.rs`) plans only the units nobody has
calibrated — but every member plans that same set from the same substrate, and
unleased each one calibrated all of it: on 2026-10-31 BlackWorld and WhiteWorld both
took the same fifteen code_reading units at startup, and WhiteWorld's copy — 24
questions a unit, each in a conversation of its own — filled its 24 GB card with
conversations it could not admit while BlackWorld's had already sealed. The member
the vote names calibrates the unit; another leaves it and counts it `left`, still
owed, and one that takes the lease to find the calibration already there counts it
`elsewhere`, paid; a calibration handed back is looked for again before it is asked
for twice. Left units pay nothing because nothing is known to have calibrated them:
a vote that cannot finish — the cluster socket dropping, as each gateway restart
drops it — also leaves the unit, and counted paid, a member with no other settled
1,669 units no one calibrated (BlackWorld, 2026-12-19). A unit
calibrated as its ingest commits it is already under that reading's `ingest/` lease.

**A lease is held only while its work moves.** The holder renews on a timer, so a
lease lasts exactly as long as the reading or calibration waiting under it — and every
one of those waits gives its turn up once the turn has made no progress for a minute
(`candle-conversation/src/handle.rs` `STALL`): no token decoded, no prefill chunk run.
Being told it is still queued is not progress. Without that limit a member whose card
was full held its units for as long as the card stayed full: on 2026-11-11 WhiteWorld,
its 24 GB card carrying every character, held 48 calibration leases — one per thread
of its pass — for over an hour with none admitted, and BlackWorld's idle 72 GB card,
whose own pass found all 48 `elsewhere`, did nothing. A wait given up drops its turn,
which withdraws it from the scheduler, and the unit's lease goes back with it; the
next pass of whichever member takes the lease does the work. A batch — a calibration's
questions — moves while any of its turns moves, so a question queued behind running
siblings is not given up.

Two members can still both finish a reading: one was not joined, or both passed the
grant. Both units' conversations arrive everywhere. **The conversation whose first
turn has the lower version stamp (§6.2) holds the unit**, the timeline breaking a
tie — unless every one records its model's quantization, when the highest holds and
the stamp breaks a tie (`holder_of`) — and the planner tombstones the other
(`zend/src/branch_ingest/plan.rs`) — the
same choice on every member in any arrival order, since the stamps and timelines
are the records' own. Compaction then drops the tombstoned conversation's records,
as it drops any record §6.5 makes dead. Unlike two turns at one index (§6.6), two
ingests of one unit are the same content twice, so keeping one loses nothing.

npcd's mind ingest is done only by the authority of the world that reads the mind, by
the same rule.

**A member may take no unit at all** (`zend/src/ingest_holdoff.rs`), for either of two
reasons, both checked before a lease is asked for, so every reading, calibration and
face lease is left as one another member holds is:

- **Its ingest is off** — `ingest: false` in a tenant's section of `motherd.yaml`, or
  `--no-ingest`. zend then leaves every unit to the others and replicates their
  readings; npcd writes none of the mind's documents or lives at its start and reads
  what another member wrote. A member whose card runs the cast turns it off, as one
  turns `characters` off (§9.5). With no cluster there is nobody to leave it to, and
  the start is refused.
- **One of its readings failed or stalled a moment ago.** The lease goes back as the
  reading ends; the member then takes no new unit for a minute
  (`FAILURE_COOLDOWN`), because a card too full to move one turn fails the next unit
  the same way. On 2026-11-21 WhiteWorld held seven folders' leases through a
  25-minute pass that committed none, took all seven again on the next pass, and
  BlackWorld, idle, was refused every one. Readings already holding a lease go on.
  The cooldown was ten minutes until 2026-12-17, when a busy card's stalls — moving
  again within half a minute each time — held WhiteWorld's ingest off for up to fifty
  minutes in two: a stalled unit's lease goes back as its reading ends whatever the
  cooldown, so the minute need only outlast that.

---

