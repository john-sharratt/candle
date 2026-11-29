# Journals as markdown

**Status:** design, 2026-11-29. Not built.

The journals repository (`john-sharratt/journals`, `docs/memory_backbone.md`)
keeps every journal as a folder of YAML: a `journal.yaml` and one file per
entry. This changes each journal to **one markdown file**, the way the
`memories/` files are kept: a short frontmatter, then the summary, then one
bullet a line. A journal reads as a document, and a model can be handed one
whole.

## 1. Why

Today's store, measured on 2026-11-29:

- **6,834 files for 133 journals** (13 MB): 6,693 entry files, one YAML file
  each, plus `archive/<period>/` folders of further entry files.
- **Machinery beside the memory.** A `journal.yaml` holds, besides its name and
  cue: the summary's fingerprint, build time, line and child counts and a list
  of cited line ids per sentence; and, for a conversation, `activity:` — one
  record per tool call it made (`image_generate`, `remove_background`, …),
  which the gateway's logs already hold.
- **Each entry repeats its frame**: `at`, `kind`, `account`, `by`, `speaker`
  and a terms block, around a sentence of text.

The memory files carry the same kind of knowledge in a form that reads: a
frontmatter that says when to open the file, and facts as bullets, each tagged
with how it is known and where it came from.

## 2. The layout

A journal is still a folder, so the tree, its paths and its sub-journals keep
their shape. Inside the folder, **`journal.md`** replaces `journal.yaml` and
every entry file; each folded period is one file, `archive/<period>.md`.

```
groups/zen/journal.md                         the master
groups/zen/topics/candle/journal.md
groups/zen/topics/candle/archive/2026-10.md   a folded period
groups/zen/topics/candle/cluster/journal.md
groups/zen/conversations/2026-11-29-1044-claude-code/journal.md
```

`group.yaml`, `person.yaml` and the group's `README.md` are unchanged.

## 3. `journal.md`

```markdown
---
cue: open for the candle fork — the inference engine, its cluster, Zen Code and the papers
created: 2026-05-13T12:41:14Z
repo: candle
links:
  - {name: zen, to: people/zen, cue: open for Zen itself}
summarised: e5862399
---
The candle fork is John's Rust ML framework implementing an unbounded-context
inference engine…

- 2026-11-01 23:23 john: Noticed the democratic-ai doc task was started twice on T:democratic-ai. ^b519
- 2026-11-03 22:15 john: Planned work: expose MCP tools for branch-aware file reads. ^07cb
- 2026-11-29 21:40 john [concluded · src: docs/fork_and_merge.md §11.7]: Fork-and-merge step 2 is built. ^3e1a
- 2026-11-29 22:05 worker [proposed · until 2026-12-31]: … ^9c40
- 2026-11-29 22:10 john [replaces ^07cb]: The branch-aware reads are built. ^41dd
```

### 3.1 Frontmatter

YAML, only the fields that are set:

| Field | Was | |
|---|---|---|
| `cue` | `cue` | when to open it; a fixed journal's is in code and not written |
| `created` | `created` | |
| `closed` | `closed` | a conversation, thread or task that ended |
| `folded` | `folded` | `true` when left out of its parent's index |
| `repo` | `repo` | the repository a topic is |
| `links` | `refs` | `{name, to, cue}` each |
| `speaker`, `about` | `focus` | a conversation's focus |
| `summarised` | `summary.over` | the fingerprint of the lines the summary was built over, 8 hex digits |
| `digest` | `summary.digest` | a root's short form for voice clients |
| `sensitivity` | — | who may be told it: `public`, `general` or `confidential` (`journals::memories::Sensitivity`, `docs/memories.md` §1.3); `general` when left out, a value that names no level read as `confidential` |

**Dropped:** `name` (it is the folder's), the summary's `built`, `lines`,
`children`, `stale` and per-sentence `cites`, and a conversation's
`activity`. A summary is stale when the lines' fingerprint is no longer
`summarised`, which the service computes on load.

### 3.2 The summary

Every paragraph between the frontmatter and the first line is the summary:
zend's, plain prose, no ids. None is written when there is none.

### 3.3 A line

```
- <yyyy-mm-dd hh:mm> <who>[ [<terms>]]: <text> ^<xxxx>
```

- **When**: the minute, UTC. A line's id is that minute and the four hex digits
  after `^`, so `topics/candle#2026-11-01-2323-b519` names the first line
  above, as it does today.
- **Who** wrote it, one token: the account (`john`); `john/yen` when the
  conversation's speaker was not the account's person; `server`, `zend`,
  `npcd` or `worker` for those writers.
- **Terms**, in one bracket, `·`-separated, each only when set: `concluded`,
  `src: <source>`, `until <date or stamp>`, `replaces ^<xxxx>`, `proposed`,
  `fold <period>` or `fold <child>` for a fold, `felt <kind>[ <about>]` for a
  bot's experience.
- **Text** runs to the id. A line whose text spans several lines continues on
  lines indented two spaces; the id ends the last.

Lines are in the order written. Within one minute, file order is the order.

### 3.4 An archive

`archive/<period>.md` holds the lines of a folded period, as bullets, with no
frontmatter and no summary.

## 4. Concurrent writes

One file a journal means two writers appending at once touch one file.

- **The service** never merges: a write that loses the race to origin is
  replayed onto origin's new head as the operation it was (`store::replay`),
  so it lands after the other.
- **Every other writer** — a hand edit, a job's push, npcd's own clone — is
  merged by git's `union` driver, which keeps both sides' lines. The
  repository's `.gitattributes` says so:

  ```
  *.md merge=union text eol=lf
  *.yaml text eol=lf
  ```

  A union merge can also keep both sides of a change to the same line — two
  summaries, or two edits of one line. `journals check` reports a journal with
  two summaries or a repeated id, and the service's next write of it keeps the
  newer.

## 5. What else changes with it

- **Conversations can be recorded by hand.** A member's AI may create a
  conversation journal with `journal_create` (today only the connector's
  numbered mode may), and `conversations` keeps every child live and indexes
  the most recent ten, as `bots` does, instead of folding past ten. The
  claude.ai history (2026-11-29, 1593 conversations) is recorded this way.
- **`memories/`** stays beside the journals, no journal's
  (`docs/memory_backbone.md` §3).

## 6. Migration

`journals migrate <dir>` rewrites a repository in place: each folder's
`journal.yaml`, entry files and archive folders become its `journal.md` and
`archive/<period>.md`, every line's id kept, and adds the `.gitattributes`.
Its result is checked with `journals check` — every journal, line and id the
YAML held is in the markdown, and nothing else — before it is committed as
one commit. The service reads and writes only markdown from the deploy that
carries it; the migration commit is pushed in the same window.
