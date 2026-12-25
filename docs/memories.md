# Memories

**Status:** built, except the sensitivity filter (§1.3). Designed 2026-11-29.

What the household's assistants remember of the people they talk to and what
those people are about, kept as markdown files beside the journals
(`john-sharratt/journals`, `memories/`), shared by **zend** and **npcd's Zen**:
both read every memory, and both keep them — add, edit, remove — through the
same tools. A journal is what was said and done, in order; a memory is what is
known now, one fact a line, kept current.

The first memories are claude.ai's, as exported on 2026-11-29.

## 1. The files

```
memories/
  profile/profile.md        who the household's people are
  profile/preferences.md    how they like to be answered and worked with
  profile/history.md        what the conversations established, as prose
  people/ben.md             a person each
  areas/zend.md             an ongoing project, role or build each
  topics/wine.md            a standing interest or subject each
```

### 1.1 Categories

A memory is `<category>/<name>`. The categories are **fixed** in code, and the
memory tools' `category` argument is an enum over them, so the grammar a model
calls under cannot name another:

| Category | Holds |
|---|---|
| `profile` | who the household's people are as a whole, how they like to work, and the history the conversations established |
| `people` | one person each: who they are, how they relate to the household, what to know when they come up |
| `areas` | one ongoing project, role, build or responsibility each: what it is, where it stands, what was decided |
| `topics` | one standing interest or subject each: preferences, what is owned, what is wanted |

A name is kebab-case, at most 40 characters.

### 1.2 A memory file

```markdown
---
name: aquarium
description: John's paludarium and planned open aquarium; read for aquarium or paludarium questions
sources: [chat]
aliases: [planted tank, paludarium]
---

- [stated] Paludarium tank chosen (late Sept 2026): Reptile One RTF-600HT on a ROC-600 cabinet [s:53410ce01fbc57cb]
- [stated] Wants no 240 V going into the water — pumps must be low-voltage
```

- **Frontmatter**: `name` (the file's), `description` — what it holds and when
  to read it, the line every index shows — `sources`, `aliases`, and
  `sensitivity` (§1.3).
- **Facts**: one bullet each, `- [<how>] <text>`, optionally ending
  `[s:<id>,…]` for where it came from. `how` is `stated` (somebody said it)
  or `inferred` (an assistant concluded it). A fact is addressed by its
  number in the file, from 1.
- **Prose**: a file may hold paragraphs and headings instead of, or as well
  as, facts (`profile/history.md` is prose). They are kept as written and
  never numbered.

`journals::memories` parses and renders a file. Rendering a parsed file gives
back its bytes exactly when nothing was changed.

### 1.3 Sensitivity

Who may be told a memory, or a conversation (`docs/journal_markdown.md`
§3.1), written in its frontmatter as `sensitivity: <level>`. The levels are
fixed in code (`journals::memories::Sensitivity`):

| Level | Who may be told it |
|---|---|
| `public` | anyone, outside the household too |
| `general` | anyone in the household — what a file with no label is |
| `confidential` | only the one it belongs to, and never volunteered |

A value that names no level is read as `confidential`, so a mistyped label
tells fewer people, never more. The label is written only when it is not
`general`. `memory_read` shows it beside a memory's name wherever the memory
is listed or read, and `memory_add` takes it, as `sensitivity`, when it opens
a memory; a memory's label is set when it is opened, or by hand.

**Nothing filters on it yet**: every reader is told every memory as before.
A filter that compares the label with who is asking comes after. The
claude.ai memories and conversations that hold health, finances, personal
security or an employer's confidential matters are `confidential` (19 files,
2026-11-30).

## 2. The store

`memories/` is no journal's: the tree never reads it (`docs/memory_backbone.md`
§3). The journals `Store` reads its files and writes them as one commit onto
the service's head (`Store::write_memories`), as it writes the diaries; a
commit carries the trailer `Journal-Memories: update`, and a replay onto a
moved origin carries its files onto the newer base, the last write of a file
standing. Every other writer's merge is git's `union` driver
(`docs/journal_markdown.md` §4).

## 3. The tools

**One implementation, reached three ways.** zend's `mcp::tools::memory`
runs every call, as a person, over `Shelf` (`journals::memories`):

- **The MCP connector** calls it directly, as the caller's person; a guest
  reaches none of it. `memory_read` and `memory_grep` only read, so a private
  conversation may call them; the writes may not.
- **Zend's own conversations** call the forwarders of `zend_tools`
  (`tools::memory`, definitions `memory_*.yaml`), which hand the call to the
  daemon's operations runner (`mcp::ops_tools`): any member's, as the person
  the conversation is with, and a write from a turn that read content from
  outside waits for that person's approval, as a journal write does.
- **npcd's Zen** reaches them as acts (`reaches: memories`, §5), each called
  on zend's `/v1/mcp` as Zen — the person `zen` — through the gateway.
The tools:

| Tool | Does |
|---|---|
| `memory_read {category?, name?}` | no argument: every category with its memories and their descriptions; a category: its memories; a memory: its whole file, facts numbered |
| `memory_grep {pattern, category?}` | the facts and prose lines that hold `pattern`, ignoring case, each with its memory and number |
| `memory_add {category, name, fact, how?, description?, sensitivity?}` | adds a fact to a memory, opening the memory when it is new — then `description` is required, and `sensitivity` labels it (§1.3) |
| `memory_edit {category, name, fact, text}` | rewrites fact number `fact` |
| `memory_remove {category, name, fact?}` | removes fact number `fact`, or with no `fact` the whole memory |

A write that changes nothing is refused. Writes are the memories' own
commits, never a journal's.

The `memories` guide (`mcp/src/guides/memories.md`) says what a memory is for
against a journal, which category a fact belongs in, and to edit a fact that
changed rather than add a second.

## 4. zend

zend's workspace holds the journals checkout, so every memory file is already
a `code_reading` unit. A group of its own, `memories`, draws `journals/memories/`
out of `scopes` as `guidance` draws the guides, scanned as its own competition
and placed under the journals' share of the room (`share: journals`); it does
not fade with age. The `journals` group draws `journals/groups/`, where every
journal lies, so a memory is placed through one group only.

## 5. npcd

npcd's journals clone (`npcd.journals_dir`) holds the same files.

- **A personality whose `reaches:` names `memories` — Zen — has the memory
  tools as acts** (`engine::beyond`, group `memories`), each run on zend as
  Zen (`Call::Zend`).
- **The mind's `household` layer holds every memory file and every imported
  journal** (§6), one document a file, written at each start after the mind's
  own layers by the same windowed ingest (`engine::memories`,
  `runtime::house_memories`). They are read from the journals store as origin
  holds them — the checkout synced first (`Live::sync_now`,
  `Live::files_beside`), never its working tree, which the service does not
  move; a checkout that cannot be read retires nothing. A document is known
  by its address, `household/memories/people/ben` or
  `household/imports/claude-ai/<name>`, whose topic (`memories`, `imports`) a
  bearing may draw by.
- **Shared ground, drawn only where a bearing says so.** The layer's group is
  one of the bearings' shelves: `bearings.yaml` names it for `zen-moon`
  (`household: all`) and for nobody else, so no character of the game knows
  the family. A mind with no bearings leaves the group closed. It is ranked
  beneath the talk layers, so a conversation's turn reaches it.
  > It is not the `memory` layer, though the first build wrote there: that
  > layer's documents go to the live group, which is closed, and it ranks
  > above the talk layers, so a conversation's turn sees neither — the
  > memories reached no turn.
- **Recorded under keys of their own**, `journals/<file>`, in the ingest
  ledger and on their conversations — never a mind path, so the mind's
  retirement passes them by. A file whose content moved is written again and
  its old conversation retired; a record whose file is gone, or that names no
  file the layer holds, is retired at the next start.

## 6. Imports

`imports/<source>/<name>.md` holds journals of conversations held elsewhere,
one markdown journal a conversation, written as `docs/journal_markdown.md` §3
sets a journal out: `imports/claude-ai/` is claude.ai's export of 2026-11-29,
1313 conversations, the sensitive ones left out. The tree never reads them
(`journals::imports`); they wait for the markdown migration
(`docs/journal_markdown.md` §6), which places each in its group's
`conversations/`. Until then npcd's `household` layer holds them (§5), so Zen
recalls what those conversations established.

**They are the household's.** zend's ingest reads them, and the memories, into
its knowledge base, and a conversation is shown them only when its person is in
the household's group, `zen` (`docs/zen_memory_and_guides.md` D2): never a
guest, a person of another group only, or a conversation nobody signed in to.
