# Reasoning-driven retrieval: the think block asks, reprojection answers

**Status: parked (2026-12-14).** Steering the think block (branch points, nudges, a
recall branch, activation steering, forks) was judged too much work for its risk: every
mechanism touches the model's own sampling, and a forced opener already broke half the
turns it was tried on. The direction taken instead is `docs/calibration_experience.md`: calibration
questions run as conversations in rounds, what their reasoning found and used kept as
experience and proposed at every reprojection, with the think block left alone. The
finding kept from this work is how a failed answer ends: it names what it lacks, then decides
to stop (`docs/results/battery_128_2026-12-14_light/NOTE.md`). Nothing here is built except
what §2 lists as existing. It builds on `docs/provenance_selection_v2.md` (the three phases, §3.1's
windows), `docs/placed_section_layout.md` (the range, residency and step admission),
`docs/stencil_tree.md` (the think-steering front-end) and
`docs/thinking_span_projection.md`.

## 1. The problem

Selection is matching. Phase 1 ranks every file section by how strongly the
question's signature locks onto it, so it finds an answer that shares something with
the question: a named identifier, shared vocabulary, a similar question asked
before. It can't find a file the question reaches only through a step it never
mentions.

**Measured.** The selection probe on build 7da4b0837 (120 live questions) places an
answer file for 84. Of the 36 misses:

| Stage the answer falls out at | Misses |
|---|---:|
| Phase 1: never shortlisted (lock rank 34 to 5,244 of 14,746 files) | 29 |
| Phase 2: cut | 3 |
| Fill: kept, no room | 4 |

| Category | Miss rate |
|---|---:|
| Direct (names the thing) | 21% |
| Transitive (one or two hops) | 29% |
| Architectural (several hops, prose) | 42% |

The misses grow with the number of hops between the question's words and the
answer.

**The t28 run (2026-12-13).** A reworded t28 (sealed turn's index pages → log), asked
with tools on, was answered correctly through 17 tool rounds and about 28 tool calls.
- The memory placed none of the four answer files at any of 483 projection points.
- The first reading placed off-topic files. Together with the seed files they led the
  model's first reasoning toward the journals system.
- The model then walked the answer by hand: one grep hit, then one call site per tool
  call.
- The reasoning windows (§2) placed two of the answer files, but only after the tools
  had read them and the reasoning was quoting their names.

**The claim this design tests.** One-shot similarity retrieval answers one-hop
questions. A multi-hop question needs retrieval interleaved with reasoning: each step
of the reasoning names the next hop, and that name retrieves it. This is the result
of IRCoT (Trivedi et al., 2023) on multi-hop benchmarks; FLARE, DRAGIN, Self-Ask,
ReAct, Search-o1 and Search-R1 are variants of it. All of them retrieve text and
append it as an observation. Here, what a step retrieves is re-placed as K/V, probed
with the model's own Q rows, and nothing is appended (§9).

## 2. What exists

- **Reasoning windows** (`scheduler/reasoning_widen.rs`, d85315538). At a
  reprojection, once the decode is 64 tokens in and every 256 after, its last 64
  tokens go through the three phases as a phase-1 window. Phases 2 and 3 attend with
  the question held from its first reading. The placed files join the files set
  (`FilesSet::widen`), are made resident at the next boundary, and are admitted by a
  decode step when the reasoning reads them as hard as what is placed.
  - On 12-14 (52 C1 answers), C1's placement rose from 61.5% at the opening to 69.2%
    at the first answer token, and it brought in 20.0% of the opening's misses
    (12-13: 0.7%).
  - **The cadence is per turn.** A question answered over tool rounds is a decode
    a round, each about 150–230 tokens. The cadence once carried its last window
    across turns, so after the first window no round reached the next: in the t28
    run, 15 tool rounds read none. Each turn's first reprojection now restarts it,
    so every round reads its early window at 64 tokens. §4 replaces the cadence.
- **The think stencil** (`stencil/think.rs`): every effort dial is `Static("\n")` →
  one free span → `Static("</think>")`. The span carries `close_boost` and
  `suppress_penalty`.
- **Ephemeral forks** of a slot (`scheduler/ephemeral_fork.rs`), for §7.

## 3. The rule nothing breaks: no words in the think block

`stencil/think.rs` and the 2026-09-10 investigation settle this by measurement.
- Forcing `<think>\nOkay,` gave 10 of 20 usable answers, 7 empty, about 5 with a
  confabulated question, and persona breaks ("I'm Qwen").
- Forcing the newline alone gave 20 of 20 usable.
- The model reads text it did not sample, in a block where only its own words ever
  appear, as input to interpret: it quoted its own forced opener back as the user's
  words.
- The forced continuation phrases ("But wait, …") went out with the opener and were
  never measured apart from it.

**Every mechanism below keeps every token of the block the model's own sample.** It
may change when retrieval runs, what the model attends to, and the distribution it
samples from. It may never write a word. The guard
`no_tree_injects_words_into_the_block` stays, and each mechanism adds its own test
that nothing is written.

## 4. Branch points: a paragraph is a hop

The model's reasoning already moves in paragraphs, roughly one step each. A
**branch point** is a paragraph break the model writes (`\n\n`) inside the think
block. The stencil driver already tracks the block, so it can name these positions.

At a branch point:
1. **The window is the paragraph just written:** its tokens' lock rows and ids,
   within the lock kernel's limit of 72 rows a question, so a longer paragraph is
   read by its last 64. Phases 2 and 3 attend with the held question, as now.
2. **What it places is admitted at once,** not at the next boundary. The slot pauses
   for the window's phases and the re-layout, and the next paragraph decodes over the
   new placement. That is the point of a hop: the next step reads what this step
   asked for.
3. **Not every paragraph.** A branch point fires only when the paragraph names
   something not named before: an identifier, a path, a backticked name, a type.
   Phase 1's exact matching locks onto these, and a paragraph of pure prose rarely
   carries a hop.

This replaces the 64-then-every-256 cadence, and is per turn by nature.

**Cost.** A window measured 1.2–2.7 s on its thread, with 144–390 ms of lock
launch on the wave thread. Admitting at once makes the slot wait on it: a branch
point costs its own slot about 1–2 s and every other slot the lock launch.
- **Open:** whether a paused slot keeps its wave cohort, or rejoins at the next wave.
- **Open:** whether the lock launch for several slots' branch points can share one
  launch. `LOCK_LAUNCH_ROWS` is 2,048, enough for about 28 windows.

## 5. Consideration nudges: raise the odds, never write

A line of reasoning that asks ("Let me check where…", "Which file…") is where a hop
gets named. The model writes such lines on its own, but the deeper effort dials lost
their push to keep reasoning when the continuation phrases went (§3): Deep and
Exhaustive now close after about 150–300 tokens alike. A **nudge** raises the
probability of a consideration line without writing one.

- **What.** An additive logit bias `b` on the first token of a set of openers, at
  the first token of a line inside the think block. Only the first token: a taken
  opener's rest is the model's own, and one not taken changes nothing.
- **Which openers.** Mined from Flash-Next's own reasoning, not chosen by hand:
  openers of the lines that went on to name an identifier or file not named before,
  the lines that produced a hop. Candidates to compare: "Let me check", "Where",
  "Which", "Actually", "Hmm", "Alternatively", "Wait". "Wait" may lead more often to
  second-guessing than to looking something up, and the mining decides.
- **When.**
  - Not before the opening's framing is done: the first paragraph, or 64 tokens.
  - Strongest early to middle, fading to 0 well before the budget, so the close
    ramp (`close_boost`) owns the end.
  - At temperature 0.70, `b` = 1.0 multiplies an opener's odds by about e^(1/0.7) ≈
    4.2 (the sampler divides logits by the temperature).
- **Loop guards.**
  - A cooldown of one or two line starts after a nudged opener is taken.
  - A cap on nudged lines per block.
  - No nudge on a line start when the last two lines opened with the same opener.
- **Where.** A per-dial setting of the think tree beside `close_boost` and
  `suppress_penalty`: tokens, bias, start, fade, cooldown and cap, configured with the
  dialect's other think settings. The 09-10 note already named this, a negative
  `suppress_penalty` raising the Wait/Hmm/Alternatively logits, unmeasured and
  unbuilt.

Nudges matter only together with §4. Without branch points, more asking lines are
more tokens; with them, each asking line is a retrieval.

## 6. The recall branch: the model writes its own query

The strongest form of §4: the model chooses when to retrieve and what for.

- The think tree allows a tool-call opening inside the block for one tool, `recall`,
  its arguments held to the tool grammar as every call is (`stencil_tree.md`). These
  are the model's own trained tool tokens, so nothing foreign enters the block.
- The scheduler catches the call and does not run a tool. It runs the three phases
  with the call's query as the phase-1 window, its text for the exact matches and its
  tokens' Q rows for the lock. It re-places the slot, and the same think block goes
  on.
  - **No result text is appended.** The model now attends over the new files; the
    call's own tokens stay as its record of what it asked.
- **Why it should beat §4.** The model reformulates. "How does the blob reach the
  log" becomes "seal index page enqueue write queue settle", which locks far better
  than the user's words, and fixes the t28 failure where the question's wording
  pointed the first placement the wrong way.
- **Open: whether the model calls it.** Qwen calls tools after `</think>`, not
  inside. Inside the block it may need the tool described in the system prompt, or a
  nudge (§5) on the call's opening token at line starts. Measure before assuming.
- **Open: what the turn records.** The call is in the think block, so it is windowed
  out of later turns' K/V (`thinking_span_projection.md` §1) like the rest of the
  reasoning. The hop it found is what the graph (§8) keeps.

## 7. Activation steering

The heavier relative of §5: shift the model's state toward reconsidering rather than
the probability of particular tokens.

- **Prior work:** ActAdd (Turner et al., 2023), Representation Engineering (Zou et
  al., 2023), Contrastive Activation Addition (Rimsky/Panickssery et al., 2024),
  Inference-Time Intervention (Li et al., 2023). Applied to reasoning models: Venhoff
  et al. (2025), with directions for backtracking, uncertainty and example testing in
  R1-distilled models; SEAL (2025); ThinkEdit (2025).
- **Here:**
  - A direction at one middle layer: the mean difference of Flash-Next's
    activations at line starts that open an asking line against those that do not.
    The same traces as §5's mining.
  - Added as α times the direction to the rows of the marked line starts: one fused
    add per marked row at one layer, its scale from a per-row table. No host sync, no
    copy, no launch beyond the add (`AGENTS.md` hot-path invariants 1–6).
  - A second direction, toward naming a concrete identifier rather than paraphrasing,
    would feed phase 1's exact matching directly.
- **Caveats.** A direction is one model's and one layer's, re-derived for each model
  as its KV thresholds are. Too much α degrades coherence. The published effects are
  modest. Built only if §5 shows the asking lines matter and logit nudges cannot raise
  them enough.

## 8. Forked branches, and the graph

**Forks.** At a branch point, fork the reasoning into two or three ephemeral
sequences, each reprojected differently (the question's choice, the window's, a graph
spread), and keep the branch whose answer is best grounded or whose placed files it
reads hardest. The most expensive form here; deferred until §4–§6 are measured.

**The graph** is the other half of multi-hop and has its own document to come. Hops
reasoned through before are stored as edges between sections:
- cold start: calibration's answers found elsewhere (1,484 "elsewhere" flags), and
  flow questions asked on purpose;
- growth: the hops tool reads and recall calls (§6) record in live conversations.

A branch point's window and a graph spread from what the model reads hardest are two
ways to reach the next hop: reasoned now, or reasoned before. Battery conversations
never teach the graph (`dependency_battery` sweeps and tombstones them).

## 9. How each piece is measured

Each step is measured by the **light battery**: C1, one run of the 120 questions,
against the last full battery's C1 (`zend/examples/dependency_battery/main.rs`).

| Measure | Read from |
|---|---|
| Answer file placed at the opening, and for the first answer token | `summary.md` §6.5 |
| The opening's misses brought in during reasoning | `summary.md` §6.5 |
| Recall; recall with an answer file placed and without | Figures 9.12-1, 9.12-6 |
| Think length and decode rate (cost) | the answers' `think`; telemetry |
| Consideration lines and recall calls per block | from the answers' think text |
| Loops, drift, persona breaks | **hand-read**, about 20 think blocks a setting |

The hand-read is not optional: the 09-10 investigation showed a keyword classifier
scoring 14 of 20 "proper" where reading found 9.

**Order.**
1. §4 branch points. Compare with 12-14: C1 at 69.2% for the first answer token,
   20.0% of misses brought in.
2. §5 nudges on top, sweeping `b` over 0.5, 1.0 and 1.5, after mining the openers.
3. §6 the recall branch.
4. §7 steering, only if §5 shows a ceiling.
5. §8 forks, and the graph in its own document.

## 10. Open questions

1. Does a branch point need every paragraph break, or only those after a paragraph
   naming something new (§4)? Measure both on the light battery.
2. Admission at once against at the next boundary: what the pause costs other slots,
   and whether batching branch points' lock launches across slots (§4) removes it.
3. The windows placed tool definitions (`zend-tools/definitions/*.yaml`) for
   reasoning that names no tool: prose locks with prose. Should a window's phase 1
   weigh exact identifier matches over prose locks?
4. Does Flash-Next call a tool inside its think block at all (§6), and with what
   prompting?
5. The seed files: every round of the t28 run placed the four repositories' READMEs,
   AGENTS files and listings. Should a question confined to one repository keep the
   others'?
