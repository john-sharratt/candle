# Continuous Fair Waves

**Thesis.** Stop *time-sharing* decode and prefill. Run them **concurrently** by
decoupling the rate at which each advances through the model's layers: fast
decode sweeps every layer on every wave (a token per sweep) while a large prefill
**creeps** through the layers in the background at a throttled rate. Because
decode re-touches every layer's experts continuously, its hot expert working set
is never evicted by the background prefill — so the "cold decode after a big
prefill" penalty disappears, and decode/prefill overlap becomes continuous rather
than an either/or flip.

This supersedes the small⇄large **flip + recovery cooldown** of
[`unified_wave_inference_engine.md`](archived/unified_wave_inference_engine.md). That design
still ran one homogeneous mode at a time and then spent a cooldown re-warming
decode after each large prefill smashed the LRU. Continuous fair waves removes the
smash at its source, so there is nothing to cool down from.

---

## 1. The problem it solves

The flip loop dispatched one forward at a time and flipped between a small
(decode) forward and a large (prefill/glue) forward. A large prefill forward ran
**all layers, all 128 experts/layer** in one shot. On the streaming box (weights
don't fit; experts DMA from pinned RAM), that one forward loaded every expert of
every layer into the LRU and **evicted the tail — which is exactly the working set
the live decode conversations were riding.** The next several decodes were cold:
they re-streamed their experts from RAM and ran far below steady state.

The flip design papered over this with a *recovery cooldown* — after a large wave,
run decode-only waves until decode tps recovers before allowing the next large
wave. That is a scheduling band-aid over a structural problem: **decode and the
big prefill were fighting over the same resident-expert LRU because they never
shared the layer traversal.**

## 2. Core idea — decouple the layer wave from the inference wave

Two distinct notions of "wave" were conflated in the flip loop:

- **Layer wave** — the traversal `layer 0 → 1 → … → N-1`. This is where the
  expensive work is: per layer, load/prefetch this layer's experts (Markov
  predictor, `transition.rs`) and run one grouped GEMM over whatever tokens are
  present.
- **Inference wave** — the logical unit of *output*: one decode token, or one
  completed prefill forward.

There they were locked together: an inference wave *was* one full layer traversal.
Continuous fair waves **decouples them**. The layer wave runs continuously; two
independent cursors move through it at different speeds:

- **Decode cursor** advances one layer per step and completes a full sweep
  `0→N` every wave — one token per wave, exactly as today.
- **Prefill / glue cursor** advances through the layers **slowly**, governed by a
  priority ratio (§3). Its inter-layer hidden state (the residual stream between
  layers) is **persisted across waves** rather than living only inside a single
  forward call — so a prefill can pause at layer `L`, let many decode sweeps
  overtake it, and resume at `L` later.

Wherever the two cursors coincide at a layer, their tokens **co-batch through that
layer's experts in one grouped GEMM** — the expert load is shared. Where they
don't, decode runs that layer alone (it was going to pay that layer's decode-set
load anyway).

The result: decode touches every layer every wave, so its top-8 experts/layer stay
at the head of the LRU and never age out. The background prefill still activates
all 128 experts/layer, but it does so **one layer at a time, spread across many
waves**, and each of those loads lands in the LRU *behind* decode's continuously
re-touched set. The prefill's expert churn no longer evicts the decode working
set — it fills the cold slots around it.

## 3. Decode priority — the throttle

New per-layer metadata in `projection.yaml`:

- Each **layer** declares a `decode_priority`: `Low` | `Normal` | `High` | `Urgent`
  (`DecodePriority`, `projection/schema/layer.rs`). A conversation may carry its
  own band in its `decode_band` metadata, which takes the layer's place.
- A conversation inherits its layer's priority when it is created and attached.
- **Default is `Low`** for every layer; zend's **dialogue** layer is `Urgent`
  (a person is waiting on each turn), above `High`, which is work somebody waits
  on that is not a live conversation (npcd's `talk` layer, a Maker's table call).

The priority is the **decode-to-prefill airtime ratio** `R` — how many decode
tokens are produced for each prefill forward that completes:

Each band's ratio is a tunable (`forward.ratio_low`, `forward.ratio_normal`,
`forward.ratio_high`); the defaults:

| priority | R (decode tokens per completed prefill) | effect |
|---|---:|---|
| Low    | 1  | prefill drains at full speed; least decode protection (bulk ingest) |
| Normal | 16 | prefill stretched ~16× while 16 decode tokens land |
| High   | 64 | prefill heavily throttled; decode latency maximally protected |
| Urgent | 64 | the same ratio as `High`, and ranked above it (zend's dialogue) |

Concretely, with `N` layers the prefill cursor is given a budget of `~N/R` layers
of forward progress per wave (fractional, accumulated):

- **Low (R=1):** `N/1 = N` — the prefill clears all layers in one wave, i.e. it
  fully overlaps a single decode token. Maximum ingest throughput, minimum decode
  shielding.
- **Normal (R=16):** `N/16 ≈ 3` layers/wave — the prefill completes over ~16
  decode sweeps.
- **High (R=64):** `N/64 < 1` — the prefill advances roughly one layer every one
  or two waves, creeping in the deep background while ~64 decode tokens land.

`R` is the single knob that trades ingest throughput against decode latency, set
per layer by how interactive that layer's conversations are. The layer budget
keeps each step's slice of the creep small; how often a slice rides is set by
airtime — decode gets `R` times the creep's share of the device (§6).

**Beside decode rows the slice is also bounded in time** (`scheduler/creep_slice.rs`):
no more than one decode-only step's worth of layers, at what a layer-row of creep
has cost on the steps it rode (learned per step; a single layer until measured).
`N / R` alone made the `R = 1` slice the whole sweep: an 8K-row ingest group at
depth rode one decode step for 1.7 s, and every decode beside it stood still for
each of them — ~5 tokens a second where it ran ~100 alone (`.5`, 2026-10-17;
`decode:cobatched:step` 1,737 ms against 34 ms decode-only). Bounded, the same
group's co-batched steps measured 133 ms. The share `R` sets is unchanged — the
debt is still the slice times `R` — it is only paid in steps rather than seconds.
With nothing decoding there is nothing to protect, and the creep runs its `N / R`.

That bound is the decode cadence only where the creep **yields** to a decode
beside it — an outranking band, or `High` beside `High`. Beside only decodes of
its own band (`R = 1`) the slice takes the same arrival bound a decode-less creep
does (`forward.decode_less_slice_ms`, 250 ms): those decodes are owed equal airtime and no
more, and a decode-only step's worth of layers under-paid the creep even that,
since the debt — its share over a decode-only step — is repaid by the next decode
step, which is longer. BlackWorld's layer ingest (2026-10-29: 3,072-row `Low`
cohorts beside 1–3 `Low` decodes) held the creep to 43 ms of every ~190 and
prefilled at 0.5–2.6k tok/s on a card measured at 6.7k. The arrival bound keeps
what a higher band's prompt waits at the step's end where it was.

**An outranking decode is protected, and a live one from live work of its band too.**
The creep yields to the decodes that outrank it — and, when it is `High` or
`Urgent`, to the decodes of its own band — at the highest of their ratios; with
none, `R = 1` and it clears
every layer in one wave. `R` is re-read every wave, so the creep returns to full
speed the wave the last such decode finishes. A creep runs at the band of its
highest-ranked prompt (a decode or prompt whose layer does not resolve counts as
`High`, the band it is gated in), and section chunks, which are background
ingest, ride at the band of the prompt they joined — alone, at their own: the
knowledge base's seals at `Normal` (`files::KNOWLEDGE_BAND`), the band its
calibration runs at too, so calibration never outranks the ingest it waits on
(`scheduler::prefill::throttle_ratio`).

**Below `High`, a band never holds back its own work.** Latency matters less
than throughput there, so a `Normal` or `Low` creep beside a decode of its own
band runs whole, co-batched with it.

**A live creep (`High` or `Urgent`) beside a decode of its own band shares airtime at `R = 2`**
(`forward.high_beside_high_ratio`). A conversation is never on both sides: while it
prefills (a turn, a tool result) it is not decoding. The collision is between two
conversations of one band — two zend dialogues, or a dialogue and a client's
passthrough conversation. When only an outranking decode counted, a same-band
creep rode the step whole — a full chunk through every layer — and the decode
beside it waited all of it: measured on `.5`, 2026-10-16, a dialogue's decode
step that took 17–19 ms alone took 3.2 s (profile build) whenever an npcd turn's
chunk, with the section chunks riding it, shared the step.

So the creep keeps its chunk whole — each layer's experts are still loaded once
for all its rows, which matters when they stream from RAM or NVMe — and takes the
same time-bounded slices and airtime debt as any other outranked creep, with the
decode keeping two thirds of the device. Pacing it in tokens instead (9 prefill
tokens per decode token) starved it: a tool result's prefill beside another
dialogue's decode took 8–27 s to reach its first token, which is the pause a user
sees at the end of a tool call. Airtime keeps the decode's step bounded by the
slice and the prefill's progress bounded below by the ratio, on every machine.

**On a card that streams its experts the split never goes below `R = 2`**
(`turn_airtime::on_streaming_card`, gated on `Scheduler::card_streams_experts`).
The backlog split (`turn_airtime::high_airtime_ratio`) lets the side with less
outstanding work go first, and a stream of short prompts always has less: an NPC
turn of 10–30 tokens takes ~0.2 s alone, so any wait makes it due and `R` pinned
at `1/64`. Decode was owed nothing and every decode step carried a prompt's rows.
That interleaving costs a streaming card more than airtime: a 30-token chunk
routes 330–390 of 512 experts a layer, and those sweeps evict the ten or so a
decode routes, so the decode beside them misses what it had just loaded. On
WhiteWorld (2026-11-25, seven NPC missions) decode steps took 140–320 ms where
the decode's own expert pass took ~45 ms. Held at `R = 2`, each step that
carries prompt rows owes decode-only steps for its share (`debt_ratio`), so
prompts prefill in bursts and decode runs between them on the experts it keeps.
A card that holds its experts keeps the backlogs' split.

Every decode has a band. zend's dialogue and a client's passthrough conversation
are `Urgent`. npcd's background layers (perception, action and interaction,
among others) are `Normal`; a character's own turns and the words of its posts
are `High` (the `talk` layer, `npcd::engine::talk::voice::POST_BAND`). zend
outranks both, so a character's turn creeps beside a zend dialogue's decode, and
a zend prompt is never paced by a character's. The titler and summary probes are `Normal` too: background to the
dialogue they serve. Each creep group logs
its band, ratio, budget and rows at debug on
`candle_conversation::scheduler::creep`.

### 3.1 Bands share; nothing is paused

The throttle is nearly the whole of priority. Every band's decode rows ride
every decode step — decode is width-bound, so a row beside the dialogue's costs
it little and is the other row's whole progress — and each band's prefill
creeps at the ratio of the decodes that outrank it, a live one beside a decode
of its own band sharing airtime (§3). Priority orders the rows (the highest band leads, so
the one-adapter rule keeps the dialogue's), admission's per-band offer, and the
keep-one-alive head (the highest band's first queued turn).

**The one exception: `Low` beside an `Urgent` decode** (`scheduler/urgent_hold.rs`).
While a turn a person is waiting on right now decodes or prefills, each `Low` row
rides one decode step in `LOW_RIDES_EVERY` (4), on a step its id picks, so the
rows spread across the four rather than stalling every stream on one wide step. Width-bound is not always true: rows that bring
long contexts make the step bound by attention instead, and then every row is
the dialogue's latency. Measured on `.5`, 2026-10-30: a zend dialogue decoding
beside 12–13 ingest turns of ~75k positions each — ~1M positions a step, 165–250
ms a step against 80–110 ms at three or four rows — decoded at 15–20 tokens a
second. The hold is not the pause below: it keys on `Urgent` alone, which the
cast never is; it holds `Low` alone; it lasts only while the `Urgent` turn is in
flight, with no tail; and a held row still rides one step in four, so the
background never stops.

**Work owes no airtime to decodes it outranks.** The debt a co-batched step runs
up is decode's protection from that work, so a step whose band is above every
decode beside it owes none, and those rows rode the step regardless. Owed anyway,
a dialogue's tool results repaid background decodes step for step: on `.5`,
2026-10-31, `owed` steps took 34 s of a minute and a 2,328-token `Urgent` prompt
took 7.8 s.

**Why there is no pause.** One was built: while any higher band had work, and
for 15 s after, every lower band was held out of every forward. It was meant to
keep one person's dialogue the device through its tool rounds. Beside npcd's
cast it was a mode switch that never switched back — the characters tick every
few seconds and are `High`, so the gap the pause waited for never came. Measured
on `.5`, 2026-10-16, with two characters running and zend's repo-map ingest
queued: decode one row wide, forwards on the device ~12% of the wall clock, and
30 folder workers finishing 0.7 folders a minute. Its measured motivation — a
dialogue's belief-scan index invalidated by ingest uploads, its forwards widened
by ingest rows — is a cost the throttle bounds; stopping the ingest is not the
price of it.

**Admission is not held behind a band it outranks.** The admission floors defend
the residency the running slots decode at, and when those slots are a lower
band's, they are what spent it — and they hold it until they finish. A prompt of
a band some running slot yields to is judged on the forward's row cap alone
(`admit::WaveRate::try_outranking`, `admit::Ground::outranks_active`), and the
width backstop does not turn it away either. Measured on `.5`, 2026-10-17: with
fourteen ingest and character slots in flight, a dialogue's two-row continuation
was refused at the decode floor on every pass (21.5 GiB resident against a
25.3 GiB floor), and the person's tool result waited for background work to drain
before it was even admitted. Among equals the floors hold as before.

**Only a band somebody waits on spends the hold.** The exemption is for a
person, so it is a live band's (`DecodePriority::is_live`: `High`, `Urgent`). A
band that outranks lower work with nobody waiting on it token by token — a
calibration sweep at `Normal` over a `Low` ingest — is refused where its claim
would leave residency under the decode floor (`admit::breaks_the_hold`); above it
the trades judge it as any outranking turn. Judged on the prefill floor alone, it
took every byte the decodes stood on: on BlackWorld (b5d60732, 2026-11-08) all 69
admissions of a pass were outranking calibration, none refused, and residency
fell to 4.1 GB against a 29.7 GB hold while the expert hit rate went from 99% to
61%.

**On a card that streams its experts, every prefill keeps the hold.** Where the
weight zone at the most it could reach leaves more than 30% of the model's
expert set unheld (`admit::gate::streams_experts`, `STREAMING_SHARE`) — not a
card that streams only the handful its zone never quite reaches — every byte a prefill takes is a miss on
every later decode step, and its recurrent store stays for the conversation's
whole life — so every prefill and section is refused where its claim would leave
residency under the decode floor, a live band's included. The head of an idle
wave is still carried, so a turn too large to fit cannot block the queue. A card
whose zone holds all or nearly all its experts keeps the live exemption above. Measured on
WhiteWorld (2026-11-22, Flash-Next Q3_KO: ~14.8 GB achievable against ~48 GB of
experts): a restart's live backlog took 23 recurrent stores, the zone fell from
10.9 GB to 6.1 GB under its 7.4 GB hold, and prefill ran at ~60 t/s with 10–30%
of routed experts resident.

**On such a card a new member's store must buy its own ground in rows.** The
floor bounds how far residency may fall, not how many turns may stand above it:
with the hold at half the achievable residency, a backlog's trade admitted
narrow prefill after narrow prefill — each a ~210 MB store advancing 10–20
tokens a forward, the forward carrying ~150 rows between them — until sixteen
stood (WhiteWorld, 2026-11-23). The store and the forward's tier come out of the
same expert zone, so where turns already in the wave have rows waiting, a
prefill or section whose rows add fewer tier bytes than its store costs is
refused: the same ground carries more rows widening the turns already there.
With nothing else waiting for rows it is the wave's work and is admitted on the
rules above, and the head of an idle wave is carried. Asking the new turn's
decode whether it pays (`WaveRate::decode_would_carry`) did not bind: beside a
few running decodes one more always reads as a gain, while the cost lands in the
prefill phase. A card whose zone holds its experts judges prefills on their
trade alone, as before; each member's `learned rates published` line says which
(`streams`).

**A turn the forward takes whole is exempt while the zone stays in its upper
half.** A turn whose rows are the whole of its prefill (`Cost::finishes`) holds
no store across narrow forwards: it finishes in the forward it joins and its
store serves the decode it becomes, in whatever wave the prefill runs. Refused,
it only returns as a later wave's head, which is carried, and claims the same
store there. So while the residency it leaves stays above the zone's midpoint
(`Headroom::midpoint`, halfway between the hold and the achievable residency —
the margin `gate::may_start_decode` keeps a decode's working set alive with) it
is admitted beside the others on the rules above; below it, the rule judges it as
any other turn. Both sides were measured on WhiteWorld (2026-11-24, seven NPC
missions, Flash-Next Q3_KO: hold 7.4 GB, achievable ~14.8 GB, so a midpoint near
11 GB). Held to the rule, turns of 10–30 tokens — whose rows add a few tens of MB
of tier against a ~66 MB store — were refused behind each wave's first: prefill
width 1 with 16 queued, residency 13–15 GB. Exempted without a bound, they ran
2–9 to a wave and stood their stores at once: residency fell to the hold, the
expert hit rate from ~60% to 20–50%, disk reads per wave from ~200–450 to
600–1,800, and the decode step from ~100 ms to 300–600 ms. A card whose zone
holds its experts never meets the rule (`Budget::streams_experts`).

**A short prompt rides as a stencil run does, a short span a step.** A prompt of
at most four of the model's short spans (`ManagedBatchedModel::short_span_rows`,
eight rows on a recurrent stack; `creep_slice::short_piece`, `SHORT_PIECES`) is
cut to one span per sweep when every member of its group is that short
(`cut_to_short_pieces`). A group whose every member is within the span sweeps
every layer in the step that carries it (`creep_slice::sweeps_whole`), beside
the decodes or alone, as a stencil's played run rides the decode step
(`stencil_wave`). So a prompt of up to 32 rows finishes in at most four steps. A
span within the short span is written into the recurrent timeline and claims no
prefill scratch, so admission charges such a turn its store alone
(`AdmitPass::recurrent_charge`), and the cohort fit charges scratch only to a
member whose rows run past the span. These steps teach the slice's costs
nothing (`wave_step_short_sweep`): those costs price the wide creeps that are
sliced, and a whole-sweep sample of a few rows would drag the per-layer floor
down under them.

Before this, a slice cut a short prompt like any creep. On WhiteWorld
(2026-11-23) a 7-row prompt priced at the ~60 ms per-layer floor learned from
wide creeps advanced one layer a step beside a decode, and four alone within the
250 ms decode-less slice. Each step was a forward of its own, and the turn was
charged a 144 MiB scratch it never took. On BlackWorld (72 GB, eight answers in
flight), 75 of 241 prefill forwards in 27 minutes carried nine rows or fewer,
each beside six to eight waiting decodes.

**So do the questions people wait on, as many as the replies beside them**
(`creep_slice::questions_ride_whole`): a group of `Urgent` prompts no fewer than
the decoding replies, its rows within what a step carries for them
(`beside_decodes`, 1,024 for each question a reply is held up for, eight such
shares at most), sweeps every layer in one step and owes the replies nothing for
it. Fewer questions than replies, a wider group and every other band are sliced
as before. Of 32 questions asked together, thirteen were let in after 27 s with
280 rows between them, and advanced a slice a step beside nine replies while the
same steps ran every layer for other questions' heads; all but one of the 32 had
no first word before 53 s (BlackWorld, 2026-12-28). The replies counted are the
ones somebody waits on (`Scheduler::replies_awaited`), not the background decodes
beside them: with 22 journal drafts counted beside one reply, two questions of 70
rows crept for 16 s and held fourteen others out of the group behind them.

The background launches (`scheduler/background_scans.rs`) — raw group-vote
scans and the chunk-exclusion learner's held launches — are the one piece of
background work that does not ride a forward: they run on the loop thread, one
launch per loop iteration, which a decode quantum bounds to one per
wave slice (`forward.wave_slice_ms`).

## 4. Glue rides with prefill

Glue (boundary gap-fill, `paged-glue`) is treated as **prefill-class** by the
wave loop: it inherits the prefill ratio and its cursor advances on the same
throttle. It differs only in the attention kernel that runs at each layer
(`paged_glue_attn` vs `paged_prefill_batched` vs `paged_decode`) — the layer
traversal, expert load, and grouped GEMM are identical. Glue *is* part of getting
a reprojected context prefilled, so it belongs on the prefill cursor.

## 5. What stays exactly the same

- **Slot allocation and the single background scheduler thread** — unchanged.
- **Concurrency levels** (active decode / prefill / section counts) — unchanged.
- **Attention kernels** — `paged_decode`, `paged_prefill`, `paged_glue` are
  untouched; each still fills its own disjoint rows.
- **The layer traversal is still single-threaded, start → end**, and still uses
  the **Markov expert prediction + per-layer expert streaming** exactly as today
  (`quantized_qwen3_moe/mod.rs`, `expert_lre/`).
- **Decode state** — the sampler, DRY window, sampling-state-per-sequence — is
  unchanged; it is simply applied to the decode cursor's rows within the unified
  waves.

The novelty is entirely in **(a)** lifting the prefill/glue inter-layer buffers
out of the per-forward scope so they persist across waves, and **(b)** the
per-cursor layer-advance throttle driven by `decode_priority`.

## 6. Why it works

- **Expert cache pressure is fixed at the source.** Continuous decode sweeps keep
  the interactive experts resident *through* a large background prefill. No
  wholesale eviction, so no cold-restart penalty — and therefore **no recovery
  cooldown** to schedule around.
- **Continuous decode/prefill overlap.** Decode and prefill are no longer mutually
  exclusive modes; a large ingest prefill runs *underneath* live dialogue decode,
  cutting the latency of mixed decode+prefill workloads instead of serialising
  them.
- **One knob, per-layer, matched to interactivity.** `High` on dialogue protects
  first-token and inter-token latency; `Low` on bulk-ingest layers lets prefill
  run at full speed when nothing interactive is in flight. The same loop serves
  both without a mode switch.

## 7. Wave time-slicing and mid-wave admission

The decode *quantum* — the batch of decode steps one scheduler-loop iteration
runs before returning to the top — is bounded by **wall-clock, not step count**.
It is clipped to the wave slice (`forward.wave_slice_ms`, 2 s) regardless of whether the in-flight
generations have finished; unfinished sequences persist in `active_decodes` and
resume in the next quantum, so clipping simply passes the remaining work forward.
(A large `MAX_DECODE_STEPS` backstop only engages if steps ever run far under the
~74 ms/step WDDM launch floor.) Time-slicing replaces the old fixed 32-step
budget so the loop returns to the top on a predictable cadence no matter how fast
or slow the steps run.

The quantum is the cadence of the loop top — relief, guests, the warm-up,
telemetry. It is **not** the cadence of the creep: every decode step is a wave.

- **The creep rides every step its airtime allows.** A step that carried the
  creep (or a section chunk) owes decode its share times `R` of decode-only
  airtime, its share being the step's length less what a decode-only step takes
  now (an average over recent decode-only steps, `decode_only_step`); decode-only
  steps pay it down, and the next step after it is paid carries the creep again —
  across quantum boundaries, the debt kept on the scheduler (`creep_owed`). At
  `R = 1` decode and creep get equal airtime; at `R = 64` decode gets 64 times the
  creep's. The creep used to ride only a quantum's first step: whenever anything
  decoded, a prefill advanced once per wave slice — an 8K chunk that runs in
  120 ms went once every 2 s, and a dialogue's tool result waited out the rest of
  another conversation's slice before its prefill moved.
- **The debt is the creep's share, not the step's length over `R`.** Owing
  `d / R` assumed the creep's `N/R` layers were a sliver of the step they rode.
  At depth they are not: one layer of an eight-member ingest group at 300K
  positions cost ~40 ms beside a ~30 ms dialogue decode, owed 1 ms at `R = 64`,
  and so rode every step — the dialogue decoded 13–15 steps a second where it ran
  33 alone (`.5`, 2026-10-17). Owed as its share times `R`, the ingest rides about
  once per 2.5 s of dialogue decoding and at full speed the moment the dialogue
  stops.
- **Mid-wave admission.** After every step the quantum runs the same admission it
  runs at the loop top — `drain_submissions` → `promote_new_prefills`, under the
  identical `admit_window`/VRAM entry criteria —
  so a conversation that queues *while a wave is executing* is projected and
  seated in `active_prefills` immediately. It joins the creep the next time
  `form_wave_group` re-forms: the next step the creep rides with no group in
  flight. The creep's held residual is a fixed-member-order invariant, so new
  work is never injected mid-sweep — only picked up at the group's sweep
  boundary.
- **An outranked creep pauses.** Every creep step is bounded in time — by the
  decode cadence, or by the decode-less slice — so a group takes many steps to
  reach its sweep boundary whether it is throttled or not, and a prompt that
  outranks it — a dialogue's tool result beside an ingest group — would wait all
  of them. A section counts at its own band: a schema's sections are `Low`, and
  a section a conversation submits for itself (a journal entry its next turn
  reads) runs at the band that conversation decodes at. Measured on `.5`,
  2026-10-24, before sections had a band: a dialogue's 38-row journal entry
  waited out a 6,213-row ingest sweep beside four `Low` decodes — a creep no
  decode throttled, so nothing paused it — then rode the next, 41 s to seal. The
  group is set aside at the layer it reached with its residual, members and rows
  (`scheduler::paused_creep`); the prompt's band forms a group of its own and
  sweeps; the paused group resumes at the same layer once nothing above its band
  is waiting. Nothing touches a paused member's state meanwhile — it is
  mid-prefill — and a paused member is in no other group and no standalone
  section pass. With a group already paused, the one in flight finishes its
  remaining layers in one step instead (`creep_outranked_by_a_waiting_prompt`).
- **A `High` group carries `High` prompts only.** Every row of a group rides
  every layer of its sweep, so a person's prompt beside eight characters' and
  ingest chunks waits for all of their rows: measured on `.5`, 2026-10-17, a
  10-member, 8,190-row group creeping a layer a step held a dialogue's first
  token ~24 s. A waiting `High` section makes the group `High` too, carrying
  only `High` sections; with no `High` prompt beside it, it runs in the
  standalone section pass. Below `High`, throughput matters more than latency,
  and the bands and section chunks mix as before.
- **A prompt three groups went without is owed the next one**
  (`scheduler::prefill::passed_over`). The rules above each fill one group well —
  the highest band leads, a live group carries nothing below it, the nearest
  prompt goes first, one adapter rides, live sections hold rows back, an outranked
  creep waits — and none of them looks at how long a prompt has waited. So a steady
  stream of short or live work held the same prompt out of every group: 4,442
  tokens stood at their first for eleven minutes, admitted, while groups had room
  (BlackWorld, 2027-01-02). A prompt counts the groups that formed without it since
  its last such turn, an empty one left to a live section among them, and one that
  gave it less than its turn would: the last rows of a full group are no turn. At
  three it leads the next, whatever its band, and so sets its adapter; it takes at
  most half the rows while others want them, and the live sections hold back no more
  than the other half. A creep that carries such a prompt is not paused, and a paused one
  that holds it resumes. Of several, the one submitted first leads, so a long one
  has every fourth group until it is done, however many prompts come behind it. Once
  that group has run it waits its turn again, so beside a steady live stream the
  work below it has about an eighth of the group rows. It counts groups and not
  seconds, since a sweep's time differs a hundredfold with what rides it. The airtime
  debt (§3) needs no such bound: it is a fixed time, and every decode step pays it down. The oldest prompt that stands still is logged
  every five seconds with what kept it out (`a prompt stands still`).
- **A live prompt joins a full forward when it would take rows there.** A
  forward whose rows are spent takes no more turns (`admit_ground::room_left`):
  filled in order, a turn behind the rest would hold its store while it
  advanced nothing. But a `High` or `Urgent` prompt need not be behind them.
  Its group carries its own band and above only, so work below it is no
  competition — a creep of theirs pauses for it — and the group re-forms at
  its sweep boundary nearest-first. What stands ahead of it is work above its
  band, a paused creep of its band or above (which resumes first), and the
  prompts of its own band nearer their first token; when those leave a chunk
  of the pass budget, and none of them carries another adapter, it takes rows
  (`Scheduler::runs_ahead`). Such a prompt is offered as a join, sharing the
  forwards rather than widening them; refused, its band ends and nothing else
  does (`Cost::ahead`): no rows close and no wave latches. A section is
  offered at its own band, ahead of that band's prompts, and one of a live
  band joins a spent forward the same way, while the live sections in flight
  leave a chunk of the pass budget (`Scheduler::section_runs_ahead`): a turn
  is blocked on its seal. It rides behind the prompts in a group, in rows the
  group holds back for it (`gang::prompt_budget`). Below the live bands a
  short section still joins (a frame with a turn behind it,
  `joins_a_full_forward`), a `Normal` prompt joins as a live one does, and bulk
  ingest keeps the full forward's rule. Offered at `Low` with no way to join,
  a 149-token `High` section waited 40 minutes on WhiteWorld (2026-10-31) with
  ten more behind it, and nothing sealed for 47. Turned
  away with the rest, a live prompt waited for rows only it could have taken: on WhiteWorld (2026-10-27 22:46–22:48) one `High` member 158k
  tokens long held all 3,072 rows of every forward, four `Urgent` content
  checks were never offered for ninety seconds, and an 87-token `High` turn
  waited six minutes. At `Low` throughput leads, and a full forward takes no
  more turns.
- **A sweep is never restarted.** Its finished layers have taken its rows into
  their carried state — the QSA index, the DeltaNet state, the PLE history — and
  nothing rolls that back; only the K/V is position-addressed, so only the K/V
  survives a rerun. Restarted, an outranked group ran its rows into those layers
  twice: measured on `.5`, 2026-10-16, three section slots' indexes stood 2,545
  tokens ahead of their K/V after two restarts, and the next append needed an
  index page inside the forward, which the partition refuses — failing the wave
  and the dialogue decode riding it. So a member that leaves mid-sweep (its slot
  freed, its prompt errored) takes its rows out of the held residual and the
  survivors carry on (`Scheduler::drop_wave_members`); a window that fails
  mid-sweep on a device OOM or a refused tier is retried in place, at most four
  times, with its residual put back; and anything else mid-sweep fails the
  creep's members rather than replaying them.
- **Per-slice relief.** The cheap ingest throttle (`regulate_ingest_admission` +
  the gentle warm-backed demote) also runs after each step, self-gated on an
  active ingest, so KV production is bound to the hot→warm drain rate *across* a
  long slice rather than only once per quantum.

## 8. Open questions

- **Per-cursor layer budget arithmetic.** `N/R` is the clean statement of intent;
  the exact fractional-accumulator rule (and whether prefill advances in
  contiguous layer runs or single layers per wave) is the primary tuning knob and
  should be validated against realised decode tps and ingest throughput.
- **Co-batch dtype at the shared layer.** Where decode (int8 context) and prefill
  (float context) coincide at a layer, their o_proj inputs must reconcile to one
  hidden dtype before the shared FFN — the same reconciliation the archived
  unified-wave design calls out (cheap; o_proj output is common hidden).
- **Persisted prefill activation VRAM.** Holding a large prefill's residual stream
  between waves costs `[prefill_tokens, hidden]` of resident activation for the
  duration of its (now stretched) traversal. On the 16 GB box this competes with
  KV; the throttle must fall back toward `Low` (drain fast, hold briefly) under
  VRAM pressure.
- **Bounded ingest context (prerequisite, unchanged from the archived
  unified-wave design §4.7).** Each prefilled scope must attend a bounded window, not the whole
  growing file, or the persisted prefill activation and its swept KV grow without
  limit.
