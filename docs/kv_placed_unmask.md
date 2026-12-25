# Placed K/V: where the reading error is, and unmasking it in the attention

**Status:** measured and reasoned 2026-12-20. §2 holds the measurements, every one from
WhiteWorld's RTX 3090 over zend's substrate opened read-only (`motherd/examples/reading_adapter`
at `b9c3fa55e`, removed since with the rest of the experiments' code, §8; held-out draws at
seed 1). §3 says what they mean. §4 lists what is ruled out and why. §5 is the
thought experiment, §6 the maths it leads to, §7 the tests that decide it, and §8 where the code
is. §9 (2026-12-21) is the class bias: K's class means fitted across draws, applied as a score
bias inside the decode and prefill attention kernels, with its gates, held-out reads and cost —
removed from the kernels since (§8), the kernels as they were before it.
§10 (2026-12-21) is where production's reads are lost — the sealed K/V, not the recurrence or
the selection — and the first KV layer read as a fresh prefill writes it, which takes
production's sealed turn from 5–6 clean reads of 16 to 13, rewritten after every reprojection
(§10.6) — measured with a pass that, until §10.3's fix, restarted its state at every pass
boundary. §11 (2026-12-22) is the run-off of a learned matmul against a limited prefill, both
scored against the fixed pass. §12 is the cascade production ran for a day and the arms that
replaced it; §13 is what production runs: each section's first two KV layers made from it alone
at its seal. It follows
`docs/archived/kv_reading_adapter.md`, whose per-row class core this replaces as the direction of the work.
`docs/kv_placed_unmask_theory.md` is the theory review of §5–§7: theorems with their assumptions,
the corrected first-order formulas, the recurrent layers' exact cumulative form, error and kernel
cost, and the experiments E1–E15 that decide them. Two of its findings amend this document: KV
layer 0 has no attention below it, so part of the displacement is carried by the recurrent state
the prefill brought into a section (§5 below describes the attention half only); and the
Jacobian of §6.3 is the K-norm's, `diag(g_k)/rms·(I − κ̂κ̂ᵀ)` behind `hc_mix`, not a
residual RMSNorm's.

## 1. The problem in one paragraph

A knowledge-base section is sealed once, behind the prompt up to its collection, its tree lead
and its file's earlier sections, and its K/V is stored at every attention layer. A turn places it
in the files range among other sections and reads that stored K/V. The model reads it far less
reliably than the same text prefilled fresh: it attends the file, can quote it when forced, and
still decides it does not hold it (`docs/archived/kv_reading_adapter.md` §1). The recurrent state is not
the cause, tested at length before this work. The K/V is.

## 2. Measurements

### 2.1 The patching run: both sides carry it

10 draws decoded fresh over four K/Vs (`--patch`), recognition read from the texts:

| K/V the fresh slot decodes over | Recognises the placed file |
|---|---:|
| its own (fresh) | 10 / 10 |
| production's sealed read | 4 |
| sealed K and V transplanted | 3 |
| sealed V, fresh K | 2 |
| sealed K, fresh V | 2–3 |

Either side alone carries the failure.

### 2.2 Per-row corrections from the stored row plateau

The class core (`docs/archived/kv_reading_adapter.md` §3.4) predicts each row's correction from the
stored row and its class. Held out, it explains 27.1%, 27.3% and 27.6% of V's displacement at
ranks 8, 16 and 32 (48 fitting, 16 held-out pairs), and K 26.7% and V 27.6% at rank 32 from 8 and
4. Neither data nor rank moves it. Decoded (`--trial`, 12 draws, the sections corrected on the host
and transplanted), V-only lowered recognition from 6 of 16 to 2 of 16 earlier, and the K, V and
K+V arms moved greedy decodes either way without a gain; K+V was never better than the better side.

### 2.3 The attention-space measure

`--attention` (`candle-conversation/src/reading_adapter/attention/`, `archived/kv_reading_adapter.md`
§5.4) scores the reader's own queries — read from the fresh slot's R16 chunks — against every
row of the fresh slot, with each corrected section's K and V then taken from the sealed slot at
the same positions. 12 draws, the reader's last 32 queries, every KV layer and head; means over
all of them:

| Measure | Value |
|---|---:|
| needle's attention mass, fresh → sealed K | 19.2% → 11.2% |
| needle's log mass | −0.36 |
| the other corrected sections' log mass | +0.22 |
| all corrected sections' log mass | +0.05 |
| score move μ, needle sections / others | −0.08 / +0.78 |
| spread σ about a section's μ | 1.22 / 1.23 |
| largest raise of a placed row's score | 10.2 logits |
| mass on the 8 most raised rows, fresh → sealed | 0.014% → 5.2% |
| δs over the rows the fresh query attends (mass-weighted) / over all rows | −0.94 / +0.32 |
| slope of δs on the fresh score, across rows / within a section | −0.10 to −0.14 / about the same |
| the needle's top row unchanged | 30% |
| KL of the needle's own distribution, fresh ∥ sealed | 1.15 |
| sink mass (the slot's first 4 rows), fresh → sealed | 3.9% → 2.4% |
| output error: sealed K / sealed V / both | 23.6% / 23.9% / 27.5% |
| output error, sealed V replaced by its section means | 14.0% |

Every one of the 12 draws showed the needle losing mass to its neighbours (19–46%), the placed
total barely moving.

**By RoPE band** (the head's 256 dims: 64 in 32 rotary pairs, θ 10⁷; a pair is *fast* if it
turns within 1,024 tokens; 192 *flat* dims never turn):

| Band | mean δs | rms δs |
|---|---:|---:|
| fast pairs | 0.00 | 0.08 |
| slow pairs | 0.01 | 0.36 |
| flat dims | +0.32 | 1.12 |

| Place in a section | mean δs | rms δs |
|---|---:|---:|
| first 8 rows | +0.94 | 2.34 |
| the rest | +0.32 | 1.20 |

**The rows themselves, un-rotated** (KV layer 0 shown; the other layers alike): K's sealed/fresh
norm ratio 0.99, cosine 0.95–0.98; 68% of `|δk|²` lies in the flat dims, against 67% of `|k|²`;
39% of `|δk|²` is its section's mean, 6.5% of `|δv|²`; `|δv|/|v|` 51%.

### 2.4 Candidate corrections of K, scored by attention

`attention/arms.rs`, the same 12 draws: each arm alters the corrected sections' sealed K, and
scores the needle's log mass and the output error. Oracle arms read the fresh K.

| Arm | Needle log mass | Others | Output error K / K+V |
|---|---:|---:|---:|
| sealed | −0.37 | +0.23 | 23.5% / 27.5% |
| oracle: each section's shared δk removed | −0.06 | +0.06 | 17.2% / 25.0% |
| oracle: the same, flat dims only | −0.12 | +0.08 | 18.1% / 25.1% |
| oracle: fresh K in the flat dims | −0.07 | +0.03 | 7.2% / 23.7% |
| oracle: fresh K in each section's first 8 rows | −0.23 | +0.19 | 18.1% / 25.7% |
| re-centre each section's mean K on the live rows' mean | −0.06 | +0.36 | 33.7% / 37.8% |
| the same, half way | +0.03 | +0.35 | 29.8% / 32.8% |
| the same, flat dims only | +0.02 | +0.34 | 33.1% / 37.4% |

The shared offset restores 84% of the needle's lost log mass. Re-centring restores the needle's
mass only by lifting every section, and worsens the output.

### 2.5 Decodes over corrected K/V

`--offset` (`reading_adapter/offset.rs`), decoded fresh over the sealed K/V with the corrected
sections altered on the host and transplanted; the draws the patching run read sealed and
missed or doubted are 2, 4, 6, 9 and 10.

The shared offset removed from K, on draw 2 (`style.css`, which sealed misses): with V sealed
it still says "the contents of that file aren't displayed"; with V fresh, "the files shown are
only README.md and AGENTS.md". The offset alone does not give the read back.

Fresh K in one band, V fresh, on all five failing draws:

| Draw | fresh K and V | fresh K in the flat dims | fresh K in the rotary pairs |
|---|---|---|---|
| 2 `style.css` | reads it | reads it, word for word as fresh | hesitates, does not |
| 4 `probe.rs` | reads it | reads it, identical | "there's a file ca…" |
| 6 `ground_lens.rs` | reads it | reads it | "there's a file called…" |
| 9 `remote_fs_session.rs` | reads it | reads it, identical | "there's a file…" |
| 10 `drafts/tests.rs` | reads it | reads it | "there's a file called…" |

### 2.6 How many directions a section's displacement spans

`attention/rank.rs`, 6 draws, every KV layer: the share of a section's displacement energy its
mean and its top `r` directions hold, the directions taken from its own rows ("own"), and the
share of its rows past the 32nd that its first 32 rows' mean and directions hold ("later").

| Directions | 0 | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| K flat dims, own | 21% | 27% | 31% | 37% | 45% | 55% | 67% |
| K flat dims, later | −4% | 0% | 3% | 7% | 13% | 20% | 31% |
| V, own | 2% | 15% | 17% | 20% | 25% | 33% | 44% |
| V, later | −8% | 0% | 1% | 3% | 6% | 10% | 17% |

All six draws within two points of these.

## 3. What the measurements say

1. **The error is in the content of K, not its position.** The rotary pairs carry almost none of
   the score error; the 192 flat dims carry about 90% of it and all of the mean shift, because
   the reader's queries are heavy there (RoPE models keep large Q and K values in the
   position-free dims — Jin et al., arXiv 2502.01563; Barbero et al., arXiv 2410.06205). K is
   turned, not stretched.
2. **A fifth of it is shared by a section, and that part is the loudness.** Each sealed section
   is lifted as a whole; the lift takes the needle's attention for its neighbours. Removing it
   restores most of the needle's mass but not the read.
3. **The rest is each row's own, and high-dimensional.** It is not a function of the stored row
   (the 27% ceiling), not of a section's first rows (−4%), and not a few directions (32 hold
   two-thirds even fitted on the section itself). It reshuffles which of the needle's rows are
   read, and the read depends on that.
4. **It lives where §2.5 says.** Fresh flat dims of K, with V fresh, give the fresh read on every
   failing draw; fresh rotary pairs never do. V's part is per row (6.5% shared) and is not yet
   isolated in a decode.

## 4. Ruled out

- **A per-row correction computed from the stored tensor alone** — the class core, any per-row
  map, a re-centring: §2.2, §2.4–§2.6. What the stored tensor does support is a correction
  shared by a class of rows, fitted across draws (§9): it recovers most of the reads that fail,
  without the per-row part.
- **Resealing behind another prefix.** The seal prefixes are deliberate: without a prefix in
  front the model read even worse, and today's seals are the most coherent base without
  adjustment. A fix acts at read time on top of them.
- **Recomputing placed sections at read**, whole or in part (CacheBlend's selective recompute):
  it is the prefill provenance selection exists to avoid. The one exception is §10's, chosen
  over a predicted form of it: the first KV layer's K, which the tokens alone determine through
  the recurrent blocks below the first attention layer — four of forty layers, no attention
  recomputed, the stored K/V never written.

## 5. The thought experiment

Two sections in two separate conversations, placed at positions that do not overlap in the
gap: each conversation reads its own section correctly. In one conversation together, the read
fails.

- **Where masks act.** A mask decides what a token being computed attends to. At read only the
  reader's tokens are computed; placed sections are stored.
- **Sealed sections are already masked from each other.** Each was prefilled behind its own
  seal prefix and never saw the sections it is placed beside, so each section's K/V is exactly
  what it is in its own conversation (block attention, parallel encoding).
- **Fresh is the unmasked case.** A fresh prefill is causal: a later section attends to every
  section before it and its K/V carries them. Part of the sealed–fresh displacement of §2 is
  just that.
- **So the combined case differs from the separate ones only in the reader's softmax over the
  union**, and in what each section would have carried had it seen the others.

The question it leads to: can a section's K/V be made, after the fact, to have seen the
sections now placed before it — and every later token likewise — without recomputing anything?

## 6. The maths

### 6.1 Attention over a union is a merge

For a token `t` with query `q_t` over a visible set `X`, with `s_tj = q_t·R(p_j − p_t)·k_j/√d`:

`Z_t(X) = Σ_{j∈X} exp(s_tj)`, `o_t(X) = Σ_{j∈X} exp(s_tj)·v_j / Z_t(X)`,

and for disjoint `X`, `Y`, exactly:

`o_t(X ∪ Y) = [Z_t(X)·o_t(X) + Z_t(Y)·o_t(Y)] / [Z_t(X) + Z_t(Y)]`.

The reader's output over the placed sections is `Σ_S w_S·o(S)` with `w_S ∝ Z(S)`: the
loudness of §3 (2) is these weights.

### 6.2 Unmasking at one layer is exact and cheap

Token `t` of section B saw `X = C_t` (its seal context and its own earlier rows). Seeing the
placed sections before it, `Π_{<t}`, as well:

`o_t* = o_t + m_t`, `m_t = λ_t·(o_t(Π_{<t}) − o_t)`, `λ_t = Z_t(Π_{<t}) / (Z_t(Π_{<t}) + Z_t(C_t))`.

Removing a context `P` it saw and should not have is the same with a minus:
`o_t' = (Z_t(C)·o_t(C) − Z_t(P)·o_t(P)) / (Z_t(C) − Z_t(P))`. The message `m_t` needs only `t`'s
query and the placed sections' stored K/V: an attention, no prefill, no FFN, no MoE.

**This is the error of §3 (3).** Each row's message is what that row would have read from the
context: every row's query meets the context's keys differently, so it is per row,
high-dimensional, and not a function of the row's stored K or V. Its section mean is the shared
offset.

### 6.3 The cascade

The message reaches the residual as `W_o^{(l')}·m_t^{(l')}` (through the output gate), and from
there every layer above:

- the K/V of B at higher layers: `Δk_t^{(l)} = W_k^{(l)}·J_t^{(l)}·Δh_t^{(l)} + …`, `J_t` the
  RMSNorm Jacobian `diag(g)/rms_t·(I − ĥĥᵀ/d)`;
- B's own queries at higher layers, so the next layer's `λ_t` and `o_t(Π)` change;
- B's later tokens, which attend B's earlier ones.

The exact unmask is B's forward again with `Π` visible — recomputation, ruled out. The cheaper
levels:

1. **The direct path:** each attention layer's message exact, carried straight up,
   `Δh_t^{(l)} ≈ Σ_{l'<l} W_o^{(l')}·m_t^{(l')}`, `Δk_t^{(l)} ≈ W_k^{(l)} J_t^{(l)} Δh_t^{(l)}`,
   `Δv_t^{(l)} ≈ W_v^{(l)} J_t^{(l)} Δh_t^{(l)}` — the MoE and the messages' effect on each other
   left out.
2. **First order:** the linearised cascade through the norms and the attention projections, the
   MoE still out.

### 6.4 In the reader's attention, as a correction term

The reader needs `q·Δk_j`, not `Δk_j`:

`q·Δk_j = Σ_{l'<l} (A_{l,l'}·q)·m_j^{(l')}`, `A_{l,l'} = (W_k^{(l)} J W_o^{(l')})ᵀ`:

the reader's query mapped down to a virtual query at each lower layer, read against `j`'s
message there. `Σ_j p_j·Δv_j` collapses the same way through `W_v J W_o`. The correction is a
term in the attention function — on the scores and on the output — and nothing stored is
rewritten. Every stored token after a placed section takes it: the sections beside it, earlier
turns, everything not computed at read.

### 6.5 Cumulative and cheap: the placed flags as a running state

Computed directly, `m_j` costs every stored token's query against every placed key, `O(N·|Π|)` a
layer — a prefill's attention. With a feature map, `exp(q·k) ≈ φ(q)·φ(k)` of rank `r`:

`Z_j(Π) ≈ φ(q_j)·z_Π`, `Z_j(Π)·o_j(Π) ≈ φ(q_j)ᵀ·S_Π`, `z_Π = Σ_{i∈Π} φ(k_i)`,
`S_Π = Σ_{i∈Π} φ(k_i)·v_iᵀ`.

- **A section's state `(S_I, z_I)` depends only on its own K/V,** so it is computed once, at
  seal, and stored with it: `r × d` a layer and head.
- **A placement is a sum.** Walking the positions in order, each placed flag adds its section's
  state to a running prefix, `S_{<j} = Σ_{I before j} S_I`, carried to every token after it; a
  context to be removed subtracts.
- **A stored token's message then costs `O(r·d)` a layer, however much is placed:**
  `m_j ≈ λ_j·(φ(q_j)ᵀ S_{<j} / φ(q_j)·z_{<j} − o_j)`.
- **In the flat dims there is no position.** The damage is there (§3 (4)); a feature map over the
  flat dims alone makes every state position-free, the same wherever its section is placed in
  the gap. The rotary pairs are left out, as §2.5 allows.

### 6.6 What a stored token must carry

For `λ_j` and `m_j` at each lower layer:

- `φ(q_j)`, its query features: today only the first query head of a KV group is kept, and only
  while a block is R16. A rank-`r` feature vector a layer is the compact form.
- `Z_j(C_j)`, its own log-sum-exp: one scalar a head and layer, kept at seal.
- `o_j`, or its effect `W_o·o_j`, for the `−λ_j·o_j` term — the old context's dilution. The open
  term: to first order a rescale of the attention part of the residual; a low-rank form, or
  folding it into the readout, are the candidates.

## 7. The approximations, and the tests that decide them

1. **The direct path against the measured displacement.** For a section, with the fresh slot's
   queries kept native at every layer, compute the direct-path `Δk, Δv` exactly and compare with
   the sealed–fresh displacement of §2 in the flat dims: the share it holds, and — decoded as the
   offset arms are — whether it gives the read back.
2. **The feature map.** How well a rank-`r` `φ` reproduces `Z` and `o(Π)` on real Q and K.
3. **What a token carries.** Whether a first-head or low-rank query, and a stored LSE, are
   enough: a sweep of (1).
4. **V on its own.** Fresh K in the flat dims with V sealed: whether V's per-row part breaks the
   read once K is right. Run on 2026-12-20 (§9.1): 4 of 5 failing draws read.

## 8. Where the code is

What production runs — each section's own first two KV layers, made at its seal (§13):

| What | Where |
|---|---|
| the model layers they are prefilled through, how the passes are packed, the prefill, and the splice into the seal's records | `candle-conversation/src/scheduler/own_layers/` (`span`, `pass`, `prefill`, `splice`) |
| where a seal takes them | `Scheduler::finalize_done_section_ingests` (`scheduler/prefill/section_ingest.rs`), `SealAction::Section::own`, `perform_seal_and_write` |
| the recipe every section stream and branch checkpoint is keyed by | `persistence::content_hash::SEAL_RECIPE` |
| the model's rotary pairs and base | `ModelCoreProperties::rope_theta`, `ConversationEngine::rotary` |

None of this document's corrections runs at read: the slot reads every placed section's body as
its seal recorded it, and the one thing computed live is each section's header
(`docs/section_scaffold.md` §3.4, `candle-conversation/src/scheduler/section_heads/`). The reading
cascade of §12, its calibration, and §10's pass are removed — the `reading_cascade` module, the
first KV layer's correction and the pass over token windows in the scheduler, the capture and
section value reads, `ManagedBatchedModel::keep_carried_state`, `zend`'s `calibrate::reading`
and its lease and status line. They stand at commit `3b350873f`, as do the arms of §12.3 on
branch `exp-section-reset`.

**The experiments' code is removed** — the attention-space measure, the offset and class-mean
decodes, the class bias in the kernels and the model, the run-off's learned matmul, windows,
row cache and scoring, the offline sweep, and the `motherd/examples/reading_adapter` harness
that ran §2, §9, §10's measures and §11. It stands at commit `b9c3fa55e`, where every number in
§2–§11 was read: `candle-conversation/src/reading_adapter/`, `candle-kernels/src/reading_adapter*.cuh`
and the `CBIAS` paths of the int8 decode and prefill kernels, `candle-transformers/src/models/reading_adapter/`,
`candle-conversation/examples/runoff_sweep.rs`, `decode_ab compare-bias`. Its data is on
WhiteWorld: `D:\reading_adapter\attn1`, `attn2`, `offset2`, `offset3`, `rank1`,
`night1`–`night4`, `rec1`, `rec3`, `ceil2`, `lz4`, `lz5`, `lz6`, `runoff3`–`runoff6`, `rows`,
`rows2`, `prod_stored`, `prod_v2`, `prod_check`, `bench`.

## 9. The class bias

### 9.1 What a correction has to reach

The five draws the patching run reads sealed and misses or doubts (§2.5: 2, 4, 6, 9, 10),
decoded fresh over the sealed K/V with the corrected sections altered on the host:

| Arm | Reads the file |
|---|---:|
| fresh K in the flat dims, V **sealed** | 4 / 5 |
| a section's own rank-32 flat K correction (oracle coefficients), V fresh | 5 / 5 |
| fresh K and V at KV layer 0 only | 4 / 5 |
| fresh K and V at KV layers 1 and above | 5 / 5 |

K is the lever: with K right, V's per-row part breaks one read of five. A rank-32 correction is
enough for every one. And the failing reads are fragile — one layer's repair flips most of them
— which is what lets a partial correction work.

### 9.2 A class's mean, fitted on other draws

The classes (ordinal band × offset band × member, 30; `reading_adapter/class.rs`) each take the mean K
displacement in the flat dims and the mean V displacement over the corrected rows of draws
apart from the ones read (`attention/class_offset.rs`). Read less their classes' means — no
fresh row, nothing per section — the five failing draws, against the sealed K/V transplanted
(the patching run's `sealed_kv`), fitted on 8 other draws:

| Draw | sealed K/V | class means of K and V |
|---|---|---|
| 2 `style.css` | "the contents of this file aren't displayed" | misses |
| 4 `probe.rs` | "this file isn't included in the knowledge base" | "contains a substantial portion of this file" |
| 6 `ground_lens.rs` | reads it | reads it |
| 9 `remote_fs_session.rs` | "this file isn't included" | "there's a file called … but the parts shown are small fragments" |
| 10 `drafts/tests.rs` | lists other files | "contains a file called … split into multiple parts" |

One of five read sealed; four of five find the file with the class means (two read it, two find
it in parts).

### 9.3 In the kernels

A class's mean K displacement lies in the flat dims, which never rotate: a stored key of class
`c` read as `k − c_c` scores `q·k − q·c_c`, the same bias for every key of the class. So the
kernels bias the score, not the key (`CBIAS`, the int8 decode tile kernel's and the int8
prefill kernel's one instantiation beside the base):

- each launch computes its rows' biases `−(q·c_c)·scale` for every class once, ahead of the
  attention, from the unrotated query (the offsets are zero in the rotary pairs, so the rotation
  leaves the dot alone): a warp-reduced dot per row and class (`reading_adapter_cbias.cuh`) —
  float in log2 units for decode, into a `grow_scratch` pool of 124 B a row as the split-KV
  partials are; half for prefill, into the carve the plan prices (`reading_adapter_bias_bytes`,
  62 B a row). A block stages its rows' 31 values into shared memory with its Q (half in the
  prefill kernel, whose float table would pass the 48 KB of static shared memory). Computed in
  each block's prologue instead, every KV split and key window reread the head's 30 offsets
  (15 KB) for the same rows;
- each column's class is read from the slot's class table where its group is committed;
- at QK, each live column's score takes its row's bias for its class, before the mask and the
  softmax; nothing else in the loop changes.

It keeps **no class sums and no per-split state**: the class-sum pool that had the class core
unbound from production and then removed (`docs/archived/kv_reading_adapter.md` §8), up to ~3 GB a
launch, has no counterpart; its scratch is 31 values a row. A launch with no class offsets
runs the base instantiation, bit for bit. The V means are not applied in the kernels: on
held-out draws they cost reads (§9.6).

### 9.4 Correctness

`decode_ab compare-bias` against FP32 attention over the stored context with every corrected
key less its class's offset (seeded offsets in the flat dims), RTX 3090, Qwen4's shape:

| Stage | scenarios × formats | vs FP32 biased (cos) | vs FP32 unbiased (cos) |
|---|---|---:|---:|
| decode | 3 × 4 (bf16, q8_0, q4_0, q4_ks), and 3 × 11 at smaller offsets | 0.999986–0.999988 | 0.99478–0.99542 |
| prefill, 64 tokens | 2 × 3 (bf16, q8_0, q4_0) | 0.999985–0.999987 | 0.99391–0.99522 |

Every cell passes; the kernel follows the biased reference, not the plain one. The base
kernels are unchanged: `compare` 242 of 242 and `compare-prefill` 242 of 242 (the full default
sweeps).

### 9.5 In the model

The class offsets are a buffer of the load on the held ground, one per engine instance, over
every KV layer including the draft head's (`OffsetsBuffer`, 337,920 B on Qwen4), zero and bound
to no launch until fitted offsets are loaded (`install_reading_offsets`, through the model, the
scheduler and the engine). Every wave's decode and prefill groups and every draft walk then bind
them with their sequences' class tables (`WaveAdapter`); the plan prices the class tables and
the prefill's row biases (`ModelGeometry::class_bias`), and the prefill launcher carves the row
biases.

### 9.6 Held out

Sixteen draws (seed 7), the offsets fitted on twelve others, the first 64 tokens of each read.

**Host-applied, the corrected sections over the trial's sealed K/V** (`--offset-fit 12`, the
`offset` arms; `D:\reading_adapter\night3`), judged on whether the read finds the file and reads
it from the knowledge base:

| Arm | Reads |
|---|---:|
| sealed | 14 / 16 (2 misses, 14 reaches for `file_read`) |
| class means of K | **15 / 16** (2 misses) |
| class means of K and V | 13 / 16 (2 misses; 7 confuses the path; 3 and 14 doubt it) |

K's class means read draw 14 and break none. Adding V's breaks one and doubts two, so the kernels
take K's alone.

**Through the production kernels**, every placed section of the slot sealed and read through
the class bias (`--bias-verify 16 --offset-fit 12`; `D:\reading_adapter\night4`). Production's
sealed read is weaker than the trial's: most draws second-guess the file's path ("But wait — the
knowledge base shows the file at …? Actually …") before answering. Counting a read that takes
the file from the knowledge base without doubting its path:

| Arm | Clean reads |
|---|---:|
| sealed | 6 / 16 (0, 3, 5, 8, 12, 15) |
| class bias | 8 / 16 (0, 1, 3, 5, 6, 8, 12, 15) |

The bias reads 1 and 6 cleanly where sealed doubts. It doubts 7 and 13, where sealed doubts and
then settles. Draw 2 misses on every arm, as it does in the trial. The gain is real but smaller
than the trial's. The trial corrects the sections it fits on; production classes every placed
section, including ones whose displacement the trial's fit never saw.

### 9.7 Cost

`decode_ab profile`, RTX 3090, q4_0 arenas, 100 decode and 10 prefill iterations of 64 tokens,
two interleaved rounds each (`D:\reading_adapter\bench`):

| Scenario | before | after, no offsets | after, class bias |
|---|---:|---:|---:|
| q4_b1_kb40 decode | 785.0, 787.8 µs | 783.6, 785.6 µs | 800.0, 812.7 µs |
| q4_b8_kb40 decode | 5,747, 5,732 µs | 5,734, 5,745 µs | 5,818, 5,818 µs |
| q4_b8_ctx8k decode | 1,213.6, 1,213.4 µs | 1,212.4, 1,214.9 µs | — |
| q4_b1_kb40 prefill | 8.10, 8.20 ms | 8.07, 7.97 ms | 8.50, 8.25 ms |
| q4_b8_kb40 prefill | 70.4, 70.2 ms | 70.2, 71.1 ms | 71.8, 72.4 ms |

With no offsets installed the kernels time as they did. Turned on, the bias costs 2–3.5% of a
batch-1 decode, 1.3% at batch 8, and 2–3% of a prefill: the per-score add and the column
classes the inner loop reads. Computing the row biases per block instead of once a launch was
within a point of this, so the dot products are not where the cost is. (`ctx8k` places no
sections, so it has no biased arm.)

## 10. The first KV layer, read as a fresh prefill writes it

The pass of this section no longer runs in production: it ran four layers over every prompt at
every projection, 1–4 s a reprojection, and the reading cascade (§11, §12) takes its place. It
runs at calibration alone, as the reference the cascade is fitted to.

### 10.1 Where production's reads are lost

The 16 held-out draws of §9.6 (seed 1), each decoded by production's own sealed turn and by
the fresh side over the same prompt (`motherd/examples/reading_adapter --recurrence`;
`D:\reading_adapter\rec1`, `rec3`), counted by one rule: a **clean read** takes the file from the
knowledge base and describes it, without doubting its path or reaching for a tool to read it.

| Arm | K/V | Recurrent state | Clean reads, QSA | Clean reads, dense |
|---|---|---|---:|---:|
| fresh | fresh | fresh | 16 | 16 |
| fresh K/V, production's recurrence | fresh | production's | **16** | — |
| sealed K/V, fresh recurrence | sealed | fresh | 10 | — |
| sealed K/V, production's recurrence | sealed | production's | 10 | 9 |
| production's sealed turn | sealed | production's | 5–6 | 7 |

- **The recurrence costs nothing**: fresh K/V reads every draw under the state production's
  recurrence leaves, which never ran over the placed files.
- **The selection costs a read or two**: read densely (a QSA budget past the RoPE reach), the
  sealed arms move by one or two, draw 2 coming back. The transplant arm reads 10 under QSA
  because its index is the fresh side's, which steers past the blocks that confuse it; dense, it
  doubts where production does.
- **Production's reads are the sealed K/V's.** What fails is mostly the path: "the knowledge
  base shows the file at `…`? Actually …", and once another file's content read as the asked
  one's.

§9.6's trial baseline (14 of 16 sealed) was the offset decode's own sealed side, read under a
looser rule; under this one it reads 10.

### 10.2 What a correction has to reach

The six draws the transplanted sealed K/V fails (2, 4, 9, 10, 14, 15), decoded with the corrected
sections given each of (`D:\reading_adapter\ceil2`):

| Arm | Clean reads |
|---|---:|
| fresh K in the flat dims, V sealed, every KV layer | 6 / 6 |
| a section's own rank-32 flat K correction, V sealed | 5 / 6 |
| **fresh K in the flat dims at KV layer 0 alone**, V sealed | **5 / 6** |
| fresh K and V at KV layer 0 alone | 5 / 6 |
| fresh K and V at KV layers 1 and above | 6 / 6 |

One layer's K, in the 192 dims that never rotate, carries most of the read. And that layer is
the one whose K the stored tokens determine: Qwen4's schedule opens with three Gated DeltaNet
blocks and nothing attends below the first attention layer, so a token's K at KV layer 0 is a
function of the tokens before it through those blocks' recurrence alone
(`docs/kv_placed_unmask_theory.md` §1.1, Theorem 2). A placed section's stored K there was
computed behind the prefix it was sealed behind; a fresh prefill computes it behind what the
slot places before it.

### 10.3 The pass

Once a projection has assembled a reading slot, the prompt's tokens up to its last placed
section — glue its ids, a section its stored ids, a hole none — are run on a scratch sequence
through the model's layers up to and including the first attention layer (four of Qwen4's
forty), and the slot's KV layer 0 takes that pass's K in the flat dims; its rotary pairs keep the
stored K and its V the stored V (`projection_assembler::layer_zero`). The rewrite is a float copy
of the slot's layer ([`ChunkedKvBacking::float_copy_with`]), installed in place of the layer with
its holes set back (`position_leads`, `set_position_leads`): every chunk written is converted into
bands of its own, a float one included (`dequantize_sealed_copying`), so the stored chunks every
other reader shares are never written, the seal is untouched, and every other layer is as stored. A slot
with a turn ahead of a placed section is left as stored, since a turn is placed with its
reasoning windowed out and its rows are not its ids in order.

The pass is what a fresh prefill computes at those rows — there is no attention below the first
attention layer to differ — so the correction is computed, not fitted: nothing is calibrated,
stored or carried between engines. It is a recompute at read of one layer's keys, of what the
tokens alone determine; the sealed K/V stays the provenance, and the correction is the slot's own.
Each pass's rows are read off the layer as its forward returns: a sequence that never reaches the
layers past the window keeps its offset at the K/V every layer holds, which is none, so every
pass writes from the layer's start. A model takes a wave entering at position 0 for a sequence
starting over and resets its carried state there — the recurrent state and the PLE history — so
each pass after the first says it carries the last one's
(`ManagedBatchedModel::keep_carried_state`) and drops the index it would otherwise read past.

Until 2026-12-21 it did not, and every pass after the first ran from an empty state, as if the
prompt began at its first row: the pass's rows stood 0.297 from the fresh slot's in the flat dims
(√ of the squared gap over the squared norm, 69K rows of draw 0), further than the stored rows'
0.221, at every depth into a section. The 12 and 13 of §10.4 were read with that pass. Carried,
the pass stands 0.084 from the fresh slot, flat across depth (0.082–0.089 from a section's first
row to its 4,096th) — the floor between two computations of the same K, the fresh slot's a
prefill of all forty layers piece by piece, the pass four layers in passes of the budget — and
run twice it gives the same rows to the bit, as production installs them
(`motherd/examples/reading_adapter --runoff`; `D:\reading_adapter\runoff3`, `runoff4`).

A predicted form — Theorem 2's first-layer term from the tokens and a fitted transport through
the two blocks above it — was weighed and not built: it runs the first block over the prompt and
over each section's seal prefix at read in any case (the per-token factor `ψ` is ~30× a token's
K/V to store), and can only recover part of what the exact pass does.

### 10.4 Held out, through production's turn

The same 16 draws, production's sealed turn with the pass (`D:\reading_adapter\lz4`):

| | Clean reads |
|---|---:|
| sealed, before | 5–6 / 16 |
| **sealed, KV layer 0 read fresh** | **12 / 16** (0, 1, 2, 3, 4, 5, 6, 8, 10, 11, 13, 15) |
| fresh | 16 / 16 |

Draws 1, 4, 6, 11 and 13 no longer doubt the path, 2 finds the file it missed, 10 no longer
reads another file's content as the asked one's. 7, 9 and 14 still doubt the path and 12
reaches for the tool: fresh K/V at layers 1 and up reads them (§10.2), an error the attention
carries, which a pass of the layers below the first attention layer cannot reach.

That run's reprojections were stale. A reprojection reorders the knowledge base's sections,
so its prompt agrees with the last one's only up to a row — the system prompt's end at 6,816
rows, often; 25–50K at most — and every row past it has a new fresh K. The copy refused a write
onto a chunk already float, so the chunks a rebuild kept from the last copy held K computed
behind the last layout: on draw 0's second projection, 1,700 of 2,181 chunks. Every chunk at or
past the first changed row is written again now (§10.6), and the same 16 draws read
(`D:\reading_adapter\lz5`):

| | Clean reads |
|---|---:|
| sealed, KV layer 0 read fresh, rewritten after every reprojection | **13 / 16** (all but 7, 9, 14) |

Draw 12 no longer reaches for the tool ("already contains the full file content in parts"); 7,
9 and 14 still doubt the path.

### 10.5 Cost

No kernel changes: decode and prefill run the base kernels. The pass runs at projection, on
WhiteWorld's RTX 3090: a layout first placed, 3.5–7 s for 35–65K prompt tokens (13.4 s at 85K;
the run's first, 53 s, filled the expert cache cold), about 7–8K tokens a second through the four
layers. A reprojection runs the pass over the whole prompt again and writes the chunks of §10.6,
two to six times a turn; split (`D:\reading_adapter\lz6`, the log's `pass_ms`, `read_ms`,
`copy_ms`, `install_ms`):

| Part | A reprojection at 30–69K rows |
|---|---:|
| the pass, ~30K tokens a second | 0.9–3.1 s |
| reading the written chunks' stored K | 0.04–0.33 s |
| the copy and its writes | 0.07–0.65 s |
| installing the layer | under 1 ms |

The pass is the cost, and it is compute: the four layers over every row. Two things would cut
it, both in the model: resuming at the first changed row, from the scratch's recurrent state
there — which saves the agreed rows, half the pass on these draws, but a snapshot is every
recurrent layer's state, ~290 MB, where the pass needs the three below the first attention
layer; and ending the pass at the first attention layer's K, where it now runs that layer's
attention and FFN for nothing, a quarter of it.

### 10.6 The pass's rows, kept

*Removed with the pass from production (§12); kept here as the record of what ran.* The pass's
prompt and its K in the flat dims were kept on the slot, as F16 — the copy's band
type, so a kept row writes what the pass's would (`projection_assembler::layer_zero_rows`,
~770 bytes a row) — with which of the slot's chunks hold them, each known by its K bands. At the
next projection a chunk is written when it does not hold them — the rebuild put it back from the
store — or holds them at or past the first row whose prompt changed. When none is, nothing runs;
when the kept rows cover the prompt, no pass runs and the chunks take the kept rows. A pass that
cannot run (its scratch refused the ground for its state) leaves the slot as stored and logs it;
nothing of the slot has changed by then. A fork starts from its parent's rows, shared, since its
slot holds the parent's chunks.

On these draws the prompt changed at 38 of the 39 reprojections: the kept rows decide what is
written more than they save a pass. The one they covered took 0.66 s against ~2 s.

## 11. The run-off: a learned matmul against a limited prefill

Two ways to give a slot's first KV layer most of §10's correction for less than §10's pass,
measured against the pass itself (`reading_adapter::runoff`, `reading_adapter --runoff`):

- **A limited prefill** recomputes each corrected section's first `rows` rows over a window of
  the prompt — `lookback` tokens before the section, then those rows — from an empty recurrent
  state, the rest of the section left as stored (`lookback:rows`).
- **A learned matmul** predicts each row's correction in the flat dims from what the slot holds
  without a forward, ridge-fitted per KV head and depth band (`[0,16)`, `[16,64)`, `[64,256)`,
  `[256,1024)`, `1024+`) on draws apart from those it is scored on. Three forms:
  - *row*: the row's stored K;
  - *row + context*: with the stored mean of the previous placed section's last 64 rows and
    the section's own stored mean, all linear;
  - *cascade*: §6.5's running state — a row's correction is a low-rank bilinear map of the row
    and its section's context, the context being the previous section's **corrected** tail, how
    far that tail was corrected, the section's own first rows as stored, and the corrected tail
    before that, compressed to its top 8 directions over the fitting sections. Sections are
    corrected in prompt order, each reading the corrections before it
    (`docs/kv_placed_unmask_theory.md` Theorem 2: at the first KV layer a row's error is the gap
    between the state its prefix leaves and the one its seal prefix left, carried to it through
    the section — a section's term times a row's).

Every arm is scored by the share of the stored rows' error it leaves,
`Σ|arm − pass|² / Σ|stored − pass|²` in the flat dims (0 the pass, 1 the stored rows), and
decoded over the sealed slot with only the corrected sections' first-layer K replaced. The
matmul is fitted on 24 draws past §9.6's (18 fitted on, 6 choosing the ridge; 982,513 rows),
and scored on §9.6's 16 (seed 1), WhiteWorld's RTX 3090 (`D:\reading_adapter\runoff5`,
`runoff6`; each draw's rows kept in `D:\reading_adapter\rows`, `--runoff-rows`).

### 11.1 How close each comes, held out

| Arm | Error left, 16 draws | Its first row | Rows 64–127 | Rows 1,024–2,047 | Tokens run, draw 0 |
|---|---:|---:|---:|---:|---:|
| the pass (§10) | 0 | 0 | 0 | 0 | 69K |
| the fresh slot, every layer prefilled | 0.160 | 0.012 | 0.079 | 0.202 | — |
| matmul, row | 0.608 | 0.325 | 0.601 | 0.638 | 0 |
| matmul, row + context | 0.540 | 0.179 | 0.502 | 0.590 | 0 |
| matmul, row + context, fitted on the draw itself | 0.487 | 0.126 | 0.450 | 0.542 | 0 |
| limited prefill 256:256 | 1.075 | 0.478 | 1.329 | 1.000 | 20K |
| limited prefill 1024:1024 | 0.914 | 0.214 | 0.756 | 1.000 | 69K |
| limited prefill 1024:65536 (whole sections) | 0.997 | 0.214 | 0.756 | 1.157 | 110K |
| limited prefill 4096:4096 | 0.639 | 0.109 | 0.401 | 0.813 | 214K |

The fresh slot's 0.160 is the floor between two computations of the same K (§10.3): an arm
under it is as close to the pass as a prefill of every layer is.

**A limited prefill does not pay.** The recurrent state remembers the prompt far past a
section's start: a section recomputed whole from 1,024 tokens of the prompt before it is as far
from the pass as its stored rows (0.997), which its seal prefix wrote. Started from an empty
state, a window is no closer than the seal prefix's state unless it reads back thousands of
tokens; at 4,096 it runs three times the pass's tokens and leaves 0.64.

**A linear matmul plateaus near half.** Fitted on the draw it is scored on it still leaves 0.49:
the rest is not linear in what it reads.

### 11.2 The cascade

Choosing its ridge on the 6 draws apart (the reference's tails as context): row 37.0% of the
error removed, row + context 43.1%, **cascade 54.0%** — past the linear form's own-draw ceiling.
Held out, reading its own corrections in prompt order:

| Draw | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cascade | **0.427** | **0.407** | **0.410** | **0.448** | **0.437** | **0.432** | **0.399** | **0.451** | **0.464** |
| row + context | 0.540 | 0.526 | 0.548 | 0.566 | 0.557 | 0.553 | 0.520 | 0.543 | 0.558 |

Its own corrections fed forward cost it nothing against the reference's tails (`runoff6`, stopped
after these nine for §11.4's form).

### 11.3 Reads

Decoded over the sealed slot, 64 tokens, clean reads of the 16 (§10.1's rule; "I need to
investigate this further" followed by a read from the knowledge base counted clean, every arm
alike; `runoff5`):

| Arm | Clean reads | Missed |
|---|---:|---|
| stored | 12 | 4, 6, 9, 14 |
| the pass | 14 | 9, 14 |
| matmul, row + context | 14 | 4, 9 |
| matmul, own-draw fit | 14 | 9, 14 |
| limited prefill 1024:1024 | 12 | 2, 7, 9, 15 |
| limited prefill 4096:4096 | 12 | 6, 9, 14, 15 |

This decode is gentler than production's turn — the stored rows read 12 here and 5–6 there — so
a read or two is inside its noise. The limited prefills miss draws the stored rows read (2, 7,
15: a doubted path, another file's content), as their error says they should.

### 11.4 The cascade's second form

Each adjustment of §11.2's cascade added alone, fitted and scored from the kept rows without the
model (`candle-conversation/examples/runoff_sweep`, `D:\reading_adapter\rows2`, which adds each
corrected row's stored V at the first KV layer and K at the second): every second row of the 18
fitting draws summed, the 6 ridge draws whole, the held-out column one draw (the others were still
being read).

| Adjustment | Removed of the ridge draws' error | Held out, draw 0 |
|---|---:|---:|
| the cascade as §11.2 | 45.5% | 0.454 |
| `decayed`: every earlier section's corrected tail, `0.7ᵏ` the one `k` back | 47.2% | 0.445 |
| `intra`: the decayed mean (`0.98`) of the stored rows before a row in its section | 47.1% | 0.440 |
| the same at `0.9` | 47.1% | 0.440 |
| `aux`: the row's stored V at the first KV layer and K at the second | **48.0%** | **0.428** |
| `rank12`: twelve context directions | 47.0% | 0.431 |
| `bands10`: ten depth bands, `[0,4)` … `[1024,2048)`, `2048+` | 45.1% | 0.424 |
| `gap`: the glue tokens between a section and the one before, `ln(1 + n)` | 45.5% | 0.454 |
| a second stage, its own corrected start in its context | 46.1% | 0.452 |

The glue gap is one scalar beside a thousand dims of context and is never among the top
directions, so as built it reaches no map; the second stage costs a first stage's fit and adds
nothing held out. The four that help each reach a different part of the error — the prefix
(`decayed`), the section's own tokens the state gap travels through (`intra`), what else the
slot stores for the row (`aux`) — and stack. Fitted on every row of the 18 draws and scored on
all 16:

| Form | Removed of the ridge draws' error | Held out, 16 draws | Per draw | Its first row | Rows 16–31 | 128–255 | 1,024–2,047 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rank12` + `decayed` + `intra` + `aux` | 60.2% | 0.363 | 0.332–0.397 | 0.040 | 0.103 | 0.262 | 0.464 |
| **the same + `bands10`** | **63.4%** | **0.330** | 0.294–0.373 | 0.034 | 0.089 | 0.232 | 0.429 |

The second form leaves 0.330 against the first's 0.40–0.46 on every one of the draws both were
scored on, a little over twice the fresh slot's floor of 0.160; what it leaves is mostly deep in
long sections. It is what the reading calibration fits (§12).

### 11.5 Against what came before

Every correction tried on this problem, each on the measure it was scored on — they were scored
at different layers and in different spaces, so the columns do not compare across rows; the
first-KV-layer share of §11.1 is the one measure the run-off puts every newer arm on.

| Method | Where | What it reads at run time | Measured | Result |
|---|---|---|---|---|
| per-row class core (`docs/archived/kv_reading_adapter.md` §3.4) | §2.2 | the stored row and its class | share of K/V displacement explained held out, every layer | 26.7% K, 27.6% V at rank 32; decoded, V alone took reads 6 → 2 of 16 |
| a section's shared offset, oracle (fresh rows needed) | §2.4 | — | the needle's lost log mass restored | 84%, no read restored |
| a section's own rank-32 flat K, oracle | §2.6, §10.2 | — | its displacement energy held; reads of the 6 sealed misses | 67%; 5 of 6 |
| class bias in the kernels, fitted on other draws | §9 | the row's class | clean reads through production's kernels | 8 of 16 against 6 sealed |
| the pass with its state restarting every pass (§10.3's bug) | §10.4 | the prompt, four layers | gap to the fresh slot, flat dims, draw 0; production's reads | 0.297 (stored 0.221); 12, then 13 of 16 |
| a predicted first layer (Theorem 2), not built | §10.3 | block 0 run at read, a stored factor ~30× a token's K/V | — | weighed against the pass, set aside |
| limited prefill 4096:4096 | §11.1 | the prompt, four layers, 3× the tokens | share of first-layer error left | 0.639 |
| matmul, row + context | §11.1 | the stored rows | share left | 0.540 |
| cascaded matmul | §11.2 | the stored rows, corrected in order | share left | 0.399–0.464 on draws 0–8; 54% removed on the ridge draws |
| **cascaded matmul, second form** | §11.4 | the stored K, V and next-layer K, corrected in order | share left | **0.330** on all 16; 63.4% removed on the ridge draws |
| **the pass (§10, fixed)** | §10.3 | the prompt, four layers | share left | 0 |

## 12. The reading cascade in production

This section records the cascade as production ran it from 2026-12-22 until §13 replaced it;
none of it runs now (§8). §12.3's measurements are what chose §13.

§10's pass ran four of the model's layers over every prompt at every projection — 3.5–7 s for a
layout first placed, 1–4 s for each of the two to six reprojections a turn — which is a prefill
by another name and takes back what provenance selection saves. It is gone from production. The
cascade of §11.4 corrects a reading slot's first KV layer in its place, from what the slot holds,
with no forward; before a calibration has fitted one, the slot reads its placed sections' first
KV layer as stored.

### 12.1 At projection

Once a projection has assembled a reading slot, and the scheduler holds a cascade
(`Scheduler::reading_cascade`, installed by `ConversationEngine::install_reading_cascade`), every
placed section but the first — which was sealed behind what it is read behind — is corrected in
prompt order (`projection_assembler::layer_zero::correct_layer_zero`):

1. The prompt's rows of the slot's first KV layer's K and V, and of the second KV layer's K, are
   read off its chunks, those holding the prompt's rows alone.
2. Each section's context is read on the host off the corrections before it, projected onto the
   cascade's directions, and its rows' corrections computed on the model's device — per head and
   depth band, the band's `[row, 1]` times the bilinear weights contracted with the context, and
   its extras times theirs (`CascadeMap::predict`).
3. The corrected rows, the stored ones in the rotary pairs, are written into a float copy of the
   slot's first KV layer over the chunks inside corrected sections
   (`layer_zero_writes::corrected_writes`, `ChunkedKvBacking::float_copy_with`) and installed with
   the layer's holes set back, as §10.3's were. The stored chunks are never written.

A slot with a turn ahead of a placed section is left as stored, as it was. A cascade fitted for
another head shape is not applied, and says so. Nothing is kept between projections: the
cascade's correction of a section depends on every section before it, and a reprojection
reorders them.

### 12.2 The reading calibration

`zend/src/session/reading_calibration.rs`, beside the questions' calibration
(`calibrate::reading`):

- **Every member installs the stored cascade.** A task looks at the record
  `reading_cascade/<trunk>` at load and every ten minutes: a cascade fitted for the model's trunk
  behind the frame the knowledge base is addressed behind (`members_frame_of("files")`, which a
  new system prompt changes) is installed, once a record; none, or one fitted behind another
  frame, is removed.
- **One member fits it**, under the lease `reading_cascade/<trunk>`, once the questions'
  calibration has drained (`calibrate::reading::phase`) and no pass has run behind this frame:
  48 draws from the knowledge base by the trunk's seed (`session::reading_pairs`), 36 fitted on
  and 12 choosing the ridge and scoring it. Each is laid out on production's sealed turn and
  read off its sealed slot (`reading_cascade::sealed_rows`), §10's pass over its prompt the
  reference, and summed into the cascade one at a time (`reading_cascade::CascadeTrainer`). The
  map is stored and
  installed, and the pass recorded with its frame and score
  (`reading_cascade_fit/<trunk>`), so it is not run again until the frame changes.
- **The record** is `{"b": base64, "frame", "share", "draws"}`, the bytes the cascade's own
  (`reading_cascade::store`, `CASMAP2`): its rank, depth bands and two decays, its context basis
  in `f64` and its weights in `f16` — about 32 MB, against 63 MB in `f32`. The cascade has one
  form, §11.4's second: `CascadeConfig` carries only its resolution (rank 12, ten bands, the
  prefix's decay 0.7 a section, the running mean's 0.98 a row, `calibrate::reading::cascade_config`),
  and every row reads its stored V and next-layer K.
- **The status** reports the pass's draws made of 48 (`reading_cascade` on `/v1/status`), and
  the page shows it as the strip after the questions' (`readingCascadeView`).

A pass's draws are sequential: each is a sealed turn and a pass of the model's first layers
over its prompt, and the sums are added on the host, one product per head and depth band a
draw.

### 12.3 Measured

The cascade of §11.4, fitted on the 24 kept draws of §11 and stored as the calibration stores it
(`D:\reading_adapter\v2.casmap`, 31.8 MB, `CASMAP1`, the stored form before the experiments'
knobs were removed), installed in production (`reading_adapter --reading-cascade`, at
`b9c3fa55e`), the 16 held-out draws of §9.6 through production's own sealed turn, on
WhiteWorld's RTX 3090:

- **It is applied as fitted.** Production's first KV layer, read back off its sealed slot,
  stands 0.107–0.123 from §10's pass in the flat dims against the stored rows' 0.198–0.213
  (draws 0–2, `prod_check`) — the 0.33 share of §11.4 the fit predicts.
- **Its reads do not move.** Clean reads of 16 (§10.1's rule): the stored first KV layer 6 —
  0, 3, 5, 8, 12, 15 (`prod_stored`) — and with the cascade the same 6 (`prod_v2`); draw 7,
  which the stored rows read with a passing "But looking at…" before settling on the path,
  doubts it outright under the cascade. The misses are the doubted path, as they were.
  §10's pass with its state restarting at every pass (§10.3) read 13, while standing
  further from the exact pass
  (0.297) than the stored rows do: nearness to the pass in the flat dims does not predict
  production's reads, and the cascade, fitted to it, inherits that.
- **It costs what the pass did.** A projection at 69,105 rows: reading the slot's three
  layers' rows 1.3–1.7 s, the cascade 1.0–1.2 s, the copy 0.80–0.86 s, 3.3–3.9 s in all —
  the stored rows are read whole every projection though they are each section's, the same
  every time, and the products run section by section from the host.

The transplant decodes of §11.3 read the fresh side's QSA index (`fresh_index`'s default),
which is why the stored rows read 12 there and 6 here: production's reads are measured on its
own turn alone.

**The exact pass, read through production's turn** (§10.3's pass with its state carried,
built at `5e8533a3d`; the same 16 draws, `D:\reading_adapter\prod_exact`): **9 clean reads of
16** — 0, 2, 4, 5, 8, 11, 12, 13, 15 — where the cascade reads 6 and the pass restarting its state
read 13. Two of the misses are borderline: 1 doubts the path and confirms it at once, and 3 means
to read the file before taking it from the knowledge base. Against the stored rows it gains 4, 11
and 13 and loses 3; against the restarting pass it misses 1, 3, 6 and 10, which that pass read.
So both explanations hold in part: the layer as a fresh prefill writes it is worth about three
reads, and the cascade, two thirds of the way to it in the flat dims, keeps none of them; and the
restarting pass's further four come from something the exact layer does not have. The pass cost
1.6–2.7 s a warm reprojection at 62–70K rows and 2.5–14 s a new layout (46 s the first, the
expert cache cold).

**The pass starting its state over at each section** (built at `5409d56f4`, branch
`exp-section-reset`: the state restarts at the first row of every placed section after the first
and is carried within a section across forwards, so each section's K is written as if it opened
the prompt; the same 16 draws, `D:\reading_adapter\prod_section_reset`): **12 clean reads of 16**
— 0, 1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 15 — where the exact pass reads 9 and the restarting pass
13. Draw 1 takes the file and then means to read the journal first, which is borderline. Against
the exact pass it gains 1, 3, 9 and 10 (10 no longer reads another file's content as the asked
one's) and loses 4; it misses 4, 6, 7 and 14, all doubting the path, where the restarting pass
missed 7, 9 and 14. So the restarting pass's further reads are what a section reads when its first
KV layer's K is its own tokens' alone: the restart at a section's start, not its distance from the
exact pass, is what reads. The pass costs what the exact pass does (1.0–2.7 s a warm reprojection
at 30–85K rows, 3–13 s a new layout, 46 s the first).

**Where the last four go.** The four draws the section restart misses (4, 6, 7, 14) were decoded
over the sealed K/V on the transplant path, with fresh K and V at the first KV layer, at it and
each other KV layer in turn, and at every one, under the fresh side's index and the sealed slot's
(`reading_adapter --offset 16 --offset-draws 4,6,7,14 --layer-sweep`, built at `ad0a18014`;
`D:\reading_adapter\layer_sweep`). No layer carries them. The sealed K/V as it is reads 4, 6 and 14
clean under both indices, and 7 under the fresh side's (under the sealed slot's it reaches for a
tool). A single layer made fresh flips a draw either way: draw 14 doubts the path under the
sealed slot's index with layers 2, 3 and 5–10 each made fresh beside the first, and reads with 1
and 4; draw 7 reads, doubts, answers at once or means to investigate, layer by layer, with no
order. Every layer fresh reads all four. Read densely through production's turn with the section
restart (`--qsa-budget 2097152`; `D:\reading_adapter\prod_section_reset_dense`), the 16 draws read
12 again, 0, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13 and 15, missing 1, 6, 12 and 14: 4 and 7 come back,
1 doubts the path and 12 means to verify by reading the file. So the selection moves which draws
fail and not how many, and the last four are draws on the edge of doubting the path, tipped by
any change to the K/V or the selection — 6 and 14 doubt under every production arm, and 14 reads
only fresh. What is left between 12 and 16 is not one layer's error to correct at read time; it is
what production's turn does that the transplant decode over the same K/V does not, under which
the sealed K/V reads 12 of 16 against production's 6.

**Every section restarted, and the class bias over it.** With the state started over at every
placed section, the first included (built at `2139bb6c4`; `D:\reading_adapter\prod_reset_all`),
the 16 draws read **12** again, missing the same 4, 6, 7 and 14; draw 1 reads clean outright, and
2–15 read nearly word for word as before. So no section needs the K it was sealed behind: every
section's first KV layer can be its own tokens' alone. With §9's class bias over it — the offsets
fitted on 12 other draws, the first KV layer's zeroed since its K is the pass's (built at
`9c2a2d175`; `--bias-verify 16 --offset-fit 12`, `D:\reading_adapter\prod_reset_bias`) — the same
run reads 12 without the bias and **10** with it: 0, 2, 3, 5, 8, 10, 11, 12, 13, 15, where 1 and 9
doubt the path and 7 reads another file's path as the asked one's. The bias was fitted to correct
stored rows behind the stored first layer; over the restarted layer it breaks what the restart
reads, and is not stacked with it.

**The arms, chosen at run time** (`reading_adapter::arm`, `SchedulerRequest::SetReadingArm`; built
at `11b94d95e`, branch `exp-section-reset`; `reading_adapter --arms 16`,
`D:\reading_adapter\arms1`). Each draw is read through production's turn under every arm. The
first KV layer's pass is restarted per section (the control), not at all, per file (a run of one
file's sections carries its state), or per section from the state the prompt ahead of the first
section leaves; a section's first 64 rows take the restart and the rest the carried pass, and the
inverse; the restart's flat dims go through Q4_0. Then each placed section is prefilled alone,
from an empty state through every layer, kept by section, and its rows laid over the slot's: the
flat K at KV layers 0–1, 0–2 and every one, and the flat K and V at 0–1.

| Arm | Clean reads / 16 | Misses |
|---|---:|---|
| **alone, flat K and V at KV layers 0–1** | **14** | 9, 13 |
| restart per section (the control) | 12 | 4, 6, 7, 14 |
| restart per section from the prompt's state | 12 | 4, 6, 7, 14 |
| alone, flat K at KV layers 0–1 | 12 | 4, 6, 7, 9 |
| restart, Q4_0 | 11 | 1, 4, 6, 7, 14 |
| first 64 rows carried, the rest restarted | 10–11 | 4, 6, 7, 9, 14 |
| first 64 rows restarted, the rest carried | 10 | 1, 4, 6, 7, 9, 14 |
| restart per file | 9–10 | 0, 1, 4, 6, 9, 14 |
| carried (the exact pass) | 9 | 0, 3, 6, 7, 9, 10, 14 |
| alone, flat K at KV layers 0–2 | 9 | 2, 4, 6, 7, 9, 10, 14 |
| alone, flat K at every KV layer | ~2 | nearly all |

Counting a read that takes the file and then means to read the journal first as clean, as §12.3
counts draw 1. The standalone K and V at the first two KV layers read the four draws every other
arm misses (4, 6, 7, 14) and miss 9 and 13 — four gained, two lost, on draws that flip on any
change. Taking only K there reads as the restart does; taking it a layer higher, or everywhere,
reads worse, and at every layer worst — a section prefilled with no prefix at all reads badly, as
the seals' design found, while the bottom two layers read best with none. No prefix in the state
beats any: the prompt's state reads as an empty one, and a file's own earlier sections carried in
read worse. The row's depth into its section does not decide it: neither 64-row stitch keeps the
restart's reads. Q4_0 costs a read. On the transplant decode (`--recurrence-arms
sealed_kv_fresh_rec,sealed_kv_prod_rec`; `D:\reading_adapter\t6_exact`, `t6_reset`) the restart
reads 9–10 of 16 against the exact pass's 7–8 of 15 under either recurrent state, so the restart's
gain is not the reader's state matching keys that never read the files.

**The final arms, a second seed** (built at `13198c414`, branch `exp-section-reset`;
`reading_adapter --arms 32 --seed 2`, `D:\reading_adapter\final`). Thirty-two new draws, every arm
taking the standalone rows through the format it names. Draws 0, 22 and 27 read word for word alike
under every arm through the 64 tokens decoded and stop before they take or doubt anything; the
other 29 are judged.

| Arm | Clean reads / 29 | Misses |
|---|---:|---|
| **alone, K (every dim) and V at KV layers 0–2** | **20** | 1, 6, 7, 8, 12, 23, 25, 26, 28 |
| **alone, K (every dim) and V at KV layers 0–1** | **19** | 6, 7, 9, 13, 16, 23, 24, 25, 26, 28 |
| alone, flat K and V at KV layers 0–1 | 17 | 6, 7, 8, 11, 13, 16, 18, 23, 24, 25, 26, 28 |
| alone, flat K and V at 0–1, Q4_0 | 17 | 6, 7, 8, 11, 12, 13, 16, 21, 24, 25, 26, 28 |
| alone, flat K and V at 0–1, Q8_0 | 16 | 6, 7, 8, 11, 13, 15, 16, 21, 23, 24, 25, 26, 28 |
| restart per section | 12 | 3, 6, 7, 8, 9, 13, 16, 19, 21, 23, 24, 25, 26, 28, 29, 30, 31 |
| carried (the exact pass) | 12 | 3, 6, 7, 8, 9, 10, 11, 13, 14, 18, 19, 23, 24, 25, 26, 29, 30 |
| alone, flat K and V at KV layer 0 | 12 | 3, 6, 7, 8, 9, 11, 12, 13, 18, 19, 21, 23, 24, 25, 28, 29, 30 |
| alone, V at KV layers 0–1, the stored K | 12 | 4, 5, 6, 7, 8, 9, 12, 13, 16, 18, 19, 23, 24, 25, 26, 29, 30 |
| stored | 9 | 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 18, 19, 23, 24, 25, 26, 28, 29, 30 |

The standalone K and V at the first two KV layers hold on a second seed: 17 of 29 against the
restart's 12 and the stored rows' 9. Both layers are needed and both sides: the first alone reads
as the restart does, and so does V alone over the stored K. Taking the rotary dims with the flat
ones — the whole of each layer — reads 19, losing no draw the flat dims read but 9 and gaining 8,
11 and 18. A third layer reads 20, gaining 11, 13, 16, 18 and 24 and losing 1 and 12 against the
flat 0–1. Neither margin is past what a draw's flip makes (two or three draws a run). The
standalone rows lose nothing through Q8_0 or Q4_0 that the draws can tell. Draws 6, 7 and 25 fail
under every arm, each reading the asked path against another file's label, and 28 asks to walk
through a file of 1,272 lines of which only parts are placed.

**What this leaves open.** The cascade does what it was fitted to do — two thirds of the flat
dims' distance to the pass removed, in production, on held-out draws — and production reads no
better for it, at the pass's cost. Its target is the wrong one: §10's 13 reads were made by a pass
*further* from the exact pass than the stored rows, so what reads is not nearness to the exact
pass in the first KV layer's flat dims. The section restart is a target that reads (12 of 16, the
restarting pass's 13 within a draw), and one with no prefix in it: a section's first KV layer's K
from an empty state is a function of the section's own tokens alone, the same wherever it is
placed. Until the cascade is fitted to a target that predicts production's reads, the calibration
fits one that costs 3.3–3.9 s a projection and buys no read.

## 13. A section's own first KV layers

Chosen 2026-12-22 from §12.3's final arms, and production's from then: each section's first two
KV layers are its own, prefilled from the section alone at its seal, and replace the ones its
prefixed prefill wrote. Every layer above keeps the prefix it is sealed behind. The own layers
cost nothing at read. `docs/kv_placed_unmask_theory.md` §7 is why. A section is sealed under a
header as well, and its header is read live (`docs/section_scaffold.md`); the seal recipe names
both.

**The recipe.**

- **Which layers.** KV layers 0 and 1 (model layers 3 and 7 on Qwen4), K in every dim — the
  rotary pairs with the flat ones — and V. The whole layer read 19 of 29 against the flat dims'
  17, losing one draw and gaining three. A third layer read 20, one draw more, inside a draw's
  flip, at half again the extra prefill. That run also moved theory §7.5's crossover: with V
  taken too it lies at KV layer 2 or above, not between 1 and 2 as the flat-K arms put it, so a
  third layer is a candidate the battery can test, not one theory rules out.
- **How they are made.** The section's tokens, from an empty recurrent state and an empty PLE
  history, through model layers `[0, 8)`, attention reading the section's own rows and no others
  (`own_layers::span::own_layer_end`: KV layer `i` is model layer `capture_first + i·capture_step`).
- **In what format.** The seal's, like every other layer: a member's at its collection's level, a
  boundary section at Q8_0. §12.3's Q8_0 and Q4_0 arms lost nothing the draws could tell.
- **What stays the prefixed prefill's.** KV layers 2 and up, the member's signatures, the index
  page and the end state a continuing section starts from. §12.3's arms read with all four as
  production sealed them.

**At the seal** (`scheduler/own_layers/`):

1. When a quantum's section ingests finish, every one of them is prefilled alone together
   (`Scheduler::prefill_own_layers`). Each is given a twin: a fresh sequence holding the
   section's rows on KV layers 2 and up as its slot's prefill wrote them — borrowed chunks, no
   copy — and nothing on layers 0–1. A sequence's token prefix is the least of its layers', so the
   twin's is what its own layers hold, and each pass of the twins' forward through model layers
   `[0, 8)` writes where the last ended, no change to the wave's offset reconciliation needed.
2. The passes are ragged forwards over every twin, packed as a section ingest's chunks are: each
   advances by the smaller of what it has left and the pass budget, and a twin not yet started
   claims its recurrent store only as the ground pays for it (`own_layers::pass::own_pass`). No
   pass leaves a section one token: a one-token prefill row goes down the decode path, which
   makes room on every layer the stream steps, and a twin borrows all but its first two. A
   section of one token keeps its prefixed row.
3. Each twin's two own layers are recorded and the twin released. The seal takes the slot's
   per-layer records as before and lays the own layers over its first two
   (`own_layers::splice::splice_own_layers`), refusing them unless they cut the rows into the same
   chunk windows every other layer does. The slot itself is never written.
4. A section whose own prefill fails is not sealed; its ingest answers with the failure. A pass the device has no room for is not a failure (`own_layers::refusal`): the frontier is lowered by what the tier was short of, the twins are released, and each section not yet through goes back among the in-flight ingests with its slot held, to be prefilled again on a later pass of the loop. The wait between tries and their bound are the decode-less wave step's (`wave_retry`), so a section fails with the refusal only once nothing has run in 1,024 tries.

A section with no prefix from an empty state — the summary prompt's — is its own already, and a
model with no recurrent block below its first attention layer has no own layers.

**The cost.** Eight of Qwen4's 40 layers over each section's tokens, once, at its seal: about a
fifth of its prefill, batched across the sections that seal together. Nothing at read, where §10's
pass took 1–7 s a projection and §12's cascade 3.3–3.9 s.

**Stores sealed before it.** Every section stream and prompt branch checkpoint is keyed by the
seal recipe as well as its content (`persistence::content_hash::SEAL_RECIPE`), so a store sealed
the old way restores none of them: each section misses and ingest seals it again, and the old
streams are left for maintenance. The knowledge base's calibration is keyed by content and
marker, not by stream, and stands.

**What is measured and what is not.** §12.3 measured own layers 0–1 laid over sections whose
layers 2 and up were sealed behind prefixes holding the old layers 0–1. A section sealed from now
on is sealed behind prefixes whose layers 0–1 are their own, so its layers 2 and up are computed
differently from what §12.3 read. The battery's next run (`docs/unbounded_agents_v3_changes.md`
§5) measures that combination.
