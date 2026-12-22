# Unmasking placed K/V: theory, error bounds and kernel cost

**Status:** theory review of `docs/kv_placed_unmask.md`, 2026-12-20, from reading the design
documents and the code; §1–§6 were written before the measurements, §7 (2026-12-22) after them,
and it explains why the bottom KV layers read best computed from each section alone. Each claim
is tagged **[P]** proven, **[A]** an approximation with a bound, or **[C]** a conjecture to test. §6 lists the experiments
that decide them, cheapest first. The DeltaNet recurrence it assumes was checked against
`candle-kernels/src/delta-net/delta_net_decode_kernel.cuh`: `S ← e^g·S`,
`S ← S + β·(v − S·k)⊗k`, `o = S·q`.

## 1. What changes the design

1. **The first KV layer's displacement is not an attention effect. [P]** The schedule is three
   Gated-DeltaNet blocks, then one attention block (`docs/qwen4_35b_a3b.md`: 40 layers, 30
   DeltaNet and 10 attention; `config.rs` puts the first attention at block 3). Nothing attends
   before KV layer 0, so its sealed–fresh displacement (cosine 0.95–0.98, `|δv|/|v|` 51%,
   `kv_placed_unmask.md` §2.3) comes only from the recurrent state the prefill carried into the
   section — the seal prefix's at seal, the preceding sections' when fresh — and the short
   convolutions at the section's edge. An attention-only unmask predicts zero there.
   - It does not contradict "the recurrent state is not the cause": the *reader's* state is not;
     the *stored K/V* was computed from a recurrent state that differed between seal and fresh.
   - `kv_placed_unmask.md` §5's "fresh is the unmasked case" is incomplete: 30 of the 40 mixers
     pass context by recurrence, which no attention mask describes.
2. **The recurrent layers have an exact cumulative form. [P at the first DeltaNet layer]** A
   section acts on the incoming state as an affine map, so placed sections compose as a product
   in placement order, with no feature map (§2.3).
3. **A rank-`r` feature map caps a section's correction at rank `r`. [P]** The direction count of
   `kv_placed_unmask.md` §2.6 is its ceiling: 67% of K's flat displacement energy at `r = 32`,
   44% of V's. Positive random features are unusable at this model's score scale (§2.5).
4. **The Jacobian of `kv_placed_unmask.md` §6.3 is the wrong one for this model. [P]** The block
   input is `hc_mix` of the wide residual, and Q and K have per-head RMSNorms; the K-norm
   annihilates the radial part of any perturbation, which is why K is turned, not stretched.
5. **Per-section states and per-token scalars reach the shared offset and a direction or two**
   (21–31% of the flat `δk` energy): the loudness, not the read. The per-row part needs a
   per-token vector or a reader-side correction (§3, §4).

## 2. Theory

### 2.1 Notation, as the code has it

- Block input `x_t = hc_mix(H_t)`, `H_t ∈ R^{4×2048}` the wide residual (`hyper.rs`).
- Query head `h` in KV group `g(h)` (16 query heads, 2 KV heads, `d = 256`):
  `q_{t,h} = N_q(W_{q,h} x_t)`, `k_{t,g} = N_k(W_{k,g} x_t)`, `v_{t,g} = W_{v,g} x_t` (V not
  normed); output gate `γ_{t,h} = σ(W_{gate,h} x_t)`.
- Score `s^h_{tj} = q_{t,h}ᵀ R(p_j − p_t) k_{j,g(h)} / √d` over the visible set `X` — the causal
  rows QSA selected, at most 2,051 cells once the context is longer (`qsa.rs`).
- `Z(X) = Σ_X e^s`, `N(X) = Σ_X e^s v_j`, `o(X) = N/Z`.
- Block output `y_t = W_o[γ_{t,h} ⊙ o_{t,h}]_h`, written back `H_t += w_t ⊗ y_t`,
  `w_t = 2σ(inject_t/4)`.

### 2.2 Theorem 1: the moment pair is additive [P]

For fixed `(t, h)`, `X ↦ (Z(X), N(X))` is additive over disjoint unions and extends to signed
multisets as a homomorphism into `(R × R^d, +)`.

- Merge: `o(X ∪ Y) = (N(X) + N(Y)) / (Z(X) + Z(Y))`.
- Adding `Π` to a context `C`: `o* = o + λ·(o(Π) − o)`, `λ = σ(log Z(Π) − log Z(C))`.
- Removing `P ⊂ C`: `o' = o + ρ/(1 − ρ)·(o − o(P))`, `ρ = Z(P)/Z(C)`.
- Net: `o' = (N(C) + N_net)/(Z(C) + Z_net)`, `(Z_net, N_net) = Σ_I c_I·(Z(I), N(I))`,
  `c_I = 1[I read before t] − 1[I in t's seal context]`.

Proof: sums over disjoint index sets. ∎

- **This is the precise form of the cumulative placed flags.** A section both in the seal prefix
  and in the layout has `c_I = 0` and cancels by set logic; compute the net sum from multiplicities
  each turn, never by adding a state and later subtracting it numerically.
- **The kernels already merge this way:** a split-KV partial is `(m, l, acc)` and the combine is
  `Σ acc_s·e^{m_s − gm} / Σ l_s·e^{m_s − gm}` (`split_kv_combine.cuh`).
- **Removal is ill-conditioned. [P]** An error `(ε_Z, ε_N)` in a removed state gives
  `‖δo'‖ ≤ (‖ε_N‖ + |ε_Z|·‖o'‖) / (Z(C) − Z(P) − |ε_Z|)`, amplified by `1/(1 − ρ)`. A section's
  first rows attend mostly the seal prefix's tail, so `ρ → 1` exactly where the error is largest
  (first 8 rows, rms 2.34). Clamp the denominator to at least `η·Z(C)` and accept the bias.
- **QSA changes the target. [P]** Fresh attends `Sel_t(C ∪ Π)`, not `C ∪ Π`: a state summed over
  all of `Π` includes a tail the fresh model never saw and overestimates `λ`.
- **Position. [A]** Shared prefix rows sit at another offset at read than at seal; in flat-only
  scoring they cancel exactly, in the rotary pairs not, bounded by the rotary share of the score.

### 2.3 Theorem 2: the recurrent layers

With `S_t = S_{t−1}·A_t + B_t`, `A_t = α_t(I − β_t k_t k_tᵀ)`, `B_t = β_t v_t k_tᵀ`, `α_t = e^{g_t}`,
read `S_t q_t`: over section `I`, `S_out = S_in·Φ_I + U_I`, `Φ_I = Π_t A_t`. For row `t` of
section `B`:

`Δy_t = ΔS_in · ψ_t`, `ψ_t = Φ_{B,≤t} · q_t`.

- **Exact at the first DeltaNet layer [P]**, where `A_t, B_t, q_t` depend only on the token (up to
  the short-convolution boundary rows); first order at deeper layers. **[A]**
- Sections compose `(Φ_1, U_1) ∘ (Φ_2, U_2) = (Φ_1Φ_2, U_1Φ_2 + U_2)`: a prefix product in
  placement order.
- `‖ψ_t‖ ≤ (Π_{j≤t} ‖A_j‖)·‖q_t‖` decays into the section only along the key directions the
  section writes; along every other direction `Φ` is the scalar gate product (§7.2). The
  first-rows excess is the frequent-key part. The rest persists for thousands of rows, which
  refutes the conjecture as first stated (`kv_placed_unmask.md` §11.1).
- `Δy_t` is bilinear in a per-turn context state and a per-token stored vector — the shape the
  feature-map state wants, but exact.

### 2.4 Theorem 3: linear response and the direct-path bound

Section `B`'s forward is `H^{b+1} = H^b + G_b(H^b; E_b)` over sub-blocks, `E_b` the external
context (attention: `q ↦ (Z_ext, N_ext)`; DeltaNet: `S_in`; MoE: none). The injection at the
sealed trajectory, `u_b = G_b(H_s^b; E_b^fresh) − G_b(H_s^b; E_b^sealed)`, is computable without a
forward: attention `u = w_t ⊗ W_o[γ_{t,h} ⊙ m_{t,h}]_h` with `m` from Theorem 1 over all 16
heads' sealed queries; DeltaNet from Theorem 2.

**Bound [P].** With `L_m` the Lipschitz constant of `H ↦ G_m(H; E^fresh)` and
`Δ^b = H_fresh^b − H_sealed^b`:

`‖Δ^b − Σ_{b'<b} u_{b'}‖ ≤ Σ_{b'<b} ‖u_{b'}‖·[Π_{b'<m<b}(1 + L_m) − 1]`.

Proof: `Δ^{b+1} = Δ^b + [G_b(H_f) − G_b(H_s)] + u_b`, so `‖Δ^{b+1}‖ ≤ (1 + L_b)‖Δ^b‖ + ‖u_b‖`;
unroll and telescope. ∎

- Seven sub-blocks lie between adjacent attention layers; the relative error stays under 50% only
  if the mean `L` is about 0.06. **[C]** Unlikely for MoE blocks: the direct path must be
  measured, not assumed.
- The omitted terms are first order: the token's own MoE and DeltaNet Jacobians, its query's
  change, and its attention to earlier rows of `B` that also moved.
- The exact unmask is a strictly lower-triangular system in (layer, position); forward
  substitution is recomputation, the direct path its first Neumann term. At relative
  displacements of 0.2–0.5, **[C]** first order recovers at most roughly 50–80% even with exact
  injections.

**Corrected first-order formulas [P].** With `M_j = ∂hc_mix/∂H` at `H_j`:

- `Δv_j^{(l)} = W_v·M_j·ΔH_j`;
- `Δk_j^{(l)} = J^k_j·W_k·M_j·ΔH_j`, `J^k_j = diag(g_k)/rms_j·(I − κ̂_j κ̂_jᵀ)`, `κ̂_j` the unit
  pre-norm key;
- `ΔH_j^{(l)} ≈ Σ_{b<l} T_{l←b}(j)·u_j^{(b)}` over attention and DeltaNet sub-blocks.

A virtual query `A_{l,l'}·q` exists only with `M_j`, `J^k_j`, `T(j)` replaced by token-independent
means. **[A]** The rank-1 part of `J^k_j` needs none: it contributes `−s_j·(κ̂_j·a_j)` from the
stored key. **Fit the transport, do not assume it:** ridge-regress the measured `δk^{(l)}, δv^{(l)}`
on the host-computed injections; the held-out share is the ceiling of any linear correction.

### 2.5 Feature maps on the flat dims

- **Position-free states. [P]** With `s = s^flat + s^rot`, a map `e^{s^flat} ≈ φ(q)·φ(k)` gives
  `z_I = Σ φ(k_i)`, `S_I = Σ φ(k_i)v_iᵀ`, independent of placement and additive by Theorem 1.
  Dropping `s^rot` costs the rotary share of the score variance (E5).
- **Theorem 4: a multiplicative kernel error gives an error free of context size. [P]** If
  `κ̂ = κ·(1 + e_i)`, `|e_i| ≤ ε < 1`, then `|logit λ̂ − logit λ| ≤ −log(1 − ε)`, so
  `|λ̂ − λ| ≤ λ(1 − λ)·ε/(1 − ε)`, and `‖ô(Π) − o(Π)‖ ≤ 2ε/(1 − ε)·R_v`,
  `R_v = max_i ‖v_i − o(Π)‖` — neither depends on `|Π|`, the number of sections or depth. Proof:
  `p̂_i = p_i(1 + e_i)/(1 + ē)`, `ē = Σ p_i e_i`, so `ô − o = Σ p_i·((e_i − ē)/(1 + ē))·(v_i − o)`.
  ∎ This is the link to the O(1)-error theme: the error is per token and constant in how much is
  placed, provided the kernel error is multiplicative. Report `Ẑ`'s multiplicative error and the
  weights' total variation, not a Frobenius norm.
- **FAVOR+ fails here. [P formula, C numbers]** Positive random features have relative variance
  `(e^{|x+y|²} − 1)/m`, `|x + y|² = (|q_F|² + |k_F|²)/√d + 2s`; at norm gains near 1 that is about
  `21 + 2s`, so `m ≈ e^{21}`. Measure `|q_F|`, `|k_F|`.
- **Rank ceiling. [P]** Every predicted numerator `S_Πᵀ φ(q_j)` lies in the row space of `S_Π`,
  so a section's predicted displacement has rank at most `r` plus the dilution term. Retrieving
  attention (each query dominated by a distinct key) is near a permutation, whose best rank-`r`
  approximation leaves `√(n − r)` in Frobenius norm. **[C]** The per-row remainder is mostly that
  peaked part.
- **Section-pair form, small `λ`. [A, O(λ²)]** `m_j ≈ (N_j(Π) − Z_j(Π)·o_j)/Z_j(C)`; averaged over
  `B`'s rows, `m̄_B = S_netᵀ·a_B − B_B·z_net`, with receiver states stored at seal
  `a_B = mean_j φ(q_j)/Z_j(C)`, `B_B = mean_j o_j·φ(q_j)ᵀ/Z_j(C)`. The shared offset is an exact
  pairing of `B`'s receiver state with the signed sum of emitter states; the recurrent part is
  `ΔS_in·ψ̄_B`, with no feature map.
- **A low-rank map, if used,** takes data-dependent probe queries (Nyström): error at most the
  product of the two projection residuals, exact at the probes; it can go negative, so clamp.
- **MomentKV (arXiv 2606.01563) is this with `φ(k) = [1, k]`:** the state `(n, Σk, Σv, Σ v·kᵀ)`
  is additive (about 130 KB in F16 per KV head and layer). Its bias is conservative:
  `Z ≥ n·exp(q·k̄/√d)` by Jensen, so `λ` is underestimated and the correction under-corrects;
  the error is additive, so Theorem 4 does not apply. Its bound depends on the spread of centred
  *fresh* logits within a section (tallied as `s.fresh.sd`), not the 1.22 of the sealed–fresh move.
  A per-set centre makes the receiver side context-dependent; a fixed per-layer, per-head centre
  `k₀` keeps the pairing bilinear at the price of a larger spread. Second order adds `Σ k·kᵀ`:
  `log Z ≈ log n + q·k̄/√d + ½·qᵀ·Cov(k)·q/d`, the cumulant series of §2.8.

### 2.6 The dilution term `−λ_j·o_j`

Exact, not an approximation. **[P]** For K, its component along the pre-norm key is annihilated by
`J^k` **[P]**; V has no such relief. Its section mean is carried exactly by `B_B` in the small-`λ`
regime. **[C]** Its per-row remainder is small beside the gain term, `o_j` being the row's habitual
read and largely shared across a section (E10); if not, store one band-projected vector per token
and layer, scaled by a per-turn mean `λ̄_j`.

### 2.7 GQA [P]

The injection sums over the 16 query heads; the R16 format keeps one per KV group, only while a
block is R16, so it determines 2 of 16 summands, and nothing bounds the other seven of a group from
the first. The stored-token side needs every head's receiver information, stored at seal or
reconstructed from the stored row (E9); the reader side is unaffected.

### 2.8 Why neighbours crowd the needle

For a section `I` under the fresh within-section weights `p`, exactly:
`Δ log Z_I = log E_p[e^{δs}] = E_p[δs] + ½·Var_p[δs] + …` **[P, cumulant series]**. For
independent noise the second term is `½σ²(1 − Σ p_j²)`: a diffuse section gains up to
`σ²/2 ≈ 0.74` at `σ = 1.22`, a peaked one nothing. The needle's first term is negative; the
measured mass-weighted `δs` of −0.94 and slope −0.10 to −0.14 fit
`s_sealed − s̄ ≈ 0.88·(s_fresh − s̄) + noise` — keys turned about 28° in the reader's metric. No
statistical recalibration recovers which rows were attended.

## 3. Lowest error against a fresh prefill, in expected order

Error against a fresh prefill is the right objective only when every layer is corrected
together. In a slot whose upper layers stay sealed, the lowest-error first layer does not read
best, and §7 gives the objective that does.

1. **Split the displacement by origin first (E1, E3, E15).** If KV layer 0 carries a large part of
   the read failure, the recurrent algebra of §2.3 comes before any attention feature map. Kamera
   (arXiv 2606.23581) finds an attention-borne deficit grows with depth (relative norm 0.08 →
   0.49); a deficit already full at the first KV layer points to the recurrence.
2. **V's shared offset is the cheapest real gain.** Replacing `δv` by its section mean leaves 14.0%
   of the 23.9% output error: 6.5% of the energy that does not average out. One vector a section,
   predicted by the same pairing as K's.
3. **K's shared offset through the pairing of §2.5.** The oracle restores 84% of the needle's lost
   log mass but not the read: necessary, not sufficient.
4. **Rank in the reader's metric (E4).** The direction count is Euclidean; the reader sees `q·δk`.
   Weight rows by the reader-query covariance `Σ_q`. Kamera finds next-token KL knees near rank 32
   while 90% of energy needs about 120, and a pooled per-layer basis does as well held out as each
   item's own: `r_u = 32` on a fixed per-layer basis is the working target (E11).
5. **A reader-side tier ahead of the per-token band (Tier A′).** A key correction linear in the
   stored key moves onto the query exactly, `q·(P_I k_j) = (P_Iᵀ q)·k_j`, trivially commuting with
   RoPE on the flat dims; swapped at the class switch, no band, no per-token storage. A global
   query map from the stored row alone reduces to the stored-row regression and its 27% ceiling
   **[P, q and k independent]**; what can do better is a map from the reader's own block input,
   which knows what is placed — ATTUNER's (arXiv 2609.36722) query LoRA, there trained. Its
   closed-form analogue: per reader row solve the attention-weighted least squares for the `Δq*`
   that best restores fresh scores on placed rows, then ridge-regress `Δq*` on the reader's block
   input `x`, applied on placed runs only (E13). ATTUNER's finding that routing alone restores
   reading does not carry over: here fresh K with sealed V reads 2 of 10 and leaves 23.9% output
   error, V being displaced 51%.
6. **The per-row term needs a per-token vector**, by decreasing accuracy: exact messages from
   stored all-head queries (about 4 bits a dim on a calibrated subset of heads, roughly +50–100%
   of K/V storage); stored receiver features (16 heads × `r` plus `ψ` features, roughly +35–65%,
   capped by the rank ceiling; KVFocus's token-risk score, arXiv 2611.36349, can choose which
   tokens carry them); queries reconstructed from the stored `(k, v)` by a fitted map (E9).
7. **Order:** layers ascending, sections in placement order, so a later section reads an earlier
   one's corrected emitter state.
8. **Merge calibration:** after the offsets, a per-section bias `−½·σ̂²·(1 − p_max)` from the run
   snapshots; no temperature unless the measured shrink differs from 1. Clamp `λ`, the bias and
   the removal denominator. A slot with nothing placed stays bit-exact base.
9. **Closed-form fits,** bottom-up as PatchKV (arXiv 2609.39329) patches block by block, each
   layer fitted with the lower layers' corrections applied: the transport `T̄`, the mean
   Jacobians, `Σ_q`, the residual variance for the bias, the probe queries, the query-from-K/V map.

## 4. Lowest kernel cost

Estimates, not measurements. `d = 256`, 16 query heads, 2 KV heads, 11 KV layers; base attention
about 16.8 M multiply-adds per reader token per layer, QSA-limited to 2,051 cells.

### Tier A: per-section terms

- **Score side.** A per-section offset `c_I` is the bias `b = q·c_I/√d`. Decode: in the combine,
  from the per-run `(acc, l, m)` snapshots the adapter already takes,
  `out = [acc + Σ_I (e^{b_I} − 1)·acc_I] / [l + Σ_I (e^{b_I} − 1)·l_I]` — Theorem 1, nothing in
  the hot loop. Prefill: load the bias at the class switch and add it to the tile's scores.
- **Output side.** `o += Σ_I P_I·d_I` in the epilogue, before the gate.
- **Cost** about 164 K multiply-adds a side for 40 sections × 256 × 16 heads, about 1% of base;
  about 41 KB of `c_I, d_I` a layer. Per turn, one small launch a layer pairs receiver states with
  the signed prefix sum of emitter states into a per-slot buffer. The class byte becomes a section
  ordinal into a device table of `{ptr, stride}`.
- **Storage a section:** emitter about 0.36 MB, receiver about 0.7 MB (output folded to 64 dims),
  the projected DeltaNet state about 4 MB at rank 16 over 30 layers — about double a 500-token
  section's footprint, dominated by the recurrent state.

### Tier A′: per-section virtual query

`q'_I = q + P_Iᵀ q` on the flat dims at the class switch, `P_I` rank `r` set per turn from the
context states; K read as stored. About `2·r·d` a switch.

### Tier B: the per-row unmask band

- Each placed token carries `r_u` extra key dims `c_j` per KV head and layer, written per turn by
  one batched placement launch a layer into a per-slot overlay (`alloc_uninit`, fully overwritten,
  descriptor table `{state ptr, token range}`). The reader's query gets `g = Gᵀq`,
  `G = J̄·W_k·M̄·U` fixed per layer, emitted by the Q producer (no `cat`, no `to_dtype`); the kernel
  reads the band as a fifth palette band on chunks of a non-zero class. The V side accumulates
  `Σ p_j·c_j` and applies `D = W_v·M̄·U` in the epilogue.
- At `r_u = 32`: QK on placed tiles +12.5% (about +6% of attention); PV the same if V is
  corrected; `g` and `D` about 131 K multiply-adds each a layer (0.8%); +32 bytes a placed token a
  KV head (int8) against 256–512 for K and V; the placement pass about 11 K multiply-adds a token a
  layer, about 2.5 GFLOP a turn for 20 K tokens × 11 layers; the overlay 704 B a token, about
  14 MB a 20 K-token slot.
- **Risk:** both attention kernels are at the 128-register cap; an `r_u`-wide accumulator must be
  measured with `ncu`, as the adapter was. Nothing goes to the host, everything is batched over
  slots, stored K/V is never rewritten.

## 5. Not verified

Whether section-end recurrent states are already stored; the tile kernels' thread and register
layout; every figure in §4.

## 6. Experiments, cheapest decisive first

- **E1. Origin by layer.** Tally the row geometry per KV layer and per offset at KV layer 0; decode
  arms on draws 2, 4, 6, 9, 10 with fresh flat K and V at KV layer 0 only, and at layers ≥ 1 only.
  Decides how much of the read is recurrence-borne.
- **E2. V alone.** The built `k_flat_fresh_v_sealed` arm.
- **E3. One-layer unmask as a regression.** Compute the exact message for the stored head at layer
  `l`; ridge-regress the measured flat `δk^{(l+1)}`, `δv^{(l+1)}` on it, with and without the stored
  row. A held-out share well above 27% means the signal is real (a lower bound: 2 of 16 heads).
- **E4. Reader-metric rank.** The direction count with rows weighted by `Σ_q^{1/2}`; sets `r_u`.
- **E5. Feature map.** Flat-only against full `Z_j(Π)`, `o_j(Π)`; the multiplicative error and the
  weights' total variation of probe-query maps at `r` = 16, 32, 64; `|q_F|`, `|k_F|`.
- **E6. Predicted against oracle offsets.** The pairing of §2.5 against the oracle K and V means.
- **E7. Decodes** of a predicted-rows variant on the five failing draws.
- **E8. QSA.** The share of dense `Z_j(Π)` inside the fresh selection.
- **E9. Query from K/V.** Ridge from stored `(k, v)` to the co-stored Q, held out.
- **E10. Dilution.** The variance split of the gain and dilution terms, section mean against row.
- **E11. Pooled basis at rank 32**, oracle coefficients, decoded on the five failing draws, beside
  the built per-section `k_r{0,4,16}_v_fresh` arms: if the read does not come back, no rank-32
  band can restore it.
- **E12.** Per-section reduced-rank regression of flat `δk` on the stored key, fitted on half a
  section's rows, tested on the other: the ceiling of Tier A′.
- **E13.** The two-stage query map, scored by the needle's log mass held out.
- **E14.** MomentKV's emitter against the exact `Z_j(Π)`, `o_j(Π)`, with `s.fresh.sd` (in E5).
- **E15.** The relative deficit norm by KV layer (in E1).

## 7. Why the bottom layers read best with nothing before them

Written 2026-12-22 against `kv_placed_unmask.md` §12.3, with the tags of §1.

### 7.1 What is to be explained

Clean reads through production's turn, Qwen4 on the RTX 3090 (§12.3): 16 draws at seed 1, and
29 judged of 32 fresh draws at seed 2:

| First KV layers given | Seed 1 / 16 | Seed 2 / 29 |
|---|---:|---:|
| as stored (sealed behind each section's seal prefix) | 6 | 9 |
| a fitted map to the exact pass (rank 12) | 6 | — |
| the exact pass: the state carried across the slot, as a fresh prefill computes it | 9 | 12 |
| the state restarted at each section, flat K at KV layer 0 | 12, 12, 12 | 12 |
| the state restarted every forward window, ignoring sections | 13 | — |
| each section prefilled alone, flat K at KV layers 0–1 | 12 | — |
| each section prefilled alone, flat K and V at KV layers 0–1 | **14** | 17 |
| each section prefilled alone, K (every dim) and V at KV layers 0–1 | — | **19** |
| each section prefilled alone, K (every dim) and V at KV layers 0–2 | — | 20 |
| alone at KV layer 0 only, K and V / V alone at 0–1 | — | 12 / 12 |
| each section prefilled alone, flat K at 0–2 / at every layer | 9 / ~2 | — |
| restart from the prompt's state rather than an empty one | 12, word for word the restart | — |
| restart per file, a file's earlier sections carried in | 9–10 | — |
| a fresh prefill of every layer | 16 | — |

Two of these contradict §3's objective. The layer nearest a fresh prefill (exact, 0.084 from it
in the flat dims) reads worse than one further away (the window restart, 0.297, reads 13). And a
section with no prefix at all reads best at the bottom two KV layers and worst at every layer.

### 7.2 The carry-in is a retrieval from foreign content

**[P, structure.]** At the first DeltaNet layer, Theorem 2 splits row `t`'s output exactly:
`o_t = U_{B,≤t}·q_t + S_in·Φ_{B,≤t}·q_t`, the section's own term and the carry-in. The kernel
l2-normalises Q and K per head (`delta_net_common.cuh`, `dn_l2_scale`), so
`A_j = α_j(I − β_j k̂_j k̂_jᵀ)` contracts only along the key `k̂_j` the token writes. For a unit
direction `u` orthogonal to every key the section has written up to `t`,
`Φ_{B,≤t}·u = (Π_{j≤t} α_j)·u`. Write the incoming state as the prefix's associations,
`S_in = Σ_{i∈C} c_i·v_i·k̂_iᵀ`, with `c_i` their decayed weights. Then the carry-in term is
`Σ_i c_i·v_i·(k̂_iᵀ·Φ_{B,≤t}·q_t)`: the prefix's values, retrieved by the row's own query in the
directions the section never overwrites.

**[Measured.]** The persistence is long. Frequent key directions (the fence template,
punctuation) are rewritten within a few rows. Rare ones, such as identifiers and path components,
fade only at the gate product. Recomputed from 1,024 rows of lookback, a section stands as far
from the pass as the stored rows; at 4,096 it is still 0.64–0.81 (§11.1). The far component is
flat with depth.

**[P.]** A second, short channel: the PLE n-gram history injected at the second layer crosses the
section's boundary for its first `n` rows only. It cannot account for a flat-with-depth effect.

**[Inference.]** So a row's first-layer K and V carry, beside its own tokens, what its context
associates with its rare tokens, and for a knowledge base that context is other files:
- **A stored row** carries its seal prefix: the repository's root listing and the file's folder
  listing, which name the file itself and its siblings, then the file's earlier sections
  (`placed_section_layout.md` §3.5b, §3.5e).
- **An exact row** carries every section placed before it.
- **A restarted or standalone row** carries neither.

A reader's query for path `X` then meets rows that answer for `X` in sections that are not `X`'s:
the neighbours' share of the needle's attention (`kv_placed_unmask.md` §2.3), and the failures read,
"the knowledge base shows the file at …? Actually …", and once another file's content taken as
`X`'s.

### 7.3 A carry every section shares is harmless

**[P.]** If every placed section receives the same `S_in`, here the state the prompt ahead of the
first section leaves, the carry-in differs between sections only through their own `ψ_t`. It holds
no other file's content, so it cannot make one file's rows answer for another's.

**[Measured.]** Restarting each section from the prompt's state reads, on all 16 draws, word for
word as restarting from an empty one. What harms is not having a state; it is having another file
in it. The stored rows' damage is their listings' and their earlier sections', not the prompt's.

**[Inference.]** Carrying a file's own earlier sections into each later one reads worse (9–10). A
later part's rows then answer for the earlier parts' content too, so a query for the file finds
it smeared across its parts, and a part read on its own looks incomplete. Two of those misses say
as much: "I should read the file to be accurate". The grouping by file is read from each section's
`file=` header, so a grouping error could also lower that arm.

### 7.4 Why the exact first layer is not optimal in a sealed slot

**[P, by counterexample; measured.]** Lowest error against the fresh prefill does not order reads.
In flat-dim distance from the fresh slot, stored is 0.221, window-restart 0.297 and exact 0.084;
they read 6, 13 and 9.

**[Inference.]** A fresh prefill is optimal jointly. Every layer saw the same context, so the upper
layers' attention can resolve what the bottom layer's carry-in associates, because they see the
associated files in place. In a sealed slot the KV layers above the corrected ones were each
computed in their own section's seal context:
- **Stored:** the bottom carries the seal context's files, consistent with the top but foreign to
  the slot (6).
- **Exact:** the bottom carries the placed context, the top the seal context. Two foreign contexts,
  neither resolving the other (9).
- **Restarted:** the bottom carries none (12).

The objective for a mixed slot is not nearness to fresh but **no foreign content in the corrected
layers**.

### 7.5 Where the prefix becomes necessary

**[C.]** Split the read error a KV layer `ℓ` contributes into two terms:
- **`f_ℓ`, foreign content:** other files' content in the rows.
- **`m_ℓ`, the missing frame:** what a row needs from the prompt, namely that it lies inside a
  knowledge base, after a system prompt, in a conversation.

A standalone prefill at `ℓ` removes `f_ℓ` and costs `m_ℓ`. Every layer standalone reads about 2,
which matches the earlier finding that sections sealed behind no prefix read worse than today's
seals (`kv_placed_unmask.md` §4), so the crossover exists. Where it is depends on what is taken:
- **Flat K alone** puts it between KV layers 1 and 2: 12 at 0–1, 9 at 0–2.
- **K and V** do not. The whole of KV layers 0–2 reads 20 against 0–1's 19, a draw inside a
  draw's flip, so with V taken too the crossover lies at KV layer 2 or above, and the runs do not
  say where. One reading consistent with §7.6: V at layer 2 carries enough foreign content that
  replacing K alone there trades `f_2` for `m_2` at a loss, and replacing both does not.

Production takes KV layers 0–1 (`kv_placed_unmask.md` §13): the third layer bought one draw, at
half again the seal's extra prefill.

**`f_ℓ` is largest at the bottom [inference]:** the recurrence carries rare-key content forward
almost unattenuated (§7.2), and one layer's K carries most of the read (`kv_placed_unmask.md`
§10.2).

**For `m_ℓ`, the leading candidate is the attention sink [C].**
- A sequence's first token becomes the sink for most heads from the early-middle layers on, and
  carries massive activations there.
- A section prefilled alone has its own first row at position 0. Above the layer where the sink
  forms, its rows' K and V are computed with attention parked on that row.
- In the slot that row is an ordinary row in the middle of the prompt, and the reader's sink is
  elsewhere. Below the sink's formation there is no such mismatch.

**Prediction, testable without a decode:** in a standalone prefill the first row's hidden-state
norm rises sharply somewhere above model layer 7. The flat-K arms put it between model layers 7
and 11, KV layers 1 and 2; the K-and-V arms put it at model layer 11 or above.

### 7.6 Why V matters at the bottom

**[Inference.]** The reader's output at a layer is `Σ p_j·v_j`. A corrected K fixes the weights
`p`; the values still carry the foreign content, and V is displaced 51% by the seal context
(`kv_placed_unmask.md` §2.3). The read at KV layers 0–1 enters the reader's residual stream and
forms its queries at every higher layer, so foreign values at the bottom mis-aim all later
attention.

**[Measured.]** Flat K alone at 0–1 reads as the restart does (12). K and V together at 0–1 read
the four draws every K-only arm misses (14).

**The class bias fails for the same reason [inference]:** it was fitted to reader queries formed
over the stored bottom layers, and over the restarted layer it double-corrects (12 → 10). A fit
must be made under the bottom layers it will run over.

### 7.7 A property of the section alone

**[P.]** A section's standalone KV layers 0–1 are a function of its tokens alone, for two reasons:
- **Layer 0** is Theorem 2 with `S_in = 0` and the PLE history empty.
- **Layer 1:** its attention ranges over the section's own rows only, and the DeltaNet layers below
  start empty.

Stored K is unrotated and the rotary pairs score relative position, so the rows are the same
wherever the section is placed.

**Consequence.** They are computed once per section, through model layers 0–7 of 40 with attention
over the section alone, about a fifth of the seal's prefill. They are then identical beside
whatever else is placed. The correction costs nothing at read and is O(1) in the number and size
of the sections placed, which is the per-token, context-free property Theorem 4 asks of an error
term.

### 7.8 What would falsify it

1. **The crossover.** Standalone K and V at KV layers 0–2 reading at or above 0–1 would put the
   crossover higher than the flat-K arms did. **Met:** the final run's whole 0–2 read 20 against
   0–1's 19 (`kv_placed_unmask.md` §12.3), and §7.5 is revised to match. The crossover for K and V
   is at KV layer 2 or above. A run of K and V alone at 0–3 and 0–4 would place it.
2. **The sink.** No rise in the first row's norm above model layer 7 of a standalone prefill, and
   below the crossover, would leave `m_ℓ` without its mechanism.
3. **Placement against misses.** Two predictions, free to tabulate from the draws' layouts:
   - stored misses rise with the asked file's siblings named in its folder listing;
   - exact misses rise with the sections placed before the asked one.
   No correlation in either would leave §7.2's account of the failures without its evidence.
4. **Common mode.** A restart from a state that holds another file, as opposed to the prompt's,
   reading as well as an empty one would refute §7.3.
