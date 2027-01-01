# Candle's design documents

The index of `candle/docs/`. How the whole system fits together is one level up,
in [`candle/ARCHITECTURE.md`](../ARCHITECTURE.md): read that first.

Design documents for the unbounded-context inference engine, its two products
(Zen Code / `zend`, Battle Cities), and the research programme around them.

**These documents are authoritative.** Per the repo-wide rule in `AGENTS.md`:
when a design doc and the code disagree, the doc wins and the code is the bug
— fix the code (or, if the doc's design genuinely changed, fix the doc in the
same commit). Several documents below carry an explicit `Status:` line stating
how far implementation has progressed against the design (draft / built /
built-with-divergences); read that line before assuming the doc describes
exactly what ships today.

Every `.md` directly in `docs/` and in `docs/deepseek/` is listed below.
Superseded and historical material lives in `docs/archived/` — see
[`docs/archived/README.md`](archived/README.md). Do not treat anything there
as current design; where an archived document is still the only full account of
something, the row that points at it says so.

## Core architecture & theory

The foundational papers. Read these first for orientation; nearly everything
else in this directory extends one of them.

| Doc | Covers |
|---|---|
| [`unbounded_agents.md`](unbounded_agents.md) | **"One Card, One Stack"** — the working copy of the technical report, which the next version starts from. The published **v3** (26 December 2026, [10.5281/zenodo.25646655](https://zenodo.org/records/25646655)) is [`unbounded_agents_v3.md`](unbounded_agents_v3.md), rendered at `tokera.com/papers/one-card-v3`. The published **v2** (25 November 2026) is [`unbounded_agents_v2.md`](unbounded_agents_v2.md), rendered at `tokera.com/papers/one-card-v2`, and the published **v1** is [`unbounded_agents_v1.md`](unbounded_agents_v1.md), archived unchanged with an erratum and rendered at `tokera.com/papers/one-card` (`web/content/tokera/papers.yaml`; see [`web_gateway_design.md`](web_gateway_design.md) §4), so an edit to any of the three archives is an edit to a public paper. What v3 changes from v2 is recorded in [`unbounded_agents_v3_changes.md`](unbounded_agents_v3_changes.md). Asymptotic Numerical Stability theorem (O(1) error at unbounded context depth), the four integrated system contributions (Markov expert prediction, adaptive KV quantization, attentional provenance indexing, three-tier paged context), and the measured throughput numbers. Read this first. |
| [`theory_of_the_mind.md`](theory_of_the_mind.md) | "The Conversations a Mind Needs" — functional decomposition of the cognitive substrate into parallel sub-conversations (specialists, affect, goals, relationships, self), argued from engineering constraints and clinical phenomenology. Underlies `npc_mind_design.md`, `archived/cognitive_coding.md`, and `sdlc_agent.md`. |
| [`what_is_consciousness.md`](what_is_consciousness.md) | Substrate Composition Theory — consciousness as the compound effect of attention-weighted composition over specialised parallel sub-minds; reports an experimental protocol run on the substrate architecture. Read for the theoretical grounding behind the multi-layer substrate design, not for build details. |
| [`democratic-ai.md`](democratic-ai.md) | "Toward Democratic AI" — the position piece on what running the whole stack on one card, owned by its user, changes about who holds AI. |
| [`palquant.md`](palquant.md) | PalQuant — calibration-free 7× KV cache compression via adaptive per-block quantization; the paper-form account of the C0–C10 scheme. |

## Provenance & retrieval

Q-vector fingerprinting, the Binary Directional Provenance (BDP) scan, and
score selection — the mechanism that picks *what* enters context at each step.

| Doc | Covers |
|---|---|
| [`archived/attention_provenance.md`](archived/attention_provenance.md) | **Superseded, archived.** Attentional Provenance Indexing — the original paper on capturing live Q vectors as cognitive-state fingerprints, the three-depth-band fingerprint format, and the flat CPU scan that replaces hierarchical retrieval. |
| [`gallery_residency.md`](gallery_residency.md) | Which turns may be resident in the VRAM-resident gallery arena (`candle-conversation/src/provenance/gallery_arena/`), and when each kind goes: shared turns and conversation turns. How a page is laid out, uploaded and scanned is in the archived original, [`archived/paged_gallery_arena.md`](archived/paged_gallery_arena.md) (built, target met); the scan backends it describes are replaced by the version-2 INT8 tensor-core scan (`candle-kernels/src/provenance/bdp_v2.cu`, [`provenance_selection_v2.md`](provenance_selection_v2.md)). |
| [`gallery_dedup.md`](gallery_dedup.md) | The dedup overlay: near-duplicate tokens within a turn are kept off the card while the substrate keeps every token. |
| [`incremental_chunk_exclusion.md`](incremental_chunk_exclusion.md) | The anomalous-chunk exclusion learned incrementally from a fixed sample of calibration questions, kept as mergeable per-question records replicated in the substrate. |
| [`provenance_scoped_signatures.md`](provenance_scoped_signatures.md) | **Partly built.** Gallery windows cut by the same boundary formula and to the same shape as projection's probes: the boundary rule (`provenance::boundaries`) and the windows (`provenance::probe_windows`) are built; the window aggregations were measured offline and did not ship, and their code is not in the tree. The doc carries the gates — boundary parity, capture coverage, self-retrieval — and what remains. |
| [`provenance_signature_v2.md`](provenance_signature_v2.md) | **Built and switched (2026-12-02).** The provenance signature: three unfolded signed layers, 256 bytes a token (`candle-conversation/src/provenance/sig_v2/`), which replaced the folded three-group signature. |
| [`provenance_selection_v2.md`](provenance_selection_v2.md) | **The three phases select the knowledge base live (2026-12-06).** Selection on the GPU over the version-2 signature: the scan, then phase locks, reverse attention and forward attention (`candle-conversation/src/provenance/three_phase/`). |
| [`archived/provenance_on_device.md`](archived/provenance_on_device.md) | **Superseded, archived.** Provenance on the device: what runs at a boundary, and the pass that moves the tally and the normalization onto the card. |
| [`calibration_ranking.md`](calibration_ranking.md) | Calibration ranking: forced ranks for questions and content, and the dials that cut by them. |
| [`calibration_experience.md`](calibration_experience.md) | Calibration as experience: calibration questions run as conversations in rounds, and what they found is proposed at every reprojection. |
| [`conversation_experience.md`](conversation_experience.md) | **Built up to the choice of an arm.** Selection learned from ordinary conversations: a small marked calibration set that walks the connections selection misses, grown as trees, then every conversation a reader may open; what each records, who draws on it, and how a holdout test reads the marked set alone. |
| [`reasoning_driven_retrieval.md`](reasoning_driven_retrieval.md) | **Parked (2026-12-14).** Steering the think block so reprojection answers what the reasoning asks; `calibration_experience.md` is the direction taken instead. |
| [`archived/provenance_score_normalization.md`](archived/provenance_score_normalization.md) | **Superseded, archived.** Normalizing raw per-candidate provenance scores against the candidate's background so they are comparable across candidates of very different scale. |
| [`provenance_adaptive_projection.md`](provenance_adaptive_projection.md) | **Built (Concepts A–D, F, G; E rejected).** Scoring coverage, attention budgets, turn locality, anchors, probe composition and consensus fusion in the projection policy. |
| [`hit_driven_projection.md`](hit_driven_projection.md) | A dialogue's slot holds what the model's own indexer keeps asking for, with a pool up to four times the slot standing behind it in the warm tier; what the indexer would have read is loaded at the next projection. |
| [`qsa_stratified_selection.md`](qsa_stratified_selection.md) | Stratified QSA selection on Qwen3.8-Flash-Next: the cells selected per query by indexer score, the pinned ranges, and the kernel and live recall. |
| [`qsa_index_q8.md`](qsa_index_q8.md) | **Built.** QSA index keys stored in Q8_0, with the INT8 tensor-core scoring arm. |
| [`tool_provenance_distillation.md`](tool_provenance_distillation.md) | How a calibration turn's tokens/KV are discarded after its Q-signature (`WideQSig`) is captured, via a `Distilled` substrate marker — shrinks the tool-calibration corpus to signature-only. |
| [`tool_calibration.md`](tool_calibration.md) | How tools are calibrated for provenance selection. |
| [`tool_selection_provenance_results.md`](tool_selection_provenance_results.md) | **Shipped 2026-07-06.** The production tool-selection mechanism (per-token signatures in the `WideQSig` record, late-fusion `z × margin` vote) and the `belief-*` harness subcommands that evaluated it. The folded signature and the CPU scorer it was measured on are replaced by the version-2 signature and the GPU scan. §§1–22 are research history; §23+ is the shipped design. |

## KV cache, tiering & VRAM residency

The three-tier paged KV cache (GPU hot / RAM warm / NVMe cold), its
persistence layer, and the memory-residency design above it. The original
tier-migration design (`kv_pack`/`kv_unpack`, hot→warm→cold pipeline, redo-log
persistence; built with two known divergences, listed in `AGENTS.md`) is
archived at [`archived/kv_tier_migration.md`](archived/kv_tier_migration.md);
the documents below are the current ones.

| Doc | Covers |
|---|---|
| [`warm_lift.md`](warm_lift.md) | **Built.** The warm leg of `elevate_to_hot`: RAM → VRAM, batched and sync-free (`candle-nn/src/kv_cache/chunked/warm_lift/`, `lift_warm_to_gpu`), replacing the per-layer path. |
| [`kv_quantize_in_the_gap.md`](kv_quantize_in_the_gap.md) | **Built, with open items.** K/V is compressed on the scheduler thread in the gap where it is made, and persistence only copies; the per-thread copy stream is not built, and the removals it calls for are listed at its end. |
| [`kv_drain_under_pressure.md`](kv_drain_under_pressure.md) | A quant reserve, and compaction that never blocks migration; superseded in part by `kv_quantize_in_the_gap.md`. |
| [`held_ground_elimination.md`](held_ground_elimination.md) | **Built 2026-10-18.** How held ground was eliminated from the partition, with what was measured. |
| [`vram_governor_design.md`](vram_governor_design.md) | Cross-platform module measuring real free VRAM: the startup half (probes, balloon-and-measure, `AllocClass` tags, the capacity arithmetic the span is sized from) is built; the runtime criticality ladder was removed when KV moved onto a static reservation. |
| [`vram_span_partition.md`](vram_span_partition.md) | **Current.** How device memory is laid out and handed out today: one span shared by persist staging, KV regions, the per-forward transient tier and the expert weight zone, with the elastic `weight_floor` between the last two. Written for a newcomer; covers the flow of weights, transients and experts, the placement rules and why each is a refusal, the measured cost of the KV side not compacting, and the continuous left-side compaction that fixes it. |
| [`kv_fixed_names.md`](kv_fixed_names.md) | **Built.** A KV slot's name is not its address: one entry says where a piece stands, a compaction's move writes that entry, and the card patches the resident records in place. What a reader that keeps an address must hold, and why the patching of September corrupted. |
| [`driver_model.md`](driver_model.md) | The driver model — WDDM, TCC, Linux — read from the device, and how it changes the memory arithmetic. |
| [`archived/elastic_vram_partition.md`](archived/elastic_vram_partition.md) | **Historical design argument** for the span partition. Replaced the static `kv_floor` / `expert_budget` split with one reservation and a moving boundary: KV arenas grow left-to-right, expert slots right-to-left, the boundary renegotiated at the expert pipeline's end-of-pass. §14 records where the build diverged from the design and why. |

## MoE & expert cache

Expert prefetch/eviction prediction and the expert cache that streams a model
larger than the card.

| Doc | Covers |
|---|---|
| [`expert_cache_design.md`](expert_cache_design.md) | **Built, and measured 12–87 % faster than the two-tier cache it replaces** (every config of `test_parallel_batched_forwarding`). VRAM ↔ RAM ↔ NVMe over an authoritative repacked pack file: with a cold tier that always holds a copy, eviction is a drop, the elastic partition's boundary is uncapped, and a restart skips the 42 s repack. §12 records what the build settled. |
| [`moe_live_dispatch_design.md`](moe_live_dispatch_design.md) | **Implemented (revision 2, §0).** The expert forward for every `ExpertCache` model with no host round trip: `bucketize` classifies routed experts VRAM / pinned / cold against a live pointer table, the expert kernels' worker blocks copy pinned misses into VRAM scratch and compute them, a stager thread (no CUDA calls) stages cold experts from NVMe, and the routing summary is read asynchronously from a mapped ring. Supersedes [`archived/gpu_native_moe_dispatch.md`](archived/gpu_native_moe_dispatch.md). |
| [`self_contained_model_packs.md`](self_contained_model_packs.md) | **Built (2026-10-10).** The repacked pack is the model's only run-time file — every tensor, the metadata and the tokenizer in one GGUF container (`candle-transformers/src/models/model_pack/`). The repack fingerprint is per format, so a repack change invalidates only the packs that contain that format. Supersedes `expert_cache_design.md` §5.2. |
| [`elastic_warm_tier.md`](elastic_warm_tier.md) | **Built (2026-11-21).** The elastic warm tier — pageable expert RAM that follows the machine. |
| [`cpu_expert_compute.md`](cpu_expert_compute.md) | **Built in part.** CPU expert compute: the host pool, its rings and the CPU class in `moe_bucketize` are built; the split's resident phase, the partition's refill price, half-waves and multi-GPU are not. |
| [`archived/markov_expert_prediction_eval.md`](archived/markov_expert_prediction_eval.md) | **Archived evaluation.** "The Markov Wave" — ID-only Markov models for MoE expert promotion/eviction prediction, evaluated by 21-fold cross-validation on a captured Qwen3-30B-A3B routing trace. The live predictor is in `expert_lre/transition.rs` and `expert_lre/blend.rs`. |

## Scheduler & wave engine

The wave scheduler that steps many concurrent sessions through decode, prefill
and glue together, and the machinery around one wave.

| Doc | Covers |
|---|---|
| [`continuous_fair_waves.md`](continuous_fair_waves.md) | **Supersedes `archived/unified_wave_inference_engine.md`.** Runs decode and prefill concurrently at decoupled per-layer rates instead of time-sharing a flip, so decode's hot-expert working set is never smashed by a background prefill; the `decode_priority` bands (`Low`/`Normal`/`High`/`Urgent`), airtime debt, time-sliced quanta and mid-wave admission. |
| [`async_wave_submission.md`](async_wave_submission.md) | **Built.** How work reaches the wave engine without a thread blocked on every in-flight turn: `flume` channels, awaitable turns, and npcd rebuilt as supervised character tasks so one slow mind never stalls the cast. |
| [`wave_feeder.md`](wave_feeder.md) | The wave feeder — a fat pipe, a smart valve, and a simulator to tune it. §4.11 is the admission design as built; §4.1–§4.10 are the kept record of what was tried before it and why each attempt was falsified. |
| [`wave_step.md`](wave_step.md) | The wave step: where a residual lives between forwards (the co-batched step and the creep), for how long, and what it costs. |
| [`prefill_gangs.md`](prefill_gangs.md) | How a prefill group divides its budget between the prompts waiting on it, and why background ingest is divided differently from dialogue. |
| [`prefill_decode_handoff.md`](prefill_decode_handoff.md) | The prefill → decode handoff: the checkpoint, resuming, admission while a turn waits, and the background phases. |
| [`decode_graphs.md`](decode_graphs.md) | Decode CUDA graphs — the hybrid wave run as multiple graphs chained with no host sync (`candle-core` `cuda_backend/graph/`), with status per model and the measurements that chose the design. |
| [`phased_buffers.md`](phased_buffers.md) | The transient tier placed by a typed program: how the device ground one forward's intermediates live on is bought and placed. |
| [`cooperative_admission.md`](cooperative_admission.md) | How a zend cluster places turns across members: decodes concentrated where weights are resident, prefill kept off the decode set's card. Placement itself is now [`static_placement.md`](static_placement.md). |
| [`static_placement.md`](static_placement.md) | Where every unit of work in the cluster runs, decided from a table the deployment states rather than from figures the members measure; replaces the measured placement of `cooperative_admission.md`. |

## Recurrent (DeltaNet) models

The hybrid Qwen3.5/3.6/3.8 lineage and Qwen4-35B-A3B, the model the daemons
run, whose recurrent state has to be saved, forked and rewound like KV.

| Doc | Covers |
|---|---|
| [`deltanet_state_persistence.md`](deltanet_state_persistence.md) | Switching to the hybrid: recurrent state, glue and provenance — how the state is sealed, restored and forked across turns. |
| [`deltanet_timeline.md`](deltanet_timeline.md) | **Implemented.** One state buffer per layer with a timeline of rows, and a partial accept that picks a row (replacing the verify stash). |
| [`recurrent_state_behavioural_tests.md`](recurrent_state_behavioural_tests.md) | The behavioural test catalogue for conversational memory on a recurrent stack. |
| [`progressive_yarn.md`](progressive_yarn.md) | **Built.** A per-slot RoPE schedule for every model. |
| [`qwen4_35b_a3b.md`](qwen4_35b_a3b.md) | **The model every daemon runs** (`MODEL` in `zend/src/model.rs` and `npcd/src/model.rs`). Qwen4-35B-A3B StyleTune: its geometry (the `qwen4exp` architecture), how the loader gaps were closed, and the order of work. |
| [`flash_next_vision.md`](flash_next_vision.md) | Flash-Next vision: images in a turn — the tower, preprocessing, virtual ids in the wave and the conversation layer. |
| [`vision_models.md`](vision_models.md) | Images for any model with a Qwen3-VL tower: what a model plugs in. [`vision_handover.md`](vision_handover.md) records what of image turns is built, proven and left. |

## DeepSeek-V4-Flash (`docs/deepseek/`)

The native-sparse 1M-context port of the sparse-latent MoE family
(`candle-transformers/src/models/latent_moe/`).

| Doc | Covers |
|---|---|
| [`deepseek/deepseek_v4_flash.md`](deepseek/deepseek_v4_flash.md) | DeepSeek-V4-Flash support — the design document. |
| [`deepseek/deepseek_batched_paged_attention_plan.md`](deepseek/deepseek_batched_paged_attention_plan.md) | Batched/paged hybrid attention and kernelization plan: architecture foundations, implementation plan, `paged-deepseek` kernel design, and the test-driven migration plan. |
| [`deepseek/deepseek_hot_path_invariants.md`](deepseek/deepseek_hot_path_invariants.md) | The study behind the hot-path invariants in `AGENTS.md` (the compute-bound prefill and decode targets and every violation found, with references). Authoritative. |
| [`deepseek/deepseek_int8_hot_corpus.md`](deepseek/deepseek_int8_hot_corpus.md) | The int8-hot corpus and BF16 rope bands for the latent attention. |
| [`deepseek/deepseek_prefill_tensorcore_pv.md`](deepseek/deepseek_prefill_tensorcore_pv.md) | The latent prefill kernel (HEAD_DIM=512): tensor-core PV, 2-block occupancy, pre-quantized V corpus. |
| [`deepseek/deepseek_turn_seal_persistence.md`](deepseek/deepseek_turn_seal_persistence.md) | Turn seal and resume: window-ring snapshot, closed corpus and Indexer wide-Q. |
| [`deepseek/deepseek_v4_speculative_decode.md`](deepseek/deepseek_v4_speculative_decode.md) | **Built.** DSpark speculative decode for DeepSeek-V4-Flash: drafter, virtual-slot verify, partial accept. |

## Conversation substrate & projection

How the unbounded substrate compresses into a fixed context window every turn.
The original projection-builder design
([`archived/conversation_builder.md`](archived/conversation_builder.md)) and the
immutable summary forest
([`archived/immutable_summary_forest.md`](archived/immutable_summary_forest.md))
are archived; the code under `candle-conversation/src/projection/` and
`summary_tree/` is the current form.

| Doc | Covers |
|---|---|
| [`stencil_tree.md`](stencil_tree.md) | **Implemented.** Schema-guided constrained decoding (`candle-conversation/src/stencil/`) — forces tool calls to an exact catalog name + JSON schema, plus a fourth "think steering" front-end for `<think>` block control. |
| [`submitted_sections.md`](submitted_sections.md) | Per-conversation collection members: sections a conversation submits for itself, how they are sealed and addressed. |
| [`request_steps.md`](request_steps.md) | **Built (2026-11-19).** A request's steps, and the request turn that anchors them. |
| [`thinking_span_projection.md`](thinking_span_projection.md) | **Implemented, authoritative.** How a turn's thinking span is projected. |
| [`projection_swap_cap.md`](projection_swap_cap.md) | A mid-decode reprojection brings only a few new conversations into each selected group; the rest wait for the next reprojection. |
| [`substrate_lock_free.md`](substrate_lock_free.md) | The substrate without locks: the audit of every critical section around a substrate, its redo log and zend's engine, and the design that removed them. |
| [`section_scaffold.md`](section_scaffold.md) | **Built.** The attention tree over stored sections: each knowledge-base section sealed under a header that says what it is — its file, its lines, a paragraph the model writes of it, the names it defines — and only the headers of the placed sections read live, in one run. Why a sealed section was misread, why a header anchors only when it is both sealed and read, the trial that measures it, and the prior work. |
| [`knots_and_twigs.md`](knots_and_twigs.md) | **Measured, not adopted.** The scaffold's next form: one knot for every placed file, whichever of its sections leads, and a live twig at the parts worth one, each attending to the sealed bodies ahead of it and starting from the system prompt's static state, with the score that chooses which twigs are computed live and when, and the sweep that loosens it from the best reading down. |
| [`provenance_system_collection.md`](provenance_system_collection.md) | The `files` collection: what provenance retrieves is placed in the system prompt as members of a knowledge base, not as reading turns. [`archived/provenance_system_collection_build.md`](archived/provenance_system_collection_build.md) is its **archived** build plan and status, stage by stage. |
| [`placed_section_layout.md`](placed_section_layout.md) | Placed-section layout: a reserved position range for each placed section, ordered by relevance, per layer. |
| [`kv_placed_unmask.md`](kv_placed_unmask.md) | Placed K/V: where the reading error of a stored section is, measured, and the corrections tried against it. [`kv_placed_unmask_theory.md`](kv_placed_unmask_theory.md) is the theory review: error bounds, kernel cost, and why the bottom KV layers read best computed from each section alone. |
| [`archived/kv_reading_adapter.md`](archived/kv_reading_adapter.md) | **Superseded, archived.** The reading adapter: a low-rank correction of what attention reads from placed sections, fitted in closed form. |
| [`reprojection_batching.md`](reprojection_batching.md) | Reprojection batching: what a reprojection's prepare costs, the batch, and the cool-off. |
| [`fork_and_merge.md`](fork_and_merge.md) | **Built (§9 steps 1–2).** One mind, a branch per request: a character's trunk, a fork for each request, and the merge behind the head. |
| [`substrate_scale.md`](substrate_scale.md) | Substrate cost proportional to what is used, not to what is stored: what the open reads and keeps, and what the in-RAM index costs. |
| [`guidance_layer.md`](guidance_layer.md) | Guides and journals placed by provenance, calibrated as they are used. |
| [`shared_journal_sections.md`](shared_journal_sections.md) | Shared journal sections. |
| [`turn_handover.md`](turn_handover.md) | **Built.** A member that leaves hands its turns on. |

## The zend product & tool system

Zen Code: the persistent coding-assistant daemon, its tool surface, and its
web UI.

| Doc | Covers |
|---|---|
| [`archived/cognitive_coding.md`](archived/cognitive_coding.md) | **Superseded, archived.** Extends the inference stack into a coding-agent architecture that continuously pulls context during decode (driven by attention) instead of one-shot RAG retrieval before generation. |
| [`sdlc_agent.md`](sdlc_agent.md) | "The Vertically-Complete Engineering Agent" — extends Zen Code's substrate vertically across 28 layers spanning silicon-to-operations, so the agent reasons across the whole software lifecycle in one mind rather than one layer. |
| [`paper_conversation_replay.md`](paper_conversation_replay.md) | **The acceptance test for scoring, provenance and working-set work.** Four messages replayed on a fresh conversation (tour → the paper → improve it → make the changes): how to run and grade it, what a good projection holds per turn, the 2026-10-25 baseline, and a verified answer key. |
| [`tool-system.md`](tool-system.md) | Specifies the server-registered tools, the client-specific tool semantics (Continue client-executed vs. web-chat server-executed), and the Hermes-style `<tools>`/`<tool_call>` prompt format. |
| [`web_search_design.md`](web_search_design.md) | **Built.** `web_search` (Tavily) and `web_fetch` (a local fetch behind the public-address guard); the Gemini-hosted family it replaced is kept as a note. |
| [`zend_working_set.md`](zend_working_set.md) | **Built.** The working set — what a dialogue already knows about the code. |
| [`zend_layers.md`](zend_layers.md) | How layers above `code_reading` are built; zend's schema declares none now, and the engine is kept for per-file and per-day units. |
| [`zend_branch_ingest.md`](zend_branch_ingest.md) | **Built and unit-tested.** Ingesting repository branches as origin holds them. |
| [`zend_git.md`](zend_git.md) | **Built.** The git layer of the `zend-vfs` crate and the model-facing `git_*` tools; work is published on each conversation's own branch, which replaced the VFS purge. |
| [`zend_journal.md`](zend_journal.md) | **Built.** zend's journal, adapted from npcd's. |
| [`zend_vfs_events.md`](zend_vfs_events.md) | **Built.** A conversation's files as substrate events. |
| [`zend_workspace_execution.md`](zend_workspace_execution.md) | Workspace, tooling and execution architecture: the workspace, tools, sandbox (`run_command`) and jobs on agents are built; the agent pool, golden image and lease expiry are not. |
| [`zend_ui_redesign.md`](zend_ui_redesign.md) | **Built, except unarchive.** The Zend web UI: projection timeline gutter, projection inspector, per-part upload progress, composer dials, theme switcher. |
| [`zen_chat.md`](zen_chat.md) | Zen chat: a private conversation, deleted when it is done. |
| [`zen_everywhere.md`](zen_everywhere.md) | **Built (§8 steps 1–7).** Zen everywhere, drones at rest. |
| [`zen_tool_reach.md`](zen_tool_reach.md) | **Built.** Closing the gap between Zen's tools and Claude's. |
| [`guest_access.md`](guest_access.md) | Guests: an allowlist and a role below User (built), and a queue (not built). |
| [`guest_draw_orchestration.md`](guest_draw_orchestration.md) | One call that draws now, authorizes meanwhile, and releases on both: release (a) built, release (b) not. |
| [`build_agent.md`](build_agent.md) | Builds that a planned restart never cuts short. |

## MCP, memory, journals & jobs

The connector Claude uses, the memory behind it, and the jobs it watches.

| Doc | Covers |
|---|---|
| [`claude_zend_gateway.md`](claude_zend_gateway.md) | **Built.** Claude and zend: one orchestrator, one workhorse; authoritative over the remote connector. |
| [`mcp_app.md`](mcp_app.md) | MCP as an aggregator over the apps' own servers. |
| [`mcp_guides.md`](mcp_guides.md) | **Built (2026-10-26).** A skill library the connector serves. |
| [`mcp_user_context.md`](mcp_user_context.md) | **Built (2026-10-29).** Memory and a per-client guide over MCP. |
| [`mcp_file_tools.md`](mcp_file_tools.md) | **Built.** File, log and site tools in the Zen MCP, and the gateway's pub/sub. |
| [`jobs.md`](jobs.md) | **Built (2026-11-19).** Everything that runs longer than a call is a job, watched, read, searched, listed and stopped with the same five tools. |
| [`journal.md`](journal.md) | The journal: a short, dated record a character keeps beyond the tail of its conversation. |
| [`memory_backbone.md`](memory_backbone.md) | **Built** (`journals/`). One master journal per group, in git. |
| [`memories.md`](memories.md) | **Built, except the sensitivity filter (§1.3).** Memories: what the household's assistants remember of the people they talk to, kept as markdown files beside the journals. |
| [`journal_markdown.md`](journal_markdown.md) | **Design, not built.** Journals as markdown: each journal one markdown file in place of a folder of YAML. |
| [`zen_memory_and_guides.md`](zen_memory_and_guides.md) | Zen's memory, guides and task driving: the build plan from the 2026-11-08 audits; the branch is merged to `main`. |
| [`private_mode.md`](private_mode.md) | **Built.** Private mode and diaries. |
| [`cluster_status_story.md`](cluster_status_story.md) | **Partly built.** A failed install: what the member does, and what `cluster_status` says. |
| [`memory_census.md`](memory_census.md) | The memory census: counting what motherd allocates, what the OS has committed for it, and what each substrate holds. |

## Battle Cities: NPCs & the narrative engine

| Doc | Covers |
|---|---|
| [`npc_mind_design.md`](npc_mind_design.md) | "The Asynchronous Mind" — the NPC cognitive architecture: one mechanism (gather substrate under salience, attend, act, write back) applied uniformly, with a mutable substrate the model influences but never controls and an immutable core it cannot write. |
| [`asynchronous_mind_hierarchy.md`](asynchronous_mind_hierarchy.md) | The asynchronous mind's hierarchy, invented tools, and learned memory. |
| [`reflection_and_dreams.md`](reflection_and_dreams.md) | The second and third conversations a character runs: `reflect` as a one-shot transient conversation over a deep dream gather, and a private per-NPC dream corpus maintained as a quality-diversity search — anti-correlated generation, relevance selection, recency reaping. Implements the reflection half of `theory_of_the_mind.md`'s layers 14/16/17/19. |
| [`narrative_engine.md`](narrative_engine.md) | Roleplay Engine (RPE) design: translates structured player `Input` events into narrated prose via a conversation-as-KV-cache narrator, with `parse_turn`/`text_to_inputs` as the crate's entry points. |
| [`npc_engine_design.md`](npc_engine_design.md) | The NPC engine, `npcd`. The HTTP surface and console it defers to the gateway doc for are described in [`web_gateway_design.md`](web_gateway_design.md). |
| [`keeper_in_the_game.md`](keeper_in_the_game.md) | **Design.** One Keeper that plays a tower of Battle Cities: it sees by the perception view and acts by programs, npcd knows nothing of the game, what wakes it, and the order of building. |
| [`perception_view.md`](perception_view.md) | **npcd's half built, the game's is design.** What a character sees, filled in by its world just before each decision: shared blocks of ground and words for the rest, held in VRAM, and the view it points at its avatar, its tower or a place. |
| [`world_workspace.md`](world_workspace.md) | **Design.** The files and jobs a world offers a character: programs it starts, writes and is woken by, who has the body when several run, the abstraction from the game, and the limits. |
| [`npc_conversations.md`](npc_conversations.md) | **Built.** Conversations an NPC holds one-to-one beside its main loop, as the same person. |
| [`npcd_worlds_and_layers.md`](npcd_worlds_and_layers.md) | Worlds, layers and the shared corpus. |
| [`npcd_cast_lock_free.md`](npcd_cast_lock_free.md) | The cast without a lock. |
| [`npcd_anchored_edits.md`](npcd_anchored_edits.md) | **Implemented.** Anchored document edits in npcd and zend. |
| [`npcd_workflows.md`](npcd_workflows.md) | npcd operation workflows; [`npcd_workflows_current.yaml`](npcd_workflows_current.yaml) is the hardcoded pipeline as it runs, in the workflow format. |
| [`npcd_guardian.md`](npcd_guardian.md) | npcd guardian: proposal. |
| [`npc_mind_layout.md`](npc_mind_layout.md) | **Design.** The mind's layout: six regions on one native window. |
| [`npc_trials.md`](npc_trials.md) | Trial turns: a suspended character, one turn at a time. |
| [`drone_hall.md`](drone_hall.md) | **Agreed 2026-11-29.** The work hall: Drones as directors, work as missions. |
| [`npcd_discord.md`](npcd_discord.md) | npcd on Discord. |
| [`npcd_discord_voice.md`](npcd_discord_voice.md) | npcd on Discord voice: the transport, the audio, the voice parasite and the link to Zen. [`npcd_discord_voice_progress.md`](npcd_discord_voice_progress.md) records where it stands. |
| [`voice_ground_compaction.md`](voice_ground_compaction.md) | The voice parasite's ground, lent from the expert zone: the block, its lend and return and the accounting are built; the parasite's mount onto it is not. |
| [`house_lights.md`](house_lights.md) | The house's lights: a look for every mode and time of day (looks, schedule and settings built 2026-12-18), and a show when the lights follow the decks (design). |
| [`mission_generator.md`](mission_generator.md) | The Command Table's mission generator. |
| [`mission_templates.md`](mission_templates.md) | Mission templates. |
| [`the_effector.md`](the_effector.md) | The effector device and `http://local`: the fixed surface, the dynamic world API, and the stencil that makes the model call it well. |
| [`tool_world_acts.md`](tool_world_acts.md) | Acting on the world — bodies, Battle Cities, and the Tower. |
| [`vault_world.md`](vault_world.md) | The Vault. |
| [`world_rename.md`](world_rename.md) | Renaming a world. |
| [`house_modes.md`](house_modes.md) | **Built (2026-11-09).** The house has one mode at a time. |
| [`zen_moon_mind.md`](zen_moon_mind.md) | Zen, the Moon's Mind. |
| [`battlecities_app.md`](battlecities_app.md) | Battle Cities on the cluster. |
| [`yenbot_app_host.md`](yenbot_app_host.md) | **Built.** Yen Bots: an app host for Yen. The site's own code is the `yenbot` repository; this is its design. |
| [`yenbot_preview.md`](yenbot_preview.md) | **The connector's side is built**; the preview kit is the `yenbot` repository's. Yen Bots previews: an app on claude.ai, published from the page. |

## ZenJ: Zen as DJ

| Doc | Covers |
|---|---|
| [`zenj.md`](zenj.md) | **Built (`zenj/`, 2026-11-08); the spikes of §12 run on BlackWorld against it; first use New Year's Eve 2026.** Zen running the music on BlackWorld: rekordbox 7.2.19 as the engine with the DDJ-FLX4 attached, TIDAL for audio, Spotify for taste and phone requests; the `zenj` cluster member; the brain (set plan, next-track shortlist with Zen choosing, transition plans), the beat-accurate conductor over a virtual MIDI controller, human/assist/ZenJ hand-off, the four-screen visuals, failure ladder, spikes and build order. |
| [`zenj_scenarios.md`](zenj_scenarios.md) | ZenJ — the rekordbox scenarios: window and screen state, navigation, loading to a deck, recovery. |
| [`zenj_simulation.md`](zenj_simulation.md) | ZenJ's night, simulated: the simulated rekordbox (`sim`), the run, the judge and the mishaps. |

## Web tier & deployment

| Doc | Covers |
|---|---|
| [`web_gateway_design.md`](web_gateway_design.md) | **Built.** The `web` crate: one front door for the estate. Host→site→upstream routing with layered content roots, tokera.com rendered from markdown (blog and the papers, read live from this directory), OIDC sign-in whose parent-domain cookie carries one account across `code.` and `bot.`, per-upstream backoff with readable error pages, and websocket tunnelling. Read before touching anything under `web/`. |
| [`gateway_deception.md`](gateway_deception.md) | **Built (2026-12-16).** The gateway's deception: a client the gateway is sure is attacking is answered with what looks like success, slowed, and recorded. |
| [`parasite_model.md`](parasite_model.md) | **Being built (step 1 on main).** One card, several models. Each tenant names its own model, and tenants on one model share one engine slot (built, `host/src/slots.rs`). The card's primary is chosen by its size: Qwen4-35B-A3B below 32 GB, Flash-Next from 32 GB. Every other model is a parasite, mounted into ground the primary gives up, held while used and unmounted when the primary wants it back (not built). That covers another tenant's LLM (a switch mode with a slice), the image generator and matte model (mounts with a cooldown), and vision towers (companions of their text model). One expert cache per card, shared across models. Supersedes `shared_model_host.md` decision 7 and §5. |
| [`shared_model_host.md`](shared_model_host.md) | **Built (phases 1–7, §6.1).** One host process for every daemon: the `host` crate's startup, server, shared endpoints and identity rule; zend and npcd as its tenants on one engine core, each with its own substrate bound to the prescribed model; `motherd`, both in one process. Read before touching `host/`, a tenant's routes, or how a daemon starts. |
| [`replicated_substrate.md`](replicated_substrate.md) | **Built in §15's order (chunks 1–10).** zend, npcd and CPU agents started with `--cluster` dial one or more active-active gateways over one authenticated WebSocket per app and become their upstreams; every substrate record replicates to the other members, applied so arrival order never changes the result, with sender retransmit and a header-first catch-up; a member cut off keeps writing and rejoins behind a Paxos-decided generation; Paxos among the members decides world authorities and group values; file-backed state moves into VFS records published by git merges that agents run; a per-app build floor, model lock, A/B certification and self-installing rollouts govern builds. |
| [`substrate_git.md`](substrate_git.md) | Git in the substrate: repositories replicate as packs (stages 1–4 built). |
| [`nightly.md`](nightly.md) | Dev builds and narrow tests by day; the regression sweep, the reviews, their fixes and the release deploys at night: the rule, what it covers, a build's profile in its identity, and the order of a night. |
| [`deployment.md`](deployment.md) | Which machine runs what, the recorded launch lines `/up` replays, the gateway's TLS entrance, and the health checks. |

## Hardware & measured results

Workstation build specs and standalone quality/throughput measurements.

| Doc | Covers |
|---|---|
| [`performance.md`](performance.md) | Performance — the fleet: headline results at the top, every row per machine, and the published figures they are compared with. Quote numbers from here. |
| [`performance_series.md`](performance_series.md) | How the performance readings (`/v1/telemetry`'s engine half and `/v1/phases`) are answered, and how a cluster's are added up. |
| [`hardware_machine_consumer.md`](hardware_machine_consumer.md) | Parts list and cost for the AM5 + single RTX PRO 5000 Blackwell (72 GB) Battle Cities workstation build. |
| [`hardware_machine_enterprise.md`](hardware_machine_enterprise.md) | Parts list and cost for the 4× RTX PRO 4500 Blackwell Threadripper PRO production workstation build, sized to saturate aggregate GPU ingress via a 16-way PCIe 5.0 NVMe array. |

## Open designs — designed, not built

Each stays in its document as the plan of record, marked **Not built** there.

| Where | What |
|---|---|
| [`parasite_model.md`](parasite_model.md) | Steps 2–6 and step 7's measurement: the card's expert cache, guests as mounts, the card driver and LLM parasites. The per-tenant model (step 1) is built. |
| [`memories.md`](memories.md) §1.3 | The sensitivity filter. |
| [`guest_access.md`](guest_access.md) §3–§4 | The guest queue, `Cost` and `people_busy`. |
| [`guest_draw_orchestration.md`](guest_draw_orchestration.md) §4 | Release (b): `MemberState::Paused` and `GuestOccupancy`. |
| [`cluster_status_story.md`](cluster_status_story.md) §2.3–§2.5 | A build stranded after its retries are spent; `restored_from`; a connector that follows its daemon out of rotation. |
| [`zend_ui_redesign.md`](zend_ui_redesign.md) decision 11 | Unarchiving a conversation. |
| [`zend_workspace_execution.md`](zend_workspace_execution.md) §7–§8 | The agent pool, golden image and lease expiry. |
| [`wave_feeder.md`](wave_feeder.md) §4.11.4, §4.11.9 | The producer gate (`decode_starved` / `decode_carried`), the hit-rate width controller, `TIER_MARGIN_REGIONS`, `TIER_REFUSALS_BEFORE_FAIL`, lease renewal, batched park and resume. |
| [`deltanet_state_persistence.md`](deltanet_state_persistence.md) §4.6, §4.7d | Sealed `TreeGlue` and baked `member_glue`. |
| [`stencil_tree.md`](stencil_tree.md) §10, §13 | The decode-health suspension while a stencil drives, and the ablation flag. |
| [`request_steps.md`](request_steps.md) | The end-to-end request-turn, carry and handover tests. |
| [`kv_quantize_in_the_gap.md`](kv_quantize_in_the_gap.md) §5 | The per-thread copy stream and the gap-event wait. |
| [`kv_drain_under_pressure.md`](kv_drain_under_pressure.md) §4 | The relief ladder run before a failed step retries. |
| [`warm_lift.md`](warm_lift.md) §4 | The cold lift sharing the warm lift's ring and scatter. |
| [`cpu_expert_compute.md`](cpu_expert_compute.md) | The split's resident phase, the refill price, half-waves, multi-GPU. |
| [`deepseek/deepseek_turn_seal_persistence.md`](deepseek/deepseek_turn_seal_persistence.md) §9.2 | The conversation side of the DeepSeek turn seal. |
| [`deepseek/deepseek_batched_paged_attention_plan.md`](deepseek/deepseek_batched_paged_attention_plan.md) §E–§G | The compression-seam fold in the glue kernel, and baked static `TreeGlue`. |
| [`npc_engine_design.md`](npc_engine_design.md) Parts X, XIV | The move of zend's modules into candle-conversation; the shared test harness. |
| [`the_effector.md`](the_effector.md) §9.1.1 | The `WorldRoutes` trait. |
| [`zen_moon_mind.md`](zen_moon_mind.md) §3.2, §4, §6 | Focus attention, per-room terminal events, and the mail, calendar, tracking and camera terminals. |
| [`reflection_and_dreams.md`](reflection_and_dreams.md) §8, §9, §12 | `LayerHit`, the 500-dream recency reaper, seed dreams. |

## Open items — code a design removes, and known defects

Each is listed in full in its document's **Open items** section.

| Where | What |
|---|---|
| [`kv_quantize_in_the_gap.md`](kv_quantize_in_the_gap.md) | `MigrateFlight` still taken by the warm copy; the `run_palette4` host readback; persistence's `device.synchronize`. |
| [`deltanet_state_persistence.md`](deltanet_state_persistence.md) §13 | The rewind and `truncate_sequence_to_tokens` survive. |
| [`wave_feeder.md`](wave_feeder.md) | The AIMD fields of `AdmissionSection` and `Scheduler::admit_budget` survive. |
| [`deepseek/deepseek_batched_paged_attention_plan.md`](deepseek/deepseek_batched_paged_attention_plan.md), [`deepseek/deepseek_int8_hot_corpus.md`](deepseek/deepseek_int8_hot_corpus.md) | `latent_moe/footprint.rs` accounts the corpus as f32 while the gallery stores int8 + BF16: the footprint is wrong. |
| [`deepseek/deepseek_hot_path_invariants.md`](deepseek/deepseek_hot_path_invariants.md) | The q/kv F32→BF16 input casts, the `PrefillSel::Host` arm, per-row `kernel_attn_decode_capture`, the pageable warm tier, the `CorpusCache::build` zeroing. |
| [`deepseek/deepseek_v4_speculative_decode.md`](deepseek/deepseek_v4_speculative_decode.md) | The scheduler-driven engine attaches no drafter; the drafter's 64 GiB gate keeps the 16 and 24 GB cards from it. |
| [`decode_graphs.md`](decode_graphs.md) §5 | Fusing all-resident MoE layers. |
| [`zen_moon_mind.md`](zen_moon_mind.md) §17.5 | `sim/missions/agendas.rs` tells Zen to `focus`, which the engine refuses a mind that takes no orders. |

## Other files in this directory

`results/` holds the dated measurement records (per-machine baselines, width-gate
sweeps, the dependency battery runs, the provenance gates and scoring lab).
`provenance_expectations/` holds the expected working sets the provenance gates
and the dependency battery grade against. `images/` holds figures referenced by
the documents above.
