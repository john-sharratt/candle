//! Multi-layer projection engine for unbounded-context LLM inference.
//!
//! # What this is
//!
//! `projection` compresses an **unbounded layered substrate** of conversation
//! content into a **fixed-size context window** by applying declared budget
//! and selection rules at every level of the hierarchy.
//!
//! The substrate grows without bound — turns accumulate across cognitive
//! cycles, conversations span sessions, every layer of the substrate produces
//! content over time. The window does not grow. Every cognitive step requires
//! a fresh projection: which substrate content survives the budget, in which
//! order, framed by which system prompt.
//!
//! # What this is NOT
//!
//! This module is a **pure structural reconciler**. It does not own:
//!
//! - **Turn or section content** — the caller stores content and resolves it
//!   from `(GroupId, TurnIndex)` or `SectionId` keys after projection emits
//!   them
//! - **Tokenization** — token counts are supplied through the resolver; no
//!   tokenizer touches this module
//! - **Scoring** — scores are computed externally (typically from a Binary
//!   Directional Provenance scan against a live query) and supplied through
//!   the resolver per projection
//!
//! # Conversation model (ASCII)
//!
//! ```text
//! Schema (immutable after construction)
//! └── Layers                                   [ordered, layer 0 first]
//!     ├── Layer { name, window, score_threshold, budget }
//!     │   │
//!     │   │   `window` = total turn-budget when THIS layer is the
//!     │   │             projection target.  Different targets get
//!     │   │             different pies.
//!     │   │   `budget` = flex weight when SOME OTHER layer is the
//!     │   │             target and this layer is visible.
//!     │   │
//!     │   ├── system_prompt                    [framing for THIS layer
//!     │   │   └── Section, Section, ...        as the projection target;
//!     │   │                                    sections emit in full,
//!     │   │                                    declaration order]
//!     │   │
//!     │   └── Groups                           [unordered structurally]
//!     │       ├── Group { selection, score_threshold, budget }
//!     │       │   └── Turns                    [append-only, opaque to crate]
//!     │       └── Group { ... }
//!     └── Layer { ... }
//! ```
//!
//! Each layer carries its own system prompt because each cognitive layer
//! (live dialogue, bug analysis, dream exploration, daily convergence …) is
//! a distinct conversation with its own framing. The `system_prompt` block
//! is **required** on every layer, with at least one section — a layer
//! without framing isn't a usable projection target. Section names are
//! per-layer scoped, so `dialogue` and `bug_analysis` may both declare a
//! `frame` section without conflict.
//!
//! Sections have no token budget — they always emit in declaration order,
//! in full. What the system prompt projects to is what it is.
//!
//! - **Layers are ordered** (layer 0 first) — used by masking and emission
//! - **Groups within a layer are unordered structurally** — at projection time
//!   they are sorted by their derived group score
//! - **Turns within a group are ordered by insertion** (which is time order,
//!   since appends are append-only)
//! - **Sections** within the system prompt are ordered by declaration
//!
//! # Identifiers
//!
//! Two kinds of stable identifiers are handed out by the crate:
//!
//! | Type        | Scope                        | Assigned at        |
//! |-------------|------------------------------|--------------------|
//! | [`LayerId`] | Whole schema                 | Construction       |
//! | [`GroupId`] | Whole schema (globally)      | Construction       |
//! | [`SectionId`] | Whole schema               | Construction       |
//! | [`TurnIndex`] | Single group               | [`Builder::append`](builder::Builder::append) |
//!
//! # Projection flow
//!
//! Calling [`Builder::project`](builder::Builder::project) runs this 12-step
//! pipeline (see [`project::run`] for the implementation):
//!
//! ```text
//!   ┌────────────────────────────────────────────────────────────────┐
//!   │ 1. Apply target mask                                           │
//!   │    → which layers/groups are visible from this target?         │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 2. Score every visible turn via resolver                       │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 3. Apply group score thresholds                                │
//!   │    → eligible turns per group                                  │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 4. Apply selection rules under unbounded budget                │
//!   │    → naturally-selected turns per group                        │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 5. Compute group scores via FIXED_FORMULA (Span α=2.0)         │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 6. Apply layer score thresholds → surviving groups             │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 7. Filter empty groups and empty layers                        │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 8. Emit target layer's system-prompt sections (no reconcile)   │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 9. Reconcile turn budget across layers, then groups, where the │
//!   │    total = target_layer.window.  Flexbox with natural-         │
//!   │    consumption caps redistributes between visible layers.      │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 10. Run bounded selection per group with allocated budget      │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 11. (Iterative redistribution if needed — see project.rs)      │
//!   ├────────────────────────────────────────────────────────────────┤
//!   │ 12. Emit:                                                      │
//!   │     • sections in declaration order                            │
//!   │     • layers in declaration order, groups by ascending score   │
//!   │       (so highest-scored emit LAST, near attention sink)       │
//!   │     • turns within each group in insertion order               │
//!   └────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Masking semantics (visualised)
//!
//! Masking is parameterised by the projection target — `(LayerId, GroupId)`.
//! For a target of `(motivational, active_mission)`:
//!
//! ```text
//!                                            visible?
//! SystemPrompt                                YES (always)
//! Layer perceptual_ground                     YES (lower than target)
//!   ├── group type_specialist                 YES
//!   └── group structure_specialist            YES
//! Layer motivational                          partial
//!   ├── group active_mission     [TARGET]     YES
//!   └── group goal_pressure                   NO  (same layer, sibling)
//! Layer dialogue                              NO  (higher than target)
//!   └── group primary_conversation            NO
//! ```
//!
//! Masked nodes are excluded from reconciliation entirely. Their declared
//! minimums do not reserve budget; the visible nodes split the full window
//! between themselves.
//!
//! # Variable substitution
//!
//! YAML templates may carry `{name}` placeholders for values that vary per
//! deployment (workspace name, user identity, deployment environment).
//! Substitution happens **once**, at [`Builder::from_yaml_with_vars`]
//! construction. The resulting schema is immutable and carries the
//! substituted content forever — there is no projection-time
//! substitution path. This is load-bearing: the system-prompt KV cache is
//! prefilled from the rendered system prompt; if substitution varied
//! across projections the cache would silently invalidate.
//!
//! # Quick-start
//!
//! ```rust,ignore
//! use candle_conversation::projection::{Builder, ProjectionTarget};
//!
//! let mut builder = Builder::from_yaml_with_vars(
//!     SCHEMA_YAML,
//!     &[("workspace", "candle")],
//! )?;
//!
//! // Resolve human-readable names from YAML to opaque ids.
//! let dialogue_layer = builder.id_for_layer("dialogue").unwrap();
//! let conv_group    = builder.id_for_group("primary_conversation").unwrap();
//!
//! // Append turns as they arrive (content is stored by the caller, keyed by
//! // (GroupId, TurnIndex)).
//! let idx = builder.append(conv_group);
//! my_storage.put((conv_group, idx), turn_content);
//!
//! // At inference time, project for a target group:
//! let target = ProjectionTarget { layer: dialogue_layer, group: conv_group };
//! let projection = builder.project(target, &my_resolver);
//! //   projection.system_prompt — sections in declaration order
//! //   projection.turns         — ordered list of (group, index) to feed the LLM
//! ```
//!
//! # Module map
//!
//! | Submodule       | Purpose                                                        |
//! |-----------------|----------------------------------------------------------------|
//! | [`builder`]     | Public [`Builder`] type, lifecycle, projection entry-point     |
//! | [`schema`]      | All schema types ([`Schema`], [`LayerSchema`], …)              |
//! | [`ids`]         | [`LayerId`], [`GroupId`], [`SectionId`], [`TurnIndex`] newtypes |
//! | [`yaml`]        | YAML deserialisation + parse-time validation                   |
//! | [`error`]       | [`ConstructionError`] enum (parse + construction errors)       |
//! | [`resolver`]    | [`ContentResolver`] trait — only dynamic input to projection   |
//! | [`score`]       | [`ScoreFormula::aggregate`] — turn scores → group score        |
//! | [`selection`]   | All four selection rules, with budget-bounded variant          |
//! | [`reconcile`]   | CSS-flexbox-style budget distribution                          |
//! | [`project`]     | Full projection pipeline orchestrator                          |
//! | [`plain_prompt`] | Where a plain prompt's frame section is sealed               |
//! | [`owned_sections`] | Ids and ownership of sections one conversation adds at runtime |
//! | [`owned_prefix`] | The prefix a collection's late members seal against          |

pub mod adaptive;
pub(crate) mod belief_files;
pub(crate) mod belief_members;
mod belief_scan_split;
mod builder;
mod chunk_exclusion;
mod cold_to_warm;
pub mod dialogue_fill;
mod error;
pub(crate) mod event;
pub(crate) mod files_kinds;
pub mod fill;
mod fill_report;
mod group_assembly;
mod group_votes;
mod hits;
mod ids;
pub mod layer_toggle;
pub mod operation;
mod owned_prefix;
mod owned_sections;
mod persisted_ids;
mod pins;
mod plain_prompt;
mod policy;
mod prefix_item;
mod project;
mod prompt_tokens;
pub mod question_order;
mod reconcile;
pub mod replication;
mod resolver;
pub mod rounds;
pub mod scan_census;
pub(crate) mod scan_plans;
pub mod scan_stats;
mod schema;
mod score;
mod script;
mod selection;
mod subwindow;
mod swap_cap;
pub(crate) mod working_set_observe;
mod working_set_pick;
mod yaml;

#[cfg(test)]
mod dialogue_fill_grammar_tests;
#[cfg(test)]
mod face_tests;
#[cfg(test)]
mod operation_tests;
#[cfg(test)]
mod remote_turn_tests;
#[cfg(test)]
mod replication_tests;
#[cfg(test)]
mod stale_index_reload_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod turn_order_tests;
#[cfg(test)]
mod working_set_tests;

// ── Public surface ────────────────────────────────────────────────────────────

pub use crate::substrate::{ContentResolver, Substrate, SubstrateRead};
pub use adaptive::{
    attention_mass, AnchorConfig, AnchorMember, BudgetAdaptive, LocalityConfig,
    MemberBudgetAdaptive, ScanCases, ScanNorm, ScanPolicy,
};
pub use builder::Builder;
pub use chunk_exclusion::{CompetitionCut, ExclusionLearner, FoldCounts, FoldReport};
pub use cold_to_warm::Warmed;
pub use error::ConstructionError;
pub use event::experience::{
    finished as finished_experience, mark_tool_call, ExperienceHit, ExperienceKind,
    ExperienceRecord, SpanPart, WindowSpan,
};
pub use event::{
    aggregate, decode_events, decode_points, encode_events, from_projection,
    from_projection_with_origins, staged_ingest_event, summary_node_event, BucketKind,
    MaterializedPiece, ProjectionBucket, ProjectionEvent, ProjectionPoint, ProjectionSelection,
    SelectedSection, SelectedTurn, SelectionScores, SystemItem,
};
pub use fill_report::{PieceReport, Standing, Unpooled, UNPOOLED_KEPT};
pub use group_votes::GroupVotes;
pub use hits::{HitMomentum, HitsConfig};
pub use ids::{
    process_timeline_allocator, CollectionId, GroupId, LayerId, Reserved, SectionId,
    TimelineAllocator, TimelineId, TurnId, TurnIndex, TurnKey,
};
pub use owned_prefix::{prefix_before_collection, prefix_before_summary};
pub use owned_sections::{OwnedSection, OwnedSections};
pub use pins::{within_budget, Pin, PinSet};
pub use plain_prompt::PlainPromptFrames;
pub use policy::{PolicyConfig, PolicyPreset, SelectionPolicy};
pub use prefix_item::{prefix_sections, runs_are_empty, sections_prefix, PrefixItem, TokenRun};
pub(crate) use project::{files_relayout, turn_belief_key};
pub use project::{
    GeneratedIdentity, GroupKey, OptionalState, PriorBelief, Projection, ProjectionLevel,
    ProjectionMode, ProjectionSegment, ProjectionTarget, ReprojectionMode, ResolvedSection,
    ResolvedSelection, ResolvedTurn, SealedKind, SelectionState, FORCE_TOOL_SELECTOR,
    FORCE_TOOL_SEPARATOR, NO_THINK_SELECTOR, PROJECTION_SELECTOR, REPROJECTION_SELECTOR,
    SEED_SELECTOR, TOOLS_ENABLED_SELECTOR, TOOL_ROUND_SELECTOR,
};
pub use reconcile::{EPSILON_TOKENS, MAX_ITERATIONS};
pub(crate) use resolver::SubstrateRef;
pub use resolver::{
    Conversation, GalleryPreload, MaintenanceOp, RankPace, RankPass, SampledSection, SectionLoads,
    SectionScore, TargetedRead,
};
pub use schema::{
    collection_of, node_options_tokens, node_slot, section_slot, summary_points, tree_prefix,
    tree_slot, unpack_selection, Budget, CompressionPrompt, Content, CorruptTurnPolicy,
    DecodePriority, Draws, GatherScope, GroupSchema, LayerDials, LayerSchema, LayerSummary,
    RangeFill, Recency, ReservedRange, Schema, ScoreFormula, SectionCollection, SectionSchema,
    SectionTree, SelectionRule, SystemPromptItem, SystemPromptSchema, TreeDim, TreeNode,
    TreeOption, TreeVariant, TurnSummary, WorkingSetShare, LINEAGE_BASE, MAX_KV_LEVEL,
    MEMBER_KV_LEVEL,
};
pub use script::{recorded_dials, ProjectionScript};
pub use working_set_pick::{SlotBoundary, WorkingSetMembers};
