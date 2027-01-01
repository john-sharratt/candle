//! Construction-time errors.
//!
//! Projection itself never errors — it is pure given a valid schema and a
//! working resolver. All failures surface at parse or construction time.
//!
//! # Error categories
//!
//! ```text
//!   ┌──────────────────────┬─────────────────────────────────────────────┐
//!   │ Phase                │ Errors                                      │
//!   ├──────────────────────┼─────────────────────────────────────────────┤
//!   │ Parse-time           │ YamlParse                                   │
//!   │   (yaml.rs)          │ DuplicateGroupName                          │
//!   │                      │ PersistedIds                                │
//!   │                      │ DuplicateSectionName                        │
//!   │                      │ UnknownSelectionKind                        │
//!   │                      │ InvalidPriority      (priority <= 0)        │
//!   │                      │ InvalidPercentage    (outside 0..=100)      │
//!   │                      │ InvalidMinYarnFactor (below 1)              │
//!   │                      │ InvalidTopK          (k missing or 0)       │
//!   │                      │ InvalidConversationK (recent=0 AND tk=0)    │
//!   ├──────────────────────┼─────────────────────────────────────────────┤
//!   │ Construction-time    │ MinPercentExceedsTotal                      │
//!   │   (builder.rs)       │ MaxLessThanMin                              │
//!   │                      │ NegativeScoreThreshold                      │
//!   │                      │ EmptyLayerSystemPrompt                      │
//!   │                      │ InvalidSummary                              │
//!   ├──────────────────────┼─────────────────────────────────────────────┤
//!   │ Projection-time      │ (none — pure given valid inputs)            │
//!   └──────────────────────┴─────────────────────────────────────────────┘
//! ```

/// Errors from parsing YAML or constructing a [`super::Builder`].
///
/// All variants implement [`std::error::Error`] via thiserror. Diagnostics
/// include the offending node's name where applicable.
#[derive(Debug, thiserror::Error)]
pub enum ConstructionError {
    // ── Parse-time ────────────────────────────────────────────────────────────
    /// The YAML document was malformed or missing a required field.
    #[error("YAML parse error: {0}")]
    YamlParse(String),

    /// Two groups in the schema share the same string name. Group names must
    /// be unique across the whole schema (not per-layer).
    #[error("duplicate group name {0:?} — group ids must be unique across the whole schema")]
    DuplicateGroupName(String),

    /// A schema's `persisted_id`s are unusable: some layers or groups carry one
    /// and others do not, two share one, one is zero, or one reaches the band
    /// reserved for the system prompt and the engine.
    #[error("persisted ids: {0}")]
    PersistedIds(String),

    /// Two sections share the same string name.
    #[error("duplicate section name {0:?} — section ids must be unique")]
    DuplicateSectionName(String),

    /// Two collections in the same layer share the same string name.
    #[error("duplicate section-collection name {0:?} within a layer")]
    DuplicateCollectionName(String),

    /// Selection rule kind is not in the closed set
    /// (`always_visible`, `top_k`, `single`, `conversation`).
    #[error("unknown selection kind {0:?}")]
    UnknownSelectionKind(String),

    /// Priority must be a positive float.
    #[error("priority for {name:?} must be positive, got {value}")]
    InvalidPriority { name: String, value: f32 },

    /// `min_percent` and `max_percent` are bounded to 0..=100.
    #[error("percentage for {name:?} must be in 0..=100, got {value}")]
    InvalidPercentage { name: String, value: f32 },

    /// A `hits:` block the counting cannot run: an empty or out-of-range
    /// layer sample, a negative gain, a leak outside `(0, 1]`.
    #[error("{0}")]
    InvalidHits(String),

    /// Items flagged `pin: true` with no `pin_tokens` to hold them, or a flag
    /// on an item the built prompt does not hold.
    #[error("{0}")]
    InvalidPins(String),

    /// A collection `range:` no member could stand in: zero positions, or a
    /// small-context size past the full one.
    #[error("{0}")]
    InvalidRange(String),

    /// The file a `kind: view` slot names for its blank is not there, or says
    /// nothing.
    #[error("view {view:?}: its blank {path:?} is not there or is empty")]
    NoBlank { view: String, path: String },

    // ── Construction-time ─────────────────────────────────────────────────────
    /// Sum of declared `min_percent` across siblings exceeds 100. Statically
    /// infeasible — the configured floors cannot all be honoured.
    #[error("sum of min_percent for siblings of {parent:?} is {sum:.1}, exceeds 100")]
    MinPercentExceedsTotal { parent: String, sum: f32 },

    /// `max_percent < min_percent` for a single node.
    #[error("max_percent < min_percent for {name:?}")]
    MaxLessThanMin { name: String },

    /// A collection member could not be marked mandatory: the section is not in
    /// the collection, or the collection has no member budget to sit outside.
    #[error("mandatory collection member: {0}")]
    MandatoryMember(String),

    /// Negative `score_threshold`. Thresholds are eligibility floors.
    #[error("score_threshold for {name:?} must be >= 0, got {value}")]
    NegativeScoreThreshold { name: String, value: f32 },

    /// The schema declared no top-level `system_prompt:` sections. The unified
    /// system prompt is shared by every projection target, so it must contain at
    /// least one section for any layer to be usable as a target.
    #[error("schema must declare at least one top-level system_prompt section")]
    EmptySystemPrompt,

    /// A `summary:` block (on a layer or a section group) had a non-positive
    /// `max_tokens`, or an empty `system_prompt` / `user_prompt`. Every layer
    /// and every collection must declare a usable summary so its content is
    /// always compressible.
    #[error(
        "summary for {owner:?} must have max_tokens >= 1 and non-empty \
         system_prompt + user_prompt"
    )]
    InvalidSummary { owner: String },

    /// A summary level's `content:` was not `decode` or `structural`.
    #[error(
        "summary for {owner:?} has unknown content {content:?} (expected `decode` or `structural`)"
    )]
    InvalidSummaryContent { owner: String, content: String },

    /// A summary level's `scope:` was not `union` or `line_spans`.
    #[error(
        "summary for {owner:?} has unknown scope {scope:?} (expected `union` or `line_spans`)"
    )]
    InvalidSummaryScope { owner: String, scope: String },

    /// A `content: structural` summary level also set `scope:`, which it would
    /// ignore — a structural level derives both halves from its children's
    /// skeletons.
    #[error(
        "summary for {owner:?} sets `scope:` alongside `content: structural`, which ignores it \
         (a structural level derives both halves from its children's skeletons)"
    )]
    ScopeOnStructuralSummary { owner: String },

    /// A `{name}` placeholder remained in the YAML template after
    /// substitution — either the caller forgot to supply that variable, or
    /// the template has a typo (`{wokrspace}` vs `{workspace}`).
    ///
    /// All variable substitution happens **once** at builder construction
    /// time. After that the schema is immutable, so a missed substitution
    /// here is the difference between the system-prompt KV cache being
    /// stable across invocations and being silently broken.
    #[error(
        "unresolved {{{name}}} placeholder in YAML template — \
             pass it via Builder::from_yaml_with_vars or fix the template"
    )]
    UnresolvedVariable { name: String },

    /// `top_k` selection had a missing or zero `k`.
    #[error("top_k k must be >= 1 for {name:?}")]
    InvalidTopK { name: String },

    /// `conversation` selection had both `recent = 0` and
    /// `historical_top_k = 0` (no turns can ever survive).
    #[error("conversation rule for {name:?} must have recent >= 1 or historical_top_k >= 1")]
    InvalidConversationK { name: String },

    /// `named` selection had a missing or empty `selector` (nothing could
    /// ever resolve a member to pick).
    #[error("named rule for {name:?} must have a non-empty selector")]
    EmptyNamedSelector { name: String },

    /// A `policy:` block named a preset that does not exist.
    #[error("policy for {name:?} names unknown preset {preset:?}")]
    UnknownPolicyPreset { name: String, preset: String },

    /// A `policy:` block resolved to invalid values (bad beta, thresholds, or budget).
    #[error("policy for {name:?} is invalid: {reason}")]
    InvalidPolicy { name: String, reason: String },

    /// Runtime mutator (e.g. [`super::Builder::add_section`]) was given an
    /// id that no layer in the schema owns.
    #[error("unknown layer {0:?}")]
    UnknownLayer(String),

    /// Runtime mutator (e.g. [`super::Builder::add_section_to_collection`])
    /// was given a collection id that no layer in the schema owns.
    #[error("unknown collection {0:?}")]
    UnknownCollection(String),

    /// A post-construction override (`set_group_selection`, `set_group_tags`)
    /// named a turn group no layer in the schema declares.
    #[error("unknown group {0:?}")]
    UnknownGroup(String),

    /// Runtime mutator (e.g. [`super::Builder::set_collection_single_section`])
    /// was given a section name the collection does not contain.
    #[error("unknown section {0:?} in collection")]
    UnknownSection(String),

    /// A `kind: template` item referenced a `dialect:` name that
    /// [`candle_transformers::models::dialect::DialectTemplate::from_yaml_name`]
    /// could not resolve.
    #[error("unknown dialect template {name:?} on item {item:?}")]
    UnknownDialectTemplate { item: String, name: String },

    /// A `kind: template` item appeared in the YAML but no
    /// [`Dialect`](candle_transformers::models::dialect::Dialect) was
    /// supplied to the parser. Use
    /// [`super::Builder::from_yaml_with_vars_and_dialect`] when the
    /// schema uses template items.
    #[error(
        "schema contains `kind: template` item {item:?} but no dialect was \
         supplied to the parser — use Builder::from_yaml_with_vars_and_dialect"
    )]
    DialectRequired { item: String },

    /// A `kind: section_tree` optional node's `default:` was neither `present`
    /// nor `absent`.
    #[error(
        "section_tree node {item:?} has invalid default {value:?} (expected `present` or `absent`)"
    )]
    InvalidToggleDefault { item: String, value: String },

    /// A `kind: selector` node's `default:` named an option id that none of its
    /// `options` declares.
    #[error("section_tree selector {item:?} default names unknown option {option:?}")]
    UnknownTreeOption { item: String, option: String },
}
