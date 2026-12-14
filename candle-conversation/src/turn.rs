use std::sync::Arc;

use crate::config::SamplingConfig;
use crate::projection::SelectionState;
use crate::recurrent_span::TextSpan;
use crate::stencil::{TriggerRegistry, TurnGrammar};
use crate::token_buffer::TokenBuffer;
use crate::vision::TurnImage;
use serde::{Deserialize, Serialize};

/// Monotonic turn identifier within a conversation.
pub type TurnId = u64;

/// Role of a turn participant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// System prompt (always turn 0, pinned HOT).
    System,
    /// User message.
    User,
    /// Assistant response (generated).
    Assistant,
}

impl Default for Role {
    /// `Role::Assistant` — substrate turn entries represent completed
    /// user→assistant exchanges, so the assistant role is the natural
    /// default for a sealed entry.
    fn default() -> Self {
        Self::Assistant
    }
}

/// A single conversation turn.
#[derive(Debug, Clone)]
pub struct Turn {
    /// Unique, monotonic turn identifier within this conversation.
    pub id: TurnId,

    /// The role (System, User, or Assistant).
    pub role: Role,

    /// Raw text content.
    pub text: String,

    /// Pre-tokenized form (cached to avoid re-tokenization).
    pub token_ids: TokenBuffer,
}

/// Per-turn options, overriding conversation defaults.
#[derive(Debug, Clone, Default)]
pub struct TurnOptions {
    /// Max tokens to generate. `None` = conversation default.
    pub max_tokens: Option<usize>,

    /// End the decode where its answer begins: past the think block's close,
    /// with no tool call opened (`scheduler::decode::answer_end`). A
    /// calibration run's turns (`docs/calibration_experience.md` §2) decode
    /// their reasoning and their tool calls and never the response. `false` =
    /// decode the answer.
    pub end_at_answer: bool,

    /// Sampling configuration override for this turn.
    /// `None` = use conversation default.
    pub sampling: Option<SamplingConfig>,

    /// Additional tokens to ban for this turn only.
    /// These are merged with the conversation's banned token list.
    pub turn_banned_tokens: Vec<i32>,

    /// Stencil constraint override for this turn.
    /// If set, overrides any conversation-level stencil.
    pub turn_stencil: Option<Vec<i32>>,

    /// Text to prefill as the start of the assistant's response, decoded from
    /// rather than sampled. The model is forced to continue from this prefix —
    /// e.g. seeding `<tool_call>` commits the decode to the tool-call grammar so
    /// it cannot refuse, narrate, or fabricate a result. The prefix is pinned
    /// into the turn's K/V and sealed as part of the assistant content; the
    /// model decodes the continuation. `None` = ordinary free decode.
    pub assistant_prefill: Option<String>,

    /// A grammar the turn **begins inside**, rather than one it may enter later.
    ///
    /// [`Self::triggers`] answers "did the model just open a call?", which is
    /// the right question for a reply that is mostly prose with a call in it.
    /// It is the wrong question for a reply that *is* a grammar — an action
    /// loop, a form to fill — because it leaves "no call at all" a reachable
    /// outcome, and because the token it keys on is one the caller usually
    /// wants prefilled rather than sampled. Prefilling a trigger token defeats
    /// a trigger completely: prefilled tokens go into the turn's K/V without
    /// passing the sampler, so neither registry check ever sees them.
    ///
    /// Set this instead and the driver is armed before the first sampled token.
    /// The tree's leading static runs are appended to the assistant prefill and
    /// written in the same pass as the rest of the prompt, and the first token
    /// the model chooses is already under the tree's mask, its value spans held
    /// to the grammar's held values (`docs/stencil_tree.md` §9.2.2). `None` =
    /// the turn starts free and may enter a grammar through `triggers`.
    pub turn_grammar: Option<TurnGrammar>,

    /// Section-tree selector choices for this turn (e.g. the composer
    /// thinking-effort / response-length dials).  Becomes the conversation's
    /// current selection, used by every projection until the next turn changes
    /// it.  Empty = the schema's authored defaults.
    pub selection: SelectionState,

    /// Gather-scope tags for this turn (e.g. `["tool"]` on calibration turns).
    /// Persisted onto the turn so a projection policy's `tags:` filter can scope
    /// its provenance gallery. Empty = an untagged live turn.
    pub tags: Vec<String>,

    /// Tool-call stencils that may fire during this turn, keyed by trigger
    /// token.  The default is an empty registry — no constrained decoding.
    pub triggers: Arc<TriggerRegistry>,

    /// The ids an earlier run of this turn sealed
    /// ([`SealedTurn::token_ids`](crate::SealedTurn::token_ids)), decoded again
    /// instead of sampled. The turn prefills as usual, then commits the
    /// recorded reply one token per step, so it seals the recorded ids under
    /// the page cuts, reasoning boundary and reprojections of a live decode.
    /// [`Self::triggers`] and [`Self::turn_grammar`] run as they would live —
    /// what they play is in the recording, and where they cut pages is part of
    /// what is replayed — and the turn fails the moment one of them departs
    /// from the recording. `None` = an ordinary sampled decode.
    pub recorded_turn: Option<Vec<u32>>,

    /// Force only this many ids of [`Self::recorded_turn`], then sample on up
    /// to [`Self::max_tokens`] — the decode from a point inside a recording.
    /// `None` replays the whole of it and ends where it ended.
    pub forced_tokens: Option<usize>,

    /// Ids forced after those [`Self::forced_tokens`] kept, before sampling
    /// starts: a question put to the model from inside its own reply.
    pub forced_suffix: Vec<u32>,

    /// Spans of the user half whose recurrent state is captured — the rows
    /// arrive as [`TurnEvent::RecurrentCapture`](crate::TurnEvent::RecurrentCapture)
    /// before `Done` — or replayed from a record
    /// (`docs/deltanet_timeline.md` §14).
    pub recurrent_spans: Vec<TextSpan>,

    /// Images the user half opens with, in order: each one's block of ids and
    /// its marker in the text go ahead of the message
    /// ([`crate::vision::turn_images`] makes them).
    pub images: Vec<TurnImage>,
}

impl TurnOptions {
    /// Create options with just max tokens.
    pub fn with_max_tokens(max_tokens: usize) -> Self {
        Self {
            max_tokens: Some(max_tokens),
            ..Default::default()
        }
    }

    /// Create options with sampling config.
    pub fn with_sampling(sampling: SamplingConfig) -> Self {
        Self {
            sampling: Some(sampling),
            ..Default::default()
        }
    }

    /// Builder: set max tokens.
    pub fn max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Builder: set sampling config.
    pub fn sampling(mut self, config: SamplingConfig) -> Self {
        self.sampling = Some(config);
        self
    }

    /// Builder: add banned tokens for this turn.
    pub fn ban_tokens(mut self, tokens: Vec<i32>) -> Self {
        self.turn_banned_tokens = tokens;
        self
    }

    /// Builder: set stencil constraint for this turn.
    pub fn stencil(mut self, tokens: Vec<i32>) -> Self {
        self.turn_stencil = Some(tokens);
        self
    }

    /// Builder: seed the assistant response with `prefix`, forcing the decode to
    /// continue from it (see [`Self::assistant_prefill`]).
    pub fn assistant_prefill(mut self, prefix: impl Into<String>) -> Self {
        self.assistant_prefill = Some(prefix.into());
        self
    }

    /// Builder: set the tool-call stencil registry for this turn.
    pub fn triggers(mut self, triggers: Arc<TriggerRegistry>) -> Self {
        self.triggers = triggers;
        self
    }

    /// Builder: begin this turn inside `grammar` (see [`Self::turn_grammar`]).
    pub fn turn_grammar(mut self, grammar: TurnGrammar) -> Self {
        self.turn_grammar = Some(grammar);
        self
    }
}
