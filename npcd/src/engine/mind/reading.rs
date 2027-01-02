//! npcd's projection for the reading adapter (`docs/archived/kv_reading_adapter.md`
//! §5.1): a character's conversation, resumed under the mind's projection as
//! its talk turn resumes it, and the lines its turns read, read again over it.
//!
//! The schema is built as the loader builds it, its acts and response
//! templates installed. The identities are not: they are built from the worlds
//! the cast stands in and selected by a persona, and a read of the substrate
//! holds neither. What a turn gathers is the projection's own: a conversation
//! resumed here places what its live turn would.

use anyhow::Context;
use candle_conversation::projection::{ReprojectionMode, SelectionState, TimelineId};
use candle_conversation::{ConversationEngine, Sequence};

use super::{frame_fingerprint, Minds, Projected, CONTEXT_WINDOW_TURNS};
use crate::engine::agenda::ordered::ORDERED_ACTS;
use crate::engine::fork::acts::FORK_ACTS;
use crate::engine::identity;
use crate::engine::prompt::{Stance, STANCE_SELECTOR};
use crate::engine::reflect;
use crate::engine::schema;
use crate::engine::talk::{key, templates};
use crate::engine::tools;
use crate::engine::workspace::acts::WORKSPACE_ACTS;
use crate::mind::files::MindFiles;

/// The world the mind's schema is built for, as the loader builds it.
const WORLD: &str = "battle-cities";

/// One character's conversation, and the user text of each of its turns.
#[derive(Debug, Clone, PartialEq)]
pub struct Talked {
    pub timeline: TimelineId,
    pub npc_id: u64,
    pub lines: Vec<String>,
}

/// The mind's projection, its acts and response templates installed as the
/// loader installs them.
pub fn reading_projection(files: &MindFiles) -> anyhow::Result<Projected> {
    let mut p = schema::build(files, WORLD)
        .map_err(|why| anyhow::anyhow!("the mind's projection.yaml: {why}"))?;
    let acts = tools::CATALOG
        .iter()
        .chain(ORDERED_ACTS)
        .chain(FORK_ACTS)
        .chain(WORKSPACE_ACTS)
        .chain(reflect::ASKED);
    tools::install(&mut p.builder, acts, |_, _| {})?;
    let templates = templates::install(&mut p.builder, Some(files))?;
    Ok(Projected {
        frame: frame_fingerprint(&schema::frame(&p.builder)),
        prompt: p.prelude,
        builder: p.builder,
        layer: p.layer,
        group: p.group,
        talk: p.talk,
        playing: p.playing,
        identities: identity::Installed::default(),
        templates,
    })
}

/// Every conversation a character holds in `engine`'s substrate and has not
/// retired, with the user text of each turn it took.
pub fn talks(engine: &ConversationEngine) -> Vec<Talked> {
    engine
        .conversations_with_conv_id_prefix("npc-")
        .into_iter()
        .filter(|(timeline, _)| !engine.is_timeline_tombstoned(*timeline))
        .filter_map(|(timeline, id)| {
            let npc_id = key::npc_of(&id)?;
            let lines: Vec<String> = engine
                .turn_texts(timeline)
                .into_iter()
                .map(|(user, _)| user)
                .filter(|user| !user.trim().is_empty())
                .collect();
            (!lines.is_empty()).then_some(Talked {
                timeline,
                npc_id,
                lines,
            })
        })
        .collect()
}

impl Minds {
    /// Character `npc_id`'s conversation `timeline`, resumed under the mind's
    /// projection as a talk turn resumes it, and the selection its words are
    /// read under: the talking stance, no act shown, its opening its only
    /// projection.
    pub fn reading_talk(
        &self,
        timeline: TimelineId,
        npc_id: u64,
    ) -> anyhow::Result<(Sequence, SelectionState)> {
        let p = self
            .projected()
            .context("no projection: conversations need the mind's schema")?;
        let mut config = self.base_config.clone();
        config.context_window_turns = CONTEXT_WINDOW_TURNS;
        let sequence = self.engine.resume_conversation_with_projection(
            timeline,
            &p.prompt,
            self.scoped_for(&p.builder, npc_id),
            config,
        )?;
        let mut selection = SelectionState::new();
        selection.set_reprojection_mode(ReprojectionMode::Opening);
        selection.select(STANCE_SELECTOR, Stance::Talking.id());
        tools::show_none(&mut selection);
        Ok((sequence, selection))
    }
}
