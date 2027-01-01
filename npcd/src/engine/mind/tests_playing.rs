//! Tests of the `playing` layer (`docs/keeper_in_the_game.md` §6): which
//! characters live on it, and that the others are read exactly as they are
//! without it.

use std::path::Path;

use candle_conversation::projection::{
    ContentResolver, ProjectionMode, ProjectionSegment, ProjectionTarget, SealedKind, SectionId,
    SelectionRule, TurnIndex, TurnKey,
};

use super::*;
use crate::engine::runtime::OwnedPersona;
use crate::engine::schema;
use crate::mind::files::MindFiles;

/// The layer as a mind declares it: last, so no other layer's place moves, and
/// at the live layer's rank — the bundled schema's `interaction` is its third.
const PLAYING: &str = "  - name: playing
    window: 16000
    rank: 2
    gather_scope: conversation
    decode_priority: high
    on_corrupt_turn: drop_turn
    reasoning_turns: 8
    reasoning_tokens: 6000
    budget: { priority: 100 }
    summary:
      turns: { max_tokens: 192, assistant: { system_prompt: Shorten it., user_prompt: Shorten it. } }
      summaries: { max_tokens: 192, assistant: { system_prompt: Merge them., user_prompt: Merge them. } }
    groups:
      - id: playing_conversation
        selection: { kind: birth, window: 16000, most: 32 }
        budget: { priority: 100 }
";

/// The bundled mind's schema with `layer` declared after its own, as a mind's
/// conversations are held under it.
fn projected(layer: &str) -> Projected {
    let dir = tempfile::tempdir().unwrap();
    let bundled = include_str!("../../../projection.yaml").replace("\r\n", "\n");
    let yaml = format!("{}\n{layer}", bundled.trim_end());
    std::fs::write(dir.path().join("projection.yaml"), yaml).unwrap();
    let p = schema::build(Some(&MindFiles::folder(Path::new(dir.path()))), "world")
        .expect("the schema parses");
    Projected {
        frame: frame_fingerprint(&schema::frame(&p.builder)),
        prompt: p.prelude,
        builder: p.builder,
        layer: p.layer,
        group: p.group,
        talk: p.talk,
        playing: p.playing,
        identities: identity::Installed::default(),
        templates: templates::Installed::default(),
    }
}

/// Forty turns of 500 tokens in every group, the closed ones left out.
struct Forty {
    /// The conversations' groups the reader's own is not
    /// ([`Minds::close_conversations`]).
    closed: Vec<GroupId>,
}

fn timeline() -> TimelineId {
    TimelineId::from_raw(1).expect("a timeline id is non-zero")
}

impl ContentResolver for Forty {
    fn group_turns(&self, group: GroupId) -> Vec<TurnKey> {
        let held = if self.closed.contains(&group) { 0 } else { 40 };
        (0..held)
            .map(|i| TurnKey::new(timeline(), TurnIndex(i)))
            .collect()
    }

    fn turn_token_count(&self, _turn: TurnKey) -> usize {
        500
    }

    fn trained_window(&self) -> Option<usize> {
        Some(262_144)
    }

    fn turn_score(&self, turn: TurnKey) -> f32 {
        ((turn.index.0 * 7) % 40) as f32
    }

    fn section_token_count(&self, _section: SectionId) -> usize {
        10
    }

    fn section_score(&self, _section: SectionId) -> f32 {
        0.0
    }
}

/// What a conversation kept on `(layer, group)` reads under `p`.
fn read(p: &Projected, (layer, group): (LayerId, GroupId)) -> Vec<ProjectionSegment> {
    let target = ProjectionTarget {
        layer,
        group,
        timeline: timeline(),
    };
    let conversations = [
        Some(p.group),
        p.talk.map(|(_, group)| group),
        p.playing.map(|playing| playing.group),
    ];
    let closed = conversations.into_iter().flatten();
    let forty = Forty {
        closed: closed.filter(|g| *g != group).collect(),
    };
    p.builder
        .project_with_mode(
            target,
            &forty,
            ProjectionMode::Decode,
            &SelectionState::default(),
        )
        .segments
}

/// The turns of `group` among `segments`, in the order they are read.
fn turns(segments: &[ProjectionSegment], group: GroupId) -> Vec<u32> {
    segments
        .iter()
        .filter_map(|s| match s {
            ProjectionSegment::Sealed(SealedKind::Turn(t, _)) if t.group() == group => {
                Some(t.index().0)
            }
            _ => None,
        })
        .collect()
}

/// **The rest of the cast is read as it is without the layer**: the same ids,
/// and segment for segment the same prompt and turns, older ones by score
/// among them.
#[test]
fn an_ordinary_characters_reading_is_the_same_with_and_without_the_layer() {
    let (without, with) = (projected(""), projected(PLAYING));
    assert_eq!(without.playing, None);
    assert!(with.playing.is_some());
    assert_eq!((without.layer, without.group), (with.layer, with.group));
    assert_eq!(without.talk, with.talk);

    let ordinary = OwnedPersona::default();
    let home = with.home_of(&ordinary.as_persona());
    assert_eq!(home, (with.layer, with.group));
    for target in [home, with.talk.expect("the bundled schema has one")] {
        let (before, after) = (read(&without, target), read(&with, target));
        assert!(
            !turns(&before, target.1).is_empty(),
            "nothing was read to compare"
        );
        assert_eq!(format!("{before:?}"), format!("{after:?}"));
    }
}

/// A character whose world has a workspace lives on the layer, and reads its
/// newest 32 turns by birth, which at 500 tokens each are within the window.
#[test]
fn a_character_that_plays_lives_on_the_layer() {
    let p = projected(PLAYING);
    let plays = OwnedPersona {
        works: true,
        ..Default::default()
    };
    let playing = p.playing.unwrap();
    let home = p.home_of(&plays.as_persona());
    assert_eq!(home, (playing.layer, playing.group));
    assert_eq!(p.layer_name(playing.layer), PLAYING_LAYER);
    let own = turns(&read(&p, home), home.1);
    assert_eq!(own, (8..40).collect::<Vec<u32>>());
}

/// **Moving between the layers is another frame**, so the conversation is opened
/// anew on the other, continuing what it was. Without the layer nobody moves.
#[test]
fn the_frame_says_which_layer_a_conversation_is_kept_on() {
    let ordinary = OwnedPersona::default();
    let plays = OwnedPersona {
        works: true,
        ..Default::default()
    };
    let p = projected(PLAYING);
    assert_eq!(p.frame_of(&ordinary.as_persona()), p.frame);
    assert_ne!(p.frame_of(&plays.as_persona()), p.frame);

    let p = projected("");
    assert_eq!(p.frame_of(&plays.as_persona()), p.frame);
    assert_eq!(p.home_of(&plays.as_persona()), (p.layer, p.group));
}

/// A layer of the name whose turns are not kept by birth is no place to live.
#[test]
fn a_layer_that_does_not_select_by_birth_is_not_lived_on() {
    let birth = "{ kind: birth, window: 16000, most: 32 }";
    let other = PLAYING.replace(
        birth,
        "{ kind: conversation, recent: 16, historical_top_k: 8 }",
    );
    assert_ne!(other, PLAYING);
    let p = projected(&other);
    assert_eq!(p.playing, None);
    let groups = p.builder.schema().layers.iter().flat_map(|l| &l.groups);
    assert!(!groups
        .into_iter()
        .any(|g| matches!(g.selection, SelectionRule::Birth { .. })));
}
