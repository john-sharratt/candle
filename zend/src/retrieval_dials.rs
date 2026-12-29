//! A turn's retrieval dials as a caller names them — the `projection`, `seed`
//! and `reprojection` fields of a chat request, and the same arguments of the
//! MCP tools that start a turn — and their mapping onto the turn's selection
//! (`candle_conversation::projection` turn dials).
//!
//! Every dial is optional. A turn that names none runs at the provenance its
//! tools call for ([`ProvenanceDial::for_tools`]), whoever sent it: memory where
//! it has tools and can read a file it wants, balanced where it has none and
//! knows only what it is shown. An absent one of the three is what the provenance
//! dial makes it.
//!
//! **`provenance` is the one a person turns** — off, memory, balanced or
//! extensive, beside the thinking, answer and tools dials of the composer, which
//! starts by the same rule — and sets the three together. A chat request that names
//! one of them as well has that one. The conversation's own turns are placed at
//! every setting, off included.
//!
//! **All but extensive choose once.** With 32 replies decoding, the sections that
//! enter their ranges as they write cost more than everything else the replies
//! do: chosen at the opening alone they ran at 19.7 tokens a second each, where
//! re-choosing as they went ran at 7.2 and no memory at all at 18.9. On the
//! battery's 127 questions, twice each, balanced named 41.9% of what they ask for
//! at 84 s a question at the median and extensive 47.6% at 152 (BlackWorld,
//! 2026-12-29). Those had no tools. With them, eight tours of the workspace read
//! by hand the same night: four of the six shown files took one repository's
//! rules or links for another's, neither of the two shown none did.

use candle_conversation::{ProjectionLevel, ReprojectionMode, SelectionState};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// `provenance`: how much of the memory a turn is shown and how often that is
/// chosen again, as one setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceDial {
    /// The conversation alone, and no seeds.
    Off,
    /// The conversation and the journals, chosen once at the turn's opening, and
    /// no seeds.
    Memory,
    /// Every kind in a part of its room, chosen once at the turn's opening.
    Balanced,
    /// Everything, chosen again as the turn goes.
    Extensive,
}

impl ProvenanceDial {
    /// The dial's settings, in the order a composer shows them: a setting's
    /// level is its index.
    pub const ALL: [ProvenanceDial; 4] =
        [Self::Off, Self::Memory, Self::Balanced, Self::Extensive];

    /// What a turn that names no dial runs at, by whether it has `tools`.
    pub const fn for_tools(tools: bool) -> Self {
        match tools {
            true => Self::Memory,
            false => Self::Balanced,
        }
    }

    /// The id a request names it by, and a conversation's record keeps.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Memory => "memory",
            Self::Balanced => "balanced",
            Self::Extensive => "extensive",
        }
    }

    pub const fn level(self) -> u8 {
        self as u8
    }

    /// The setting `selection` runs at, by how much it takes of the memory.
    pub fn of(selection: &SelectionState) -> Self {
        match selection.projection_level() {
            ProjectionLevel::Full => Self::Extensive,
            ProjectionLevel::Light => Self::Balanced,
            ProjectionLevel::Limited => Self::Memory,
            ProjectionLevel::Minimal => Self::Off,
        }
    }

    fn apply(self, selection: &mut SelectionState) {
        match self {
            Self::Off => selection
                .set_projection_level(ProjectionLevel::Minimal)
                .set_seeds(false)
                .set_reprojection_mode(ReprojectionMode::Opening),
            Self::Memory => selection
                .set_projection_level(ProjectionLevel::Limited)
                .set_seeds(false)
                .set_reprojection_mode(ReprojectionMode::Opening),
            Self::Balanced => selection
                .set_projection_level(ProjectionLevel::Light)
                .set_reprojection_mode(ReprojectionMode::Opening),
            Self::Extensive => selection.set_projection_level(ProjectionLevel::Full),
        };
    }
}

/// `projection`: how much of the retrieved memory the turn's slot takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionDial {
    /// Every kind provenance selects from.
    Full,
    /// Every kind, each in a part of its room.
    Light,
    /// The journals alone.
    Limited,
    /// The tool catalog alone — and so nothing, with tools off.
    Minimal,
}

/// `reprojection`: when the decode re-selects its working set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReprojectionDial {
    /// At every boundary, inside the think block as in the answer.
    Full,
    /// Not inside the think block: once at its close, and through the answer.
    Held,
    /// Only at the turn's opening.
    Opening,
}

/// The dials a turn may name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalDials {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<ProvenanceDial>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<ProjectionDial>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reprojection: Option<ReprojectionDial>,
}

impl ProjectionDial {
    fn level(self) -> ProjectionLevel {
        match self {
            Self::Full => ProjectionLevel::Full,
            Self::Light => ProjectionLevel::Light,
            Self::Limited => ProjectionLevel::Limited,
            Self::Minimal => ProjectionLevel::Minimal,
        }
    }
}

impl ReprojectionDial {
    fn mode(self) -> ReprojectionMode {
        match self {
            Self::Full => ReprojectionMode::Full,
            Self::Held => ReprojectionMode::Held,
            Self::Opening => ReprojectionMode::Opening,
        }
    }
}

impl RetrievalDials {
    /// Set the turn's dials on `selection`, which has its tools dial: the
    /// provenance dial's three, the one its tools call for where none is named,
    /// then each of the three this names.
    pub fn apply(&self, selection: &mut SelectionState) {
        self.provenance
            .unwrap_or_else(|| ProvenanceDial::for_tools(selection.tools()))
            .apply(selection);
        if let Some(p) = self.projection {
            selection.set_projection_level(p.level());
        }
        if let Some(s) = self.seed {
            selection.set_seeds(s);
        }
        if let Some(r) = self.reprojection {
            selection.set_reprojection_mode(r.mode());
        }
    }

    /// The dials an MCP call's arguments name: `projection`, `seed` and
    /// `reprojection`, each optional. A value of the wrong shape or an unknown
    /// name is refused, never taken for the default.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let pick = |name: &str| args.get(name).filter(|v| !v.is_null());
        let projection = pick("projection")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|_| "`projection` is `full`, `limited` or `minimal`".to_string())?;
        let seed = match pick("seed") {
            None => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return Err("`seed` is `true` or `false`".into()),
        };
        let reprojection = pick("reprojection")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|_| "`reprojection` is `full`, `held` or `opening`".to_string())?;
        Ok(Self {
            provenance: None,
            projection,
            seed,
            reprojection,
        })
    }

    /// `definition`, an MCP tool's, with the three arguments added to its
    /// `inputSchema`'s properties.
    pub fn with_schema(mut definition: Value) -> Value {
        if let Some(properties) = definition
            .pointer_mut("/inputSchema/properties")
            .and_then(Value::as_object_mut)
        {
            for (name, schema) in Self::schema_properties() {
                properties.insert(name.to_string(), schema);
            }
        }
        definition
    }

    /// The JSON schema properties the three arguments take, for an MCP tool's
    /// `inputSchema`.
    fn schema_properties() -> [(&'static str, Value); 3] {
        [
            (
                "projection",
                serde_json::json!({
                    "type": "string",
                    "enum": ["full", "limited", "minimal"],
                    "description": "How much of the memory the turn is shown: `full` everything provenance selects, `limited` the journals alone, `minimal` none of it — the tool catalog only, so nothing with tools off. Unnamed, the journals alone for a turn with tools. Use a lower level to keep a task to what it is given."
                }),
            ),
            (
                "seed",
                serde_json::json!({
                    "type": "boolean",
                    "description": "Whether the knowledge base holds the repositories' root listings and anchor documents — README, ARCHITECTURE, AGENTS, CLAUDE — on every turn. Unnamed, only for a turn with no tools."
                }),
            ),
            (
                "reprojection",
                serde_json::json!({
                    "type": "string",
                    "enum": ["full", "held", "opening"],
                    "description": "When the turn re-selects what it is shown: `full` as it reasons and answers, `held` not while it thinks, `opening` (the default) only once at the start."
                }),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::projection::TOOLS_ENABLED_SELECTOR;
    use candle_conversation::OptionalState;
    use serde_json::json;

    /// **A turn that names no dial runs at memory with tools and at balanced
    /// without**, and one that names one of the three at that but for that one.
    #[test]
    fn a_turn_that_names_no_dial_runs_at_what_its_tools_call_for() {
        let opening = Some(ReprojectionMode::Opening);
        for (tools, dial, seeds) in [
            (OptionalState::Present, ProvenanceDial::Memory, false),
            (OptionalState::Absent, ProvenanceDial::Balanced, true),
        ] {
            let mut s = SelectionState::new();
            s.set_optional(TOOLS_ENABLED_SELECTOR, tools);
            RetrievalDials::default().apply(&mut s);
            assert_eq!(ProvenanceDial::of(&s), dial);
            assert_eq!((s.seeds(), s.reprojection_mode()), (seeds, opening));
        }
        let mut s = SelectionState::new();
        RetrievalDials {
            projection: Some(ProjectionDial::Full),
            ..RetrievalDials::default()
        }
        .apply(&mut s);
        assert_eq!(s.projection_level(), ProjectionLevel::Full);
        assert_eq!(s.reprojection_mode(), opening);
    }

    /// **The provenance dial sets the three together**: off takes nothing and
    /// seeds nothing, memory the journals, balanced a part of everything chosen
    /// once, extensive all of it as the daemon is configured. The setting reads
    /// back off the selection.
    #[test]
    fn the_provenance_dial_sets_the_three() {
        let ran = |provenance| {
            let mut s = SelectionState::new();
            RetrievalDials {
                provenance,
                ..RetrievalDials::default()
            }
            .apply(&mut s);
            let dial = ProvenanceDial::of(&s);
            (s.projection_level(), s.seeds(), s.reprojection_mode(), dial)
        };
        let opening = Some(ReprojectionMode::Opening);
        let [off, memory, balanced, extensive] = ProvenanceDial::ALL;
        assert_eq!(
            ProvenanceDial::ALL.map(|d| ran(Some(d))),
            [
                (ProjectionLevel::Minimal, false, opening, off),
                (ProjectionLevel::Limited, false, opening, memory),
                (ProjectionLevel::Light, true, opening, balanced),
                (ProjectionLevel::Full, true, None, extensive),
            ]
        );
        assert_eq!(ProvenanceDial::ALL.map(ProvenanceDial::level), [0, 1, 2, 3]);
        for d in ProvenanceDial::ALL {
            assert_eq!(serde_json::to_value(d).unwrap(), json!(d.id()));
        }
    }

    /// One of the three named beside the provenance dial is the one that runs.
    #[test]
    fn a_dial_named_beside_provenance_wins() {
        let d: RetrievalDials =
            serde_json::from_value(json!({"provenance": "balanced", "reprojection": "held"}))
                .unwrap();
        let mut s = SelectionState::new();
        d.apply(&mut s);
        assert_eq!(s.projection_level(), ProjectionLevel::Light);
        assert_eq!(s.reprojection_mode(), Some(ReprojectionMode::Held));
    }

    #[test]
    fn each_dial_lands_on_the_selection() {
        let mut s = SelectionState::new();
        RetrievalDials {
            provenance: None,
            projection: Some(ProjectionDial::Minimal),
            seed: Some(false),
            reprojection: Some(ReprojectionDial::Held),
        }
        .apply(&mut s);
        assert_eq!(s.projection_level(), ProjectionLevel::Minimal);
        assert!(!s.seeds());
        assert_eq!(s.reprojection_mode(), Some(ReprojectionMode::Held));
    }

    #[test]
    fn a_request_body_reads_its_dials() {
        let d: RetrievalDials = serde_json::from_value(json!({
            "projection": "limited", "seed": true, "reprojection": "opening"
        }))
        .unwrap();
        assert_eq!(d.projection, Some(ProjectionDial::Limited));
        assert_eq!(d.seed, Some(true));
        assert_eq!(d.reprojection, Some(ReprojectionDial::Opening));
        assert!(serde_json::from_value::<RetrievalDials>(json!({"projection": "some"})).is_err());
    }

    #[test]
    fn mcp_arguments_read_their_dials_or_are_refused() {
        assert_eq!(
            RetrievalDials::of_args(&json!({"text": "hi"})),
            Ok(RetrievalDials::default())
        );
        assert_eq!(
            RetrievalDials::of_args(&json!({"projection": "minimal", "seed": false})),
            Ok(RetrievalDials {
                provenance: None,
                projection: Some(ProjectionDial::Minimal),
                seed: Some(false),
                reprojection: None,
            })
        );
        assert!(RetrievalDials::of_args(&json!({"projection": "none"})).is_err());
        assert!(RetrievalDials::of_args(&json!({"seed": "no"})).is_err());
        assert!(RetrievalDials::of_args(&json!({"reprojection": 3})).is_err());
    }

    #[test]
    fn a_tool_definition_gains_the_three_arguments() {
        let d = RetrievalDials::with_schema(json!({
            "name": "t",
            "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}
        }));
        let props = d["inputSchema"]["properties"].as_object().unwrap();
        let mut names: Vec<&str> = props.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["projection", "reprojection", "seed", "text"]);
        assert_eq!(
            props["projection"]["enum"],
            json!(["full", "limited", "minimal"])
        );
        assert_eq!(
            props["reprojection"]["enum"],
            json!(["full", "held", "opening"])
        );
        assert_eq!(props["seed"]["type"], json!("boolean"));
    }

    /// A worker record kept before the dials existed reads as no dials.
    #[test]
    fn a_record_without_dials_reads_as_the_default() {
        let d: RetrievalDials = serde_json::from_value(json!({})).unwrap();
        assert_eq!(d, RetrievalDials::default());
        assert_eq!(serde_json::to_value(d).unwrap(), json!({}));
    }
}
