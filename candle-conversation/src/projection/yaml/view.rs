//! `kind: view` — a slot of the prompt the world fills (`docs/perception_view.md` §2).

use super::super::schema::ViewSlot;
use super::*;

/// One view slot as it is written.
///
/// ```yaml
/// - kind: view
///   name: ground
///   from: http://local/perceive
///   spots: 4
///   blank: views/blank_ground.md
///   range: { tokens: 16384 }
/// ```
///
/// `kept: true` keeps what last filled it until what replaces it is sealed.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct YamlView {
    pub(super) name: String,
    /// The world's address it is filled from.
    pub(super) from: String,
    #[serde(default = "one_spot")]
    pub(super) spots: usize,
    /// The file whose text every spot holds while nothing fills it.
    pub(super) blank: String,
    pub(super) range: YamlViewRange,
    #[serde(default)]
    pub(super) kept: bool,
}

/// The positions a slot always takes, its spots an equal part each.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct YamlViewRange {
    pub(super) tokens: usize,
}

fn one_spot() -> usize {
    1
}

/// What the blank of spot `at` of slot `name` is named in the schema.
fn blank_name(name: &str, at: usize) -> String {
    format!("blank/{name}/{at}")
}

/// Add the slot `view` declares to `views`, and its spots, empty until the blank is
/// read ([`super::super::Builder::read_blanks`]), to `items`.
pub(super) fn build_view(
    owner: &str,
    lid: LayerId,
    view: &YamlView,
    section_alloc: &mut SectionIdAlloc,
    maps: &mut NameMaps,
    section_names: &mut std::collections::HashSet<String>,
    items: &mut Vec<SystemPromptItem>,
    views: &mut Vec<ViewSlot>,
) -> Result<(), ConstructionError> {
    let invalid = |why: String| {
        ConstructionError::InvalidRange(format!("{owner}: view {:?}: {why}", view.name))
    };
    if views.iter().any(|v| v.name == view.name) {
        return Err(ConstructionError::DuplicateSectionName(view.name.clone()));
    }
    if view.from.is_empty() || view.blank.is_empty() {
        return Err(invalid(
            "`from` and `blank` name where it is filled from and what it holds until then".into(),
        ));
    }
    if view.spots == 0 {
        return Err(invalid("no spots hold nothing".into()));
    }
    if view.range.tokens == 0 || !view.range.tokens.is_multiple_of(view.spots) {
        return Err(invalid(format!(
            "a range of {} positions is not {} equal spots",
            view.range.tokens, view.spots
        )));
    }
    let spot_tokens = view.range.tokens / view.spots;
    let mut blanks = Vec::with_capacity(view.spots);
    for at in 0..view.spots {
        let name = blank_name(&view.name, at);
        if !section_names.insert(name.clone()) {
            return Err(ConstructionError::DuplicateSectionName(name));
        }
        let id = section_alloc.next();
        maps.section_names.insert((lid, name.clone()), id);
        blanks.push(id);
        items.push(SystemPromptItem::Section(SectionSchema {
            id,
            name,
            content: String::new(),
            priority: 50.0,
            depends_on: None,
            depends_on_absent: None,
            depends_on_configured: None,
            depends_on_unconfigured: None,
            is_template: false,
            min_tokens: spot_tokens,
            template_tokens: None,
        }));
    }
    views.push(ViewSlot {
        name: view.name.clone(),
        from: view.from.clone(),
        blank: view.blank.clone(),
        blanks,
        spot_tokens,
        kept: view.kept,
    });
    Ok(())
}
