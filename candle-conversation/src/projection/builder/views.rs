//! The blanks a schema's view slots hold, and a slot's spots filled for one
//! conversation (`docs/perception_view.md` §2).

use super::super::schema::ViewSlot;
use super::*;

impl Builder {
    /// The prompt's view slots, in the order they stand.
    pub fn views(&self) -> &[ViewSlot] {
        &self.schema.system_prompt.views
    }

    /// Give every view slot the text of its blank, which `read` finds by the path the
    /// schema names. Before the first projection: the prompt is sealed around it.
    pub fn read_blanks(
        &mut self,
        read: impl Fn(&str) -> Option<String>,
    ) -> Result<(), ConstructionError> {
        let prompt = &mut self.schema.system_prompt;
        for view in &prompt.views {
            let text = read(&view.blank)
                .filter(|t| !t.trim().is_empty())
                .ok_or_else(|| ConstructionError::NoBlank {
                    view: view.name.clone(),
                    path: view.blank.clone(),
                })?;
            for item in &mut prompt.items {
                match item {
                    SystemPromptItem::Section(s) if view.blanks.contains(&s.id) => {
                        s.content.clone_from(&text);
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Put section `with`, of `content`, in the spot `blank` stands in. Whether the
    /// prompt has that spot.
    pub(crate) fn fill_spot(&mut self, blank: SectionId, with: SectionId, content: &str) -> bool {
        self.schema.system_prompt.fill_spot(blank, with, content)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{
        prefix_before_collection, prefix_before_section, PrefixItem, SelectionRule,
    };

    const LAYERS: &str = r#"
layers:
  - name: dialogue
    window: 4000
    summary:
      turns:
        max_tokens: 256
        user:
          system_prompt: compress
          user_prompt: compress
        assistant:
          system_prompt: compress
          user_prompt: compress
    score_formula: max
    budget:
      priority: 100
    groups:
      - id: convo
        selection:
          kind: conversation
          recent: 4
          historical_top_k: 4
"#;

    fn with_items(items: &str) -> Result<Builder, ConstructionError> {
        Builder::from_yaml(&format!("system_prompt:\n  items:\n{items}{LAYERS}"))
    }

    const FRAME: &str = "    - { kind: section, id: frame, content: frame }\n";
    const TAIL: &str = "    - { kind: section, id: tail, content: tail }\n";

    fn view(name: &str, more: &str) -> String {
        format!(
            "    - {{ kind: view, name: {name}, from: 'http://local/perceive', \
             blank: {name}.md, {more} }}\n"
        )
    }

    fn two_slots() -> Builder {
        let mut b = with_items(&format!(
            "{FRAME}{}{TAIL}{}",
            view("missions", "spots: 2, range: { tokens: 128 }"),
            view("now", "range: { tokens: 96 }"),
        ))
        .unwrap();
        b.read_blanks(|path| Some(format!("blank of {path}")))
            .unwrap();
        b
    }

    fn id(b: &Builder, name: &str) -> SectionId {
        b.id_for_system_section(name).unwrap()
    }

    /// **A slot is its spots, each an equal part of its range, holding the blank**,
    /// wherever the schema puts it; one spot when it says no number.
    #[test]
    fn a_slot_is_spots_of_one_size_that_hold_the_blank() {
        let b = two_slots();
        let shape: Vec<(&str, usize, usize)> = b
            .views()
            .iter()
            .map(|v| (v.name.as_str(), v.blanks.len(), v.spot_tokens))
            .collect();
        assert_eq!(shape, [("missions", 2, 64), ("now", 1, 96)]);
        assert!(b.views().iter().all(|v| !v.kept), "a slot is not kept");
        let kept = with_items(&view("handbook", "range: { tokens: 96 }, kept: true"));
        assert!(kept.unwrap().views()[0].kept, "unless it says so");
        let stands: Vec<(String, String, usize)> = b
            .schema()
            .system_prompt
            .all_sections()
            .map(|s| (s.name.clone(), s.content.clone(), s.min_tokens))
            .collect();
        let want = [
            ("frame", "frame", 0),
            ("blank/missions/0", "blank of missions.md", 64),
            ("blank/missions/1", "blank of missions.md", 64),
            ("tail", "tail", 0),
            ("blank/now/0", "blank of now.md", 96),
        ]
        .map(|(n, c, t)| (n.to_string(), c.to_string(), t));
        assert_eq!(stands, want);
    }

    /// **What could not hold what fills it is refused by name**: no spots, no range,
    /// a range its spots do not share out, a name twice, a field nobody reads.
    #[test]
    fn a_slot_that_holds_nothing_is_refused() {
        for more in [
            "spots: 0, range: { tokens: 128 }",
            "range: { tokens: 0 }",
            "spots: 3, range: { tokens: 128 }",
            "range: { tokens: 128, fill: top }",
            "range: { tokens: 128 }, pin: true",
            "spots: 1",
        ] {
            assert!(with_items(&view("now", more)).is_err(), "{more}");
        }
        let twice = view("now", "range: { tokens: 64 }").repeat(2);
        assert!(matches!(
            with_items(&twice),
            Err(ConstructionError::DuplicateSectionName(n)) if n == "now"
        ));
    }

    /// **A blank that cannot be read, or says nothing, is refused**: an empty spot is
    /// no section at all, and what fills it would have nowhere to stand.
    #[test]
    fn a_blank_that_cannot_be_read_is_refused() {
        let mut b = with_items(&view("now", "range: { tokens: 64 }")).unwrap();
        for read in [None, Some(" \n".to_string())] {
            assert!(matches!(
                b.read_blanks(|_| read.clone()),
                Err(ConstructionError::NoBlank { view, path }) if view == "now" && path == "now.md"
            ));
        }
    }

    /// **A filled spot stands where its blank stood**, whatever it holds, and nothing
    /// else of the prompt changes.
    #[test]
    fn a_filled_spot_stands_in_its_blanks_place() {
        let b = two_slots();
        let (blank, with) = (id(&b, "blank/missions/1"), SectionId::new(70_000));
        let mut filled = b.clone();
        assert!(filled.fill_spot(blank, with, "the second mission"));
        let before: Vec<SectionId> = b.schema().system_prompt.all_section_ids().collect();
        let after: Vec<SectionId> = filled.schema().system_prompt.all_section_ids().collect();
        let want: Vec<SectionId> = before
            .iter()
            .map(|&s| if s == blank { with } else { s })
            .collect();
        assert_eq!(after, want);
        let held = filled.section(with).unwrap();
        assert_eq!(
            (held.content.as_str(), held.min_tokens),
            ("the second mission", 64)
        );
        assert!(!filled.fill_spot(id(&b, "frame"), with, "not a spot"));
    }

    /// **What stands before a blank is the prompt and the blanks before it, each in its
    /// place**, and a recurrence runs past every blank.
    #[test]
    fn a_blank_stands_behind_the_blanks_before_it() {
        let b = two_slots();
        let prompt = &b.schema().system_prompt;
        let tokens = |_| 10;
        let (frame, tail) = (id(&b, "frame"), id(&b, "tail"));
        let missions = [id(&b, "blank/missions/0"), id(&b, "blank/missions/1")];
        let before = |s| prefix_before_section(&prompt.items, s, None, &[], tokens).unwrap();
        use PrefixItem::{Hole, Section};
        assert_eq!(before(missions[0]), [Section(frame)]);
        assert_eq!(
            before(missions[1]),
            [Section(frame), Section(missions[0]), Hole(54)]
        );
        let now = before(id(&b, "blank/now/0"));
        assert_eq!(
            now,
            [
                Section(frame),
                Section(missions[0]),
                Hole(54),
                Section(missions[1]),
                Hole(54),
                Section(tail),
            ]
        );
        assert_eq!(
            prompt.recurrent(now, tokens),
            [
                Section(frame),
                Hole(10),
                Hole(54),
                Hole(10),
                Hole(54),
                Section(tail)
            ]
        );
    }

    /// **A prompt with no view is read as it was**: its recurrence leaves out the
    /// members of its collections and nothing else.
    #[test]
    fn a_prompt_with_no_view_keeps_its_recurrence() {
        let mut b = with_items(&format!("{FRAME}{TAIL}")).unwrap();
        let tools = b
            .add_collection("tools", SelectionRule::AlwaysVisible, 0.0)
            .unwrap();
        let member = b
            .add_section_to_collection(tools, "t1", "one", 50.0)
            .unwrap();
        let mail = b
            .add_collection("mail", SelectionRule::AlwaysVisible, 0.0)
            .unwrap();
        b.read_blanks(|_| None).unwrap();
        assert!(b.views().is_empty());
        let prompt = &b.schema().system_prompt;
        let before = prefix_before_collection(&prompt.items, mail, None, |_| 0).unwrap();
        assert!(before.contains(&PrefixItem::Section(member)));
        let want = [id(&b, "frame"), id(&b, "tail")].map(PrefixItem::Section);
        assert_eq!(prompt.recurrent(before, |_| 10), want);
    }
}
