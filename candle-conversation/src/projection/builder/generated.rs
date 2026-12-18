//! A section of the system prompt whose text its host writes at startup
//! (`docs/placed_section_layout.md` §3.1c): declared in the schema with no
//! content, a slot of its own (`min_tokens`) and nothing else, and given its
//! text from what the host knows only once it is running — the workspace's
//! repositories and their main files, say. Sealed by its content as every
//! section is, it is prefilled again only when its text changes, and its slot
//! keeps everything after it where it stands while the text fits.

use super::*;

impl Builder {
    /// Set the text of the top-level section `name` to `text`. Refused when
    /// the schema has no such section, or names a template by it.
    pub fn set_section_text(&mut self, name: &str, text: &str) -> Result<(), ConstructionError> {
        let section = self
            .schema
            .system_prompt
            .items
            .iter_mut()
            .find_map(|item| match item {
                SystemPromptItem::Section(s) if s.name == name && !s.is_template => Some(s),
                _ => None,
            })
            .ok_or_else(|| ConstructionError::UnknownSection(name.to_string()))?;
        section.content = text.to_string();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const YAML: &str = r#"
system_prompt:
  sections:
    - id: alpha
      content: "alpha"
    - id: beta
      content: ""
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

    /// **A section's text is set by its name**, and a name the schema does not
    /// declare is refused.
    #[test]
    fn a_sections_text_is_set_by_its_name() {
        let mut b = Builder::from_yaml(YAML).unwrap();
        b.set_section_text("beta", "the workspace holds `candle`")
            .unwrap();
        let beta = b.id_for_system_section("beta").unwrap();
        let content = b
            .schema()
            .system_prompt
            .items
            .iter()
            .find_map(|item| match item {
                SystemPromptItem::Section(s) if s.id == beta => Some(s.content.clone()),
                _ => None,
            });
        assert_eq!(content.as_deref(), Some("the workspace holds `candle`"));
        assert!(matches!(
            b.set_section_text("delta", "x"),
            Err(ConstructionError::UnknownSection(name)) if name == "delta"
        ));
    }
}
