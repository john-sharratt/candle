//! What a character remembers of whoever stands in a spot.
//!
//! The world sends the names of those in it beside the text, and has no part in what
//! the character holds of them (`docs/perception_view.md` §4). What it does is written
//! under the spot, a line each, as far as the spot has room.

use crate::engine::prompt::Persona;

/// What heads the lines under a spot's text.
const HEADING: &str = "What you remember of them:";

/// What `persona` holds of `names`, in the order they are given: how it stands with
/// each, then what it believes that names them.
pub fn of(persona: &Persona<'_>, names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in names.iter().map(|n| n.trim()).filter(|n| !n.is_empty()) {
        // A relationship is rendered `Name: how it stands with them`.
        let stands = persona
            .relationships
            .iter()
            .filter(|r| r.split_once(':').is_some_and(|(who, _)| who.trim() == name))
            .cloned();
        let believes = persona
            .beliefs
            .iter()
            .filter(|b| names_it(b, name))
            .map(|b| match b.starts_with(name) {
                true => b.clone(),
                false => format!("{name}: {b}"),
            });
        for line in stands.chain(believes) {
            if !out.contains(&line) {
                out.push(line);
            }
        }
    }
    out
}

/// Whether `text` holds `name` as a word of its own.
fn names_it(text: &str, name: &str) -> bool {
    text.match_indices(name).any(|(at, _)| {
        let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
        !word(text[..at].chars().next_back()) && !word(text[at + name.len()..].chars().next())
    })
}

/// `text` with `lines` under it, as many from the front as `fits` takes.
pub fn under(text: &str, lines: &[String], fits: impl Fn(&str) -> bool) -> String {
    let with = |n: usize| {
        let lines: String = lines[..n].iter().map(|l| format!("\n- {l}")).collect();
        format!("{}\n\n{HEADING}{lines}", text.trim_end())
    };
    (1..=lines.len())
        .rev()
        .map(with)
        .find(|t| fits(t))
        .unwrap_or_else(|| text.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::runtime::OwnedPersona;

    fn persona() -> OwnedPersona {
        OwnedPersona {
            relationships: vec![
                "Kestrel: you do not trust them at all. Raided you on Tuesday".into(),
                "Sable: you like them well enough".into(),
            ],
            beliefs: vec![
                "Kestrel sleeps by day".into(),
                "The gate was left open for Kestrel".into(),
                "Kestrels nest in the tower".into(),
            ],
            ..OwnedPersona::default()
        }
    }

    fn names(of: &[&str]) -> Vec<String> {
        of.iter().map(|n| n.to_string()).collect()
    }

    /// **What it holds of those it is told of, and of nobody else**: a name within
    /// another word is not theirs.
    #[test]
    fn it_remembers_those_who_are_there() {
        let p = persona();
        assert_eq!(
            of(&p.as_persona(), &names(&["Kestrel", "Nobody"])),
            [
                "Kestrel: you do not trust them at all. Raided you on Tuesday",
                "Kestrel sleeps by day",
                "Kestrel: The gate was left open for Kestrel",
            ]
        );
        assert!(of(&p.as_persona(), &[]).is_empty());
    }

    /// **It never costs the character what the world says**: lines are left out from
    /// the last until the spot holds the rest, and the text alone when it holds none.
    #[test]
    fn the_lines_take_the_room_there_is() {
        let lines = names(&["A: one", "B: two"]);
        let whole = "near: A, B\n\nWhat you remember of them:\n- A: one\n- B: two";
        assert_eq!(under("near: A, B\n", &lines, |_| true), whole);
        let one = under("near: A, B\n", &lines, |t| t.len() < whole.len());
        assert_eq!(one, "near: A, B\n\nWhat you remember of them:\n- A: one");
        assert_eq!(under("near: A, B\n", &lines, |_| false), "near: A, B\n");
        assert_eq!(under("t", &[], |_| true), "t");
    }
}
