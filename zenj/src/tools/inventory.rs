//! `zenj_inventory`: what rekordbox's browser holds, as the MIDI hands have
//! read it (`rekordbox::scenario::inventory`) — each source's playlists with
//! their rows' count, or the rows a query finds, each with the target that
//! loads it (`zenj_load`). Read from memory, inside the 30 ms rule.

use std::fmt::Write as _;

use serde_json::{json, Value};

use super::{Answer, Dj, Tool};
use crate::deck::tree::same_name;
use crate::rekordbox::scenario::inventory::Inventory;

/// The most rows a query answers with.
const FOUND: usize = 20;

pub struct InventoryTool;

impl Tool for InventoryTool {
    const NAME: &'static str = "zenj_inventory";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "What rekordbox's browser on BlackWorld holds, as ZenJ last read it: with no query, each source's playlists with how many rows each was read with (– for one not read yet); with a query, the rows whose artist and title hold its words, each with the target that loads it — Source/playlist/title — for zenj_load. zenj_survey reads every playlist afresh.",
            "annotations": {"readOnlyHint": true},
            "inputSchema": {"type": "object", "properties": {
                "query": {"type": "string", "description": "Words of an artist or title."}
            }},
        })
    }
}

/// Each source's playlists, a line each source: each playlist with its
/// rows' count as read, or – when it was not.
pub fn summary(inv: &Inventory) -> String {
    if inv.playlists.is_empty() {
        return "nothing read yet: zenj_survey reads a source's playlists".into();
    }
    let mut s = String::new();
    for (source, names) in &inv.playlists {
        let lists = inv.lists.get(source);
        let counted: Vec<String> = names
            .iter()
            .map(|n| {
                let read = lists
                    .and_then(|l| l.iter().find(|(k, _)| same_name(k, n)))
                    .map_or("–".to_string(), |(_, l)| l.rows.len().to_string());
                format!("{n} ({read})")
            })
            .collect();
        let _ = writeln!(
            s,
            "{source}, {} playlists: {}",
            names.len(),
            counted.join(", ")
        );
    }
    s.trim_end().into()
}

/// The rows `query` finds, a line each with its target.
pub fn found(inv: &Inventory, query: &str) -> String {
    let all = inv.find(query);
    if all.is_empty() {
        return format!("no row read holds \"{query}\"");
    }
    let mut s: Vec<String> = all
        .iter()
        .take(FOUND)
        .map(|f| format!("{} — {} — {}", f.target, f.row.artist, f.row.title))
        .collect();
    if all.len() > FOUND {
        s.push(format!("and {} more", all.len() - FOUND));
    }
    s.join("\n")
}

pub fn call(dj: &Dj, args: &Value) -> Answer {
    let inv = dj.inventory.lock().unwrap_or_else(|e| e.into_inner());
    match args.get("query").and_then(Value::as_str).map(str::trim) {
        Some(q) if !q.is_empty() => Answer::ok(found(&inv, q)),
        _ => Answer::ok(summary(&inv)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::tree::{Item, Openness};
    use crate::next::Source;
    use crate::rekordbox::scenario::fake_keys::row;
    use crate::tools::fixture::dj;

    /// **The inventory is told by source, each playlist with its rows'
    /// count, and searched by words**, each row with its target.
    #[test]
    fn the_inventory_is_told_and_searched() {
        let (dj, _) = dj();
        assert_eq!(
            call(&dj, &json!({})).text,
            "nothing read yet: zenj_survey reads a source's playlists"
        );
        {
            let mut inv = dj.inventory.lock().unwrap();
            let leaf = |n: &str| Item {
                at: 0,
                vtable: 0,
                name: n.into(),
                y: 0,
                height: 15,
                total: 15,
                uid: 0,
                flags: 2,
                openness: Openness::Default,
                children: vec![],
            };
            let tree = Item {
                name: "Spotify".into(),
                openness: Openness::Open,
                children: vec![leaf("NYE 2027"), leaf("ZenJ Peak")],
                ..leaf("Spotify")
            };
            inv.saw_tree(Source::Spotify, &tree);
            inv.read(
                Source::Spotify,
                "NYE 2027",
                vec![
                    row("Love Without Tragedy", "Rihanna"),
                    row("The Pact", "Anyma"),
                ],
                1,
            );
        }
        assert_eq!(
            call(&dj, &json!({})).text,
            "Spotify, 2 playlists: NYE 2027 (2), ZenJ Peak (–)"
        );
        assert_eq!(
            call(&dj, &json!({"query": "rihanna"})).text,
            "Spotify/NYE 2027/Love Without Tragedy — Rihanna — Love Without Tragedy"
        );
        assert_eq!(
            call(&dj, &json!({"query": "coldplay"})).text,
            "no row read holds \"coldplay\""
        );
    }
}
