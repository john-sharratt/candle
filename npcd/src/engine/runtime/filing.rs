//! What a character does with the files of its world's workspace
//! (`docs/world_workspace.md` §6.1).

use super::*;
use crate::engine::workspace::calls::Failed;
use crate::engine::workspace::file_told::Piece;
use crate::engine::workspace::{file_told, Workspace};

/// The most lines one reading gives.
const MOST_LINES: u64 = 200;

impl Runtime {
    /// Make `act`, one of a workspace's file tools, and say what came of it.
    pub(super) async fn file_act(
        &self,
        npc: u64,
        ws: &Workspace,
        act: &Act,
    ) -> Result<String, Failed> {
        let given = |k: &str| act.args.get(k).and_then(Value::as_str);
        let said = |k: &str| given(k).unwrap_or("").trim();
        let path = said("path");
        match act.tool {
            "file_list" => {
                let entries = ws.files_in(path).await?;
                Ok(file_told::listed(path, &entries))
            }
            "file_grep" => {
                // As it was written: a space may be what is looked for.
                let pattern = given("pattern").unwrap_or("");
                let lines = ws.grep_files(pattern, said("prefix")).await?;
                Ok(file_told::found(pattern, &lines))
            }
            "file_search" => {
                let files = ws.search_files(said("query"), said("prefix")).await?;
                Ok(file_told::about_it(said("query"), &files))
            }
            "file_read" => {
                let (from, lines) = span(said("lines"))?;
                let read = ws.read_file(path, from, lines).await?;
                self.saw_version(npc, path, Some(&read.version));
                let piece = match Piece::of(path, from, &read) {
                    Ok(piece) => piece,
                    Err(none) => return Ok(none),
                };
                let minds = self.minds.read().unwrap().clone();
                Ok(match minds.is_some_and(|minds| minds.stands(npc, &piece)) {
                    true => piece.stands(),
                    false => piece.told(),
                })
            }
            "file_write" => {
                let content = given("content").unwrap_or("");
                let after = self
                    .workspaces
                    .with(npc, |held| held.versions.get(path).cloned());
                let saved = ws.write_file(path, content, after.as_deref()).await?;
                self.file_changed(npc, path, Some(&saved.version));
                Ok(file_told::saved(path, &saved))
            }
            "file_edit" => {
                let (old, text) = (given("old").unwrap_or(""), given("text").unwrap_or(""));
                if old.is_empty() {
                    let why = "Nothing was changed: say in `old` which words are to change.";
                    return Err(Failed::Refused(why.into()));
                }
                let all = act.is_true("all");
                let saved = ws.edit_file(path, old, text, all).await?;
                self.file_changed(npc, path, Some(&saved.version));
                Ok(file_told::saved(path, &saved))
            }
            _ => {
                ws.delete_file(path).await?;
                self.file_changed(npc, path, None);
                Ok(format!("{path} is gone."))
            }
        }
    }

    /// `npc` has changed the file at `path`, which is `version` now or gone. What broke
    /// before may be mended by it.
    fn file_changed(&self, npc: u64, path: &str, version: Option<&str>) {
        self.saw_version(npc, path, version);
        self.workspaces.with(npc, |held| held.wakes.mended());
    }

    /// `npc` has seen `version` of the file at `path`, or that it is there no more.
    fn saw_version(&self, npc: u64, path: &str, version: Option<&str>) {
        self.workspaces.with(npc, |held| match version {
            Some(version) => {
                held.versions.insert(path.to_string(), version.to_string());
            }
            None => {
                held.versions.remove(path);
            }
        });
    }
}

/// The first line and how many, of `84`, `120-180`, or nothing for the top.
fn span(lines: &str) -> Result<(u64, u64), Failed> {
    if lines.is_empty() {
        return Ok((1, MOST_LINES));
    }
    let (from, to) = lines.split_once('-').unwrap_or((lines, lines));
    match (from.trim().parse::<u64>(), to.trim().parse::<u64>()) {
        (Ok(from), Ok(to)) if from >= 1 && to >= from => {
            Ok((from, (to - from).saturating_add(1).min(MOST_LINES)))
        }
        _ => Err(Failed::Refused(format!(
            "Nothing was read: `{lines}` is no line and no range of them. Write `84`, or `120-180`."
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_span_is_a_line_or_a_range() {
        assert_eq!(span("").unwrap(), (1, 200));
        assert_eq!(span("84").unwrap(), (84, 1));
        assert_eq!(span("120-180").unwrap(), (120, 61));
        assert_eq!(span("1-9000").unwrap(), (1, 200));
        for wrong in ["0", "9-3", "all", "3-"] {
            assert!(span(wrong).is_err(), "{wrong}");
        }
    }
}
