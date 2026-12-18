//! file_list tool.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use validator::Validate;

use super::locate::{folders_of, missing};
use super::{FileError, Paging};
use crate::{RegisteredTool, Replay, Tool, ToolContext};

/// Entries per page. A listing goes into the conversation verbatim, so an
/// unbounded one is a context hazard: `zend/src/` alone is 175 files ≈ 5.7k
/// tokens as JSON, larger than most whole turns. At ~30 tokens per entry this
/// keeps a page near 1.5k tokens, and the model pages when it needs more.
pub const LIST_PAGE_ENTRIES: usize = 50;

#[derive(Deserialize, JsonSchema, Validate)]
pub struct ListRequest {
    /// The repository to list inside. Required.
    #[validate(length(min = 1))]
    pub repo: String,
    /// Directory to list, relative to the repository, e.g. `src/util`.
    /// Required; `""` lists the repository's root. Must name a real directory
    /// (or the root); a file path does not resolve.
    pub path: String,
    /// Page of results to return, from 1 — 1 to start. When the response's
    /// `paging.next_page` is set, pass it here to read the following page.
    ///
    /// Required, as on every paged tool. Optional, a call for the next page
    /// that left it out was the first call again, word for word: measured, a
    /// listing turn asked for "page 2" of four directories that way, got the
    /// first page back each time, and never saw the rest.
    #[validate(range(min = 1))]
    #[schemars(range(min = 1))]
    pub page: u32,
}

#[derive(Serialize)]
pub struct FileEntry {
    /// Relative to the repository listed.
    pub path: String,
    /// Size from the directory entry's metadata — the only measure of a file a
    /// listing can give without opening it. There is deliberately no line count
    /// beside it: see [`zend_vfs::vfs::ListEntry`]. Omitted for a
    /// subdirectory entry — a directory has no size of its own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<usize>,
    /// `true` when this entry is a subdirectory. List it in turn to see what's
    /// inside — a listing is one level deep and never expands one for you.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub dir: bool,
    /// `true` when this session has written or edited the file, so the content
    /// differs from what is on disk in the workspace. Omitted when false, which
    /// is the common case — it would otherwise be a third of the payload.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub modified: bool,
}

#[derive(Serialize)]
pub struct ListResponse {
    /// The repository listed inside.
    pub repo: String,
    pub entries: Vec<FileEntry>,
    /// Which slice of this directory's entries this is, and how to get the rest.
    pub paging: Paging,
    /// Bytes held in the session layer — the 10 MiB budget's denominator.
    /// Workspace files are read on demand and cost nothing against it.
    pub total_bytes: usize,
}

pub struct FileList;

impl Tool for FileList {
    const NAME: &'static str = "file_list";
    const DESCRIPTION: &'static str =
        "List one directory's immediate contents, as visible to this session: \
         the repository on disk plus anything written or edited during the \
         session, which shadows the file of the same path on disk. `repo` is \
         required and names one repository; `path` is required too: `\"\"` lists \
         that repository's root, a directory path lists inside it. \
         A listing is one level deep — a subdirectory appears as its own \
         entry (`dir: true`), never expanded — so list it in turn to go \
         further. `path` must name a real directory; a file path does not \
         resolve. Ignored paths (per .gitignore and friends) never appear. \
         Results are paged from 1 and `page` is required — pass 1 to start; \
         the response's `paging` reports the total and, when more remain, a \
         `next_page` to pass back as `page`. Returns names \
         and byte sizes, not file contents or line counts; a file entry carries \
         `modified: true` when this session has changed it. Use file_read to \
         get a file's contents — read page 1 and its header reports the \
         file's length in pages, so there is no need to size a file before \
         reading it.";

    type Request = ListRequest;
    type Response = ListResponse;
    type Error = FileError;

    /// Lists a directory; writes nothing.
    fn replay(_req: &Self::Request) -> Replay {
        Replay::Safe
    }

    fn run(ctx: &ToolContext, req: ListRequest) -> Result<ListResponse, FileError> {
        let path = req.path.as_str();
        let total_bytes = ctx.files.total_bytes();
        let repo = req.repo;
        let store = ctx.files.repo(&repo)?;
        let all = match store.list_dir(path)? {
            Some(all) => all,
            None => {
                let folders = folders_of(&store.paths(""));
                return Err(FileError::NotFound(missing(&repo, path, &folders)));
            }
        };
        let paging = Paging::of(all.len(), req.page, LIST_PAGE_ENTRIES);
        let entries = all
            .into_iter()
            .skip(paging.skipped())
            .take(LIST_PAGE_ENTRIES)
            .map(|e| FileEntry {
                path: e.path,
                bytes: e.bytes,
                dir: e.dir,
                modified: e.modified,
            })
            .collect();
        Ok(ListResponse {
            repo,
            entries,
            paging,
            total_bytes,
        })
    }
}

pub const FILE_LIST: RegisteredTool = RegisteredTool::new::<FileList>();
