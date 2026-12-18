//! file_delete tool.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use validator::Validate;

use super::locate::{locate, Kind, Located, Reach};
use super::FileError;
use crate::{RegisteredTool, Replay, Tool, ToolContext};

#[derive(Deserialize, JsonSchema, Validate)]
pub struct DeleteRequest {
    /// The repository the file belongs to. Required.
    #[validate(length(min = 1))]
    pub repo: String,
    /// Path of the file to remove from this session's view, relative to the repository (e.g. `src/main.rs`). A project file is hidden, not erased from disk. Required.
    #[validate(length(min = 1))]
    pub path: String,
}

#[derive(Serialize)]
pub struct DeleteResponse {
    pub repo: String,
    pub path: String,
    pub deleted: bool,
}

pub struct FileDelete;

impl Tool for FileDelete {
    const NAME: &'static str = "file_delete";
    const DESCRIPTION: &'static str =
        "Remove a file from this session's view. Use for: removing a draft that's no longer \
         needed, cleaning up before exporting, getting rid of an uploaded file the user wants \
         gone, freeing space within the 10 MiB session budget. Triggered by \"delete the \
         file\", \"remove\", \"rm\", \"get rid of the file called\". Returns the repo, the \
         path and a deleted flag. A project file on disk is NOT erased — it is only hidden from this \
         session, and reappears in a new one. For removing files on remote systems use \
         remote_fs_session_delete.";

    type Request = DeleteRequest;
    type Response = DeleteResponse;
    type Error = FileError;

    /// The path is gone either way. A restart empties the overlay, so the
    /// re-issued delete re-tombstones the workspace copy exactly as the first
    /// one did rather than reaching anything the first one spared.
    fn replay(_req: &Self::Request) -> Replay {
        Replay::Safe
    }

    fn run(ctx: &ToolContext, req: DeleteRequest) -> Result<DeleteResponse, FileError> {
        let Located { store, path, .. } = locate(
            &ctx.files,
            &req.repo,
            &req.path,
            Kind::File,
            Reach::Named,
            FileError::NotFound,
        )?;
        if !store.delete(&path) {
            return Err(FileError::NotFound(path));
        }
        Ok(DeleteResponse {
            repo: req.repo,
            path,
            deleted: true,
        })
    }
}

pub const FILE_DELETE: RegisteredTool = RegisteredTool::new::<FileDelete>();
