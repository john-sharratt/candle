//! The knowledge base: the files provenance places at the end of the system
//! prompt (`docs/provenance_system_collection.md` §3).
//!
//! - [`band`] — the band the knowledge base is built at ([`KNOWLEDGE_BAND`]);
//! - [`key`] — what names a file ([`FileKey`]) and a run of its lines
//!   ([`LineSpan`], [`ChunkKey`]);
//! - [`chunk`] — a section of a file: the lines it holds and its text;
//! - [`groups`] — the sections of a file that promote together;
//! - [`mandatory`] — the files every free knowledge base places whole;
//! - [`scope`] — a reserved range's placed sections in the order they
//!   entered, and the per-step decisions that change them;
//! - [`render`] — the notation, and the pieces the prompt seals it as;
//! - [`reader`] — which files a conversation may be shown, and whose experience
//!   it draws on;
//! - [`window_log`] — the whole windows a conversation was chosen by, for those
//!   told to keep them.

pub mod band;
pub mod chunk;
pub mod experience_table;
pub mod fill;
pub mod groups;
pub mod key;
pub mod lead;
pub mod mandatory;
pub mod names;
pub mod owner;
pub mod placed;
pub mod reader;
pub mod record;
pub mod render;
pub mod scope;
pub mod set;
pub mod stream_name;
pub mod window_log;

pub use band::KNOWLEDGE_BAND;
pub use chunk::Chunk;
pub use groups::{SectionGroups, SectionRun, GROUP_SHARE};
pub use key::{content_key, ChunkKey, FileKey, LineSpan, SectionKey};
pub use lead::{Lead, LEAD_HOLD_TOKENS};
pub use mandatory::{leaves_room, mandatory_records, MandatoryFiles};
pub use owner::files_owner;
pub use placed::PlacedFile;
pub use reader::FilesReader;
pub use record::{
    path_prefix, ChunkRecord, FileRecord, FileUnit, MemberRef, SectionHeader, FILES_PREFIX,
};
pub use render::{assemble_pieces, knowledge_text, RenderedFile};
pub use set::{FilesPin, FilesSet, SectionStanding, CHOSEN_TOP};
pub use stream_name::{is_member_stream_name, member_name, member_stream_name};
pub use window_log::WindowLog;
