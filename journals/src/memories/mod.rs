//! Memories (`docs/memories.md`): what the household's assistants know of the
//! people they talk to and what those people are about, one markdown file a
//! memory under `memories/<category>/`, beside the journals and no journal's.
//!
//! | Module | |
//! |---|---|
//! | [`category`] | the fixed categories, and a memory's address in them |
//! | [`file`] | one memory file: frontmatter, numbered facts, prose — read and written exactly |
//! | [`sensitivity`] | who may be told a memory or a conversation: public, general, confidential |
//! | [`shelf`] | what the memory tools do: the index, a memory, a search, the files a change writes |

pub mod category;
pub mod file;
pub mod sensitivity;
pub mod shelf;

pub use category::{Address, Category, DIR};
pub use file::{Block, MemoryFile, INFERRED, STATED};
pub use sensitivity::Sensitivity;
pub use shelf::{is_memory_file, Shelf};
