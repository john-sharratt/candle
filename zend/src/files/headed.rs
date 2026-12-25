//! The header each section of a file is sealed under
//! (`docs/section_scaffold.md` §3): where it stands, what Zen wrote of it or,
//! for a short one, what its file opens on, and the names it defines.

use candle_conversation::files::names::chunk_name;
use candle_conversation::files::{Chunk, FileRecord, FileUnit, SectionHeader};
use candle_conversation::Sequence;

use super::ingest::FileSource;
use super::section_header::{about, named_header};
use super::section_summary::{Length, Summariser};

/// One section's header: its text, and what its record keeps of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Headed {
    pub text: String,
    pub header: SectionHeader,
}

/// What `prior`, a record of the same version of the file, keeps of the
/// summary of the section holding `chunk`'s lines.
fn kept(prior: Option<&FileRecord>, chunk: &Chunk) -> Option<String> {
    let prior = prior?;
    let at = prior.chunks.iter().position(|c| c.lines == chunk.lines)?;
    Some(prior.headers.as_ref()?.get(at)?.summary.clone())
}

/// The header of each of `chunks`, the sections of `source`; none for a
/// folder's listing. A summary `prior` keeps is taken from it, so a file sealed
/// again is sealed under the same header.
pub fn headers(
    base: &Sequence,
    source: &FileSource<'_>,
    chunks: &[Chunk],
    prior: Option<&FileRecord>,
    zen: &Summariser<'_>,
) -> anyhow::Result<Vec<Headed>> {
    if source.unit == FileUnit::Folder {
        return Ok(Vec::new());
    }
    let tokens = |text: &str| -> anyhow::Result<usize> {
        base.member_token_ids(text)
            .map(|ids| ids.len())
            .map_err(|e| anyhow::anyhow!("encoding a section of {}: {e}", source.path))
    };
    let total = chunks.last().map_or(0, |c| c.lines.last);
    let opening = chunks.first().and_then(|c| about(&c.text));
    chunks
        .iter()
        .map(|c| {
            let summary = match kept(prior, c) {
                Some(summary) => summary,
                None => match Length::of(tokens(&c.text)?) {
                    Some(length) => zen.summary(
                        &chunk_name(source.path, source.blob, c.lines),
                        source.path,
                        c.lines,
                        &c.text,
                        length,
                    )?,
                    None => String::new(),
                },
            };
            let says = match summary.is_empty() {
                true => opening.as_deref(),
                false => Some(summary.as_str()),
            };
            let text = named_header(source.path, c.lines, total, &c.text, says);
            Ok(Headed {
                header: SectionHeader {
                    tokens: tokens(&text)? as u32,
                    summary,
                },
                text,
            })
        })
        .collect()
}
