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
    let written = |c: &Chunk, length: Length| {
        let name = chunk_name(source.path, source.blob, c.lines);
        zen.summary(&name, source.path, c.lines, &c.text, length)
    };
    headed(source.path, chunks, prior, tokens, written)
}

/// [`headers`] of the file at `path`, over what counts a text's `tokens` and
/// what a section's summary is `written` by. A section with no summary — one
/// too short to be given one, or one whose summary came back empty — says what
/// its file opens on.
fn headed(
    path: &str,
    chunks: &[Chunk],
    prior: Option<&FileRecord>,
    tokens: impl Fn(&str) -> anyhow::Result<usize>,
    written: impl Fn(&Chunk, Length) -> anyhow::Result<String>,
) -> anyhow::Result<Vec<Headed>> {
    let total = chunks.last().map_or(0, |c| c.lines.last);
    let opening = chunks.first().and_then(|c| about(&c.text));
    chunks
        .iter()
        .map(|c| {
            let summary = match kept(prior, c) {
                Some(summary) => summary,
                None => match Length::of(tokens(&c.text)?) {
                    Some(length) => written(c, length)?,
                    None => String::new(),
                },
            };
            let says = match summary.is_empty() {
                true => opening.as_deref(),
                false => Some(summary.as_str()),
            };
            let text = named_header(path, c.lines, total, &c.text, says);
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

#[cfg(test)]
mod tests {
    use candle_conversation::files::LineSpan;

    use super::*;

    /// Two sections of `r/a/cache.rs`, the first opening on the file's comment.
    fn sections() -> Vec<Chunk> {
        let first = "```rust file=r/a/cache.rs part=AAAA lines=1 scope=\"file header\"\n\
                     \u{20}+1 //! The cache of a slot. Its chunks are shared.\n```\n\
                     ```rust file=r/a/cache.rs part=BBBB lines=3 scope=\"struct Cache\"\n\
                     \u{20}+1 pub struct Cache;\n```\n\n";
        let second =
            "```rust file=r/a/cache.rs part=CCCC lines=5-9 scope=\"impl Cache<K, V> > fn len\"\n\
                      \u{20}+1 pub fn len(&self) -> usize {\n```\n\n";
        vec![
            Chunk {
                lines: LineSpan { first: 1, last: 4 },
                text: first.to_string(),
            },
            Chunk {
                lines: LineSpan { first: 5, last: 9 },
                text: second.to_string(),
            },
        ]
    }

    /// A count of `text`'s tokens that makes every section long enough to be
    /// summarised: its bytes and 256.
    fn bytes(text: &str) -> anyhow::Result<usize> {
        Ok(text.len() + 256)
    }

    /// **A section whose summary came back empty is sealed under the header a
    /// short section has**: what its file opens on and the names it defines,
    /// with an empty summary in its record.
    #[test]
    fn an_empty_summary_takes_the_short_sections_header() {
        let chunks = sections();
        let out = headed("r/a/cache.rs", &chunks, None, bytes, |_, _| {
            Ok(String::new())
        })
        .expect("a file with an empty summary is headed");
        let texts: Vec<&str> = out.iter().map(|h| h.text.as_str()).collect();
        assert_eq!(
            texts,
            [
                "## cache.rs, lines 1-4 of 9\nFile: r/a/cache.rs\n\
                 The cache of a slot\nDefines: Cache\n\n",
                "## cache.rs, lines 5-9 of 9\nFile: r/a/cache.rs\n\
                 The cache of a slot\nDefines: Cache::len\n\n",
            ]
        );
        let kept: Vec<&str> = out.iter().map(|h| h.header.summary.as_str()).collect();
        assert_eq!(kept, ["", ""]);
        assert_eq!(out[0].header.tokens as usize, texts[0].len() + 256);
    }

    /// **A written summary stands in its header and its record**, and a short
    /// section is asked for none.
    #[test]
    fn a_written_summary_stands_in_the_header() {
        let chunks = sections();
        let written = |c: &Chunk, length: Length| {
            assert_eq!(length, Length::Paragraph);
            Ok(format!("Lines from {}.", c.lines.first))
        };
        let out = headed("r/a/cache.rs", &chunks, None, bytes, written).expect("headed");
        assert_eq!(
            out[1].text,
            "## cache.rs, lines 5-9 of 9\nFile: r/a/cache.rs\n\
             Lines from 5.\nDefines: Cache::len\n\n"
        );
        assert_eq!(out[1].header.summary, "Lines from 5.");
        let short = headed(
            "r/a/cache.rs",
            &chunks,
            None,
            |_| Ok(8),
            |_, _| anyhow::bail!("a short section is not summarised"),
        )
        .expect("headed");
        assert_eq!(
            short[0].text,
            "## cache.rs, lines 1-4 of 9\nFile: r/a/cache.rs\n\
             The cache of a slot\nDefines: Cache\n\n"
        );
    }
}
