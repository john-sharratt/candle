//! The selection probe's data (`docs/provenance_selection_v2.md` §9.10): for a
//! batch of questions, every pool section's lock, and for every section of each
//! question's shortlist its phase-2 attention summaries, and for those of the
//! files the cut keeps what phase 3 read of them, with what production placed —
//! so any formula of any phase can be evaluated offline.
//!
//! Little-endian. A dump starts `TPD1` and a version; a string is its byte
//! length (u32) then its UTF-8; a list is its length (u32) then its items; an
//! [`Attn`] is `n`, `lh`, `tokens` (u32 each), then its log-sum-exps
//! (`TEMPS.len() · lh · n` f32) and its maxima (`lh · n` f32); a
//! [`FileExact`] is its file (u32) and value (f32); a [`SectionRead`] is its
//! section, the blocks chosen and the blocks offered (u32 each). After the pool's sections
//! come the declared types' caps (a list of u32, `max_share × 1000` each) and
//! each file's type (a list of u32, an index into the caps or [`UNTYPED`]).

use std::io::{Error, ErrorKind, Result};

use super::attn::{Attn, TEMPS};
use super::exact::FileExact;
use super::index_reading::IndexReading;

const MAGIC: &[u8; 4] = b"TPD1";
const VERSION: u32 = 4;

/// A file of no declared type: unbounded.
pub const UNTYPED: u32 = u32::MAX;

/// One pool section: its file (an index into [`Dump::files`]) and tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolSection {
    pub file: u32,
    pub tokens: u32,
}

/// A section's attention summary: the section (an index into
/// [`Dump::sections`]) and what it gives the question.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionAttn {
    pub section: u32,
    pub attn: Attn,
}

/// What phase 3 read of a section (an index into [`Dump::sections`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionRead {
    pub section: u32,
    pub reading: IndexReading,
}

/// One question's data.
#[derive(Debug, Clone, PartialEq)]
pub struct QuestionDump {
    pub id: String,
    /// Its answer files, as the knowledge base names them.
    pub answers: Vec<String>,
    /// Its question tokens: its keys in phase 2.
    pub tokens: u32,
    /// Every pool section's lock, in pool order.
    pub locks: Vec<u32>,
    /// Phase 1's candidate files and their exact values, by file.
    pub exact: Vec<FileExact>,
    /// Phase 2: every section of its shortlisted files, its summaries over
    /// the question's keys.
    pub reverse: Vec<SectionAttn>,
    /// Phase 3: every section of the files the cut keeps, what the question's
    /// index queries chose of it. Empty for a question the model kept none of.
    pub index: Vec<SectionRead>,
    /// The files production placed, in placing order.
    pub placed: Vec<u32>,
}

/// A batch of questions against one pool.
#[derive(Debug, Clone, PartialEq)]
pub struct Dump {
    pub n_kv_head: u32,
    pub head_dim: u32,
    /// The pool's files, in index order.
    pub files: Vec<String>,
    pub sections: Vec<PoolSection>,
    /// Each declared type's most of the budget, `max_share × 1000`
    /// (`working_set::TypeShares`).
    pub types: Vec<u32>,
    /// Each file's type, an index into [`Self::types`], or [`UNTYPED`].
    pub file_types: Vec<u32>,
    pub questions: Vec<QuestionDump>,
}

impl Dump {
    /// File `f`'s type, `None` when it has none.
    pub fn type_of(&self, f: u32) -> Option<usize> {
        match self.file_types[f as usize] {
            UNTYPED => None,
            t => Some(t as usize),
        }
    }
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn put_attn(out: &mut Vec<u8>, a: &Attn) {
    put_u32(out, a.n as u32);
    put_u32(out, a.lh as u32);
    put_u32(out, a.tokens as u32);
    put_f32s(out, &a.lse);
    put_f32s(out, &a.max);
}

fn put_sections(out: &mut Vec<u8>, s: &[SectionAttn]) {
    put_u32(out, s.len() as u32);
    for x in s {
        put_u32(out, x.section);
        put_attn(out, &x.attn);
    }
}

fn put_u32s(out: &mut Vec<u8>, v: &[u32]) {
    put_u32(out, v.len() as u32);
    for &x in v {
        put_u32(out, x);
    }
}

impl Dump {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        put_u32(&mut out, VERSION);
        put_u32(&mut out, self.n_kv_head);
        put_u32(&mut out, self.head_dim);
        put_u32(&mut out, self.files.len() as u32);
        for f in &self.files {
            put_str(&mut out, f);
        }
        put_u32(&mut out, self.sections.len() as u32);
        for s in &self.sections {
            put_u32(&mut out, s.file);
            put_u32(&mut out, s.tokens);
        }
        put_u32s(&mut out, &self.types);
        put_u32s(&mut out, &self.file_types);
        put_u32(&mut out, self.questions.len() as u32);
        for q in &self.questions {
            put_str(&mut out, &q.id);
            put_u32(&mut out, q.answers.len() as u32);
            for a in &q.answers {
                put_str(&mut out, a);
            }
            put_u32(&mut out, q.tokens);
            put_u32s(&mut out, &q.locks);
            put_u32(&mut out, q.exact.len() as u32);
            for e in &q.exact {
                put_u32(&mut out, e.file);
                put_f32s(&mut out, &[e.value]);
            }
            put_sections(&mut out, &q.reverse);
            put_u32(&mut out, q.index.len() as u32);
            for s in &q.index {
                put_u32(&mut out, s.section);
                put_u32(&mut out, s.reading.hits);
                put_u32(&mut out, s.reading.offered);
            }
            put_u32s(&mut out, &q.placed);
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Dump> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != MAGIC {
            return Err(bad("not a selection-probe dump"));
        }
        let version = r.u32()?;
        if version != VERSION {
            return Err(bad(&format!("dump version {version}, not {VERSION}")));
        }
        let n_kv_head = r.u32()?;
        let head_dim = r.u32()?;
        let files: Vec<String> = (0..r.u32()?).map(|_| r.string()).collect::<Result<_>>()?;
        let sections = (0..r.u32()?)
            .map(|_| {
                Ok(PoolSection {
                    file: r.u32()?,
                    tokens: r.u32()?,
                })
            })
            .collect::<Result<_>>()?;
        let types = r.u32s()?;
        let file_types = r.u32s()?;
        if file_types.len() != files.len() {
            return Err(bad(&format!(
                "{} file types for {} files",
                file_types.len(),
                files.len()
            )));
        }
        if let Some(t) = file_types
            .iter()
            .find(|&&t| t != UNTYPED && t as usize >= types.len())
        {
            return Err(bad(&format!(
                "a file of type {t}, of {} declared",
                types.len()
            )));
        }
        let questions = (0..r.u32()?)
            .map(|_| {
                Ok(QuestionDump {
                    id: r.string()?,
                    answers: (0..r.u32()?).map(|_| r.string()).collect::<Result<_>>()?,
                    tokens: r.u32()?,
                    locks: r.u32s()?,
                    exact: (0..r.u32()?)
                        .map(|_| {
                            Ok(FileExact {
                                file: r.u32()?,
                                value: r.f32s(1)?[0],
                            })
                        })
                        .collect::<Result<_>>()?,
                    reverse: r.sections()?,
                    index: (0..r.u32()?)
                        .map(|_| {
                            Ok(SectionRead {
                                section: r.u32()?,
                                reading: IndexReading {
                                    hits: r.u32()?,
                                    offered: r.u32()?,
                                },
                            })
                        })
                        .collect::<Result<_>>()?,
                    placed: r.u32s()?,
                })
            })
            .collect::<Result<_>>()?;
        if r.at != bytes.len() {
            return Err(bad(&format!(
                "{} bytes past the dump's end",
                bytes.len() - r.at
            )));
        }
        Ok(Dump {
            n_kv_head,
            head_dim,
            files,
            sections,
            types,
            file_types,
            questions,
        })
    }
}

fn bad(m: &str) -> Error {
    Error::new(ErrorKind::InvalidData, m.to_string())
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| bad("the dump ends early"))?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| bad("a string is not UTF-8"))
    }

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        let b = self.take(n.checked_mul(4).ok_or_else(|| bad("a length overflows"))?)?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn u32s(&mut self) -> Result<Vec<u32>> {
        (0..self.u32()?).map(|_| self.u32()).collect()
    }

    fn attn(&mut self) -> Result<Attn> {
        let n = self.u32()? as usize;
        let lh = self.u32()? as usize;
        let tokens = self.u32()? as usize;
        let lse = self.f32s(TEMPS.len() * lh * n)?;
        let max = self.f32s(lh * n)?;
        Ok(Attn {
            n,
            lh,
            tokens,
            lse,
            max,
        })
    }

    fn sections(&mut self) -> Result<Vec<SectionAttn>> {
        (0..self.u32()?)
            .map(|_| {
                Ok(SectionAttn {
                    section: self.u32()?,
                    attn: self.attn()?,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One query token at one layer-head: lse 1, 2, 3, 4, 5, max 0.5, over 7
    /// keys.
    fn attn() -> Attn {
        Attn {
            n: 1,
            lh: 1,
            tokens: 7,
            lse: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            max: vec![0.5],
        }
    }

    fn dump() -> Dump {
        Dump {
            n_kv_head: 2,
            head_dim: 256,
            files: vec!["a".into()],
            sections: vec![PoolSection { file: 0, tokens: 7 }],
            types: vec![350],
            file_types: vec![0],
            questions: vec![QuestionDump {
                id: "q".into(),
                answers: vec!["a".into()],
                tokens: 1,
                locks: vec![9],
                exact: vec![FileExact {
                    file: 0,
                    value: 1.5,
                }],
                reverse: vec![SectionAttn {
                    section: 0,
                    attn: attn(),
                }],
                index: vec![SectionRead {
                    section: 0,
                    reading: IndexReading {
                        hits: 12,
                        offered: 34,
                    },
                }],
                placed: vec![0],
            }],
        }
    }

    /// **A dump is laid out byte for byte as the format says**, and reads
    /// back to itself.
    #[test]
    fn a_dump_is_laid_out_as_the_format_says() {
        let d = dump();
        let mut want: Vec<u8> = b"TPD1".to_vec();
        let u = |v: u32| v.to_le_bytes().to_vec();
        let f = |v: f32| v.to_le_bytes().to_vec();
        for part in [
            u(4),
            u(2),
            u(256),
            u(1),
            u(1),
            b"a".to_vec(),
            u(1),
            u(0),
            u(7),
            u(1),
            u(350),
            u(1),
            u(0),
            u(1),
            u(1),
            b"q".to_vec(),
            u(1),
            u(1),
            b"a".to_vec(),
            u(1),
            u(1),
            u(9),
            u(1),
            u(0),
            f(1.5),
            u(1),
            u(0),
            u(1),
            u(1),
            u(7),
            f(1.0),
            f(2.0),
            f(3.0),
            f(4.0),
            f(5.0),
            f(0.5),
            u(1),
            u(0),
            u(12),
            u(34),
            u(1),
            u(0),
        ] {
            want.extend(part);
        }
        assert_eq!(d.encode(), want);
        assert_eq!(Dump::decode(&want).unwrap(), d);
    }

    /// **A dump cut short, overlong, of another version or not a dump is
    /// refused.**
    #[test]
    fn a_damaged_dump_is_refused() {
        let bytes = dump().encode();
        assert!(Dump::decode(&bytes[..bytes.len() - 1]).is_err());
        let mut long = bytes.clone();
        long.push(0);
        assert!(Dump::decode(&long).is_err());
        let mut v1 = bytes.clone();
        v1[4] = 1;
        assert!(Dump::decode(&v1).is_err());
        assert!(Dump::decode(b"nope").is_err());
        let mut undeclared = dump();
        undeclared.file_types = vec![1];
        assert_eq!(
            Dump::decode(&undeclared.encode()).unwrap_err().to_string(),
            "a file of type 1, of 1 declared"
        );
        let mut short = dump();
        short.file_types = Vec::new();
        assert_eq!(
            Dump::decode(&short.encode()).unwrap_err().to_string(),
            "0 file types for 1 files"
        );
    }

    /// **A file's type is its index into the declared types**, none for
    /// [`UNTYPED`].
    #[test]
    fn a_files_type_is_its_index_or_none() {
        let mut d = dump();
        assert_eq!(d.type_of(0), Some(0));
        d.file_types = vec![UNTYPED];
        assert_eq!(d.type_of(0), None);
    }
}
