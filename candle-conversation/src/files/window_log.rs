//! Whole captures of the windows a conversation's knowledge base was chosen by
//! (`docs/conversation_experience.md` §4), kept on disk for the conversations
//! asked to keep them.
//!
//! A record's signature finds a window again. The later phases read more of it:
//! its keys and queries, which are on the slot when the window is taken and
//! nowhere after. Kept here, every way of choosing can be tried over a recorded
//! conversation without decoding it again. They are megabytes a window, so a
//! conversation keeps them only when it is told to.
//!
//! One file a window, `<name>.win` under the conversation's folder, `name` the
//! record's [`capture`](crate::projection::ExperienceRecord::capture).
//! Little-endian: `WIN2`, the token count, then each part as its length and its
//! items; a layer of index queries is its layer, then its values.

use std::collections::HashMap;
use std::fs;
use std::io::{Error, ErrorKind, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use crate::projection::TimelineId;
use crate::provenance::gallery_arena::LayerQueries;
use crate::provenance::three_phase::run::Captured;
use crate::provenance::ProbeRows;

const MAGIC: &[u8; 4] = b"WIN2";

/// The conversations that keep their windows, and where.
#[derive(Debug, Default)]
pub struct WindowLog {
    folders: Mutex<HashMap<TimelineId, PathBuf>>,
    named: AtomicU64,
}

impl WindowLog {
    /// Keep `timeline`'s windows under `folder`.
    pub fn keep(&self, timeline: TimelineId, folder: PathBuf) -> Result<()> {
        fs::create_dir_all(&folder)?;
        self.lock().insert(timeline, folder);
        Ok(())
    }

    /// Keep no more of `timeline`'s.
    pub fn stop(&self, timeline: TimelineId) {
        self.lock().remove(&timeline);
    }

    /// Whether `timeline`'s windows are kept.
    pub fn keeps(&self, timeline: TimelineId) -> bool {
        self.lock().contains_key(&timeline)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<TimelineId, PathBuf>> {
        self.folders.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keep `window` of `timeline`; its name, `None` for a conversation that
    /// keeps none. `at_ms` sets the names of one process's windows apart from
    /// another's.
    pub fn write(
        &self,
        timeline: TimelineId,
        window: &Captured,
        at_ms: u64,
    ) -> Result<Option<u64>> {
        let Some(folder) = self.lock().get(&timeline).cloned() else {
            return Ok(None);
        };
        let name = (at_ms << 12) | (self.named.fetch_add(1, Ordering::Relaxed) & 0xFFF);
        fs::write(path_of(&folder, name), encode(window))?;
        Ok(Some(name))
    }
}

/// Where window `name` is kept under `folder`.
pub fn path_of(folder: &Path, name: u64) -> PathBuf {
    folder.join(format!("{name}.win"))
}

fn put(out: &mut Vec<u8>, items: usize, bytes: impl Iterator<Item = u8>) {
    out.extend_from_slice(&(items as u32).to_le_bytes());
    out.extend(bytes);
}

fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    put(out, v.len(), v.iter().flat_map(|x| x.to_le_bytes()));
}

fn put_rows(out: &mut Vec<u8>, rows: &[ProbeRows]) {
    out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for r in rows {
        for (values, scales) in r.values.iter().zip(&r.scales) {
            put(out, values.len(), values.iter().map(|&v| v as u8));
            put_f32s(out, scales);
        }
    }
}

/// `window` as its file holds it.
pub fn encode(window: &Captured) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(window.n as u32).to_le_bytes());
    put(
        &mut out,
        window.tokens.len(),
        window.tokens.iter().flat_map(|t| t.to_le_bytes()),
    );
    put_rows(&mut out, &window.rows);
    put_rows(&mut out, &window.keys);
    out.extend_from_slice(&(window.queries.len() as u32).to_le_bytes());
    for q in &window.queries {
        out.extend_from_slice(&q.layer.to_le_bytes());
        put_f32s(&mut out, &q.values);
    }
    out
}

struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.0.len() < n {
            return Err(Error::new(ErrorKind::UnexpectedEof, "a window cut short"));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn words(&mut self) -> Result<Vec<[u8; 4]>> {
        let n = self.u32()? as usize;
        let bytes = self.take(n * 4)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| [b[0], b[1], b[2], b[3]])
            .collect())
    }

    fn f32s(&mut self) -> Result<Vec<f32>> {
        Ok(self.words()?.into_iter().map(f32::from_le_bytes).collect())
    }

    fn rows(&mut self) -> Result<Vec<ProbeRows>> {
        let n = self.u32()?;
        (0..n)
            .map(|_| {
                let mut row = ProbeRows {
                    values: Default::default(),
                    scales: Default::default(),
                };
                for (values, scales) in row.values.iter_mut().zip(&mut row.scales) {
                    let n = self.u32()? as usize;
                    *values = self.take(n)?.iter().map(|&v| v as i8).collect();
                    *scales = self.f32s()?;
                }
                Ok(row)
            })
            .collect()
    }
}

/// The window `bytes` holds, as [`encode`] wrote it.
pub fn decode(bytes: &[u8]) -> Result<Captured> {
    let mut b = Bytes(bytes);
    if b.take(4)? != MAGIC {
        return Err(Error::new(ErrorKind::InvalidData, "not a window"));
    }
    let n = b.u32()? as usize;
    let tokens = b.words()?.into_iter().map(u32::from_le_bytes).collect();
    let rows = b.rows()?;
    let keys = b.rows()?;
    let layers = b.u32()?;
    let queries = (0..layers)
        .map(|_| {
            Ok(LayerQueries {
                layer: b.u32()?,
                values: b.f32s()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Captured {
        rows,
        queries,
        keys,
        tokens,
        n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(v: i8) -> ProbeRows {
        ProbeRows {
            values: [vec![v, -v], vec![v], vec![]],
            scales: [vec![0.5], vec![f32::from(v)], vec![]],
        }
    }

    fn window() -> Captured {
        Captured {
            rows: vec![row(3), row(-7)],
            queries: vec![
                LayerQueries {
                    layer: 4,
                    values: vec![1.0, -2.5],
                },
                LayerQueries::default(),
            ],
            keys: vec![row(9)],
            tokens: vec![5, 70_000],
            n: 2,
        }
    }

    /// **A window reads back as it was kept**, and one cut short or of another
    /// kind is refused.
    #[test]
    fn a_window_reads_back_as_it_was_kept() {
        let bytes = encode(&window());
        assert_eq!(&bytes[..12], b"WIN2\x02\0\0\0\x02\0\0\0");
        let back = decode(&bytes).unwrap();
        assert_eq!(encode(&back), bytes);
        assert_eq!(back.rows, window().rows);
        assert_eq!(back.keys, window().keys);
        assert_eq!(back.queries, window().queries);
        assert_eq!((back.tokens, back.n), (vec![5, 70_000], 2));
        assert!(decode(&bytes[..bytes.len() - 1]).is_err());
        assert!(decode(b"TPD1\0\0\0\0").is_err());
    }

    /// **Only a conversation told to keeps its windows**, each under a name of
    /// its own, until it is told to stop.
    #[test]
    fn only_a_conversation_told_to_keeps_its_windows() {
        let dir = tempfile::tempdir().unwrap();
        let log = WindowLog::default();
        let (a, b) = (
            TimelineId::from_raw(1).unwrap(),
            TimelineId::from_raw(2).unwrap(),
        );
        log.keep(a, dir.path().join("a")).unwrap();
        assert_eq!(log.write(b, &window(), 9).unwrap(), None);
        let first = log.write(a, &window(), 9).unwrap().unwrap();
        let second = log.write(a, &window(), 9).unwrap().unwrap();
        assert_eq!((first, second), (9 << 12, (9 << 12) | 1));
        let kept = fs::read(path_of(&dir.path().join("a"), second)).unwrap();
        assert_eq!(kept, encode(&window()));
        log.stop(a);
        assert!(!log.keeps(a));
        assert_eq!(log.write(a, &window(), 9).unwrap(), None);
    }
}
