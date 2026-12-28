//! A stream's stored K/V chunk records read from the redo log without blocking
//! the log's owner. Durable records are read together on the caller's thread,
//! neighbours in one read. When any cannot be read that way, each is read as
//! [`Conversation::read_located`] reads a record: one still staged in RAM by the
//! owner, and one compaction moved where the substrate names it now. What
//! phase 3 of selection reads its keys through
//! (`docs/provenance_selection_v2.md` §9.11).

use super::*;
use crate::persistence::manifest::ChunkLoc;
use crate::persistence::record::ChunkPayload;
use crate::persistence::PersistenceError;

/// Where a chunk's record is, as a record location.
fn record_loc(c: &ChunkLoc) -> RecordLoc {
    RecordLoc {
        segment: c.segment,
        offset: c.offset,
        payload_len: c.payload_len,
        record_size: c.record_size,
    }
}

impl Conversation {
    /// The chunks of `stream_id` whose index falls in `chunks`, in index order,
    /// each with its token count. An error when the stream is unknown, when a
    /// chunk the range names is missing, or when a record cannot be read or
    /// decoded.
    pub fn read_stored_chunks(
        &self,
        stream_id: StreamId,
        chunks: Range<u64>,
    ) -> Result<Vec<(ChunkPayload, u64)>, ConversationError> {
        let locs: Vec<(u64, ChunkLoc)> = {
            let view = self.read();
            let stream = view.stream_of(stream_id).ok_or_else(|| {
                ConversationError::Model(candle::Error::Msg(format!(
                    "stored chunks: no stream {}",
                    stream_id.0
                )))
            })?;
            stream
                .chunks
                .range(chunks.clone())
                .map(|(&i, &c)| (i, c))
                .collect()
        };
        let want = chunks.end.saturating_sub(chunks.start);
        if (locs.len() as u64) != want {
            return Err(ConversationError::Model(candle::Error::Msg(format!(
                "stored chunks: stream {} holds {} of chunks {}..{}",
                stream_id.0,
                locs.len(),
                chunks.start,
                chunks.end
            ))));
        }
        let unreadable = |i: u64, e: PersistenceError| {
            ConversationError::Channel(format!(
                "chunk {i} of stream {} is indexed but unreadable: {e}",
                stream_id.0
            ))
        };
        if let Some(together) = self.read_chunks_together(stream_id, &locs) {
            return Ok(together);
        }
        locs.into_iter()
            .map(|(i, c)| {
                let bytes = self
                    .read_located(record_loc(&c), |old| {
                        let view = self.read();
                        view.stream_of(stream_id)?
                            .chunks
                            .get(&i)
                            .map(record_loc)
                            .filter(|now| *now != old)
                    })
                    .map_err(|e| unreadable(i, e))?;
                let payload = ChunkPayload::decode(&bytes).map_err(|e| unreadable(i, e))?;
                Ok((payload, c.token_count))
            })
            .collect()
    }

    /// The chunks at `locs`, in index order, their records read together: one
    /// open a segment and one read a run of neighbours
    /// ([`crate::persistence::sealed_reader::SealedReader::read_records`]).
    /// `None` when any is not durable yet, was moved, or does not read as the
    /// chunk it is named for: each is then read alone, which follows a record
    /// to where it is now and says what is wrong with one that is nowhere.
    fn read_chunks_together(
        &self,
        stream_id: StreamId,
        locs: &[(u64, ChunkLoc)],
    ) -> Option<Vec<(ChunkPayload, u64)>> {
        let at: Vec<RecordLoc> = locs.iter().map(|(_, c)| record_loc(c)).collect();
        let mut records = self.sealed.read_records(&at)?.ok()?;
        records.sort_unstable_by_key(|r| r.header.chunk_index);
        records
            .iter()
            .zip(locs)
            .map(|(r, (i, c))| {
                let named = r.header.stream_id == stream_id.0 && r.header.chunk_index == *i;
                let payload = named.then(|| ChunkPayload::decode(&r.payload).ok())??;
                Some((payload, c.token_count))
            })
            .collect()
    }
}
