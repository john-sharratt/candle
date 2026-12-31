//! A mix written to disk as FLAC, which loses nothing of it: 16-bit stereo,
//! about half the size it would be plain. Every [`BLOCK`] frames are a piece
//! that plays by itself, and the head is written again as the mix grows
//! ([`Mix::keep`]), so a file whose writer was killed plays to its last second.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use flacenc::bitsink::ByteSink;
use flacenc::component::{BitRepr, Stream, StreamInfo};
use flacenc::config::Encoder;
use flacenc::encode_fixed_size_frame;
use flacenc::error::{Verified, Verify};
use flacenc::source::{Fill, FrameBuf};

use super::capture::Frame;

/// Frames to a piece.
const BLOCK: usize = 4096;
const CHANNELS: usize = 2;
const BITS: usize = 16;

pub struct Mix {
    pub file: PathBuf,
    pub rate: u32,
    out: BufWriter<File>,
    encoder: Verified<Encoder>,
    info: StreamInfo,
    block: FrameBuf,
    /// What is heard and not yet a whole piece, left and right in turn.
    heard: Vec<i32>,
    pieces: usize,
    /// The loudest sample yet.
    peak: i32,
    bytes: u64,
}

fn bad(e: impl std::fmt::Debug) -> io::Error {
    io::Error::other(format!("FLAC: {e:?}"))
}

/// A sample as 16 bits, one past full held at full.
pub(super) fn sample(x: f32) -> i32 {
    (x * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i32
}

impl Mix {
    /// A new mix at `file`, of music at `rate`; never over one there already.
    pub fn new(file: &Path, rate: u32) -> io::Result<Mix> {
        let info = StreamInfo::new(rate as usize, CHANNELS, BITS).map_err(bad)?;
        let encoder = Encoder::default().into_verified().map_err(|e| bad(e.1))?;
        let block = FrameBuf::with_size(CHANNELS, BLOCK).map_err(bad)?;
        let out = OpenOptions::new().write(true).create_new(true).open(file)?;
        let mut mix = Mix {
            file: file.to_path_buf(),
            rate,
            out: BufWriter::new(out),
            encoder,
            info,
            block,
            heard: Vec::with_capacity(BLOCK * CHANNELS),
            pieces: 0,
            peak: 0,
            bytes: 0,
        };
        mix.info.set_block_sizes(BLOCK, BLOCK).map_err(bad)?;
        let head = mix.head()?;
        mix.write(&head)?;
        mix.out.flush()?;
        Ok(mix)
    }

    /// The file's head: its mark, and what the mix is and how long.
    fn head(&self) -> io::Result<Vec<u8>> {
        let mut sink = ByteSink::new();
        let stream = Stream::with_stream_info(self.info.clone());
        stream.write(&mut sink).map_err(bad)?;
        Ok(sink.into_inner())
    }

    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.bytes += bytes.len() as u64;
        self.out.write_all(bytes)
    }

    pub fn push(&mut self, [left, right]: Frame) -> io::Result<()> {
        for x in [sample(left), sample(right)] {
            self.peak = self.peak.max(x.abs());
            self.heard.push(x);
        }
        match self.heard.len() == BLOCK * CHANNELS {
            true => self.piece(),
            false => Ok(()),
        }
    }

    fn piece(&mut self) -> io::Result<()> {
        self.block.fill_interleaved(&self.heard).map_err(bad)?;
        self.heard.clear();
        let piece = encode_fixed_size_frame(&self.encoder, &self.block, self.pieces, &self.info)
            .map_err(bad)?;
        self.pieces += 1;
        self.info.update_frame_info(&piece);
        let mut sink = ByteSink::new();
        piece.write(&mut sink).map_err(bad)?;
        self.write(&sink.into_inner())
    }

    /// All of it so far on the disk, and the head saying how long it is.
    pub fn keep(&mut self) -> io::Result<()> {
        let head = self.head()?;
        self.out.seek(SeekFrom::Start(0))?;
        self.out.write_all(&head)?;
        self.out.seek(SeekFrom::End(0))?;
        self.out.get_ref().sync_data()
    }

    /// The last piece made whole with silence, and the file closed.
    pub fn finish(mut self) -> io::Result<()> {
        if !self.heard.is_empty() {
            self.heard.resize(BLOCK * CHANNELS, 0);
            self.piece()?;
        }
        self.keep()
    }

    pub fn seconds(&self) -> u64 {
        (self.pieces * BLOCK) as u64 / u64::from(self.rate)
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Whether nothing at all has been heard on it.
    pub fn silent(&self) -> bool {
        self.peak == 0
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use claxon::FlacReader;

    use super::*;

    /// Left and right of a tone, `n` frames of it.
    fn tone(n: usize) -> Vec<Frame> {
        let at = |i: usize, hz: f32| (i as f32 * hz * std::f32::consts::TAU / 48_000.0).sin();
        (0..n)
            .map(|i| [at(i, 440.0) * 0.5, at(i, 97.0) * 0.9])
            .collect()
    }

    fn samples(file: &Path) -> (Option<u64>, Vec<i32>) {
        let mut r = FlacReader::open(file).unwrap();
        let info = r.streaminfo();
        assert_eq!(
            (info.sample_rate, info.channels, info.bits_per_sample),
            (48_000, 2, 16)
        );
        (info.samples, r.samples().map(Result::unwrap).collect())
    }

    fn plain(frames: &[Frame]) -> Vec<i32> {
        frames.iter().flatten().map(|&x| sample(x)).collect()
    }

    /// **What is played is what is read back**, to the sample, and the file is
    /// smaller than it plain.
    #[test]
    fn a_mix_reads_back_as_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("mix.flac");
        let mut mix = Mix::new(&file, 48_000).unwrap();
        assert!(mix.silent());
        let played = tone(3 * BLOCK + 100);
        for f in &played {
            mix.push(*f).unwrap();
        }
        assert!(!mix.silent());
        mix.finish().unwrap();
        let (total, got) = samples(&file);
        assert_eq!(total, Some(4 * BLOCK as u64));
        let mut want = plain(&played);
        want.resize(4 * BLOCK * 2, 0);
        assert!(got == want);
        let len = fs::metadata(&file).unwrap().len();
        assert!(len < want.len() as u64 * 2 * 3 / 4, "{len}");
    }

    /// **A mix whose writer was killed plays to where it was last kept**, and
    /// one there already is not written over.
    #[test]
    fn a_mix_cut_off_is_whole_so_far() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("mix.flac");
        let mut mix = Mix::new(&file, 48_000).unwrap();
        let played = tone(2 * BLOCK);
        for f in &played {
            mix.push(*f).unwrap();
        }
        mix.keep().unwrap();
        let (total, got) = samples(&file);
        assert_eq!(total, Some(2 * BLOCK as u64));
        assert!(got == plain(&played));
        assert!(Mix::new(&file, 48_000).is_err());
    }

    /// **A sample past full is held at full**, and does not wrap.
    #[test]
    fn full_is_full() {
        assert_eq!(
            [1.5, 1.0, -1.0, -1.5, 0.0].map(sample),
            [32_767, 32_767, -32_768, -32_768, 0]
        );
    }
}
