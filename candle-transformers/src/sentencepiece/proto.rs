//! A SentencePiece `.model`: the `ModelProto` protobuf, read off the wire.
//!
//! Only the fields a `tokenizer.json` is built from are kept — the pieces with
//! their scores and kinds, and the trainer and normalizer settings that decide
//! how text is split before the pieces are matched. Every other field is
//! skipped by its wire type. An absent field takes its proto2 default, which is
//! how SentencePiece itself reads one: `add_dummy_prefix`,
//! `remove_extra_whitespaces`, `escape_whitespaces` and `split_by_whitespace`
//! default to true, and a piece with no kind is a normal one.
//!
//! The field numbers are `sentencepiece_model.proto`'s.

use candle::Result;

/// What a piece is to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceKind {
    Normal,
    /// The piece unmatched text maps to.
    Unknown,
    /// `<s>`, `</s>`, `<pad>`: never matched in text.
    Control,
    /// Matched in text as a whole, never split.
    UserDefined,
    Unused,
    /// `<0x00>` … `<0xFF>`: one byte of text no piece covers.
    Byte,
}

impl PieceKind {
    fn from_wire(v: u64) -> Result<Self> {
        Ok(match v {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            other => {
                candle::bail!("sentencepiece: piece type {other} is not one the format defines")
            }
        })
    }
}

/// One vocabulary entry; its id is its place in [`SpmModel::pieces`].
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    pub piece: String,
    pub score: f32,
    pub kind: PieceKind,
}

/// The parts of a `.model` a `tokenizer.json` is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct SpmModel {
    pub pieces: Vec<Piece>,
    /// `UNIGRAM` = 1, `BPE` = 2, `WORD` = 3, `CHAR` = 4.
    pub model_type: u64,
    pub split_by_whitespace: bool,
    pub split_digits: bool,
    pub treat_whitespace_as_suffix: bool,
    pub byte_fallback: bool,
    pub unk_id: u32,
    pub normalizer_name: String,
    /// The normalizer's character map; empty when the normalizer is the
    /// identity.
    pub precompiled_charsmap: Vec<u8>,
    pub add_dummy_prefix: bool,
    pub remove_extra_whitespaces: bool,
    pub escape_whitespaces: bool,
}

impl SpmModel {
    /// Read a `.model` file's bytes.
    pub fn read(bytes: &[u8]) -> Result<Self> {
        let mut model = SpmModel {
            pieces: Vec::new(),
            model_type: 1,
            split_by_whitespace: true,
            split_digits: false,
            treat_whitespace_as_suffix: false,
            byte_fallback: false,
            unk_id: 0,
            normalizer_name: String::new(),
            precompiled_charsmap: Vec::new(),
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
        };
        let mut r = Wire::new(bytes);
        while let Some((field, value)) = r.next_field()? {
            match (field, value) {
                (1, Value::Bytes(b)) => model.pieces.push(read_piece(b)?),
                (2, Value::Bytes(b)) => read_trainer(b, &mut model)?,
                (3, Value::Bytes(b)) => read_normalizer(b, &mut model)?,
                _ => {}
            }
        }
        Ok(model)
    }
}

fn read_piece(bytes: &[u8]) -> Result<Piece> {
    let mut piece = Piece {
        piece: String::new(),
        score: 0.0,
        kind: PieceKind::Normal,
    };
    let mut r = Wire::new(bytes);
    while let Some((field, value)) = r.next_field()? {
        match (field, value) {
            (1, Value::Bytes(b)) => piece.piece = utf8(b)?,
            (2, Value::Fixed32(v)) => piece.score = f32::from_bits(v),
            (3, Value::Varint(v)) => piece.kind = PieceKind::from_wire(v)?,
            _ => {}
        }
    }
    Ok(piece)
}

fn read_trainer(bytes: &[u8], model: &mut SpmModel) -> Result<()> {
    let mut r = Wire::new(bytes);
    while let Some((field, value)) = r.next_field()? {
        match (field, value) {
            (3, Value::Varint(v)) => model.model_type = v,
            (22, Value::Varint(v)) => model.split_by_whitespace = v != 0,
            (24, Value::Varint(v)) => model.treat_whitespace_as_suffix = v != 0,
            (25, Value::Varint(v)) => model.split_digits = v != 0,
            (35, Value::Varint(v)) => model.byte_fallback = v != 0,
            (40, Value::Varint(v)) => model.unk_id = v as u32,
            _ => {}
        }
    }
    Ok(())
}

fn read_normalizer(bytes: &[u8], model: &mut SpmModel) -> Result<()> {
    let mut r = Wire::new(bytes);
    while let Some((field, value)) = r.next_field()? {
        match (field, value) {
            (1, Value::Bytes(b)) => model.normalizer_name = utf8(b)?,
            (2, Value::Bytes(b)) => model.precompiled_charsmap = b.to_vec(),
            (3, Value::Varint(v)) => model.add_dummy_prefix = v != 0,
            (4, Value::Varint(v)) => model.remove_extra_whitespaces = v != 0,
            (5, Value::Varint(v)) => model.escape_whitespaces = v != 0,
            _ => {}
        }
    }
    Ok(())
}

fn utf8(b: &[u8]) -> Result<String> {
    String::from_utf8(b.to_vec())
        .map_err(|e| candle::Error::Msg(format!("sentencepiece: a string is not UTF-8: {e}")))
}

/// One field's value, by its wire type. No field the conversion reads is a
/// 64-bit fixed one, so that type is only skipped.
enum Value<'a> {
    Varint(u64),
    Fixed64,
    Bytes(&'a [u8]),
    Fixed32(u32),
}

/// A cursor over one message's wire bytes.
struct Wire<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Wire<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, at: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.buf.len());
        let Some(end) = end else {
            candle::bail!(
                "sentencepiece: a field runs {n} bytes from {} in a {}-byte message",
                self.at,
                self.buf.len()
            );
        };
        let out = &self.buf[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.take(1)?[0];
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        candle::bail!("sentencepiece: a varint runs past ten bytes")
    }

    /// The next field and its value, or `None` at the message's end.
    fn next_field(&mut self) -> Result<Option<(u64, Value<'a>)>> {
        if self.at == self.buf.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Value::Fixed64
            }
            2 => {
                let len = self.varint()? as usize;
                Value::Bytes(self.take(len)?)
            }
            5 => Value::Fixed32(u32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            other => candle::bail!("sentencepiece: wire type {other} is not one this reader takes"),
        };
        Ok(Some((key >> 3, value)))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A field's key: its number and wire type.
    pub fn key(field: u64, wire: u64, out: &mut Vec<u8>) {
        varint(field << 3 | wire, out);
    }

    pub fn varint(mut v: u64, out: &mut Vec<u8>) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    pub fn bytes_field(field: u64, b: &[u8], out: &mut Vec<u8>) {
        key(field, 2, out);
        varint(b.len() as u64, out);
        out.extend_from_slice(b);
    }

    pub fn varint_field(field: u64, v: u64, out: &mut Vec<u8>) {
        key(field, 0, out);
        varint(v, out);
    }

    /// A `SentencePiece` message.
    pub fn piece(text: &str, score: f32, kind: u64) -> Vec<u8> {
        let mut out = Vec::new();
        bytes_field(1, text.as_bytes(), &mut out);
        key(2, 5, &mut out);
        out.extend_from_slice(&score.to_le_bytes());
        varint_field(3, kind, &mut out);
        out
    }

    /// **A piece reads back as written**: the bytes of one `SentencePiece`
    /// message, every byte stated, into its text, score and kind.
    #[test]
    fn a_piece_reads_from_its_wire_bytes() {
        let bytes = [
            0x0a, 0x04, 0xe2, 0x96, 0x81, b'a', // 1: "▁a"
            0x15, 0x00, 0x00, 0x80, 0xbf, // 2: -1.0f32
            0x18, 0x01, // 3: NORMAL
        ];
        assert_eq!(bytes.as_slice(), piece("▁a", -1.0, 1).as_slice());
        let p = read_piece(&bytes).unwrap();
        assert_eq!(
            p,
            Piece {
                piece: "▁a".into(),
                score: -1.0,
                kind: PieceKind::Normal
            }
        );
    }

    /// **An absent setting takes its proto2 default**, and a set one is read:
    /// a model with no trainer or normalizer message reads SentencePiece's
    /// defaults; one that sets every field the conversion reads reads them all.
    #[test]
    fn settings_read_with_their_defaults() {
        let bare = SpmModel::read(&[]).unwrap();
        assert_eq!(bare.model_type, 1);
        assert!(bare.split_by_whitespace && bare.add_dummy_prefix);
        assert!(bare.remove_extra_whitespaces && bare.escape_whitespaces);
        assert!(!bare.split_digits && !bare.byte_fallback && !bare.treat_whitespace_as_suffix);
        assert_eq!(bare.unk_id, 0);

        let mut trainer = Vec::new();
        varint_field(3, 2, &mut trainer);
        varint_field(22, 0, &mut trainer);
        varint_field(24, 1, &mut trainer);
        varint_field(25, 1, &mut trainer);
        varint_field(35, 1, &mut trainer);
        varint_field(40, 7, &mut trainer);
        // A field the conversion does not read, of each wire type it skips.
        varint_field(4, 32000, &mut trainer);
        key(17, 1, &mut trainer);
        trainer.extend_from_slice(&[0u8; 8]);
        let mut normalizer = Vec::new();
        bytes_field(1, b"identity", &mut normalizer);
        bytes_field(2, &[1, 2, 3], &mut normalizer);
        varint_field(3, 0, &mut normalizer);
        varint_field(4, 0, &mut normalizer);
        varint_field(5, 0, &mut normalizer);
        let mut model = Vec::new();
        bytes_field(1, &piece("<unk>", 0.0, 2), &mut model);
        bytes_field(2, &trainer, &mut model);
        bytes_field(3, &normalizer, &mut model);

        let m = SpmModel::read(&model).unwrap();
        assert_eq!(m.pieces.len(), 1);
        assert_eq!(m.pieces[0].kind, PieceKind::Unknown);
        assert_eq!(m.model_type, 2);
        assert!(!m.split_by_whitespace && m.treat_whitespace_as_suffix);
        assert!(m.split_digits && m.byte_fallback);
        assert_eq!(m.unk_id, 7);
        assert_eq!(m.normalizer_name, "identity");
        assert_eq!(m.precompiled_charsmap, [1, 2, 3]);
        assert!(!m.add_dummy_prefix && !m.remove_extra_whitespaces && !m.escape_whitespaces);
    }

    /// A field that runs past its message, and a wire type the format does
    /// not use here, are refused rather than read short.
    #[test]
    fn a_truncated_or_grouped_message_is_refused() {
        assert!(SpmModel::read(&[0x0a, 0x05, b'a']).is_err());
        assert!(SpmModel::read(&[0x0b]).is_err());
    }
}
