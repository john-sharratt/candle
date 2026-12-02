//! The voice parasite's two vocabularies, for a call's transport: the
//! transcriber's word pieces into the person's text, and the character's
//! text into the front end's words, each its pieces, which force what it says
//! (`docs/npcd_discord_voice.md` §7.3).

use candle::Result;
use candle_transformers::models::kyutai_stt::KYUTAI_STT;
use candle_transformers::models::moshi::{Config, PERSONAPLEX};
use tokenizers::Tokenizer;

/// SentencePiece's word marker: a piece that starts with it starts a word.
const WORD_START: char = '\u{2581}';

/// Both vocabularies, converted from their pinned SentencePiece models.
pub struct VoiceTokens {
    heard: Tokenizer,
    front: Tokenizer,
    /// The front end's pad, which says nothing.
    pub front_pad: u32,
    /// The front end's end of padding, which opens a word and says nothing.
    pub front_epad: u32,
}

fn tokenizer(json: &str) -> Result<Tokenizer> {
    Tokenizer::from_bytes(json.as_bytes()).map_err(candle::Error::msg)
}

impl VoiceTokens {
    /// Both, fetched with their packs' tokenizers when this machine has none.
    pub fn load() -> Result<Self> {
        let front = Config::personaplex_7b();
        Ok(Self {
            heard: tokenizer(&KYUTAI_STT.tokenizer.json()?)?,
            front: tokenizer(&PERSONAPLEX.tokenizer.json()?)?,
            front_pad: front.text_pad,
            front_epad: front.text_epad,
        })
    }

    /// The person's text, from the transcriber's pieces.
    pub fn heard(&self, pieces: &[u32]) -> Result<String> {
        self.heard.decode(pieces, true).map_err(candle::Error::msg)
    }

    /// What the front end said, from its pieces, the pads left out.
    pub fn said(&self, pieces: &[u32]) -> Result<String> {
        let words: Vec<u32> = pieces
            .iter()
            .copied()
            .filter(|&p| p != self.front_pad && p != self.front_epad)
            .collect();
        self.front.decode(&words, true).map_err(candle::Error::msg)
    }

    /// The character's `text` as the front end's words, each its pieces.
    pub fn to_front(&self, text: &str) -> Result<Vec<Vec<u32>>> {
        let encoding = self.front.encode(text, false).map_err(candle::Error::msg)?;
        Ok(words(encoding.get_ids(), encoding.get_tokens()))
    }
}

/// `ids` grouped into words: a new word at each piece that starts with the
/// word marker.
fn words(ids: &[u32], pieces: &[String]) -> Vec<Vec<u32>> {
    let mut words: Vec<Vec<u32>> = Vec::new();
    for (&id, piece) in ids.iter().zip(pieces) {
        match words.last_mut() {
            Some(word) if !piece.starts_with(WORD_START) => word.push(id),
            _ => words.push(vec![id]),
        }
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Pieces group into words at the word marker**; a piece with none
    /// continues the word before it, and a first piece with none starts one.
    #[test]
    fn pieces_group_into_words_at_the_marker() {
        let pieces: Vec<String> = ["he", "\u{2581}I", "\u{2581}h", "ear", ".", "\u{2581}you"]
            .iter()
            .map(|p| p.to_string())
            .collect();
        assert_eq!(
            words(&[9, 1, 2, 3, 4, 5], &pieces),
            vec![vec![9], vec![1], vec![2, 3, 4], vec![5]]
        );
    }
}
