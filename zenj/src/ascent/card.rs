//! A track's card as the knowledge base holds it (`zenj/kb/nye/cards/`):
//! the facts the question says of it read back from the card's own lines —
//! its tempo, its key, its energy and voice, and how many published NYE sets
//! played it. The card is what Zen reads too, so ZenJ and Zen see one track.

use serde::Deserialize;

use crate::music::Camelot;

/// A track's voice, as its card says it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Voice {
    Vocal,
    Instrumental,
    /// The card says neither.
    #[serde(skip)]
    Unknown,
}

/// What a card says of its track.
#[derive(Debug, Clone, PartialEq)]
pub struct Facts {
    pub bpm: Option<f32>,
    pub key: Option<Camelot>,
    pub energy: Option<f32>,
    pub voice: Voice,
    /// How many published NYE sets played it: the anthem measure.
    pub sets: u32,
}

/// The facts of the card `text`.
pub fn facts(text: &str) -> Facts {
    let mut f = Facts {
        bpm: None,
        key: None,
        energy: None,
        voice: Voice::Unknown,
        sets: 0,
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Tempo ") {
            f.bpm = rest.split(" BPM").next().and_then(|n| n.parse().ok());
            f.key = rest
                .split_once("Key ")
                .and_then(|(_, k)| k.split([' ', ';', '.']).next())
                .and_then(Camelot::parse);
        } else if let Some(rest) = line.strip_prefix("Played in ") {
            f.sets = rest
                .split(' ')
                .next()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0);
        } else if line.ends_with('.') && is_sound(line) {
            for item in line.trim_end_matches('.').split("; ") {
                let item = item.to_lowercase();
                if let Some(e) = item.strip_prefix("energy ") {
                    f.energy = e.parse().ok();
                } else if item.starts_with("a vocal") {
                    f.voice = Voice::Vocal;
                } else if item == "instrumental" {
                    f.voice = Voice::Instrumental;
                }
            }
        }
    }
    f
}

/// Whether `line` is the card's sound line: its energy, role and voice.
pub(super) fn is_sound(line: &str) -> bool {
    let l = line.to_lowercase();
    l.starts_with("energy ")
        || l.starts_with("a vocal")
        || l.starts_with("instrumental")
        || l.contains("; a vocal")
        || l.contains("; instrumental")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A card's facts are read off its lines**: tempo, key, energy and
    /// voice, and the sets that played it.
    #[test]
    fn a_cards_facts_are_read_off_its_lines() {
        let shivers = "# Armin van Buuren – Shivers\n\n\
            NYE Ascent rank #249 of 307, trance / techno.\n\
            Tempo 135 BPM. Key 3B (C# major); mixes cleanly with 3B, 2B, 4B, 3A.\n\
            Energy 0.80; lifts the room; a vocal (female, verses+hook); a sing-along.\n\
            Set position: peak, closer.\n\
            Fit for an NYE party: 0.7 of 1.\n\
            Played in 1 published NYE set, the anthem measure: 2016-12-31 - Binary Finary @ Wax Format NYE, The Warehouse, Leeds, UK.\n";
        assert_eq!(
            facts(shivers),
            Facts {
                bpm: Some(135.0),
                key: Camelot::parse("3B"),
                energy: Some(0.8),
                voice: Voice::Vocal,
                sets: 1,
            }
        );
        let brute = "# Ferry Corsten, Armin van Buuren – Brute\n\n\
            Tempo 136 BPM. Key 10A; mixes cleanly with 10A, 9A, 11A, 10B.\n\
            Energy 0.85; peak; instrumental.\n\
            Played in 12 published NYE sets, the anthem measure: a; b; c; ….\n";
        assert_eq!(
            facts(brute),
            Facts {
                bpm: Some(136.0),
                key: Camelot::parse("10A"),
                energy: Some(0.85),
                voice: Voice::Instrumental,
                sets: 12,
            }
        );
        let bare = "# Kelly – Home Alone\n\n\
            NYE Ascent rank #13 of 307, r&b / soul.\n\
            Tempo unknown. Key unknown.\n\
            Played in 2 published NYE sets, the anthem measure: a; b.\n\
            No research on file: only its rank and stage are known.\n";
        assert_eq!(
            facts(bare),
            Facts {
                bpm: None,
                key: None,
                energy: None,
                voice: Voice::Unknown,
                sets: 2,
            }
        );
    }
}
