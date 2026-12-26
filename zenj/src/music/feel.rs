//! What a track feels like, section by section: how hard each hits, and the
//! genre it is of. The house's lights ([`crate::lights::feed`]) and the
//! screens' scenes ([`crate::visual::moment`]) both read it here, so the two
//! say the same of the same bar.

use effector_bridge::show::library::Genre;

use super::{Phrase, Profile};

/// The genre a track's tags or crate name, the first a genre is read from.
pub fn genre(p: &Profile) -> Option<&str> {
    p.tags
        .iter()
        .chain(p.crate_name.iter())
        .map(String::as_str)
        .find(|t| Genre::parse(t).is_some())
}

/// How hard `phrase` of `p` hits, `0..=1`: half what its kind says of it and
/// half how loud its beats are against the track's loudest, or its kind alone
/// where rekordbox's waveform was not read; and the more, the more energy the
/// whole track has.
pub fn strength(p: &Profile, phrase: &Phrase) -> f32 {
    let kind = phrase.kind.weight();
    let heard = p.sound.strength(phrase.start, phrase.end);
    let energy = p.energy.clamp(0.0, 1.0);
    heard.map_or(kind, |h| (kind + h) / 2.0) * (0.5 + 0.5 * energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    /// **A track is of the first genre its tags name, then its crate's**; and
    /// one with no waveform read hits as its phrases' kinds do.
    #[test]
    fn a_track_is_of_the_genre_it_is_tagged() {
        let mut p = club("a", 128.0, "8A", 1.0);
        p.tags = vec!["singalong".into()];
        assert_eq!(genre(&p), None);
        p.crate_name = Some("Peak Trance".into());
        assert_eq!(genre(&p), Some("Peak Trance"));
        p.tags.push("Tech House".into());
        assert_eq!(genre(&p), Some("Tech House"));
        assert_eq!(strength(&p, &p.phrases[2]), 1.0, "the chorus");
        p.energy = 0.0;
        assert_eq!(strength(&p, &p.phrases[2]), 0.5);
    }
}
