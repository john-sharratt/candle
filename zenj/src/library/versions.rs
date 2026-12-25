//! Which of a catalogue's tracks a song is mirrored as (§4.1): the same
//! recording, or a longer cut of the same mix, which gives a DJ more to mix
//! in and out over. A version is told by what its title says of it — the
//! words of a bracket or after ` - ` that holds a word of [`TELLS`] — so
//! another's remix, a live take and an instrumental are each another version,
//! and never taken for this one.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::matching::{normal, LENGTH_SLACK_MS};

/// The words that make a bracket, or what follows ` - `, say which version a
/// track is; without one it names a guest, or is part of the title.
const TELLS: [&str; 32] = [
    "remix",
    "mix",
    "mixed",
    "mixx",
    "edit",
    "version",
    "dub",
    "bootleg",
    "rework",
    "remode",
    "mashup",
    "treatment",
    "treat",
    "tribute",
    "instrumental",
    "acapella",
    "cappella",
    "karaoke",
    "live",
    "acoustic",
    "extended",
    "remaster",
    "remastered",
    "recorded",
    "cover",
    "slowed",
    "sped",
    "nightcore",
    "demo",
    "commentary",
    "reprise",
    "vip",
];
/// The words that say a track is made anew of another: such a one is told by
/// whose it is, and never by its length.
const REMADE: [&str; 6] = ["remix", "bootleg", "rework", "remode", "mashup", "dub"];
/// The words that name no version of their own: another cut of one mix
/// differs from it in these alone.
const PLAIN: [&str; 26] = [
    "original",
    "extended",
    "radio",
    "edit",
    "version",
    "mix",
    "mixed",
    "cut",
    "album",
    "single",
    "full",
    "long",
    "length",
    "main",
    "remaster",
    "remastered",
    "digital",
    "digitally",
    "stereo",
    "explicit",
    "the",
    "and",
    "s",
    "7",
    "12",
    "inch",
];
/// The words a longer cut goes by, `12"` among them.
const LONGER: [&str; 5] = ["extended", "original", "long", "full", "12"];
/// What no track is taken with, unless ours has it: another performance.
const OTHERS: [&str; 12] = [
    "karaoke",
    "tribute",
    "cover",
    "live",
    "acoustic",
    "demo",
    "instrumental",
    "acapella",
    "cappella",
    "slowed",
    "sped",
    "nightcore",
];
/// How much longer a cut is to be worth taking over the same recording, and
/// how long one may be: past it is a mix, or a side of a record.
const LONGER_BY_MS: u64 = 20_000;
const LONGEST_MS: u64 = 12 * 60_000;
/// How far from ours the length of the nearest cut may be when neither the
/// same recording nor a longer cut is there.
const NEAR_MS: u64 = 30_000;
/// Two lengths this close are one recording, whatever its title is given as.
const ALIKE_MS: u64 = 1_500;
/// How far apart, as a share, the tempos of two cuts of one mix may be read.
const TEMPO_SLACK: f32 = 0.04;

/// A track as a list shows it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cut {
    pub title: String,
    /// Its artists, parted by commas.
    pub artist: String,
    /// What names it to its service.
    pub path: String,
    pub length_ms: u64,
    pub bpm: Option<f32>,
}

/// Why a track was taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Why {
    /// It is the same recording.
    Same,
    /// It is a longer cut of the same mix.
    Longer,
    /// It is the same mix, and the nearest in length there is.
    Near,
    /// A person asked for it in the song's place.
    Asked,
}

/// The track taken, and the same recording where a longer cut was taken over
/// it.
#[derive(Debug, Clone, PartialEq)]
pub struct Taken<'a> {
    pub cut: &'a Cut,
    pub why: Why,
    pub same: Option<&'a Cut>,
}

/// `s` in lower case, its Latin letters without their accents: `Tiësto` is
/// `Tiesto` in one catalogue and not in the other, and `Deejay` is `DJ`.
fn folded(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .map(|c| match c {
            'à'..='å' | 'ā' => 'a',
            'ç' => 'c',
            'è'..='ë' | 'ē' => 'e',
            'ì'..='ï' | 'ī' => 'i',
            'ñ' => 'n',
            'ò'..='ö' | 'ø' | 'ō' => 'o',
            'ù'..='ü' | 'ū' => 'u',
            'ý' | 'ÿ' => 'y',
            _ => c,
        })
        .collect::<String>()
        .replace("deejay", "dj")
}

/// What a title says of its version.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Version {
    /// The words that name the mix: its remixer's, `live`, `dub`.
    mix: BTreeSet<String>,
    /// Every word, plain ones too.
    said: BTreeSet<String>,
}

impl Version {
    fn of(title: &str) -> Version {
        let t = folded(title);
        let (head, tail) = t.split_once(" - ").unwrap_or((&t, ""));
        let mut parts: Vec<String> = tail.split(" - ").map(str::to_string).collect();
        for side in [head, tail] {
            let mut rest = side;
            while let Some(open) = rest.find(['(', '[']) {
                let inner = &rest[open + 1..];
                let close = inner.find([')', ']']).unwrap_or(inner.len());
                parts.push(inner[..close].to_string());
                rest = &inner[close..];
            }
        }
        let words = |p: &String| -> Vec<String> {
            p.split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(str::to_string)
                .collect()
        };
        let said: BTreeSet<String> = parts
            .iter()
            .map(words)
            .filter(|ws| ws.iter().any(|w| TELLS.contains(&w.as_str())))
            .flatten()
            .collect();
        let year = |w: &str| w.len() == 4 && w.chars().all(|c| c.is_ascii_digit());
        let mix = said
            .iter()
            .filter(|w| !PLAIN.contains(&w.as_str()) && !year(w))
            .cloned()
            .collect();
        Version { mix, said }
    }

    fn says(&self, words: &[&str]) -> bool {
        words.iter().any(|w| self.said.contains(*w))
    }

    /// Whether it is a stretch of a mixed album, which begins and ends in
    /// another song.
    fn mixed(&self) -> bool {
        self.says(&["mixed", "cut"])
    }
}

/// Whether one of the artists of `ours` is among those of `theirs`.
fn artists_agree(ours: &str, theirs: &str) -> bool {
    let name = |s: &str| normal(&folded(s));
    let all = format!(" {} ", name(&theirs.replace(',', " ")));
    ours.split(',')
        .map(name)
        .any(|a| !a.is_empty() && all.contains(&format!(" {a} ")))
}

/// Whether `theirs` is led by an artist of `ours`: another's remake or remix
/// names ours after its own.
fn led_by(ours: &str, theirs: &str) -> bool {
    let first = theirs.split(',').next().unwrap_or("");
    artists_agree(first, ours) || artists_agree(ours, first)
}

/// How many artists of `ours` neither the artists nor the title of `c` name:
/// one title is given to a cut for each guest on it.
fn unnamed(ours: &Cut, c: &Cut) -> usize {
    let all = format!("{} {}", c.artist, c.title);
    let word = |s: &str| -> String {
        let words = folded(s);
        let words = words.split(|c: char| !c.is_alphanumeric());
        words
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let all = format!(" {} ", word(&all));
    let artists = ours.artist.split(',').filter(|a| !a.trim().is_empty());
    artists
        .filter(|a| !all.contains(&format!(" {} ", word(a))))
        .count()
}

/// Whether two tempos are one, read at half or double of each other too;
/// true when either is not known.
fn tempos_agree(a: Option<f32>, b: Option<f32>) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return true;
    };
    [0.5, 1.0, 2.0]
        .iter()
        .any(|k| (a * k / b - 1.0).abs() <= TEMPO_SLACK)
}

/// Which of `cuts` is `ours`: a longer cut of its mix, the shortest there is
/// of those named one, unless ours is one itself; else the same recording;
/// else the same mix, the nearest in length within [`NEAR_MS`]. A track that
/// another artist leads is no other cut of ours, nor ours by its length
/// alone, and no more is a remix, or anything when ours is one; of two the same,
/// the one naming more of our artists is, then the one with fewer guests that
/// ours does not name. A track of a
/// mixed album is none of them, unless ours is one.
pub fn choose<'a>(ours: &Cut, cuts: &'a [Cut]) -> Option<Taken<'a>> {
    let (title, v) = (normal(&folded(&ours.title)), Version::of(&ours.title));
    let apart = |c: &Cut| c.length_ms.abs_diff(ours.length_ms);
    let of_song: Vec<(&Cut, Version)> = cuts
        .iter()
        .filter(|c| normal(&folded(&c.title)) == title && artists_agree(&ours.artist, &c.artist))
        .map(|c| (c, Version::of(&c.title)))
        .filter(|(_, w)| v.mixed() || !w.mixed())
        .filter(|(_, w)| (OTHERS.iter()).all(|o| w.said.contains(*o) == v.said.contains(*o)))
        .collect();
    let of_mix = || of_song.iter().filter(|(_, w)| w.mix == v.mix);
    let same = of_mix()
        .filter(|(c, _)| apart(c) <= LENGTH_SLACK_MS)
        .chain(
            (of_song.iter())
                .filter(|(_, w)| !v.says(&REMADE) && !w.says(&REMADE))
                .filter(|(c, _)| apart(c) <= ALIKE_MS && led_by(&ours.artist, &c.artist)),
        )
        .map(|(c, _)| *c)
        .min_by_key(|c| (unnamed(ours, c), unnamed(c, ours), apart(c)));
    let radio = v.says(&["radio"]);
    let longer = of_mix()
        .filter(|_| !v.says(&["extended"]))
        .filter(|(_, w)| w.says(&LONGER) || (radio && !w.says(&["radio"])))
        .filter(|(c, _)| c.length_ms >= ours.length_ms + LONGER_BY_MS && c.length_ms <= LONGEST_MS)
        .filter(|(c, _)| tempos_agree(ours.bpm, c.bpm))
        .filter(|(c, _)| led_by(&ours.artist, &c.artist))
        // One named extended before another that is only longer.
        .min_by_key(|(c, w)| (!w.says(&["extended", "12"]), c.length_ms))
        .map(|(c, _)| *c);
    if let Some(cut) = longer {
        let why = Why::Longer;
        return Some(Taken { cut, why, same });
    }
    if let Some(cut) = same {
        let why = Why::Same;
        return Some(Taken { cut, why, same });
    }
    of_mix()
        .map(|(c, _)| *c)
        .filter(|c| apart(c) <= NEAR_MS && tempos_agree(ours.bpm, c.bpm))
        .filter(|c| led_by(&ours.artist, &c.artist))
        .min_by_key(|c| apart(c))
        .map(|cut| Taken {
            cut,
            why: Why::Near,
            same: None,
        })
}

/// Which of `cuts` is the track `title` of `artist`, asked for in the place of
/// `ours`: of that mix and no other; of several, the one titled as asked,
/// then with the fewest guests not named, then the nearest ours in length.
pub fn asked_for<'a>(ours: &Cut, artist: &str, title: &str, cuts: &'a [Cut]) -> Option<&'a Cut> {
    let want = Cut {
        title: title.into(),
        artist: artist.into(),
        ..ours.clone()
    };
    let (bare, v) = (normal(&folded(title)), Version::of(title));
    cuts.iter()
        .filter(|c| normal(&folded(&c.title)) == bare && artists_agree(artist, &c.artist))
        .map(|c| (c, Version::of(&c.title)))
        .filter(|(_, w)| w.mix == v.mix && w.mixed() == v.mixed())
        .min_by_key(|(c, w)| {
            let apart = c.length_ms.abs_diff(ours.length_ms);
            (w.said != v.said, unnamed(c, &want), apart)
        })
        .map(|(c, _)| c)
}

/// Whether `title` says it is an extended cut, so no longer one is looked
/// for.
pub fn is_extended(title: &str) -> bool {
    Version::of(title).says(&["extended"])
}

/// The words that name `title`'s mix, its remixer's say, in the title's
/// order; empty for a song as it is.
pub fn mix_of(title: &str) -> String {
    let mix = Version::of(title).mix;
    let words = folded(title);
    let named = |w: &&str| mix.contains(*w);
    let all = words.split(|c: char| !c.is_alphanumeric());
    all.filter(named).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(title: &str, artist: &str, s: u64) -> Cut {
        Cut {
            title: title.into(),
            artist: artist.into(),
            path: format!("{title}|{s}"),
            length_ms: s * 1000,
            bpm: None,
        }
    }

    /// What is taken of `cuts` for `ours`: its path and why.
    fn taken(ours: &Cut, cuts: &[Cut]) -> Option<(String, Why)> {
        choose(ours, cuts).map(|t| (t.cut.path.clone(), t.why))
    }

    /// **The same recording is taken**, not the live take, the mixed album's
    /// stretch or another's remix, whatever order they come in.
    #[test]
    fn the_same_recording_is_taken() {
        let ours = cut("Exploration Of Space - Extended Mix", "Cosmic Gate", 498);
        let cuts = [
            cut("Exploration Of Space", "Cosmic Gate", 215),
            cut("Exploration Of Space (Mixed)", "Cosmic Gate", 498),
            cut(
                "Exploration Of Space (Back 2 The Future Remix)",
                "Cosmic Gate",
                524,
            ),
            cut("Exploration Of Space (Extended Mix)", "Cosmic Gate", 498),
        ];
        assert_eq!(
            taken(&ours, &cuts),
            Some(("Exploration Of Space (Extended Mix)|498".into(), Why::Same))
        );
        assert_eq!(taken(&ours, &cuts[..3]), None);
    }

    /// **A longer cut of the same mix is taken over the same recording**,
    /// which is said beside it; ours extended already, it is not.
    #[test]
    fn a_longer_cut_is_better() {
        let ours = cut(
            "Titanium (feat. Sia) - Alesso Remix",
            "David Guetta, Sia",
            230,
        );
        let cuts = [
            cut(
                "Titanium (feat. Sia) [Alesso Remix]",
                "David Guetta, Sia",
                229,
            ),
            cut("Titanium (feat. Sia) [Extended]", "David Guetta, Sia", 400),
            cut(
                "Titanium (feat. Sia) [Alesso Extended Remix]",
                "David Guetta",
                403,
            ),
        ];
        let t = choose(&ours, &cuts).unwrap();
        assert_eq!(
            (t.cut, t.why, t.same),
            (&cuts[2], Why::Longer, Some(&cuts[0]))
        );
        let long = cut("Song (Extended Mix)", "A", 300);
        let longer = [cut("Song (Extended Mix)", "A", 400), long.clone()];
        assert_eq!(taken(&long, &longer), Some((long.path.clone(), Why::Same)));
    }

    /// **The song itself is taken before one made again with guests** that ours
    /// does not name, a second nearer in length as it is; with no other there,
    /// that one is, as a catalogue may name a guest where ours leaves one out.
    #[test]
    fn the_song_itself_is_before_its_guests() {
        let ours = cut("Shivers", "Ed Sheeran", 207);
        let cuts = [
            cut(
                "Shivers (feat. Jessi & SUNMI)",
                "Ed Sheeran, Jessi, SUNMI",
                207,
            ),
            cut("Shivers", "Ed Sheeran", 208),
        ];
        assert_eq!(taken(&ours, &cuts), Some(("Shivers|208".into(), Why::Same)));
        assert_eq!(
            taken(&ours, &cuts[..1]),
            Some(("Shivers (feat. Jessi & SUNMI)|207".into(), Why::Same))
        );
    }

    /// **A track asked for by name is that one**, at whatever length: not
    /// another's remix of it, and before a cut titled otherwise.
    #[test]
    fn a_track_asked_for_is_taken_by_its_name() {
        let ours = cut("Jump Around - 30 Years Remaster", "House Of Pain", 219);
        let cuts = [
            cut("Jump Around (Pete Rock Remix)", "House Of Pain", 219),
            cut("Jump Around (Remastered)", "House Of Pain", 217),
            cut("Jump Around", "House Of Pain", 214),
            cut("Jump Around", "Someone Else", 219),
        ];
        let of =
            |title: &str| asked_for(&ours, "House Of Pain", title, &cuts).map(|c| c.path.as_str());
        assert_eq!(of("Jump Around"), Some("Jump Around|214"));
        assert_eq!(
            of("Jump Around (Pete Rock Remix)"),
            Some("Jump Around (Pete Rock Remix)|219")
        );
        assert_eq!(of("Shamrocks"), None);
    }

    /// **A longer cut at another tempo is another version, and one past
    /// twelve minutes a mix**; half the tempo is the same tempo.
    #[test]
    fn a_longer_cut_keeps_the_tempo() {
        let at = |c: Cut, bpm: f32| Cut {
            bpm: Some(bpm),
            ..c
        };
        let ours = at(cut("Song", "A", 200), 128.0);
        for (bpm, s, why) in [
            (128.0, 330, Why::Longer),
            (64.0, 330, Why::Longer),
            (140.0, 330, Why::Same),
            (128.0, 800, Why::Same),
        ] {
            let cuts = [
                at(cut("Song", "A", 200), 128.0),
                at(cut("Song (Extended Mix)", "A", s), bpm),
            ];
            assert_eq!(choose(&ours, &cuts).unwrap().why, why, "{bpm} {s}");
        }
    }

    /// **Another artist's remake or remix is not ours**, as long as ours or
    /// longer (TIDAL, 2026-12-25); of two cuts as long, the one with our guests
    /// on it is.
    #[test]
    fn anothers_remake_is_not_ours() {
        let ours = cut("Gypsy Woman - Radio Edit", "Crystal Waters", 217);
        let remake = cut("Gypsy Woman", "Moji, Crystal Waters", 244);
        assert_eq!(taken(&ours, &[remake]).map(|t| t.1), None);
        let ours = cut("Pony - Ride It Mix", "Ginuwine", 305);
        let remix = cut(
            "Pony (Jump On It) (Sick Individuals Remix)",
            "Tough Love, Ginuwine",
            306,
        );
        assert_eq!(taken(&ours, &[remix]), None);
        let ours = cut(
            "Loyal (feat. Lil Wayne & Tyga)",
            "Chris Brown, Lil Wayne, Tyga",
            264,
        );
        let east = "Loyal (East Coast Version) (feat. Lil Wayne & French Montana)";
        let west = "Loyal (West Coast Version) (feat. Lil Wayne & Tyga)";
        let cuts = [cut(east, "Chris Brown", 264), cut(west, "Chris Brown", 265)];
        assert_eq!(taken(&ours, &cuts), Some((cuts[1].path.clone(), Why::Same)));
    }

    /// **A remix is not the song it was made of, nor another remix**, though
    /// they be as long (TIDAL, 2026-12-25).
    #[test]
    fn a_remix_is_told_by_its_name() {
        let plain = cut("Shivers", "Ed Sheeran", 207);
        let remix = cut("Shivers (Jax Jones Remix)", "Ed Sheeran", 207);
        let other = cut("Shivers (Navos Remix)", "Ed Sheeran", 207);
        for (ours, theirs) in [(&plain, &remix), (&remix, &plain), (&remix, &other)] {
            assert_eq!(taken(ours, std::slice::from_ref(theirs)), None);
        }
        let both = [remix.clone(), plain.clone()];
        assert_eq!(taken(&plain, &both), Some((plain.path.clone(), Why::Same)));
        let hole = cut("Black Hole - Original Mix", "Craig Connelly", 420);
        let reprise = cut("Black Hole (Reprise) (Extended Mix)", "Craig Connelly", 555);
        assert_eq!(taken(&hole, &[reprise]), None);
        let ever = cut("If We Ever", "High Contrast", 320);
        assert_eq!(
            taken(&ever, &[cut("If We Ever (VIP)", "High Contrast", 317)]),
            None
        );
        let radio = cut("Freed From Desire - Radio Edit", "Gala", 213);
        let mixx = cut("Freed From Desire (Full Vocals Mixx)", "Gala, Molella", 255);
        assert_eq!(taken(&radio, &[mixx]), None);
    }

    /// **A radio edit gives way to the full song**, however that is titled.
    #[test]
    fn a_radio_edit_gives_way() {
        let ours = cut("Pjanoo - Radio Edit", "Eric Prydz", 156);
        let cuts = [
            cut("Pjanoo (Radio Edit)", "Eric Prydz", 156),
            cut("Pjanoo", "Eric Prydz", 450),
        ];
        assert_eq!(
            taken(&ours, &cuts),
            Some(("Pjanoo|450".into(), Why::Longer))
        );
    }

    /// **A guest or a subtitle in brackets is no version**, an accent no
    /// other name, and a remaster the same song.
    #[test]
    fn what_brackets_do_not_say_is_no_matter() {
        let same = |a: &Cut, b: &Cut| choose(a, std::slice::from_ref(b)).map(|t| t.why);
        let ours = cut("I Like the Way (The Kissing Game)", "Hi-Five", 348);
        let theirs = cut("I Like The Way", "Hi-Five", 350);
        assert_eq!(same(&ours, &theirs), Some(Why::Same));
        let ours = cut("Children - Tiësto Remix", "Tiësto, Robert Miles", 400);
        let theirs = cut("Children (Tiesto Remix)", "Robert Miles", 401);
        assert_eq!(same(&ours, &theirs), Some(Why::Same));
        let ours = cut("Better Off Alone", "Alice Deejay", 215);
        let theirs = cut("Better Off Alone", "Alice DJ", 215);
        assert_eq!(same(&ours, &theirs), Some(Why::Same));
        let ours = cut("Voulez-Vous - Remastered 2001", "ABBA", 309);
        assert_eq!(
            same(&ours, &cut("Voulez-Vous", "ABBA", 309)),
            Some(Why::Same)
        );
        assert_eq!(
            same(&ours, &cut("Voulez-Vous", "ABBA Dabba", 309)),
            Some(Why::Same)
        );
        assert_eq!(same(&ours, &cut("Voulez-Vous", "Abbacadabra", 309)), None);
    }

    /// **An instrumental, a live take or a cover is never taken for the
    /// song**, though it be as long; and one of ours only as one.
    #[test]
    fn another_performance_is_not_the_song() {
        let ours = cut("Lies", "BURNS", 379);
        for other in [
            "Lies (Instrumental)",
            "Lies (Live)",
            "Lies (Acoustic Version)",
            "Lies (Karaoke Version)",
        ] {
            assert_eq!(taken(&ours, &[cut(other, "BURNS", 379)]), None, "{other}");
        }
        let ours = cut("Calling - Original Instrumental Mix", "Alesso", 341);
        assert_eq!(taken(&ours, &[cut("Calling", "Alesso", 341)]), None);
        let same = cut("Calling (Instrumental Mix)", "Alesso", 341);
        assert_eq!(choose(&ours, &[same]).unwrap().why, Why::Same);
    }

    /// **With neither, the nearest cut of the same mix is taken and said to
    /// be that**; one half a minute off is not it.
    #[test]
    fn the_nearest_is_said_to_be_near() {
        let ours = cut("Song", "A", 200);
        let cuts = [cut("Song", "A", 170), cut("Song", "A", 210)];
        assert_eq!(taken(&ours, &cuts), Some(("Song|210".into(), Why::Near)));
        assert_eq!(taken(&ours, &[cut("Song", "A", 240)]), None);
    }

    /// **A recording as long to the second is the same under a title given
    /// otherwise.**
    #[test]
    fn a_title_given_otherwise_is_no_matter_at_one_length() {
        let ours = cut("Insomnia - Monster Mix", "Faithless", 521);
        assert_eq!(
            taken(&ours, &[cut("Insomnia", "Faithless", 521)]),
            Some(("Insomnia|521".into(), Why::Same))
        );
        assert!(is_extended("Song - Extended Mix") && !is_extended("Extended Play"));
    }
}
