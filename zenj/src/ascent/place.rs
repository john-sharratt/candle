//! `zenj ascent`: `songs.yaml` worked into the ranking and the cards, which
//! are what Zen reads. A song with a stage is placed there: its stage's
//! songs from the file, lowest energy first, are spread evenly among the
//! ones the ranking holds of itself, so wherever the night stands in a stage
//! one of them is near. A song the ranking holds of itself keeps its place
//! while the file names no stage for it, and is placed in the one it names;
//! either way its card stays, taking the facts the file adds.
//!
//! Every rank after a placed song moves, so the ranking is written again
//! whole, and each card under its rank's name with every rank it says. A
//! placed song's card says it was ([`PLACED`]), which is how a second run
//! knows it: it is taken out and placed afresh, so running twice changes
//! nothing, and a song deleted from the file leaves the ranking. Last, each
//! card is given what was measured of its song ([`super::heard`]).

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::fs;
use std::path::Path;

use super::card::{facts, is_sound, Facts, Voice};
use super::heard::heard;
use super::songs::{self, Priority, Song};
use super::studied::{self, Studied};
use crate::music::Camelot;

/// The line of a card this module placed in the ranking.
pub const PLACED: &str = "Placed in the ranking from songs.yaml.";
/// The line of a card nothing was known for.
pub const UNKNOWN: &str = "No research on file: only its rank and stage are known.";
/// What a card's line of the file's wishes starts with.
const ASKED: &str = "Asked for by ";
const NOTES: &str = "Notes: ";
/// The longest slug in a card's name.
const SLUG: usize = 60;
/// The energy a song without one is placed by.
const MIDDLE: f32 = 0.6;

/// The knowledge base's text: the ranking, and each card's file name with
/// its text, rank 1 first.
#[derive(Debug, Clone, PartialEq)]
pub struct Kb {
    pub ranking: String,
    pub cards: Vec<(String, String)>,
}

/// A song as the ranking lists it.
struct Row {
    song: String,
    stage: String,
    /// The rank it had; none for one placed now.
    was: Option<usize>,
    card: String,
}

/// `song`'s part of a card's file name.
fn slug(song: &str) -> String {
    let mut s = String::new();
    for c in song.to_lowercase().chars() {
        match c.is_ascii_alphanumeric() {
            true => s.push(c),
            false if s.ends_with('-') => {}
            false => s.push('-'),
        }
    }
    let s = s.strip_prefix('-').unwrap_or(&s);
    let s = s.strip_suffix('-').unwrap_or(s);
    s.chars().take(SLUG).collect()
}

/// The rows of `kb`, in order.
fn rows(kb: &Kb) -> Result<Vec<Row>, String> {
    let mut out = Vec::new();
    for line in kb.ranking.lines() {
        let Some((n, rest)) = line.split_once(". ") else {
            continue;
        };
        let Ok(rank) = n.parse::<usize>() else {
            continue;
        };
        let (song, stage) = rest
            .rsplit_once(" (")
            .and_then(|(s, st)| Some((s, st.strip_suffix(')')?)))
            .ok_or_else(|| format!("ranking.md: #{rank} names no stage"))?;
        let number = format!("{rank:03}-");
        let card = kb
            .cards
            .iter()
            .find(|(file, _)| file.starts_with(&number))
            .ok_or_else(|| format!("#{rank} has no card"))?;
        out.push(Row {
            song: song.into(),
            stage: stage.into(),
            was: Some(rank),
            card: card.1.clone(),
        });
    }
    Ok(out)
}

/// A card's tempo and key line.
pub fn tempo_line(bpm: Option<f32>, key: Option<Camelot>) -> String {
    let tempo = bpm.map_or("unknown".to_string(), |b| format!("{b} BPM"));
    let key = key.map_or("Key unknown.".to_string(), |k| {
        let near = k.neighbours().map(|n| n.to_string()).join(", ");
        format!("Key {k}; mixes cleanly with {k}, {near}.")
    });
    format!("Tempo {tempo}. {key}")
}

/// A card's sound line; none when nothing of it is known.
pub fn sound_line(f: &Facts, singalong: bool) -> Option<String> {
    let mut s = Vec::new();
    if let Some(e) = f.energy {
        s.push(format!("Energy {e:.2}"));
    }
    match f.voice {
        Voice::Vocal => s.push("a vocal".into()),
        Voice::Instrumental => s.push("instrumental".into()),
        Voice::Unknown => {}
    }
    if singalong {
        s.push("a sing-along".into());
    }
    (!s.is_empty()).then(|| format!("{}.", s.join("; ")))
}

/// What the file wants of a song, as its card says it.
fn wish_lines(s: &Song) -> Vec<String> {
    let mut out = Vec::new();
    if !s.people.is_empty() {
        let high = match s.priority {
            Priority::High => ", at high priority",
            Priority::Normal => "",
            Priority::Never => ", and not wanted since",
        };
        out.push(format!("{ASKED}{}{high}.", s.whose()));
    }
    if let Some(n) = &s.notes {
        out.push(format!("{NOTES}{n}"));
    }
    out
}

/// The card of a song placed by the file; its rank line is written with
/// every card's.
fn new_card(s: &Song) -> String {
    let f = Facts {
        bpm: s.bpm,
        key: s.camelot(),
        energy: s.energy,
        voice: s.voice.unwrap_or(Voice::Unknown),
        sets: 0,
    };
    let mut lines = vec![tempo_line(f.bpm, f.key)];
    lines.extend(sound_line(&f, s.singalong));
    lines.extend(wish_lines(s));
    lines.push(PLACED.into());
    format!(
        "# {}\n\nNYE Ascent rank #0 of 0, .\n{}\n",
        s.song,
        lines.join("\n")
    )
}

/// `card` with what the file adds to it: a fact it says wins over the
/// card's, and a line whose facts it leaves alone stays as it was.
fn with_song(card: &str, s: &Song) -> String {
    let had = facts(card);
    let now = Facts {
        bpm: s.bpm.or(had.bpm),
        key: s.camelot().or(had.key),
        energy: s.energy.or(had.energy),
        voice: s.voice.unwrap_or(had.voice),
        sets: had.sets,
    };
    let sung = card
        .lines()
        .any(|l| is_sound(l) && l.contains("a sing-along"));
    let new_tempo = (now.bpm, now.key) != (had.bpm, had.key);
    let new_sound = (now.energy, now.voice) != (had.energy, had.voice) || (s.singalong && !sung);
    let mut out: Vec<String> = Vec::new();
    for line in card.lines() {
        let learned = line == UNKNOWN && (new_tempo || new_sound);
        if line.starts_with(ASKED) || line.starts_with(NOTES) || learned {
            continue;
        }
        if line.starts_with("Tempo ") {
            out.push(match new_tempo {
                true => tempo_line(now.bpm, now.key),
                false => line.into(),
            });
            if new_sound {
                out.extend(sound_line(&now, s.singalong || sung));
            }
        } else if !(new_sound && is_sound(line)) {
            out.push(line.into());
        }
    }
    out.extend(wish_lines(s));
    out.join("\n") + "\n"
}

/// `card` without what the file said of its song.
fn without_song(card: &str) -> String {
    let kept: Vec<&str> = card
        .lines()
        .filter(|l| !l.starts_with(ASKED) && !l.starts_with(NOTES))
        .collect();
    kept.join("\n") + "\n"
}

/// `card` at `rank` of `top` in `stage`, each rank it names moved as `now`
/// says; a pairing with a song no longer ranked goes.
fn renumbered(
    card: &str,
    rank: usize,
    top: usize,
    stage: &str,
    now: &HashMap<usize, usize>,
) -> String {
    let mut out = String::with_capacity(card.len());
    for line in card.lines() {
        if line.starts_with("NYE Ascent rank #") {
            let _ = writeln!(out, "NYE Ascent rank #{rank} of {top}, {stage}.");
            continue;
        }
        if !line.starts_with("DJs have ") {
            let _ = writeln!(out, "{line}");
            continue;
        }
        let mut rest = line;
        while let Some(at) = rest.find(" (#") {
            let (before, after) = rest.split_at(at + 3);
            let digits = after.len() - after.trim_start_matches(|c: char| c.is_ascii_digit()).len();
            out.push_str(before);
            let moved = after[..digits].parse().ok().and_then(|n| now.get(&n));
            match moved {
                Some(n) => {
                    let _ = write!(out, "{n}");
                }
                None => out.push_str(&after[..digits]),
            }
            rest = &after[digits..];
        }
        let _ = writeln!(out, "{rest}");
    }
    out
}

/// `kb` with `songs` worked into it, and what is `studied` of each song.
pub fn place(kb: &Kb, songs: &[Song], studied: &[Studied]) -> Result<Kb, String> {
    let mut own: Vec<Row> = rows(kb)?
        .into_iter()
        .filter(|r| !r.card.lines().any(|l| l == PLACED))
        .collect();
    let named: HashSet<String> = own.iter().map(|r| r.song.clone()).collect();
    for s in songs {
        match (&s.stage, named.contains(&s.song)) {
            (None, false) => {
                return Err(format!(
                    "{}: the ranking does not hold it, so it needs a stage",
                    s.song
                ))
            }
            (Some(st), _) if !own.iter().any(|r| r.stage == *st) => {
                return Err(format!("{}: the ranking has no stage {st}", s.song))
            }
            _ => {}
        }
    }
    for r in &mut own {
        r.card = match songs.iter().find(|s| s.song == r.song) {
            Some(s) => with_song(&r.card, s),
            None => without_song(&r.card),
        };
    }

    let mut stages: Vec<String> = own.iter().map(|r| r.stage.clone()).collect();
    stages.dedup();
    let mut all: Vec<Row> = Vec::with_capacity(own.len() + songs.len());
    let staged = |r: &Row| songs.iter().any(|s| s.stage.is_some() && s.song == r.song);
    let (moved, own): (Vec<Row>, Vec<Row>) = own.into_iter().partition(staged);
    let mut own = own.into_iter().peekable();
    for stage in stages {
        let mut held = Vec::new();
        while let Some(r) = own.next_if(|r| r.stage == stage) {
            held.push(r);
        }
        let mut new: Vec<&Song> = songs
            .iter()
            .filter(|s| s.stage.as_ref() == Some(&stage))
            .collect();
        let energy = |s: &Song| s.energy.unwrap_or(MIDDLE);
        new.sort_by(|a, b| {
            energy(a)
                .total_cmp(&energy(b))
                .then_with(|| a.song.cmp(&b.song))
        });
        let (n, m) = (held.len(), new.len());
        let mut held = held.into_iter();
        let mut taken = 0;
        for (k, s) in new.into_iter().enumerate() {
            // The middle of the k-th of m equal parts of the n held.
            let before = (2 * k + 1) * n / (2 * m);
            all.extend(held.by_ref().take(before - taken));
            taken = before;
            let held_as = moved.iter().find(|r| r.song == s.song);
            all.push(Row {
                song: s.song.clone(),
                stage: stage.clone(),
                was: held_as.and_then(|r| r.was),
                card: held_as.map_or_else(|| new_card(s), |r| r.card.clone()),
            });
        }
        all.extend(held);
    }

    let now: HashMap<usize, usize> = all
        .iter()
        .enumerate()
        .filter_map(|(i, r)| Some((r.was?, i + 1)))
        .collect();
    let head: String = kb
        .ranking
        .lines()
        .take_while(|l| !l.starts_with("1. "))
        .map(|l| format!("{l}\n"))
        .collect();
    let mut ranking = head;
    let mut cards = Vec::with_capacity(all.len());
    for (i, r) in all.iter().enumerate() {
        let rank = i + 1;
        let _ = writeln!(ranking, "{rank}. {} ({})", r.song, r.stage);
        let card = match studied.iter().find(|s| s.song == r.song) {
            Some(s) => heard(&r.card, s),
            None => r.card.clone(),
        };
        cards.push((
            format!("{rank:03}-{}.md", slug(&r.song)),
            renumbered(&card, rank, all.len(), &r.stage, &now),
        ));
    }
    Ok(Kb { ranking, cards })
}

/// The knowledge base at `dir`, its lines ended as they are written here
/// however git checked them out.
pub fn read(dir: &Path) -> Result<Kb, String> {
    let text = |p: &Path| {
        fs::read_to_string(p)
            .map(|t| t.replace("\r\n", "\n"))
            .map_err(|e| format!("{}: {e}", p.display()))
    };
    let folder = dir.join("cards");
    let mut cards = Vec::new();
    for e in fs::read_dir(&folder).map_err(|e| format!("{}: {e}", folder.display()))? {
        let e = e.map_err(|e| e.to_string())?;
        let file = e.file_name().to_string_lossy().to_string();
        if file.ends_with(".md") {
            cards.push((file, text(&e.path())?));
        }
    }
    cards.sort();
    Ok(Kb {
        ranking: text(&dir.join("ranking.md"))?,
        cards,
    })
}

/// `text` written to `path` whole or not at all.
fn put(path: &Path, text: &str) -> Result<(), String> {
    let part = path.with_extension("part");
    fs::write(&part, text)
        .and_then(|()| fs::rename(&part, path))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// `songs.yaml` worked into the knowledge base at `dir`, and what changed.
/// The new cards are all written before a stale one is removed.
pub fn run(dir: &Path) -> Result<String, String> {
    let songs = songs::load(dir)?;
    let was = read(dir)?;
    let now = place(&was, &songs, &studied::load(dir)?)?;
    let folder = dir.join("cards");
    let old: HashMap<&str, &str> = was
        .cards
        .iter()
        .map(|(f, t)| (f.as_str(), t.as_str()))
        .collect();
    let mut wrote = 0;
    for (file, text) in &now.cards {
        if old.get(file.as_str()) != Some(&text.as_str()) {
            put(&folder.join(file), text)?;
            wrote += 1;
        }
    }
    if now.ranking != was.ranking {
        put(&dir.join("ranking.md"), &now.ranking)?;
    }
    let kept: HashSet<&str> = now.cards.iter().map(|(f, _)| f.as_str()).collect();
    for file in old.keys().filter(|f| !kept.contains(*f)) {
        let path = folder.join(file);
        fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let placed = songs.iter().filter(|s| s.stage.is_some()).count();
    let high = songs
        .iter()
        .filter(|s| s.priority == Priority::High)
        .count();
    Ok(format!(
        "{} songs ranked, {placed} of them from songs.yaml; {high} at high priority; {wrote} cards written",
        now.cards.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::studied::{Vocals, Words};

    fn card(song: &str, rest: &str) -> String {
        format!("# {song}\n\nNYE Ascent rank #9 of 9, x.\n{rest}")
    }

    fn kb() -> Kb {
        Kb {
            ranking: "# The ranking\n\n1. A – One (hip hop)\n2. B – Two (hip hop)\n3. C – Three (house)\n".into(),
            cards: vec![
                (
                    "001-a-one.md".into(),
                    card("A – One", &format!("Tempo unknown. Key unknown.\nPlayed in 2 published NYE sets, the anthem measure: s; t.\nDJs have followed it with: C – Three (#3, s); B – Two (#2, t).\n{UNKNOWN}\n")),
                ),
                (
                    "002-b-two.md".into(),
                    card("B – Two", "Tempo 97 BPM. Key 3B (C# major); mixes cleanly with 3B, 2B, 4B, 3A.\nEnergy 0.50; holds it; a vocal (rap).\n"),
                ),
                ("003-c-three.md".into(), card("C – Three", "Tempo unknown. Key unknown.\n")),
            ],
        }
    }

    fn songs(yaml: &str) -> Vec<Song> {
        songs::parse(yaml).unwrap()
    }

    /// **Songs are spread through their stage by energy, and every rank
    /// follows**: the ranking's lines, the cards' names, each card's own
    /// rank and the ranks it names.
    #[test]
    fn songs_are_spread_through_their_stage() {
        let out = place(
            &kb(),
            &songs(
                "- {song: \"E – Loud\", stage: hip hop, bpm: 104.5, key: 8A, energy: 0.7, voice: vocal, singalong: true, for: [yen], priority: high, notes: \"Hers.\"}\n\
                 - {song: \"D – Élan!\", stage: hip hop, energy: 0.3}\n",
            ),
            &[],
        )
        .unwrap();
        assert_eq!(
            out.ranking,
            "# The ranking\n\n1. D – Élan! (hip hop)\n2. A – One (hip hop)\n3. E – Loud (hip hop)\n4. B – Two (hip hop)\n5. C – Three (house)\n"
        );
        let files: Vec<&str> = out.cards.iter().map(|(f, _)| f.as_str()).collect();
        assert_eq!(
            files,
            [
                "001-d-lan.md",
                "002-a-one.md",
                "003-e-loud.md",
                "004-b-two.md",
                "005-c-three.md"
            ]
        );
        assert_eq!(
            out.cards[1].1,
            format!("# A – One\n\nNYE Ascent rank #2 of 5, hip hop.\nTempo unknown. Key unknown.\nPlayed in 2 published NYE sets, the anthem measure: s; t.\nDJs have followed it with: C – Three (#5, s); B – Two (#4, t).\n{UNKNOWN}\n")
        );
        assert_eq!(
            out.cards[2].1,
            "# E – Loud\n\nNYE Ascent rank #3 of 5, hip hop.\nTempo 104.5 BPM. Key 8A; mixes cleanly with 8A, 7A, 9A, 8B.\nEnergy 0.70; a vocal; a sing-along.\nAsked for by Yen, at high priority.\nNotes: Hers.\nPlaced in the ranking from songs.yaml.\n"
        );
    }

    /// **A song the ranking holds keeps its place and takes what the file
    /// adds**, its researched lines standing where the file says nothing.
    #[test]
    fn a_held_song_takes_what_the_file_adds() {
        let out = place(
            &kb(),
            &songs(
                "- {song: \"A – One\", bpm: 94, key: 12A, energy: 0.6, voice: vocal, for: [yen], priority: high}\n\
                 - {song: \"B – Two\", for: [john]}\n",
            ),
            &[],
        )
        .unwrap();
        assert_eq!(out.ranking, kb().ranking);
        assert_eq!(
            out.cards[0].1,
            "# A – One\n\nNYE Ascent rank #1 of 3, hip hop.\nTempo 94 BPM. Key 12A; mixes cleanly with 12A, 11A, 1A, 12B.\nEnergy 0.60; a vocal.\nPlayed in 2 published NYE sets, the anthem measure: s; t.\nDJs have followed it with: C – Three (#3, s); B – Two (#2, t).\nAsked for by Yen, at high priority.\n"
        );
        assert_eq!(
            out.cards[1].1,
            "# B – Two\n\nNYE Ascent rank #2 of 3, hip hop.\nTempo 97 BPM. Key 3B (C# major); mixes cleanly with 3B, 2B, 4B, 3A.\nEnergy 0.50; holds it; a vocal (rap).\nAsked for by John.\n"
        );
    }

    /// **Placing twice changes nothing, and a song deleted from the file
    /// leaves the ranking** as it was before it, with what was asked of a
    /// held one.
    #[test]
    fn placing_again_is_the_same_and_deleting_undoes_it() {
        let yaml = songs(
            "- {song: \"D – New\", stage: house, energy: 0.3}\n- {song: \"B – Two\", for: [yen]}\n",
        );
        let studied = [Studied {
            song: "D – New".into(),
            words: Some(Words::Timed),
            vocals: Some(Vocals {
                sung: vec![(12_000, 60_000)],
                ..Vocals::default()
            }),
            ..Studied::default()
        }];
        let bare = place(&kb(), &[], &studied).unwrap();
        let once = place(&kb(), &yaml, &studied).unwrap();
        assert_ne!(once, bare);
        assert!(once.cards[2]
            .1
            .contains("\nVoice: comes in at 0:12, ends at 1:00.\nEnergy 0.30; a vocal.\n"));
        assert_eq!(place(&once, &yaml, &studied).unwrap(), once);
        assert_eq!(place(&once, &[], &studied).unwrap(), bare);
    }

    /// **A ranked song given a stage moves to it with its card**, every rank
    /// naming it follows, and placing twice changes nothing.
    #[test]
    fn a_ranked_song_moves_to_the_stage_the_file_names() {
        let yaml = songs("- {song: \"B – Two\", stage: house, energy: 0.8}\n");
        let out = place(&kb(), &yaml, &[]).unwrap();
        assert_eq!(
            out.ranking,
            "# The ranking\n\n1. A – One (hip hop)\n2. B – Two (house)\n3. C – Three (house)\n"
        );
        assert_eq!(
            out.cards[1],
            (
                "002-b-two.md".into(),
                "# B – Two\n\nNYE Ascent rank #2 of 3, house.\nTempo 97 BPM. Key 3B (C# major); mixes cleanly with 3B, 2B, 4B, 3A.\nEnergy 0.80; a vocal.\n".into()
            )
        );
        assert_eq!(place(&out, &yaml, &[]).unwrap(), out);

        let yaml = songs("- {song: \"A – One\", stage: house}\n");
        let out = place(&kb(), &yaml, &[]).unwrap();
        assert_eq!(
            out.ranking,
            "# The ranking\n\n1. B – Two (hip hop)\n2. A – One (house)\n3. C – Three (house)\n"
        );
        assert!(out.cards[1]
            .1
            .contains("DJs have followed it with: C – Three (#3, s); B – Two (#1, t).\n"));
    }

    /// **A song not ranked needs a stage, and one the ranking has.**
    #[test]
    fn a_song_not_ranked_needs_a_stage_there_is() {
        let err = |y: &str| place(&kb(), &songs(y), &[]).unwrap_err();
        assert_eq!(
            err("- {song: \"Z – Z\"}"),
            "Z – Z: the ranking does not hold it, so it needs a stage"
        );
        assert_eq!(
            err("- {song: \"Z – Z\", stage: polka}"),
            "Z – Z: the ranking has no stage polka"
        );
    }

    /// **The checked-in ranking and cards are songs.yaml's**: `zenj ascent`
    /// was run after its last change.
    #[test]
    fn the_checked_in_ranking_is_up_to_date() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("kb").join("nye");
        let kb = read(&dir).unwrap();
        let (songs, studied) = (songs::load(&dir).unwrap(), studied::load(&dir).unwrap());
        let now = place(&kb, &songs, &studied).unwrap();
        assert!(now == kb, "run `zenj ascent` and commit what it writes");
    }
}
