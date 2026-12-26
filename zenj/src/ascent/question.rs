//! The question Zen picks the next track from, and the knowledge base it is
//! asked over. What does not change with the moment is in the knowledge
//! base — the craft guide, the ranking, a card per track — so the question
//! carries only what does: the clock and the pace, what has played and
//! whether the floor has had a breath, what is promised and what is saved
//! for midnight, what the room said, and each candidate's sound, step, tempo and
//! key against the playing track. Every fact is worked out here; Zen only
//! judges between them.
//!
//! The sections are named weakest first, so the strongest sits beside the
//! question: cards of tracks ranked around the playing one, the cards of
//! what has played and what is promised, the ranking, the craft guide, the
//! playing track's card, and the candidates'.

use std::collections::HashSet;
use std::fmt::Write;

use super::pace::{minutes, pace};
use super::ranking::{artists_of, Ranking};
use super::songs::{names, Priority};
use super::Voice;

/// Cards of tracks ranked around the playing one placed beside the rest.
pub const NEAR: usize = 12;
/// How far apart, in ranks, those neighbours are.
pub const NEAR_STEP: i64 = 3;
/// How many anthems are saved for midnight and the hour after it.
pub const SAVED: usize = 4;
/// Until when they are saved.
pub const SAVED_UNTIL: (u32, u32) = (23, 45);
/// An energy at or over this is high.
pub const RUN_HIGH: f32 = 0.8;
/// After this many high-energy tracks in a row the floor wants a breath.
pub const RUN_LONG: usize = 4;

/// A shortlisted track: its rank, and its tempo and key against the playing
/// track's as [`super::fit`] says them.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub rank: u32,
    pub tempo: String,
    pub key: String,
    /// The way ZenJ would mix it in, when that is worked out.
    pub mix: Option<&'static str>,
}

/// A request placed for the night, due now.
#[derive(Debug, Clone, PartialEq)]
pub struct Promise {
    pub rank: u32,
    pub who: String,
    /// What it is for, as they said it; empty when they said nothing.
    pub note: String,
}

/// The moment the question is asked at.
pub struct Scene<'a> {
    /// The clock, `(hour, minute)`.
    pub clock: (u32, u32),
    /// The playing track's rank.
    pub here: u32,
    /// The ranked tracks before it, most recent last.
    pub history: &'a [u32],
    /// Every rank played tonight.
    pub played: &'a [u32],
    /// Lines said of the moment before the history.
    pub notes: &'a [String],
    pub promises: &'a [Promise],
    /// What the room said, oldest first: `who: text`.
    pub room: &'a [String],
    pub candidates: &'a [Candidate],
}

/// The question, the knowledge base it names, and how many it offers.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub user: String,
    /// Repository paths, weakest first.
    pub knowledge_base: Vec<String>,
    pub offers: usize,
}

fn song(r: &Ranking, rank: u32) -> &str {
    r.get(rank).map_or("", |t| t.song.as_str())
}

/// ` (energy 0.80, vocal)`, or what of it is known.
fn sound(r: &Ranking, rank: u32) -> String {
    let Some(t) = r.get(rank) else {
        return String::new();
    };
    let mut s = Vec::new();
    if let Some(e) = t.energy {
        s.push(format!("energy {e:.2}"));
    }
    match t.voice {
        Voice::Vocal => s.push("vocal".into()),
        Voice::Instrumental => s.push("instrumental".into()),
        Voice::Unknown => {}
    }
    match s.is_empty() {
        true => String::new(),
        false => format!(" ({})", s.join(", ")),
    }
}

fn sets(r: &Ranking, rank: u32) -> u32 {
    r.get(rank).map_or(0, |t| t.sets)
}

/// How long it is since a track with no voice, of those the question names:
/// said outright, so nobody counts it.
fn voices(r: &Ranking, s: &Scene<'_>) -> Option<String> {
    let named: Vec<u32> = s.history.iter().copied().chain([s.here]).collect();
    let voiced = named
        .iter()
        .rev()
        .take_while(|x| r.get(**x).is_some_and(|t| t.voice == Voice::Vocal))
        .count();
    if named.len() < 2 {
        return None;
    }
    Some(match voiced {
        0 => "The playing track is not a known vocal.".into(),
        1 => "The playing track is a vocal, the one before it not a known one.".into(),
        n if n == named.len() => format!("The last {n} tracks, all of these, are vocals."),
        n => format!("The last {n} tracks are vocals, the one before them not a known one."),
    })
}

/// What is said of a high-priority song: whose it is.
fn wanted(r: &Ranking, rank: u32) -> Option<String> {
    let t = r.get(rank).filter(|t| t.priority == Priority::High)?;
    Some(match t.people.is_empty() {
        true => "high priority".into(),
        false => format!("{}'s song, high priority", names(&t.people)),
    })
}

/// The question for `s` over ranking `r`.
pub fn ask(r: &Ranking, s: &Scene<'_>) -> Question {
    let now = minutes(s.clock.0, s.clock.1);
    let top = r.len();
    let shape = r.shape();
    let done: HashSet<u32> = s
        .played
        .iter()
        .chain(s.history)
        .copied()
        .chain([s.here])
        .collect();
    let pc = pace(now, s.here, &done, shape);
    let promised: HashSet<u32> = s.promises.iter().map(|p| p.rank).collect();

    // Saved: the night's biggest unplayed anthems at the dance end, kept for
    // midnight and the hour after it.
    let mut saved: Vec<u32> = Vec::new();
    if now < minutes(SAVED_UNTIL.0, SAVED_UNTIL.1) {
        saved = (shape.saved_from..=top)
            .filter(|x| !done.contains(x) && !promised.contains(x) && sets(r, *x) > 1)
            .collect();
        saved.sort_by(|a, b| sets(r, *b).cmp(&sets(r, *a)).then(a.cmp(b)));
        saved.truncate(SAVED);
    }

    // Placed: neighbours first, then what has played and is promised, the
    // ranking, the craft guide, the playing track's card, the candidates'.
    // What has played is placed before the neighbours are found, so a track
    // that is both is placed as the night so far.
    let mut placed: HashSet<u32> = [s.here]
        .into_iter()
        .chain(s.candidates.iter().map(|c| c.rank))
        .collect();
    let mut promised_ranks: Vec<u32> = promised.iter().copied().collect();
    promised_ranks.sort();
    let past: Vec<u32> = s
        .history
        .iter()
        .copied()
        .chain(promised_ranks)
        .filter(|x| placed.insert(*x))
        .collect();
    let mut nbr = Vec::new();
    'near: for d in 1..=60i64 {
        for d in [d, -d] {
            let x = i64::from(s.here) + NEAR_STEP * d;
            if x < 1 || x > i64::from(top) || !placed.insert(x as u32) {
                continue;
            }
            nbr.push(x as u32);
            if nbr.len() >= NEAR {
                break 'near;
            }
        }
    }
    let card = |x: u32| r.get(x).map(|t| t.card.clone()).unwrap_or_default();
    let mut kb: Vec<String> = nbr.iter().chain(&past).map(|x| card(*x)).collect();
    kb.push(r.path("ranking.md"));
    kb.push(r.path("craft.md"));
    kb.push(card(s.here));
    kb.extend(s.candidates.iter().map(|c| card(c.rank)));

    let here = i64::from(s.here);
    let want = i64::from(pc.want);
    let dir = match pc.goal {
        None => 0,
        Some(g) => match (want - here).signum() {
            0 => (i64::from(g) - here).signum(),
            d => d,
        },
    };
    // Said outright: a line for the room is of the year it is read in.
    let year = match minutes(s.clock.0, s.clock.1) >= minutes(0, 0) {
        true => ", and the new year is already here",
        false => "",
    };
    let mut u = String::new();
    let _ = writeln!(
        u,
        "It is {:02}:{:02}{}. The night is at #{}; {}",
        s.clock.0, s.clock.1, year, s.here, pc.say
    );
    for n in s.notes {
        let _ = writeln!(u, "{n}");
    }
    if !s.history.is_empty() {
        let _ = writeln!(u, "Played before it, most recent last:");
        for &x in s.history {
            let _ = writeln!(u, "  #{x} {}{}", song(r, x), sound(r, x));
        }
    }
    let _ = writeln!(
        u,
        "Playing: {} (#{}){}.",
        song(r, s.here),
        s.here,
        sound(r, s.here)
    );
    if let Some(said) = voices(r, s) {
        let _ = writeln!(u, "{said}");
    }
    let run = s
        .history
        .iter()
        .chain([&s.here])
        .rev()
        .take_while(|x| r.get(**x).and_then(|t| t.energy).unwrap_or(0.0) >= RUN_HIGH)
        .count();
    if run >= RUN_LONG {
        let _ = writeln!(
            u,
            "That is {run} high-energy tracks ({RUN_HIGH:.2} or more) in a row."
        );
    }
    if !s.promises.is_empty() {
        let _ = writeln!(u, "Promised:");
        let mut ps: Vec<&Promise> = s.promises.iter().collect();
        ps.sort_by_key(|p| p.rank);
        for p in ps {
            let note = match p.note.is_empty() {
                true => String::new(),
                false => format!(" ({})", p.note),
            };
            let _ = writeln!(
                u,
                "  {} (#{}) to {}{note}: due now",
                song(r, p.rank),
                p.rank,
                p.who
            );
        }
    }
    if !saved.is_empty() {
        let list: Vec<String> = saved
            .iter()
            .map(|x| format!("{} (#{x}, {} published NYE sets)", song(r, *x), sets(r, *x)))
            .collect();
        let _ = writeln!(
            u,
            "Saved for midnight and the hour after it (do not play before {:02}:{:02}): {}.",
            SAVED_UNTIL.0,
            SAVED_UNTIL.1,
            list.join("; ")
        );
    }
    if !s.room.is_empty() {
        let _ = writeln!(u, "The room said:");
        for line in s.room {
            let _ = writeln!(u, "  {line}");
        }
    }
    let recent: Vec<u32> = s.history.iter().copied().chain([s.here]).collect();
    let recent = &recent[recent.len().saturating_sub(4)..];
    let _ = writeln!(u, "Shortlist, each against the playing track:");
    for (i, c) in s.candidates.iter().enumerate() {
        let x = i64::from(c.rank);
        let step = x - here;
        let off = match pc.goal {
            Some(_) => x - want,
            None if c.rank < shape.peak_lo => x - i64::from(shape.peak_lo),
            None => 0,
        };
        let mut flags: Vec<String> = Vec::new();
        if dir != 0 && step != 0 && step.signum() != dir {
            flags.push("the wrong way".into());
        }
        let mine = artists_of(song(r, c.rank));
        for (k, &y) in recent.iter().enumerate() {
            if !artists_of(song(r, y)).iter().any(|a| mine.contains(a)) {
                continue;
            }
            let ago = recent.len() - k;
            flags.push(match ago {
                1 => "the same artist as the playing track".into(),
                n => format!("the same artist as {n} tracks ago"),
            });
            break;
        }
        if saved.contains(&c.rank) {
            flags.push("saved for midnight".into());
        }
        if let Some(p) = s.promises.iter().find(|p| p.rank == c.rank) {
            flags.push(format!("promised to {}, due now", p.who));
        }
        flags.extend(wanted(r, c.rank));
        let ahead = match dir {
            0 => off > 0,
            d => off.signum() == d,
        };
        let on = match off {
            0 => "on the pace".to_string(),
            o => format!(
                "{} {} the pace",
                o.abs(),
                if ahead { "ahead of" } else { "behind" }
            ),
        };
        let flags = match flags.is_empty() {
            true => String::new(),
            false => format!(" ({})", flags.join("; ")),
        };
        let mix = c
            .mix
            .map_or(String::new(), |m| format!("; ZenJ would mix it by {m}"));
        let _ = writeln!(
            u,
            "{}. {}{} — #{}, {:+} places, {on}{flags}; tempo {}; key {}{mix}",
            i + 1,
            song(r, c.rank),
            sound(r, c.rank),
            c.rank,
            step,
            c.tempo,
            c.key
        );
    }
    let _ = writeln!(u, "Each track's card in the knowledge base says the rest.");
    // Said last, where it is nearest the answer: the conversation holds the
    // times its earlier answers were given at.
    let left = minutes(0, 0) - now;
    if left > 0 {
        let _ = writeln!(
            u,
            "Midnight is {left} min away: any other time said earlier is past."
        );
    }
    Question {
        user: u,
        knowledge_base: kb,
        offers: s.candidates.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::fit;
    use crate::ascent::ranking::fixture::nye;

    /// The candidates of `ranks` against `here`, from the ranking's own
    /// tempos and keys, as battle-mind's test scenes have them.
    fn cands(r: &Ranking, here: u32, ranks: &[u32]) -> Vec<Candidate> {
        let h = r.get(here).unwrap();
        ranks
            .iter()
            .map(|&x| {
                let t = r.get(x).unwrap();
                Candidate {
                    rank: x,
                    tempo: fit::tempo(h.bpm, t.bpm),
                    key: fit::key(h.key, t.key),
                    mix: None,
                }
            })
            .collect()
    }

    fn played(ranks: impl IntoIterator<Item = u32>) -> Vec<u32> {
        ranks.into_iter().collect()
    }

    /// **The question to the character, on the climb**: the night so far
    /// with its run of high-energy tracks, the anthems saved for midnight,
    /// and each candidate's step, pace, tempo and key; and its sections in
    /// their order.
    #[test]
    fn the_question_on_the_climb() {
        let r = nye();
        let c = cands(&r, 346, &[348, 349, 355, 360, 352, 368, 350, 365]);
        let q = ask(
            &r,
            &Scene {
                clock: (23, 25),
                here: 346,
                history: &[311, 325, 338, 343],
                played: &played(1..=345),
                notes: &[],
                promises: &[],
                room: &[],
                candidates: &c,
            },
        );
        assert_eq!(
            q.user,
            "It is 23:25. The night is at #346; it should reach about #382 by midnight, 35 minutes and 12 tracks away, with 36 unplayed tracks between, so the next track should be about #349 (+3 places).
Played before it, most recent last:
  #311 David Guetta – Memories (energy 0.80, vocal)
  #325 La Roux – In For The Kill (energy 0.80, vocal)
  #338 Gareth Emery, Ashley Wallbridge – Mansion (energy 0.80, instrumental)
  #343 Kid Alien – The Atmosphere (energy 0.80, instrumental)
Playing: Alex M.O.R.P.H. – An Angel's Love (#346) (energy 0.80, vocal).
The playing track is a vocal, the one before it not a known one.
That is 5 high-energy tracks (0.80 or more) in a row.
Saved for midnight and the hour after it (do not play before 23:45): Delerium – Silence (#408, 12 published NYE sets); Push – Universal Nation (Tiësto Techrave Mix) (#440, 7 published NYE sets); Motorcycle – As The Rush Comes (#383, 6 published NYE sets); Tiësto – Adagio For Strings (#415, 6 published NYE sets).
Shortlist, each against the playing track:
1. Armin van Buuren – This Is What It Feels Like (energy 0.80, vocal) — #348, +2 places, 1 behind the pace; tempo -5.1%, rides; key clash
2. BT, Adam K – Tomahawk (energy 0.75, instrumental) — #349, +3 places, on the pace; tempo -5.1%, rides; key bold (-2, a drop in energy)
3. Andain – Beautiful Things (energy 0.60, vocal) — #355, +9 places, 6 ahead of the pace; tempo -1.8%, rides; key compatible (brought in a semitone off)
4. Dennis Sheperd, Cold Blue – Fallen Angel (energy 0.80, vocal) — #360, +14 places, 11 ahead of the pace; tempo -3.6%, rides; key same key
5. W&W – Impact (MaRLo Remix) (vocal) — #352, +6 places, 3 ahead of the pace; tempo -3.6%, rides; key clash
6. Ferry Corsten, Armin van Buuren – Brute (energy 0.85, instrumental) — #368, +22 places, 19 ahead of the pace; tempo -0.7%, rides; key compatible (brought in a semitone off)
7. 4 Strings – Take Me Away (Into the Night) (Vocal Mix) (vocal) — #350, +4 places, 1 ahead of the pace; tempo +0.8%, rides; key clash
8. OceanLab – Satellite (Original Above & Beyond Mix) (vocal) — #365, +19 places, 16 ahead of the pace; tempo +2.2%, rides; key clash
Each track's card in the knowledge base says the rest.
Midnight is 35 min away: any other time said earlier is past.
"
        );
        assert_eq!(q.offers, 8);
        assert_eq!(q.knowledge_base.len(), 12 + 4 + 2 + 1 + 8);
        assert_eq!(
            q.knowledge_base[..2],
            [
                "zenj/kb/nye/cards/340-above-beyond-sun-moon.md",
                "zenj/kb/nye/cards/337-robert-miles-children.md"
            ]
        );
        assert_eq!(
            q.knowledge_base[16..19],
            [
                "zenj/kb/nye/ranking.md",
                "zenj/kb/nye/craft.md",
                "zenj/kb/nye/cards/346-alex-m-o-r-p-h-an-angel-s-love.md"
            ]
        );
    }

    /// **A candidate says the way ZenJ would mix it in**, after its
    /// key.
    #[test]
    fn the_mix_is_said_beside_its_song() {
        let r = nye();
        let mut c = cands(&r, 346, &[360]);
        c[0].mix = Some("double drop");
        let scene = Scene {
            clock: (23, 25),
            here: 346,
            history: &[],
            played: &played(1..=345),
            notes: &[],
            promises: &[],
            room: &[],
            candidates: &c,
        };
        assert!(ask(&r, &scene)
            .user
            .contains("rides; key same key; ZenJ would mix it by double drop\n"));
    }

    /// **The room is heard**: it says the floor is thinning and asks for a
    /// sing-along; steps the wrong way, and key clashes, are said.
    #[test]
    fn the_question_when_the_room_speaks() {
        let r = nye();
        let c = cands(&r, 258, &[282, 208, 261, 283, 272, 271, 287, 255]);
        let room = [
            "John: floor's getting a bit empty".to_string(),
            "Yen: my feet hurt, play something we can sing to".to_string(),
        ];
        let q = ask(
            &r,
            &Scene {
                clock: (23, 0),
                here: 258,
                history: &[],
                played: &[],
                notes: &[],
                promises: &[],
                room: &room,
                candidates: &c,
            },
        );
        assert_eq!(
            q.user,
            "It is 23:00. The night is at #258; it should reach about #382 by midnight, 60 minutes and 20 tracks away, with 124 unplayed tracks between, so the next track should be about #264 (+6 places).
Playing: Avicii – Hey Brother (#258) (energy 0.85, vocal).
Saved for midnight and the hour after it (do not play before 23:45): Delerium – Silence (#408, 12 published NYE sets); Push – Universal Nation (Tiësto Techrave Mix) (#440, 7 published NYE sets); Motorcycle – As The Rush Comes (#383, 6 published NYE sets); Tiësto – Adagio For Strings (#415, 6 published NYE sets).
The room said:
  John: floor's getting a bit empty
  Yen: my feet hurt, play something we can sing to
Shortlist, each against the playing track:
1. VIZE, Alan Walker, Edward Artemyev – Space Melody (Edward Artemyev) (energy 0.75, vocal) — #282, +24 places, 18 ahead of the pace; tempo +2.4%, rides; key same key
2. Shouse, David Guetta – Love Tonight (David Guetta Extended Remix) (vocal) — #208, -50 places, 56 behind the pace (the wrong way); tempo +0.8%, rides; key compatible (-1, a settle)
3. Swedish House Mafia – Don't You Worry Child (energy 0.80, vocal) — #261, +3 places, 3 behind the pace; tempo +3.2%, rides; key compatible (brought in a semitone off)
4. Calvin Harris – Feel So Close (energy 0.85, vocal) — #283, +25 places, 19 ahead of the pace; tempo +2.4%, rides; key clash
5. David Guetta, Sia – Titanium (Alesso Remix) (vocal) — #272, +14 places, 8 ahead of the pace; tempo +0.8%, rides; key compatible (-1, a settle)
6. The Chemical Brothers – Hey Boy Hey Girl (ARTBAT Extended Mix) (vocal) — #271, +13 places, 7 ahead of the pace; tempo +0.8%, rides; key same key
7. Rihanna – We Found Love (energy 0.85, vocal) — #287, +29 places, 23 ahead of the pace; tempo +2.4%, rides; key clash
8. Kideko – The Jam (energy 0.75, vocal) — #255, -3 places, 9 behind the pace (the wrong way); tempo -0.8%, rides; key same key
Each track's card in the knowledge base says the rest.
Midnight is 60 min away: any other time said earlier is past.
"
        );
    }

    /// **The hour after midnight with the trance end used up**: the hold
    /// reaches lower, and its neighbours' cards are first.
    #[test]
    fn the_question_with_the_trance_end_used_up() {
        let r = nye();
        let c = cands(&r, 436, &[442, 427, 443, 395, 328, 325]);
        let q = ask(
            &r,
            &Scene {
                clock: (0, 38),
                here: 436,
                history: &[415, 408, 440],
                played: &played(
                    (329..=394)
                        .chain(396..=426)
                        .chain(428..=435)
                        .chain(437..=441),
                ),
                notes: &[],
                promises: &[],
                room: &[],
                candidates: &c,
            },
        );
        assert_eq!(
            q.user,
            "It is 00:38, and the new year is already here. The night is at #436; it is the hour after midnight, but only 4 tracks at the trance end (#371 to #443) are unplayed for 8 tracks until 1:00, so the hold reaches down to #325. Walk there evenly: the next track should be about #427 (-9 places).
Played before it, most recent last:
  #415 Tiësto – Adagio For Strings (energy 0.85, instrumental)
  #408 Delerium – Silence (energy 0.75, vocal)
  #440 Push – Universal Nation (Tiësto Techrave Mix) (instrumental)
Playing: Sean Tyas – Lift (Darren Porter Remix) (#436).
The playing track is not a known vocal.
Shortlist, each against the playing track:
1. Cosmic Gate – Fire Wire (Andrew Bayer Remix) (vocal) — #442, +6 places, 15 behind the pace (the wrong way); tempo -8.6%, rides if the two meet half way; key compatible (brought in a semitone off)
2. Nicky Romero – Toulouse (instrumental) — #427, -9 places, on the pace; tempo -8.6%, rides if the two meet half way; key clash
3. Missy Elliott – Get Ur Freak On - Edit (vocal) — #443, +7 places, 16 behind the pace (the wrong way); tempo +27.0% at double time, must be cut in; key clash
4. Bart Claessen, Dave Schiemann – Madness (Nitrous Oxide Remix) — #395, -41 places, 32 ahead of the pace; tempo -2.1%, rides; key compatible (brought in a semitone off)
5. High Contrast – If We Ever (vocal) — #328, -108 places, 99 ahead of the pace; tempo +23.6% at double time, must be cut in; key same key
6. La Roux – In For The Kill (energy 0.80, vocal) — #325, -111 places, 102 ahead of the pace; tempo +7.1%, rides; key compatible (brought in a semitone off)
Each track's card in the knowledge base says the rest.
"
        );
        let near: Vec<&str> = q.knowledge_base[..3]
            .iter()
            .map(|p| &p[p.rfind('/').unwrap() + 1..p.rfind('/').unwrap() + 4])
            .collect();
        assert_eq!(near, ["439", "433", "430"]);
        assert_eq!(
            q.knowledge_base[12..15],
            [
                "zenj/kb/nye/cards/415-ti-sto-adagio-for-strings.md",
                "zenj/kb/nye/cards/408-delerium-silence.md",
                "zenj/kb/nye/cards/440-push-universal-nation-ti-sto-techrave-mix.md"
            ]
        );
    }

    /// **A high-priority song says whose it is**, on its line of the
    /// shortlist.
    #[test]
    fn a_high_priority_song_says_whose_it_is() {
        let r = nye();
        let c = cands(&r, 412, &[415]);
        let q = ask(
            &r,
            &Scene {
                clock: (0, 20),
                here: 412,
                history: &[],
                played: &[],
                notes: &[],
                promises: &[],
                room: &[],
                candidates: &c,
            },
        );
        assert!(
            q.user.contains(
                "1. Tiësto – Adagio For Strings (energy 0.85, instrumental) — #415, +3 places, on the pace (Yen's song, high priority); tempo"
            ),
            "{}",
            q.user
        );
    }

    /// **A request is a promise due now**, said in its list and on its
    /// candidate, and its card placed with the night so far.
    #[test]
    fn a_request_is_a_promise_due_now() {
        let r = nye();
        let c = cands(&r, 381, &[382, 287]);
        let promises = [Promise {
            rank: 287,
            who: "Yen".into(),
            note: "for her sister".into(),
        }];
        let q = ask(
            &r,
            &Scene {
                clock: (23, 50),
                here: 381,
                history: &[],
                played: &[],
                notes: &[],
                promises: &promises,
                room: &[],
                candidates: &c,
            },
        );
        assert!(
            q.user.contains(
                "Promised:\n  Rihanna – We Found Love (#287) to Yen (for her sister): due now\n"
            ),
            "{}",
            q.user
        );
        assert!(
            q.user.contains(
                "#287, -94 places, 95 behind the pace (the wrong way; promised to Yen, due now)"
            ),
            "{}",
            q.user
        );
    }
}
