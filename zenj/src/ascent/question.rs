//! The question Zen picks the next track from, and the knowledge base it is
//! asked over. What does not change with the moment is in the knowledge
//! base — the craft guide, the ranking, a card per track — so the question
//! carries only what does: the clock and the pace, what has played and
//! whether the floor has had a breath, what is promised and what is saved
//! for midnight, what the room said, and each candidate's step, tempo and
//! key against the playing track. Every fact is worked out here; Zen only
//! judges between them.
//!
//! The sections are named weakest first, so the strongest sits beside the
//! question: cards of tracks ranked around the playing one, the cards of
//! what has played and what is promised, the ranking, the craft guide, the
//! playing track's card, and the candidates'.

use std::collections::HashSet;
use std::fmt::Write;

use super::pace::{minutes, pace, PEAK_LO};
use super::ranking::{artists_of, Ranking};
use super::Voice;

/// Cards of tracks ranked around the playing one placed beside the rest.
pub const NEAR: usize = 12;
/// How far apart, in ranks, those neighbours are.
pub const NEAR_STEP: i64 = 3;
/// How many anthems are saved for midnight and the hour after it.
pub const SAVED: usize = 4;
/// Until when they are saved.
pub const SAVED_UNTIL: (u32, u32) = (23, 45);
/// The lowest rank an anthem saved for midnight may have.
pub const SAVED_FROM: u32 = 200;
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

/// The question for `s` over ranking `r`.
pub fn ask(r: &Ranking, s: &Scene<'_>) -> Question {
    let now = minutes(s.clock.0, s.clock.1);
    let top = r.len();
    let done: HashSet<u32> = s
        .played
        .iter()
        .chain(s.history)
        .copied()
        .chain([s.here])
        .collect();
    let pc = pace(now, s.here, &done, top);
    let promised: HashSet<u32> = s.promises.iter().map(|p| p.rank).collect();

    // Saved: the night's biggest unplayed anthems at the dance end, kept for
    // midnight and the hour after it.
    let mut saved: Vec<u32> = Vec::new();
    if now < minutes(SAVED_UNTIL.0, SAVED_UNTIL.1) {
        saved = (SAVED_FROM..=top)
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
    let mut u = String::new();
    let _ = writeln!(
        u,
        "It is {:02}:{:02}. The night is at #{}; {}",
        s.clock.0, s.clock.1, s.here, pc.say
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
            None if c.rank < PEAK_LO => x - i64::from(PEAK_LO),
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
        let _ = writeln!(
            u,
            "{}. {} — #{}, {:+} places, {on}{flags}; tempo {}; key {}",
            i + 1,
            song(r, c.rank),
            c.rank,
            step,
            c.tempo,
            c.key
        );
    }
    let _ = writeln!(u, "Each track's card in the knowledge base says the rest.");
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
                }
            })
            .collect()
    }

    fn played(ranks: impl IntoIterator<Item = u32>) -> Vec<u32> {
        ranks.into_iter().collect()
    }

    /// **The question is battle-mind's, to the character** — scene T1 of
    /// `music/nye/pick_test/scenes.txt`: the night so far with its run of
    /// high-energy tracks, the anthems saved for midnight, and each
    /// candidate's step, pace, tempo and key; and its sections in their
    /// order.
    #[test]
    fn the_question_is_battle_minds_t1() {
        let r = nye();
        let c = cands(&r, 216, &[218, 219, 224, 229, 222, 237, 220, 234]);
        let q = ask(
            &r,
            &Scene {
                clock: (23, 25),
                here: 216,
                history: &[186, 197, 208, 213],
                played: &played(1..=215),
                notes: &[],
                promises: &[],
                room: &[],
                candidates: &c,
            },
        );
        assert_eq!(
            q.user,
            "It is 23:25. The night is at #216; it should reach about #250 by midnight, 9 tracks away, with 34 unplayed tracks between, so the next track should be about #220 (+4 places).
Played before it, most recent last:
  #186 David Guetta – Memories (energy 0.80, vocal)
  #197 La Roux – In For The Kill (energy 0.80, vocal)
  #208 Gareth Emery, Ashley Wallbridge – Mansion (energy 0.80, instrumental)
  #213 Kid Alien – The Atmosphere (energy 0.80, instrumental)
Playing: Alex M.O.R.P.H. – An Angel's Love (#216) (energy 0.80, vocal).
That is 5 high-energy tracks (0.80 or more) in a row.
Saved for midnight and the hour after it (do not play before 23:45): Delerium – Silence (#274, 12 published NYE sets); Push – Universal Nation (Tiësto Techrave Mix) (#304, 7 published NYE sets); Motorcycle – As The Rush Comes (#251, 6 published NYE sets); Tiësto – Adagio For Strings (#281, 6 published NYE sets).
Shortlist, each against the playing track:
1. Armin van Buuren – This Is What It Feels Like — #218, +2 places, 2 behind the pace; tempo -3.0%, rides; key unknown
2. BT, Adam K – Tomahawk — #219, +3 places, 1 behind the pace; tempo -3.0%, rides; key unknown
3. Andain – Beautiful Things — #224, +8 places, 4 ahead of the pace; tempo -2.2%, rides; key unknown
4. Dennis Sheperd, Cold Blue – Fallen Angel — #229, +13 places, 9 ahead of the pace; tempo unknown; key unknown
5. W&W – Impact (MaRLo Remix) — #222, +6 places, 2 ahead of the pace; tempo unknown; key unknown
6. Ferry Corsten, Armin van Buuren – Brute — #237, +21 places, 17 ahead of the pace; tempo +1.5%, rides; key unknown
7. 4 Strings – Take Me Away (Into the Night) (Vocal Mix) — #220, +4 places, on the pace; tempo unknown; key unknown
8. OceanLab – Satellite (Original Above & Beyond Mix) — #234, +18 places, 14 ahead of the pace; tempo unknown; key unknown
Each track's card in the knowledge base says the rest.
"
        );
        assert_eq!(q.offers, 8);
        assert_eq!(q.knowledge_base.len(), 12 + 4 + 2 + 1 + 8);
        assert_eq!(
            q.knowledge_base[..2],
            [
                "zenj/kb/nye/cards/210-above-beyond-sun-moon.md",
                "zenj/kb/nye/cards/225-mr-sam-vs-fred-baker-present-as-one-forever-waiting.md"
            ]
        );
        assert_eq!(
            q.knowledge_base[16..19],
            [
                "zenj/kb/nye/ranking.md",
                "zenj/kb/nye/craft.md",
                "zenj/kb/nye/cards/216-alex-m-o-r-p-h-an-angel-s-love.md"
            ]
        );
    }

    /// **Scene S4**: the room says the floor is thinning and asks for a
    /// sing-along; steps the wrong way, and key clashes, are said.
    #[test]
    fn the_question_is_battle_minds_s4() {
        let r = nye();
        let c = cands(&r, 146, &[164, 108, 148, 165, 157, 156, 168, 144]);
        let room = [
            "John: floor's getting a bit empty".to_string(),
            "Yen: my feet hurt, play something we can sing to".to_string(),
        ];
        let q = ask(
            &r,
            &Scene {
                clock: (23, 0),
                here: 146,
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
            "It is 23:00. The night is at #146; it should reach about #250 by midnight, 15 tracks away, with 104 unplayed tracks between, so the next track should be about #153 (+7 places).
Playing: Avicii – Hey Brother (#146) (energy 0.85, vocal).
Saved for midnight and the hour after it (do not play before 23:45): Delerium – Silence (#274, 12 published NYE sets); Push – Universal Nation (Tiësto Techrave Mix) (#304, 7 published NYE sets); Motorcycle – As The Rush Comes (#251, 6 published NYE sets); Tiësto – Adagio For Strings (#281, 6 published NYE sets).
The room said:
  John: floor's getting a bit empty
  Yen: my feet hurt, play something we can sing to
Shortlist, each against the playing track:
1. VIZE, Alan Walker, Edward Artemyev – Space Melody (Edward Artemyev) — #164, +18 places, 11 ahead of the pace; tempo +2.4%, rides; key same key
2. Shouse, David Guetta – Love Tonight (David Guetta Extended Remix) — #108, -38 places, 45 behind the pace (the wrong way); tempo +0.8%, rides; key compatible (-1, a settle)
3. Swedish House Mafia – Don't You Worry Child — #148, +2 places, 5 behind the pace; tempo +3.2%, rides; key clash
4. Calvin Harris – Feel So Close — #165, +19 places, 12 ahead of the pace; tempo +2.4%, rides; key clash
5. David Guetta, Sia – Titanium (Alesso Remix) — #157, +11 places, 4 ahead of the pace; tempo unknown; key unknown
6. The Chemical Brothers – Hey Boy Hey Girl (ARTBAT Extended Mix) — #156, +10 places, 3 ahead of the pace; tempo +0.8%, rides; key clash
7. Rihanna – We Found Love — #168, +22 places, 15 ahead of the pace; tempo +2.4%, rides; key clash
8. Kideko – The Jam — #144, -2 places, 9 behind the pace (the wrong way); tempo -0.8%, rides; key clash
Each track's card in the knowledge base says the rest.
"
        );
    }

    /// **Scene T4**: the hour after midnight with the trance end used up —
    /// the hold reaches lower — and its neighbours' cards first.
    #[test]
    fn the_question_is_battle_minds_t4() {
        let r = nye();
        let c = cands(&r, 300, &[306, 292, 307, 262, 199, 197]);
        let q = ask(
            &r,
            &Scene {
                clock: (0, 38),
                here: 300,
                history: &[281, 274, 304],
                played: &played(
                    (200..=261)
                        .chain(263..=291)
                        .chain(293..=299)
                        .chain(301..=305),
                ),
                notes: &[],
                promises: &[],
                room: &[],
                candidates: &c,
            },
        );
        assert_eq!(
            q.user,
            "It is 00:38. The night is at #300; it is the hour after midnight, but only 4 tracks at the trance end (#240 to #307) are unplayed for 6 tracks until 1:00, so the hold reaches down to #198. Walk there evenly: the next track should be about #292 (-8 places).
Played before it, most recent last:
  #281 Tiësto – Adagio For Strings (energy 0.85, instrumental)
  #274 Delerium – Silence (energy 0.75, vocal)
  #304 Push – Universal Nation (Tiësto Techrave Mix)
Playing: Sean Tyas – Lift (Darren Porter Remix) (#300).
Shortlist, each against the playing track:
1. Cosmic Gate – Fire Wire (Andrew Bayer Remix) — #306, +6 places, 14 behind the pace (the wrong way); tempo unknown; key unknown
2. Nicky Romero – Toulouse — #292, -8 places, on the pace; tempo unknown; key unknown
3. Missy Elliott – Get Ur Freak On - Edit — #307, +7 places, 15 behind the pace (the wrong way); tempo unknown; key unknown
4. Bart Claessen, Dave Schiemann – Madness (Nitrous Oxide Remix) — #262, -38 places, 30 ahead of the pace; tempo unknown; key unknown
5. High Contrast – If We Ever — #199, -101 places, 93 ahead of the pace; tempo unknown; key unknown
6. La Roux – In For The Kill — #197, -103 places, 95 ahead of the pace; tempo unknown; key unknown
Each track's card in the knowledge base says the rest.
"
        );
        let near: Vec<&str> = q.knowledge_base[..3]
            .iter()
            .map(|p| &p[p.rfind('/').unwrap() + 1..p.rfind('/').unwrap() + 4])
            .collect();
        assert_eq!(near, ["303", "297", "294"]);
        assert_eq!(
            q.knowledge_base[12..15],
            [
                "zenj/kb/nye/cards/281-ti-sto-adagio-for-strings.md",
                "zenj/kb/nye/cards/274-delerium-silence.md",
                "zenj/kb/nye/cards/304-push-universal-nation-ti-sto-techrave-mix.md"
            ]
        );
    }

    /// **A request is a promise due now**, said in its list and on its
    /// candidate, and its card placed with the night so far.
    #[test]
    fn a_request_is_a_promise_due_now() {
        let r = nye();
        let c = cands(&r, 249, &[250, 168]);
        let promises = [Promise {
            rank: 168,
            who: "Yen".into(),
            note: "for her sister".into(),
        }];
        let q = ask(
            &r,
            &Scene {
                clock: (23, 50),
                here: 249,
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
                "Promised:\n  Rihanna – We Found Love (#168) to Yen (for her sister): due now\n"
            ),
            "{}",
            q.user
        );
        assert!(
            q.user.contains(
                "#168, -81 places, 82 behind the pace (the wrong way; promised to Yen, due now)"
            ),
            "{}",
            q.user
        );
    }
}
