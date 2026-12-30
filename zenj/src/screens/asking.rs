//! Zen asked for a song's scenes (§8): of each of its parts the scenes that
//! suit it best by what is measured ([`super::choose`]) are put to it in words
//! ([`super::told`]), and it picks one of each, so the song has scenes that
//! belong together, and says whether the screens go black before the drop. No
//! part is offered a scene that does not suit it, so whatever Zen picks is fit
//! to be shown there.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;

use serde_json::{json, Map, Value};

use super::catalogue::Scene;
use super::choose::score;
use super::told::{colour, told};
use crate::music::Profile;
use crate::visual::hush::hush;
use crate::visual::moment::{moment, Moment};
use crate::visual::picked::{Part, Picked};
use crate::visual::playing::Playing;

/// How many scenes each part is offered.
const OFFERED: usize = 7;
/// What a scene loses for each song it is picked for already.
const USED: f32 = 0.6;
/// How long the reason is at most, in tokens: how zend counts a `maxLength`.
const WHY_MOST: usize = 50;
const ANSWER_MOST: u32 = 220;

const SYSTEM: &str = "You are Zen, choosing what the big screens show at John and Yen's New \
Year's Eve house party while a song plays. Each part of the song has a list of moving patterns \
that suit it; pick one from each part's own list.\n\n\
- The picks belong together: they share a colour, or a look, or grow from one another, so the \
song has a face of its own.\n\
- They follow its shape: quiet where it rests, building where it builds, and the best of them for \
its high point.\n\
- Where the beat drives, take patterns that go with the beat. Where it stops, take ones that \
glide or rest.\n\
- They suit what the song is and says: a tender song is not wild, a dance track is not sleepy.\n\
- The colours named with the song are the ones the room's lights are in.";

/// One song put to Zen.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub user: String,
    /// Each part, and the scenes it is offered, numbered from one in each.
    offers: BTreeMap<Part, Vec<String>>,
    /// Whether it has a pause the screens may go black in.
    black: bool,
}

fn clock(ms: f64) -> String {
    let s = (ms / 1_000.0).max(0.0) as u32;
    format!("{}:{:02}", s / 60, s % 60)
}

/// The parts of `p` in the order they first come, each with its strongest
/// moment and when it is.
fn parts(p: &Playing) -> Vec<(Part, Moment, Vec<u32>)> {
    let mut out: Vec<(Part, Moment, Vec<u32>)> = Vec::new();
    for (i, s) in p.feel.sections.iter().enumerate() {
        let m = moment(Some(p), f64::from(s.start));
        let part = Part::of(s.kind, s.high);
        let begins = m.part == i;
        match out.iter_mut().find(|o| o.0 == part) {
            Some(o) => {
                if m.strength > o.1.strength {
                    o.1 = m;
                }
                if begins {
                    o.2.push(s.start);
                }
            }
            None => out.push((part, m, vec![s.start])),
        }
    }
    out
}

impl Question {
    /// The question of `song`, `p` as it is played, by `artists`: scenes of
    /// `library`, those picked for other songs already, so many times, put
    /// after the rest. None when it has no parts or there is nothing to offer.
    pub fn of(
        song: &Profile,
        artists: &str,
        p: &Playing,
        library: &[Scene],
        used: &HashMap<String, u32>,
    ) -> Option<Question> {
        let parts = parts(p);
        if parts.is_empty() || library.len() < OFFERED * parts.len() {
            return None;
        }
        let bpm = f64::from(song.grid.bpm);
        let black = hush(&p.feel, &p.sound).is_some();
        let mut user = format!("\"{}\" by {artists}", song.title);
        if let Some(g) = p.feel.genre {
            let _ = write!(user, "; {g:?}");
        }
        let _ = write!(user, "; {bpm:.0} BPM; energy {:.1} of 1", p.feel.energy);
        if let Some(c) = p.feel.palette {
            let [a, b, c] = [c.a, c.b, c.c].map(|h| colour(h as f32));
            let _ = write!(user, "; colours {a}, {b} on a chorus, {c} where it rests");
        }
        user.push_str(".\n");
        let mut offers = BTreeMap::new();
        let mut taken = BTreeSet::new();
        for (part, m, starts) in &parts {
            let seed = format!("{}/{}", song.title, part.name());
            let mut by: Vec<(f32, usize)> = (0..library.len())
                .filter(|i| !taken.contains(i))
                .map(|i| {
                    let times = used.get(&library[i].name).copied().unwrap_or(0);
                    (score(library, i, m, &seed) - USED * times as f32, i)
                })
                .collect();
            by.sort_by(|a, b| b.0.total_cmp(&a.0));
            by.truncate(OFFERED);
            let at: Vec<String> = starts
                .iter()
                .map(|b| clock(song.grid.ms_at(f64::from(*b))))
                .collect();
            let _ = write!(
                user,
                "\n{} (at {}; {:.0}% of its fullest):\n",
                part.name(),
                at.join(", "),
                100.0 * m.strength
            );
            for (k, (_, i)) in by.iter().enumerate() {
                let _ = writeln!(user, "{}. {}", k + 1, told(&library[*i], bpm));
                taken.insert(*i);
            }
            let names = by.iter().map(|b| library[b.1].name.clone()).collect();
            offers.insert(*part, names);
        }
        if black {
            user.push_str(
                "\nThe beat stops for some bars before its drop. \"black\": whether the screens \
                 fade to black in that pause and are back on the drop.\n",
            );
        }
        user.push_str(
            "\nFirst \"why\": the one idea that ties this song's scenes together, in 8 to 20 plain \
             words. Then one number for each part, from its own list, to fit it.",
        );
        Some(Question {
            user,
            offers,
            black,
        })
    }

    /// The request's body on `conversation`: held to its form, and no thinking.
    pub fn body(&self, conversation: &str) -> Value {
        // The idea is said first, and the picks are made to it.
        let mut properties = Map::new();
        properties.insert(
            "why".into(),
            json!({"type": "string", "maxLength": WHY_MOST}),
        );
        for (part, names) in &self.offers {
            properties.insert(
                part.name().into(),
                json!({"type": "integer", "minimum": 1, "maximum": names.len()}),
            );
        }
        if self.black {
            properties.insert("black".into(), json!({"type": "boolean"}));
        }
        let required: Vec<String> = properties.keys().cloned().collect();
        json!({
            "model": "zen-code",
            "conv_id": conversation,
            "stream": false,
            "tools": "none",
            "provenance": "off",
            "think": false,
            "max_tokens": ANSWER_MOST,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": self.user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "scenes",
                    "schema": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            },
        })
    }

    /// What `text` picks; none when it leaves a part out or gives a number its
    /// list has not.
    pub fn read(&self, text: &str) -> Option<Picked> {
        let v: Value = serde_json::from_str(text.get(text.find('{')?..=text.rfind('}')?)?).ok()?;
        let scenes = self
            .offers
            .iter()
            .map(|(part, names)| {
                let n = usize::try_from(v[part.name()].as_u64()?).ok()?;
                Some((*part, names.get(n.checked_sub(1)?)?.clone()))
            })
            .collect::<Option<_>>()?;
        Some(Picked {
            scenes,
            black: v["black"].as_bool().unwrap_or(false),
            why: v["why"].as_str().unwrap_or_default().trim().to_string(),
        })
    }
}

#[cfg(test)]
pub mod fixture {
    use super::*;
    use crate::screens::dance::Dance;
    use crate::screens::look::Look;

    /// A hundred scenes alike but for how lively each is.
    pub fn library() -> Vec<Scene> {
        (0..100)
            .map(|i| Scene {
                path: format!("p/F/G/{i}.milk").into(),
                name: format!("p/F/G/{i}.milk"),
                family: "F".into(),
                look: Look::default(),
                dance: Dance::default(),
                figure: false,
                lively: i as f32 / 100.0,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::library;
    use super::*;
    use crate::music::track::fixture::club;

    fn asked(used: &HashMap<String, u32>) -> Question {
        let song = club("a", 128.0, "8A", 1.0);
        let p = Playing::of(song.clone());
        Question::of(&song, "A", &p, &library(), used).unwrap()
    }

    /// **Each part is offered seven of its own**, numbered from one in each,
    /// and is told with when it comes.
    #[test]
    fn each_part_is_offered_its_own() {
        let q = asked(&HashMap::new());
        let of = q.offers.iter().map(|(p, names)| (p.name(), names.len()));
        assert_eq!(
            of.collect::<Vec<_>>(),
            [
                ("edges", 7),
                ("build", 7),
                ("chorus", 7),
                ("high", 7),
                ("breakdown", 7)
            ]
        );
        assert_eq!(q.user.matches("\n1. ").count(), 5);
        let all: BTreeSet<&String> = q.offers.values().flatten().collect();
        assert_eq!(all.len(), 35, "none of them twice");
        assert!(q.user.contains("\nhigh (at 0:30; "), "{}", q.user);
        let b = q.body("c");
        let high = &b["response_format"]["json_schema"]["schema"]["properties"]["high"];
        assert_eq!(
            *high,
            json!({"type": "integer", "minimum": 1, "maximum": 7})
        );
    }

    /// **An answer is each part's scene**, and one with a number not in a
    /// part's list, or with a part left out, is none.
    #[test]
    fn an_answer_is_each_parts_scene() {
        let q = asked(&HashMap::new());
        let good = r#"{"edges":1,"build":7,"chorus":1,"high":2,"breakdown":1,"why":" w "}"#;
        let p = q.read(good).unwrap();
        assert_eq!(p.scenes[&Part::High], q.offers[&Part::High][1]);
        assert_eq!(p.scenes[&Part::Build], q.offers[&Part::Build][6]);
        assert_eq!((p.why.as_str(), p.black, p.scenes.len()), ("w", false, 5));
        assert_eq!(q.read(&good.replace('7', "8")), None);
        assert_eq!(q.read(&good.replace('7', "0")), None);
        assert_eq!(q.read(r#"{"edges":1}"#), None);
        assert_eq!(q.read("none of them"), None);
    }

    /// **A scene other songs have is offered after those they have not.**
    #[test]
    fn a_scene_used_gives_way() {
        let first = asked(&HashMap::new()).offers[&Part::High].clone();
        let used = first.iter().map(|n| (n.clone(), 9)).collect();
        let then = &asked(&used).offers[&Part::High];
        assert!(then.iter().all(|n| !first.contains(n)));
    }
}
