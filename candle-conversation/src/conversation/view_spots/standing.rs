//! What stands in the slots that are kept (`docs/perception_view.md` §7).
//!
//! A kept slot holds one text for everybody of a scope, such as the handbook of a
//! world. What stands is what was sealed last, and every reader has the same sealed
//! sections of it. A text that differs is sealed beside it by a thread of its own, its
//! unchanged spots taken as they are, and stands from the moment all of it is sealed.
//! Until then, and for good when it cannot be sealed, the one before it is read: no
//! reader waits for a prefill.
//!
//! What stands is recorded in the log with the addresses it is sealed under, so the
//! next process reads it back before it has been told anything. It is read back as it
//! was sealed even when the prompt before its slot has changed since, as a member of
//! the knowledge base is (`docs/placed_section_layout.md` §3.5g).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{HeldSpot, ViewSpots, VIEW_SPOT_NAME_PREFIX};
use crate::conversation::view_area::SpotText;
use crate::persistence::content_hash::section_stream_id;
use crate::persistence::record::CustomObjectPayload;
use crate::persistence::streams::{ContentAddress, StreamId};
use crate::persistence::SharedSubstrate;

/// What the record of a slot that is kept is named under.
const STANDS_PREFIX: &str = "view_stands/";

/// How long a text whose seal failed is left before it is tried again.
const TRY_AGAIN_AFTER: Duration = Duration::from_secs(60);

/// How a spot of one kept slot is sealed: by the conversation that asks.
pub(crate) trait Seals {
    /// What is wrong with `says` for the slot's spot `at`.
    fn check(&self, at: usize, says: &SpotText) -> Result<(), String>;

    /// Start the seal of `says`, under the name `name`, or with `sealed` have it back
    /// from the log, where it is under that address.
    fn seal(
        &self,
        name: String,
        says: &SpotText,
        sealed: Option<ContentAddress>,
    ) -> crate::Result<(Arc<HeldSpot>, ContentAddress)>;
}

/// The scope a slot is kept for, and the slot.
type Place = (String, String);

/// What stands in each kept slot.
#[derive(Default)]
pub(super) struct Standings {
    of: Mutex<HashMap<Place, Standing>>,
}

/// One spot of what stands.
#[derive(Clone)]
struct Chapter {
    says: SpotText,
    address: ContentAddress,
    spot: Arc<HeldSpot>,
}

type Chapters = Vec<Option<Chapter>>;

/// What a slot is to hold.
type Wanted = Vec<Option<SpotText>>;

#[derive(Default)]
struct Standing {
    /// What everybody reads.
    reads: Chapters,
    /// Whether another text is being sealed to stand in its place.
    coming: bool,
    /// The text that was last refused, and when it is tried again.
    refused: Option<(Wanted, Option<Instant>)>,
    /// Whether it has been logged that nothing was given in place of what stands.
    missed: bool,
}

/// What stands, as the log keeps it.
#[derive(Serialize, Deserialize)]
struct Recorded {
    knot: Option<String>,
    text: String,
    address: ContentAddress,
}

/// The record of what stands in `place` on member `node`. Each member has a copy sealed of
/// its own, so that none ends what another reads.
fn key(node: u64, place: &Place) -> String {
    format!("{STANDS_PREFIX}{node:016x}/{}/{}", place.0, place.1)
}

/// What the spots of `place` are named under.
fn names(place: &Place) -> String {
    format!("kept/{}/{}/", place.0, place.1)
}

fn recorded(shared: &SharedSubstrate, key: &str) -> Vec<Option<Recorded>> {
    let object = shared.custom_object(key);
    object
        .and_then(|o| serde_json::from_value(o.blob.get("spots")?.clone()).ok())
        .unwrap_or_default()
}

fn record(shared: &SharedSubstrate, key: String, chapters: &Chapters) {
    let spots: Vec<Option<Recorded>> = chapters
        .iter()
        .map(|c| {
            c.as_ref().map(|c| Recorded {
                knot: c.says.knot.clone(),
                text: c.says.text.clone(),
                address: c.address,
            })
        })
        .collect();
    let object = CustomObjectPayload::new(key.clone(), json!({ "spots": spots }));
    if let Err(e) = shared.put_custom_object(object) {
        tracing::error!(
            key,
            "what stands in the slot was not recorded, and the next start reads the one before \
             it: {e}"
        );
    }
}

/// `spots` with no empty ones at its end, which say nothing.
fn trimmed(spots: &[Option<SpotText>]) -> Wanted {
    let n = spots
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |at| at + 1);
    spots[..n].to_vec()
}

/// What is wrong with the text `wanted` as a whole.
fn refusal(wanted: &Wanted, seals: &impl Seals) -> Option<String> {
    let mut said = HashSet::new();
    wanted.iter().enumerate().find_map(|(at, says)| {
        let says = says.as_ref()?;
        let why = if says.text.trim().is_empty() {
            Err("it says nothing".into())
        } else if !said.insert((&says.knot, &says.text)) {
            Err("another spot says the same".into())
        } else {
            seals.check(at, says)
        };
        why.err().map(|why| format!("spot {at}: {why}"))
    })
}

/// Let what of `gone` is not in `stays` go with its last reader.
fn supersede(gone: &Chapters, stays: &Chapters) {
    let stay = |c: &Chapter| {
        let mut all = stays.iter().flatten();
        all.any(|s| Arc::ptr_eq(&s.spot, &c.spot))
    };
    for chapter in gone.iter().flatten().filter(|c| !stay(c)) {
        chapter.spot.supersede();
    }
}

impl Standing {
    fn says(&self) -> Wanted {
        let says = self.reads.iter();
        says.map(|c| c.as_ref().map(|c| c.says.clone())).collect()
    }

    /// Whether `wanted` is to be sealed now. One text is sealed at a time, and none while
    /// what stands is being read back, as its spots may be taken from there.
    fn is_new(&mut self, place: &Place, wanted: &Wanted) -> bool {
        if self.coming || self.reads.iter().flatten().any(|c| c.spot.is_sealing()) {
            return false;
        }
        if wanted.is_empty() {
            if !self.reads.is_empty() && !std::mem::replace(&mut self.missed, true) {
                tracing::warn!(
                    scope = %place.0,
                    slot = %place.1,
                    "nothing was given for the slot: what stands in it is read on"
                );
            }
            return false;
        }
        self.missed = false;
        if self.says() == *wanted {
            self.refused = None;
            return false;
        }
        match &self.refused {
            Some((refused, again)) if refused == wanted => {
                again.is_some_and(|at| Instant::now() >= at)
            }
            _ => true,
        }
    }

    /// Start the seal of `wanted`, its unchanged spots as they stand.
    fn begin(
        &self,
        place: &Place,
        wanted: &Wanted,
        seals: &impl Seals,
    ) -> Result<Chapters, String> {
        let mut coming = Chapters::new();
        for (at, says) in wanted.iter().enumerate() {
            let Some(says) = says else {
                coming.push(None);
                continue;
            };
            let same = self.reads.iter().flatten().find(|c| c.says == *says);
            let chapter = match same {
                Some(same) => same.clone(),
                None => match seals.seal(format!("{}{at}", names(place)), says, None) {
                    Ok((spot, address)) => Chapter {
                        says: says.clone(),
                        address,
                        spot,
                    },
                    Err(e) => {
                        supersede(&coming, &self.reads);
                        return Err(format!("spot {at}: {e}"));
                    }
                },
            };
            coming.push(Some(chapter));
        }
        Ok(coming)
    }

    /// Leave `wanted` out. It is tried again at `again`, and with `None` never.
    fn refuse(&mut self, place: &Place, wanted: Wanted, again: Option<Instant>, why: &str) {
        tracing::error!(
            scope = %place.0,
            slot = %place.1,
            "the new text of the slot is left out, and the one that stands is read on: {why}"
        );
        self.refused = Some((wanted, again));
    }
}

impl ViewSpots {
    /// What stands in `slot` for `scope`, a spot each, having been given `wanted` for
    /// it. Waits for nothing. A seal still running is one that is read back from the
    /// log, which its reader waits for and which prefills nothing.
    pub(crate) fn stand(
        &self,
        scope: &str,
        slot: &str,
        wanted: &[Option<SpotText>],
        seals: &impl Seals,
    ) -> Vec<Option<(SpotText, Arc<HeldSpot>)>> {
        let place = (scope.to_string(), slot.to_string());
        let mut all = self.standing.of.lock().unwrap();
        let standing = all.entry(place.clone()).or_insert_with(|| Standing {
            reads: self.read_back(&place, seals),
            ..Standing::default()
        });
        if standing.reads.iter().flatten().any(|c| c.spot.has_failed()) {
            tracing::warn!(scope, slot, "what stood in the slot could not be read back");
            supersede(&standing.reads, &Chapters::new());
            standing.reads.clear();
        }
        let wanted = trimmed(wanted);
        if standing.is_new(&place, &wanted) {
            match refusal(&wanted, seals) {
                Some(why) => standing.refuse(&place, wanted, None, &why),
                None => match standing.begin(&place, &wanted, seals) {
                    Ok(coming) => self.stand_when_sealed(standing, place, wanted, coming),
                    Err(why) => {
                        let again = Some(Instant::now() + TRY_AGAIN_AFTER);
                        standing.refuse(&place, wanted, again, &why);
                    }
                },
            }
        }
        let reads = standing.reads.iter();
        reads
            .map(|c| c.as_ref().map(|c| (c.says.clone(), Arc::clone(&c.spot))))
            .collect()
    }

    /// What stood in `place` when the log was last written, being read back from it; and
    /// end what else of the slot's is there. Nothing unless the whole of it is there.
    fn read_back(&self, place: &Place, seals: &impl Seals) -> Chapters {
        let substrate = &self.store.substrate;
        let mut stood = Chapters::new();
        let recorded = recorded(&substrate.shared(), &key(substrate.node(), place));
        for (at, r) in recorded.into_iter().enumerate() {
            let Some(Recorded {
                knot,
                text,
                address,
            }) = r
            else {
                stood.push(None);
                continue;
            };
            let says = SpotText { knot, text };
            let back = match seals.check(at, &says) {
                Ok(()) => seals
                    .seal(format!("{}{at}", names(place)), &says, Some(address))
                    .map_err(|e| e.to_string()),
                Err(why) => Err(why),
            };
            match back {
                Ok((spot, address)) => stood.push(Some(Chapter {
                    says,
                    address,
                    spot,
                })),
                Err(why) => {
                    tracing::info!(
                        scope = %place.0,
                        slot = %place.1,
                        "what stood in the slot is not read back: spot {at}: {why}"
                    );
                    supersede(&stood, &Chapters::new());
                    stood.clear();
                    break;
                }
            }
        }
        let stands: Vec<StreamId> = stood
            .iter()
            .flatten()
            .map(|c| section_stream_id(c.address))
            .collect();
        let named = format!("{VIEW_SPOT_NAME_PREFIX}{}", names(place));
        if let Err(e) = substrate.end_section_streams_under(&named, &stands) {
            tracing::warn!("replaced view spots are still in the log: {e}");
        }
        stood
    }

    /// Have `coming`, the seal of `wanted`, stand in `place` once the whole of it is
    /// sealed.
    fn stand_when_sealed(
        &self,
        standing: &mut Standing,
        place: Place,
        wanted: Wanted,
        coming: Chapters,
    ) {
        standing.coming = true;
        let (all, shared) = (Arc::clone(&self.standing), self.store.substrate.shared());
        let (at, text, new) = (place.clone(), wanted.clone(), coming.clone());
        let key = key(self.store.substrate.node(), &place);
        let started = thread::Builder::new()
            .name("view-stands".into())
            .spawn(move || all.settle(&shared, key, at, text, new));
        if let Err(e) = started {
            standing.coming = false;
            supersede(&coming, &standing.reads);
            let again = Some(Instant::now() + TRY_AGAIN_AFTER);
            standing.refuse(
                &place,
                wanted,
                again,
                &format!("its seal did not start: {e}"),
            );
        }
    }
}

impl Standings {
    /// Wait for `coming` to be sealed, and have it stand in `place`, recorded under `key`;
    /// or leave it out when a spot of it could not be.
    fn settle(
        &self,
        shared: &SharedSubstrate,
        key: String,
        place: Place,
        wanted: Wanted,
        coming: Chapters,
    ) {
        let started = Instant::now();
        let failed = coming
            .iter()
            .flatten()
            .find_map(|c| c.spot.wait().err().map(|e| e.to_string()));
        if failed.is_none() {
            record(shared, key, &coming);
        }
        let gone = {
            let mut all = self.of.lock().unwrap();
            let standing = all.entry(place.clone()).or_default();
            standing.coming = false;
            match failed {
                None => {
                    tracing::info!(
                        scope = %place.0,
                        slot = %place.1,
                        waited_ms = started.elapsed().as_millis() as u64,
                        "a new text stands in the slot, and is read from each reader's next turn"
                    );
                    supersede(&standing.reads, &coming);
                    standing.refused = None;
                    std::mem::replace(&mut standing.reads, coming)
                }
                Some(why) => {
                    supersede(&coming, &standing.reads);
                    let again = Some(Instant::now() + TRY_AGAIN_AFTER);
                    standing.refuse(&place, wanted, again, &why);
                    coming
                }
            }
        };
        // What nobody reads goes with nothing locked.
        drop(gone);
    }
}
