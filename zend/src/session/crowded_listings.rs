//! Backs `/v1/substrate/zend/files/crowded`: the knowledge base's crowded
//! listings and the files they lead, found in the live substrate and, on a
//! `DELETE`, retired so the ingest's next pass seals them again behind the
//! listings as they now read (`files::crowded_reseal`).

use std::collections::{BTreeSet, HashSet};

use candle_conversation::files::FileUnit;

use super::*;
use crate::api::substrate::CrowdedListings;
use crate::files::crowded_reseal::{led_by_crowded, listing_is_crowded, retire_path};
use crate::files::{records, unit_sections};

impl ZendSession {
    /// The folder listings that show a summary line, and the files they lead;
    /// with `retire`, each such file's members and record retired. `None`
    /// while the model is not loaded.
    pub fn crowded_listings(&self, retire: bool) -> Option<anyhow::Result<CrowdedListings>> {
        let state = self.inference.load_full()?;
        let conversation = &state.substrate;
        let tokenizer = state.engine.tokenizer();
        let decode = |tokens: &[u32]| tokenizer.decode(tokens, false).unwrap_or_default();
        let all = records::all(conversation);
        let mut folders: Vec<String> = all
            .iter()
            .filter(|r| r.unit == FileUnit::Folder)
            .filter(|r| {
                unit_sections::sections(conversation, &r.path, &r.blob, &decode).is_some_and(
                    |sections| {
                        let texts: Vec<String> =
                            sections.into_iter().filter_map(|s| s.text).collect();
                        listing_is_crowded(&r.path, &texts)
                    },
                )
            })
            .map(|r| r.path.clone())
            .collect();
        folders.sort();
        folders.dedup();
        let crowded: HashSet<String> = folders.iter().cloned().collect();
        let led = led_by_crowded(&all, &crowded);
        let mut retired_streams = 0;
        if retire {
            let paths: BTreeSet<&str> = led.iter().map(|r| r.path.as_str()).collect();
            for path in paths {
                match retire_path(conversation, path, "sealed behind a crowded listing") {
                    Ok(retired) => retired_streams += retired.streams,
                    Err(e) => return Some(Err(e)),
                }
            }
            tracing::info!(
                folders = folders.len(),
                files = led.len(),
                retired_streams,
                "the files sealed behind a crowded listing are retired; the next pass seals them again",
            );
        }
        Some(Ok(CrowdedListings {
            files: led.len(),
            retired_streams,
            folders,
        }))
    }
}
