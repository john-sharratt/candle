//! The set worked from the page (§14.1), by an admin: started, rehearsed,
//! paused and gone on with, begun again, skipped on, lent to a person and
//! given back, and stopped. Each is what ZenJ's tools ask, so the page can do
//! no more than they can. A start, a pause and a stop are the whole house's
//! ([`crate::party`]).

use chrono::Local;
use serde::Deserialize;

use super::api::{refused, No};
use super::asked::Came;
use super::{held, Page};
use crate::brain::run::Ask;
use crate::hands::Holder;
use crate::next::Source;
use crate::party::run::How;
use crate::rekordbox::control::Act;

/// What an admin asks.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case")]
pub(super) enum Set {
    /// Open rekordbox.
    Open,
    /// ZenJ the DJ, playing from `source`, for the night itself.
    Start { source: String },
    /// ZenJ the DJ, the night's clock set to `from`.
    Rehearse { from: String, source: String },
    /// Nothing played yet, a rehearsal back where it began.
    Again,
    /// The next in now.
    Skip,
    /// Another next.
    Another,
    /// The decks a person's until they are let alone.
    Lend,
    /// Lent decks ZenJ's again at once.
    Back,
    /// The decks stopped where they are, everything ready.
    Pause,
    /// Gone on with.
    Resume,
    /// The music stopped, and the house as it was before.
    Stop,
}

impl Page {
    /// What came of `set`, in a line for whoever asked.
    pub(super) async fn work(&self, set: Set) -> Result<String, No> {
        let live = self.dj.live.load_full();
        match set {
            Set::Open => match self.dj.rekordbox.act(Act::Open).await {
                Ok(_) => Ok("rekordbox is open. ZenJ sees the decks in about a minute.".into()),
                Err(why) => Err(refused(why)),
            },
            Set::Start { source } => self.start(&source, None),
            Set::Rehearse { from, source } => self.start(&source, Some(from)),
            Set::Pause => self.dj.party.pause().map_err(refused),
            Set::Resume => self.dj.party.resume().map_err(refused),
            Set::Again => {
                self.brain(|reply| Ask::Again { reply }).await?;
                Ok("From the top: this song plays on into the set's first.".into())
            }
            Set::Skip => self
                .brain(|reply| Ask::Skip { reply })
                .await?
                .map_err(refused),
            Set::Another => {
                let gone = self
                    .brain(|reply| Ask::Another { reply })
                    .await?
                    .map_err(refused)?;
                let mut requests = held(&self.requests);
                let waiting = requests.waiting(Local::now());
                for r in waiting.iter().filter(|r| r.track == gone.id) {
                    requests.settle(r.id, Came::Withdrawn).map_err(refused)?;
                }
                Ok(format!("Not {}: ZenJ is choosing another.", gone.title))
            }
            Set::Lend => self
                .brain(|reply| Ask::Lend { reply })
                .await?
                .map(|_| "The decks are yours. ZenJ is back once they are let alone.".into())
                .map_err(refused),
            Set::Back if !live.lent => Err(refused("The decks are not lent.")),
            Set::Back => {
                self.hand().await?;
                Ok("ZenJ has the decks again.".into())
            }
            Set::Stop => self.dj.party.stop().await.map_err(refused),
        }
    }

    /// The set for the whole house, playing from the service named `source`.
    fn start(&self, source: &str, rehearse: Option<String>) -> Result<String, No> {
        let source = Source::parse(source).ok_or_else(|| refused("Spotify or TIDAL?"))?;
        let how = How {
            source: Some(source),
            rehearse,
        };
        self.dj.party.start(how).map_err(refused)
    }

    /// The decks handed to ZenJ.
    async fn hand(&self) -> Result<(), No> {
        let holder = Holder::Zenj;
        self.brain(|reply| Ask::Hands { holder, reply }).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::{from_value, json, Value};

    use super::*;
    use crate::live::Live;
    use crate::page::api::tests::page;
    use crate::party::kept::Phase;

    fn set(body: Value) -> Set {
        from_value(body).unwrap()
    }

    /// The night as `holder` has it, rekordbox open or not.
    fn live(page: &Page, holder: Holder, lent: bool, rekordbox: bool) {
        page.dj.live.store(Arc::new(Live {
            holder,
            lent,
            rekordbox,
            ..Live::default()
        }));
    }

    /// **A start is the whole house's**, begun with rekordbox closed too, and
    /// stopped again before it plays.
    #[tokio::test]
    async fn a_start_is_the_whole_houses() {
        let (page, _folder, mut asks) = page();
        let start = json!({"do": "rehearse", "from": "20:00", "source": "tidal"});
        assert!(page.work(set(start.clone())).await.is_ok());
        assert_eq!(page.dj.party.phase(), Phase::Starting);
        assert!(page.work(set(start)).await.is_err());
        let brain = tokio::spawn(async move {
            while let Some(ask) = asks.recv().await {
                if let Ask::Stop { reply } = ask {
                    let _ = reply.send(Ok("Stopped.".into()));
                    return;
                }
            }
        });
        assert!(page.work(set(json!({"do": "stop"}))).await.is_ok());
        assert_eq!(page.dj.party.phase(), Phase::Stopping);
        brain.await.unwrap();
    }

    /// **What makes no sense now is refused before the brain hears of it.**
    #[tokio::test]
    async fn what_makes_no_sense_is_refused() {
        let (page, _folder, mut asks) = page();
        let start = json!({"do": "start", "source": "apple"});
        let No(_, why) = page.work(set(start)).await.unwrap_err();
        assert_eq!(why, "Spotify or TIDAL?");
        let No(_, why) = page.work(set(json!({"do": "pause"}))).await.unwrap_err();
        assert_eq!(why, "ZenJ does not have the decks.");
        live(&page, Holder::Human, false, true);
        let No(_, why) = page.work(set(json!({"do": "back"}))).await.unwrap_err();
        assert_eq!(why, "The decks are not lent.");
        assert!(asks.try_recv().is_err());
    }
}
