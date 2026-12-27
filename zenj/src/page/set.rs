//! The set worked from the page (§14.1), by an admin: started, rehearsed,
//! begun again, skipped on, lent to a person and given back, and stopped.
//! Each is what ZenJ's tools ask of the brain, so the page can do no more
//! than they can. None of it touches the stereo: only a person at the decks'
//! terminal takes that.

use chrono::Local;
use serde::Deserialize;

use super::api::{refused, No};
use super::asked::Came;
use super::{held, Page};
use crate::brain::run::Ask;
use crate::hands::Holder;
use crate::next::Source;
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
    /// The music stopped, and the decks a person's.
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
            Set::Start { .. } | Set::Rehearse { .. } if !live.rekordbox => {
                Err(refused("rekordbox is closed: open it first."))
            }
            Set::Start { .. } | Set::Rehearse { .. } if live.holder != Holder::Human => {
                Err(refused("ZenJ has the decks already."))
            }
            Set::Start { source } => {
                self.serve(&source).await?;
                self.hand().await?;
                Ok("ZenJ has the decks.".into())
            }
            Set::Rehearse { from, source } => {
                self.serve(&source).await?;
                let at = from.clone();
                self.brain(|reply| Ask::Rehearse { from, reply })
                    .await?
                    .map_err(refused)?;
                self.hand().await?;
                Ok(format!("Rehearsing the night from {at}."))
            }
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
            Set::Stop => self
                .brain(|reply| Ask::Stop { reply })
                .await?
                .map_err(refused),
        }
    }

    /// The decks played from the service named `source`.
    async fn serve(&self, source: &str) -> Result<(), No> {
        let source = Source::parse(source).ok_or_else(|| refused("Spotify or TIDAL?"))?;
        self.brain(|reply| Ask::Serve { source, reply })
            .await?
            .map(|_| ())
            .map_err(refused)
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

    /// **A rehearsal sets the service, then the clock, then hands the decks
    /// over**: were they ZenJ's before the clock was set, the night would be
    /// taken for the real one. Started for real, no clock is set.
    #[tokio::test]
    async fn a_rehearsal_is_one_before_zenj_has_the_decks() {
        let (page, _folder, mut asks) = page();
        live(&page, Holder::Human, false, true);
        let brain = tokio::spawn(async move {
            let mut heard = Vec::new();
            while let Some(ask) = asks.recv().await {
                heard.push(match ask {
                    Ask::Serve { source, reply } => {
                        let _ = reply.send(Ok(String::new()));
                        format!("serve {}", source.name())
                    }
                    Ask::Rehearse { from, reply } => {
                        let _ = reply.send(Ok(String::new()));
                        format!("rehearse {from}")
                    }
                    Ask::Hands { holder, reply } => {
                        let _ = reply.send(String::new());
                        format!("hands {}", holder.name())
                    }
                    _ => "another".into(),
                });
            }
            heard
        });
        let rehearse = json!({"do": "rehearse", "from": "20:00", "source": "tidal"});
        let said = page.work(set(rehearse)).await;
        assert_eq!(said.ok().unwrap(), "Rehearsing the night from 20:00.");
        let start = json!({"do": "start", "source": "spotify"});
        assert!(page.work(set(start)).await.is_ok());
        drop(page);
        assert_eq!(
            brain.await.unwrap(),
            [
                format!("serve {}", Source::Tidal.name()),
                "rehearse 20:00".into(),
                "hands zenj".into(),
                format!("serve {}", Source::Spotify.name()),
                "hands zenj".into(),
            ]
        );
    }

    /// **What makes no sense now is refused before the brain hears of it.**
    #[tokio::test]
    async fn what_makes_no_sense_is_refused() {
        let (page, _folder, mut asks) = page();
        let start = json!({"do": "start", "source": "tidal"});
        live(&page, Holder::Human, false, false);
        let No(_, why) = page.work(set(start.clone())).await.unwrap_err();
        assert_eq!(why, "rekordbox is closed: open it first.");
        live(&page, Holder::Zenj, false, true);
        let No(_, why) = page.work(set(start)).await.unwrap_err();
        assert_eq!(why, "ZenJ has the decks already.");
        live(&page, Holder::Human, false, true);
        let No(_, why) = page.work(set(json!({"do": "back"}))).await.unwrap_err();
        assert_eq!(why, "The decks are not lent.");
        assert!(asks.try_recv().is_err());
    }
}
