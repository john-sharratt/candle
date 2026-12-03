//! The house's terminals, worked by a person through the MCP
//! (`docs/zen_everywhere.md` §5.2): the same terminals a mind with no body
//! reaches, listed, connected to and worked the same way.
//!
//! **The connection is the person's, not the world's.** What a person is
//! connected to is held by their client — the MCP session the conversation
//! opened — and handed in with every call; nothing here writes it anywhere.
//! What the world keeps is only what is real and the same for everyone: the
//! devices, the names they go by, what pairing earned, who is home.
//!
//! **One path for both.** Every verb runs through the code Zen's acts run
//! through (`authority::terminals`' `work`), so a device worked here is worked
//! as Zen works it. What a person does not have is what belongs to a mind:
//! resting, the missions a worked terminal is recorded against, and being told
//! what a terminal raised.

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::engine::act::Act;
use crate::engine::runtime::Runtime;
use crate::engine::terminal::verbs::{self, verbs};
use crate::engine::terminal::{welcome, Kind, Terminal};
use crate::engine::tools::by_name;
use crate::world::Hosted;

impl Runtime {
    /// World `world`, when this member writes it: where its terminals are
    /// worked.
    fn home(&self, world: &str) -> Result<Arc<Hosted>, String> {
        let hosted = self
            .hosted
            .get(world)
            .ok_or_else(|| format!("There is no world `{world}`."))?;
        match self.standing.writes(world) {
            true => Ok(hosted),
            false => Err(format!(
                "World `{world}` is not run on this member just now; ask again in a moment."
            )),
        }
    }

    /// The terminal `connected` names in `hosted`, if it still stands.
    fn still_there(&self, hosted: &Hosted, connected: Option<&str>) -> Option<Terminal> {
        self.terminal_named(hosted, connected?)
    }

    /// The verbs a connection to `now` brings in `hosted`.
    fn home_verbs(&self, hosted: &Hosted, now: Option<Terminal>) -> Vec<verbs::Verb> {
        let machines = self.machines();
        let on_cluster = self.standing.member().is_some();
        hosted.sim(|s| verbs(s, &machines, on_cluster, now))
    }

    /// Every terminal of `world`, and what the caller — connected to
    /// `connected` — is connected to.
    pub async fn home_terminal_list(
        &self,
        world: &str,
        connected: Option<&str>,
    ) -> Result<String, String> {
        let hosted = self.home(world)?;
        let (_, listed) = self.list_terminals(&hosted, "home_terminal_connect").await;
        let now = match self.still_there(&hosted, connected) {
            Some(t) => format!("You are connected to {}.", t.name),
            None => "You are connected to nothing.".to_string(),
        };
        Ok(format!("{listed}\n{now}"))
    }

    /// The terminal of `world` called `terminal`, to be connected to in place
    /// of `was`: its name, for the caller to hold, and what it is with its
    /// verbs.
    pub async fn home_terminal_connect(
        &self,
        world: &str,
        terminal: &str,
        was: Option<&str>,
    ) -> Result<(String, String), String> {
        let hosted = self.home(world)?;
        let t = self.reach_terminal(&hosted, terminal).await?;
        // Connecting to the decks brings rekordbox up and takes the stereo;
        // connecting elsewhere lets the decks go.
        let opened = match (&t.kind, was) {
            (Kind::Decks, _) => format!("\n\n{}", self.decks_connected().await),
            (_, Some(was)) => self
                .let_go_of(&hosted, was)
                .await
                .map(|line| format!("\n\n{line}"))
                .unwrap_or_default(),
            (_, None) => String::new(),
        };
        let told = format!(
            "{}{opened}\n\n{}",
            hosted.sim(|s| welcome(&t, s)),
            verbs::render(&self.home_verbs(&hosted, Some(t.clone())))
        );
        Ok((t.name, told))
    }

    /// What letting go of `was` in `world` does: the stereo put back when
    /// it is the decks; nothing to say otherwise.
    pub async fn home_terminal_let_go(&self, world: &str, was: &str) -> Option<String> {
        let hosted = self.home(world).ok()?;
        self.let_go_of(&hosted, was).await
    }

    /// Take verb `act` with `args` on `connected` in `world` — or, connected
    /// or not, survey the house network. Refused, with the verbs there are,
    /// when the connection brings no such verb.
    pub async fn home_terminal_act(
        &self,
        world: &str,
        connected: Option<&str>,
        act: &str,
        args: Map<String, Value>,
    ) -> Result<String, String> {
        let hosted = self.home(world)?;
        let now = self.still_there(&hosted, connected);
        let offered = self.home_verbs(&hosted, now.clone());
        let Some(tool) = by_name(act).filter(|_| verbs::offers(&offered, act)) else {
            let at = match &now {
                Some(t) => format!("Connected to {}, there is no `{act}`.", t.name),
                None => format!(
                    "There is no `{act}` with nothing connected: `home_terminal_connect` first."
                ),
            };
            return Err(format!("{at}\n\n{}", verbs::render(&offered)));
        };
        let act = Act {
            tool: tool.name,
            args,
        };
        let (landed, answer) = match (act.tool, now) {
            ("survey_network", _) => self.survey_house(&hosted).await,
            (_, Some(terminal)) => self.work(&hosted, &terminal, &act).await,
            (_, None) => (false, "You are connected to nothing.".into()),
        };
        match landed {
            true => Ok(answer),
            false => Err(answer),
        }
    }
}
