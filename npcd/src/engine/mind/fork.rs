//! A request's fork of a character's trunk (`docs/fork_and_merge.md` §3): made
//! from the trunk's last sealed turn without waiting on the trunk, turned like
//! the trunk is — reasoning, then calls, under the character's whole catalog —
//! and merged back behind the trunk's head once its request is done.
//!
//! A fork is a conversation of its own while it works: its sections are its
//! own, reconciled as a trunk's are, and the answers to its acts ride at the
//! head of its next turn. It is durable, so a restart finds it and merges what
//! it sealed ([`Minds::settle_forks`]).

use candle_conversation::projection::DecodePriority;
use candle_conversation::Merged;

use super::viewing::with_staleness;
use super::*;
use crate::engine::talk::templates::Destination;
use crate::engine::view::Seen;

/// The metadata key a request's fork keeps its request under
/// ([`crate::engine::fork::record::Request`]) — and what marks a child of a
/// trunk as a request's fork, rather than the trunk's next generation.
pub const META_REQUEST: &str = "npc_request";

/// A fork, open while its request is worked.
pub struct Fork {
    live: Live,
    /// The forks this process is working, which this one leaves as it is
    /// dropped — merged, or cancelled with its character put down.
    working: Arc<LockFreeMap<u64, ()>>,
}

impl Fork {
    /// The fork's timeline: what its acts are known by, and what its terminal
    /// connection is held under.
    pub fn timeline(&self) -> TimelineId {
        self.live.sequence.timeline_id()
    }
}

impl Drop for Fork {
    fn drop(&mut self) {
        self.working.pin().remove(&self.timeline().raw());
    }
}

/// One turn of a fork.
pub struct ForkTurn<'a> {
    /// What the turn reads: the request's opening, or the answers to the
    /// fork's last acts with whatever has arrived since.
    pub text: &'a str,
    /// Where the fork stands, its acts the fork's ([`tools::Within::fork`]).
    pub within: &'a tools::Within,
    /// What the character's world says stands before it, `None` for a world
    /// that fills no view.
    pub seen: Option<&'a Seen>,
}

impl Minds {
    /// Fork `npc_id`'s trunk at its last sealed turn for the request kept as
    /// `request`, decoding at `band`.
    ///
    /// **It never waits on the trunk's turn**: it is made from what the trunk
    /// is forked from as of its last seal ([`Minds::fork_source_of`]), so a
    /// request is worked in seconds whatever the trunk is doing. Only a trunk
    /// that is not open yet is opened first.
    pub async fn open_fork(
        &self,
        npc_id: u64,
        persona: &Persona<'_>,
        mode: Mode,
        request: &str,
        band: DecodePriority,
    ) -> anyhow::Result<Fork> {
        let resident = self.resident_for(npc_id, persona, mode).await?;
        let source = self.fork_source_of(&resident);
        // The fork waits a moment for the snapshot its base turn sealed, on
        // this thread; off the runtime, so nothing else waits with it.
        let sequence = tokio::task::spawn_blocking(move || source.fork_continuing()).await??;
        sequence.set_metadata(META_REQUEST, request)?;
        sequence.set_band(Some(band));
        self.forks_working
            .pin()
            .insert(sequence.timeline_id().raw(), ());
        let stand_ins = self.stand_ins();
        Ok(Fork {
            live: Live {
                sequence,
                mission: Carried::behind(true, stand_ins.clone()),
                journal: Carried::behind(true, stand_ins),
                channels: Carried::new(true),
                journal_record: String::new(),
                pending: Vec::new(),
            },
            working: Arc::clone(&self.forks_working),
        })
    }

    /// One turn of `fork`: what the character reads and is shown is its
    /// trunk's — who it is, its mission and journal, what it can do from where
    /// it stands — and its `reply` the fork's, shaped by the response template
    /// of a private reply.
    pub async fn fork_turn(
        &self,
        fork: &mut Fork,
        npc_id: u64,
        persona: &Persona<'_>,
        turn: ForkTurn<'_>,
    ) -> anyhow::Result<Parsed> {
        let level = identity::Deliberation::default();
        let mut selection = self
            .prepare(&mut fork.live, npc_id, persona, turn.within)
            .await;
        self.show(&mut fork.live.sequence, persona, turn.seen).await;
        if let Some(p) = self.projection.load().as_ref() {
            p.templates.offer(&mut selection, Destination::Reply);
        }
        let grammar = self.grammar_for(level, Catalog::ROOM, turn.within);
        let options = TurnOptions {
            assistant_prefill: self.opening(level, grammar.is_some()),
            turn_grammar: grammar.map(TurnGrammar::of),
            sampling: Some(self.sampling_for(level)),
            tags: vec![dreams::tag(npc_id)],
            selection,
            ..Default::default()
        };
        // **What the fork may reach for is its character's**, from where it
        // stands: the bearing applied to the fork's own timeline before the
        // send, as the trunk's turn applies it to the trunk's. A scoped shared
        // group offers nothing to a timeline no bearing opened it to, so
        // without this a request's fork read none of the world, the guides or
        // the household — asked which dehumidifier was bought, Zen's fork
        // searched the web for it while the answer sat in its household layer.
        let scopes = self.scopes.load_full();
        let bearing = scopes.as_ref().map(|s| {
            s.apply(
                &self.engine,
                fork.timeline(),
                persona.personality,
                &turn.within.parts,
                turn.within.year,
            )
        });
        let response = fork
            .live
            .sequence
            .send_turn_with_options_async(&with_staleness(turn.text, turn.seen), options)
            .await?;
        if let Some(ev) = fork.live.sequence.projection_event(&response.stats) {
            let own = self
                .projected()
                .and_then(|p| {
                    let layers = &p.builder.schema().layers;
                    Some(layers.iter().find(|l| l.id == p.layer)?.name.clone())
                })
                .unwrap_or_default();
            tracing::info!(
                "npc {npc_id}: a fork recalled from beneath{} — {}",
                bearing
                    .as_deref()
                    .map(|b| format!(" at {b}"))
                    .unwrap_or_default(),
                recalled_said(&ev.selection.turns, &own, scopes.as_deref())
            );
        }
        Ok(act::parse(
            &response.text,
            &act_specs(Catalog::ROOM, turn.within),
        ))
    }

    /// Merge `fork` into `npc_id`'s trunk, behind its head
    /// (`docs/fork_and_merge.md` §5).
    ///
    /// The fork's slot goes first; its turns stay resident with it, since it is
    /// a splice source. The merge moves the trunk's tail, so it waits for the
    /// trunk's turn in flight to seal — which is short — and the trunk is
    /// forked from its new head after it. A trunk opened by this very merge has
    /// merged the fork already ([`Minds::settle_forks`]), and the merge asked
    /// for here places nothing twice.
    pub async fn merge(
        &self,
        npc_id: u64,
        persona: &Persona<'_>,
        mode: Mode,
        fork: Fork,
    ) -> anyhow::Result<Merged> {
        let timeline = fork.timeline();
        drop(fork);
        let resident = self.resident_for(npc_id, persona, mode).await?;
        let mut live = resident.conversation.lock().await;
        let merged = live.sequence.merge_fork(timeline)?;
        resident.forker.store(Arc::new(live.sequence.fork_source()));
        Ok(merged)
    }

    /// Whether `fork` is being worked in this process, so a trunk opened
    /// meanwhile leaves it to its own merge.
    pub(super) fn is_working(&self, fork: TimelineId) -> bool {
        self.forks_working.pin().contains_key(&fork.raw())
    }
}
