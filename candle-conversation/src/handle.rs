use crate::cancel::CancelToken;
use crate::decoded_text::{decode_text, Delimiters};
use crate::error::ConversationError;
use crate::recurrent_span::ReplyRows;
use crate::scheduler::exported_state::ExportedState;
use crate::text_stream::TextStream;
use crate::token_buffer::TokenBuffer;
use crate::turn_text::TurnText;
use crate::TurnStats;
use flume::{Receiver, RecvTimeoutError};
use futures_core::Stream;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long a background wait lets its turn stand still — no token decoded,
/// no prefill layer run, nothing ahead of it run — before it gives the turn up
/// ([`ConversationError::TurnStalled`]). Measured from the turn's last
/// movement ([`TurnHandle::moves`]), not its start, so a long decode, a long
/// prefill, or a long wait behind prefill work that is running never reaches
/// it: only a turn the card has not admitted while nothing ahead of it moved,
/// or has lost, does.
pub const STALL: Duration = Duration::from_secs(60);

/// Handle to an in-flight inference turn. Returned by [`crate::Sequence::submit_turn`].
///
/// The caller can block for the full response, stream token-by-token, or poll
/// non-blocking. If the handle is dropped before `Done` is received, the
/// scheduler detects the closed channel and stops decode at the next step.
///
/// The view sequence backing this turn is owned and auto-finalized by the
/// scheduler.  The caller never sees the view's `SequenceId`.
pub struct TurnHandle {
    rx: Receiver<TurnEvent>,
}

impl TurnHandle {
    pub(crate) fn new(rx: Receiver<TurnEvent>) -> Self {
        Self { rx }
    }

    /// The channel the turn's events arrive on, for a wait over several turns
    /// ([`crate::FinishOrder`]).
    pub(crate) fn receiver(&self) -> &Receiver<TurnEvent> {
        &self.rx
    }

    /// Classify one event on the way to completion: `Some` settles the wait —
    /// the turn's response or its error — and `None` is an intermediate event
    /// the waiters consume silently. Every wait (`wait`, `wait_cancellable`,
    /// `wait_async`) reads events through this, so a change to what ends a
    /// turn reaches the blocking and async callers together or not at all.
    pub(crate) fn settle(event: TurnEvent) -> Option<crate::Result<TurnResponse>> {
        match event {
            TurnEvent::Done(response) => Some(Ok(response)),
            TurnEvent::Error(e) => Some(Err(e)),
            _ => None,
        }
    }

    /// Whether `event` is the turn doing work, or the work it waits behind
    /// doing it: a token decoded, a prefill chunk or layer run, a wait behind a
    /// prefill window that ran ([`TurnEvent::PrefillQueued`] with
    /// `ahead_moved`), or the turn ending. A turn told it still waits with
    /// nothing ahead of it moving has not moved, and neither has one reporting
    /// its statistics — a turn never admitted is told it waits once a second,
    /// and counted as moving it would never stall.
    pub(crate) fn moves(event: &TurnEvent) -> bool {
        matches!(
            event,
            TurnEvent::Token(_)
                | TurnEvent::PrefillProgress { .. }
                | TurnEvent::PrefillLayers { .. }
                | TurnEvent::PrefillQueued {
                    ahead_moved: true,
                    ..
                }
                | TurnEvent::Done(_)
                | TurnEvent::Error(_)
        )
    }

    /// Block until the turn completes. Returns the full response.
    ///
    /// Token and PrefillProgress events are consumed silently.
    /// Does **not** consume the handle — pass it to `finish_turn` afterwards.
    pub fn wait(&self) -> crate::Result<TurnResponse> {
        loop {
            match self.rx.recv() {
                Ok(event) => {
                    if let Some(settled) = Self::settle(event) {
                        return settled;
                    }
                }
                Err(_) => return Err(ConversationError::SchedulerGone),
            }
        }
    }

    /// Block until the turn completes, but abandon the wait if a graceful
    /// shutdown latches `cancel` — the token of the substrate the turn belongs
    /// to — or once the turn has not moved ([`Self::moves`]) for [`STALL`].
    /// Used by the background decode-waits — ingest, calibration
    /// ([`crate::Sequence::ingest_scope_roundtrip_indices`]) — so a Ctrl-C
    /// mid-ingest doesn't have to wait out the in-flight summary decode, and so
    /// a turn the card never admits ends its wait instead of holding the
    /// unit's lease for as long as the card stays full.
    ///
    /// On cancel this returns [`ConversationError::IngestCancelled`], and on a
    /// stall [`ConversationError::TurnStalled`], WITHOUT consuming the handle;
    /// the caller drops it, and the scheduler — seeing the closed channel —
    /// withdraws the turn's prefill or stops its decode at the next step and
    /// auto-finalizes the view slot (see the type-level docs). The poll cadence
    /// only bounds how long after the flag flips the wait returns; it does not
    /// busy-spin, since `recv_timeout` still delivers `Done`/`Token`/etc.
    /// events the moment they arrive.
    pub fn wait_cancellable(&self, cancel: &CancelToken) -> crate::Result<TurnResponse> {
        self.wait_moving(cancel, STALL)
    }

    /// [`Self::wait_cancellable`] with the stall limit given.
    fn wait_moving(&self, cancel: &CancelToken, stall: Duration) -> crate::Result<TurnResponse> {
        let poll = Duration::from_millis(100).min(stall);
        let mut moved = Instant::now();
        loop {
            match self.rx.recv_timeout(poll) {
                Ok(event) => {
                    if Self::moves(&event) {
                        moved = Instant::now();
                    }
                    if let Some(settled) = Self::settle(event) {
                        return settled;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(ConversationError::SchedulerGone)
                }
            }
            // Every time round, not only on a quiet poll: a turn told once a
            // second that it still waits never lets a poll go quiet.
            if cancel.is_cancelled() {
                return Err(ConversationError::IngestCancelled);
            }
            if moved.elapsed() >= stall {
                return Err(ConversationError::TurnStalled {
                    secs: stall.as_secs(),
                });
            }
        }
    }

    /// Iterate over events as they arrive (blocking iterator).
    ///
    /// Yields `PrefillProgress`, `Token`, `AttentionStats`, and finally
    /// `Done` or `Error`. The iterator ends after `Done`/`Error` or if
    /// the scheduler drops the sender.
    ///
    /// Does **not** consume the handle — pass it to `finish_turn` afterwards.
    pub fn stream(&self) -> impl Iterator<Item = TurnEvent> + '_ {
        self.rx.iter()
    }

    /// Non-blocking poll. Returns `None` if no event is ready yet.
    pub fn try_recv(&self) -> Option<TurnEvent> {
        self.rx.try_recv().ok()
    }

    /// Await the turn's completion without holding a thread — [`Self::wait`]'s
    /// async counterpart. Identical event handling, identical result: the same
    /// channel serves both, so which one a caller uses is a property of the
    /// caller, not of the turn.
    ///
    /// Cancelling one turn is dropping the [`TurnHandle`]: a task that owns
    /// the handle and is aborted drops it, the scheduler sees the closed
    /// channel, and decode stops at its next step (see the type-level docs).
    /// Dropping only this future while the handle lives abandons nothing —
    /// exactly as returning early from a blocking `wait` would not. A
    /// substrate's ingest shutdown latch is a different cancellation, and
    /// [`Self::wait_cancellable_async`] is the wait that honours it.
    pub async fn wait_async(&self) -> crate::Result<TurnResponse> {
        loop {
            match self.rx.recv_async().await {
                Ok(event) => {
                    if let Some(settled) = Self::settle(event) {
                        return settled;
                    }
                }
                Err(_) => return Err(ConversationError::SchedulerGone),
            }
        }
    }

    /// The event stream as an async [`Stream`] — [`Self::stream`]'s async
    /// counterpart. Yields the same events in the same order; the stream ends
    /// when the scheduler drops its sender, which it does after `Done`/`Error`
    /// when the turn's view is finalized.
    ///
    /// Does **not** consume the handle — pass it to `finish_turn` afterwards.
    pub fn stream_async(&self) -> impl Stream<Item = TurnEvent> + '_ {
        self.rx.stream()
    }

    /// Await this turn's next event — one step of [`Self::stream_async`], for a
    /// caller holding several handles who wants whichever of them speaks first
    /// (`futures::future::select_all` over these). `None` when the scheduler
    /// has dropped its sender and the turn has nothing more to say.
    pub async fn next_event_async(&self) -> Option<TurnEvent> {
        self.rx.recv_async().await.ok()
    }

    /// [`Self::wait_cancellable`]'s async counterpart: await the turn, but
    /// resolve with [`ConversationError::IngestCancelled`] the moment a
    /// graceful shutdown latches `cancel` — woken by the latch itself rather
    /// than found on a poll cadence, because the executors that drive the
    /// ingest waits (`futures::executor::block_on` on a loader or worker
    /// thread) have no timer to poll it on.
    ///
    /// On cancel the handle is NOT consumed; the caller drops it, and the
    /// scheduler — seeing the closed channel — stops decode at its next step.
    pub async fn wait_cancellable_async(
        &self,
        cancel: &CancelToken,
    ) -> crate::Result<TurnResponse> {
        use std::future::Future;
        use std::task::Poll;
        loop {
            let mut recv = std::pin::pin!(self.rx.recv_async());
            let mut cancel = std::pin::pin!(cancel.wait());
            // The event wins a tie: a decode that finished as the shutdown
            // arrived is a real response, and taking it leaves nothing in
            // flight to unwind.
            let raced = std::future::poll_fn(|cx| {
                if let Poll::Ready(received) = recv.as_mut().poll(cx) {
                    return Poll::Ready(Some(received));
                }
                if cancel.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(None);
                }
                Poll::Pending
            })
            .await;
            match raced {
                None => return Err(ConversationError::IngestCancelled),
                Some(Err(_)) => return Err(ConversationError::SchedulerGone),
                Some(Ok(event)) => {
                    if let Some(settled) = Self::settle(event) {
                        return settled;
                    }
                }
            }
        }
    }
}

/// Events sent from the scheduler to the caller during a turn.
pub enum TurnEvent {
    /// The formatted text that was actually submitted for prefill.
    /// Includes user turn markup and the assistant start. On a suppressed turn
    /// it also carries whichever half of `Dialect::thinking_suppression` that
    /// family uses — the `/no_think` switch in the user turn, or an already-closed
    /// `<think></think>` block after the assistant header. This is the exact
    /// string tokenized and sent to the model.
    Prefill(String),

    /// Prefill progress (for visibility into long prefills).
    PrefillProgress {
        /// Tokens processed so far.
        tokens_done: usize,
        /// Total tokens to prefill.
        tokens_total: usize,
    },

    /// The turn's prefill is waiting: it has made no progress for
    /// `waiting_ms`, and this much work stands ahead of it. Sent once a second
    /// while it waits, so a caller can say why nothing is happening rather than
    /// look hung (`scheduler::prefill_wait`).
    PrefillQueued {
        /// Prompt tokens the scheduler will run before this turn's next row:
        /// the creep cohort in flight and the waiting work of at least this
        /// turn's band that came before it.
        ahead_tokens: usize,
        /// Turns and ingests among that work.
        ahead_turns: usize,
        /// Since the turn last made progress, or since it was queued.
        waiting_ms: u64,
        /// Whether the scheduler ran a prefill window since the turn was last
        /// told: the work ahead of it moved.
        ahead_moved: bool,
    },

    /// The turn's current chunk ran through the model's layers this far in a
    /// window that stopped short of the last: a creep cohort beside decode
    /// advances a few layers a window, and the chunk lands
    /// ([`TurnEvent::PrefillProgress`]) once it has run them all.
    PrefillLayers {
        /// Layers the chunk has run.
        layers_done: usize,
        /// Layers it runs in all.
        layers_total: usize,
    },

    /// A raw token ID (streamed during generation).
    ///
    /// The caller is responsible for decoding tokens into text using a
    /// [`TokenDecoder`]. This allows the caller to accumulate tokens
    /// and re-decode the full buffer on each arrival, which correctly
    /// handles multi-byte sequences (emoji, flag sequences, CJK) that
    /// BPE byte-fallback tokenizers produce as individual byte tokens.
    Token(u32),

    /// Generation complete. Contains the full response.
    Done(TurnResponse),

    /// The recurrent rows of the span this turn armed for capture
    /// ([`TurnOptions::recurrent_spans`](crate::TurnOptions::recurrent_spans)),
    /// sent once its prefill has run every recurrent layer, before `Done`.
    RecurrentCapture(Arc<ReplyRows>),

    /// A projection event: emitted once at each mid-decode reprojection, when
    /// the scheduler rebuilds the view against fresh provenance scores. Carries
    /// the materialized-context composition that reprojection selected plus the
    /// decode throughput of the span that just completed — the GUI drops a
    /// timeline dot per event (docs/zend_ui_redesign.md §2.3).
    Projection(crate::projection::ProjectionEvent),

    /// Something went wrong.
    Error(ConversationError),

    /// A decode health check triggered and the sequence was aborted early.
    ///
    /// Contains a human-readable description of the degradation that was
    /// detected. Emitted just before the final [`TurnEvent::Done`] event.
    ///
    /// Only generated when the `decode-health` feature is enabled and
    /// [`DecodeHealthConfig::enabled`](crate::config::DecodeHealthConfig::enabled)
    /// is `true`.
    HealthWarning(String),
}

/// Per-seal payload attached to [`TurnResponse`] when the scheduler
/// completes a turn or section that wrote into the substrate.
///
/// `None` for paths that don't seal-and-write (RULER eval,
/// summarisation).  When `Some`, the substrate already holds the new
/// turn or section by the time the conversation receives `Done`; the
/// payload exists so the conversation can run its post-seal
/// follow-ups (cold-store persistence) without a second round-trip to
/// the scheduler.
pub struct SealResult {
    /// Total sealed-block count for the parent slot **after** the seal
    /// advance.
    pub block_count: usize,
    /// First block index of this turn or section in the parent's
    /// block table.
    pub block_from: usize,
    /// One-past-last block index of this turn or section.
    pub block_to: usize,
    /// Total tokens in this turn or section
    /// (`parent.chunks[block_from..block_to].iter().map(.token_count).sum()`).
    pub turn_token_count: usize,
    /// Chunk size in tokens (mirrors the scheduler's chunk_size).
    pub chunk_size: usize,
    /// The substrate `TurnIndex` this seal recorded (`SealAction::Turn`
    /// only; `None` for section seals).  Callers keying per-turn persists
    /// (staged projection events) MUST use this rather than
    /// `turn_count - 1`: the async summariser appends its node turns to
    /// the same timeline, so counting races.
    pub turn_index: Option<u32>,
    /// The recurrent state the section's prefill ended on, for a section that
    /// was given the state it starts from — the state a section continuing it
    /// starts from in turn. `None` for a turn, for a section given no start,
    /// and for a model with no recurrent state.
    pub end_state: Option<ExportedState>,
}

/// Complete response from a turn.
pub struct TurnResponse {
    /// The assistant's generated text.
    pub text: String,

    /// `text`, split where the model wrote tags: the written half and every
    /// control token as markup, every run of ordinary tokens as literal (see
    /// [`crate::decoded_text`]). What a reader of the answer's markup — a tool
    /// call planner — reads, since `text` alone cannot tell a tag from its
    /// quotation.
    pub answer: TurnText,

    /// Token IDs generated.
    pub token_ids: TokenBuffer,

    /// Generation statistics.
    pub stats: TurnStats,

    /// Seal payload — present when the scheduler did a substrate
    /// write for this turn / section.  `None` for raw paths
    /// (RULER, summarisation).
    pub seal: Option<SealResult>,
}

// ────────────────────────────────────────────────────────────────────────────
// TokenDecoder — public utility for callers to decode token IDs
// ────────────────────────────────────────────────────────────────────────────

/// Decodes token IDs into text strings.
///
/// Wraps the tokenizer and abstracts away BPE details. A finished run of ids
/// is [`decode`](TokenDecoder::decode)d whole; a round being streamed goes
/// through [`stream`](TokenDecoder::stream), which decodes each token as it
/// arrives instead of the whole round again.
///
/// # Example — streaming a round's text
///
/// ```ignore
/// let decoder = engine.token_decoder();
/// let mut text = decoder.stream();
/// for event in handle.stream() {
///     if let TurnEvent::Token(id) = event {
///         let from = text.push(id);
///         // `&text.text()[from..]` is what this token released
///     }
/// }
/// ```
#[derive(Clone)]
pub struct TokenDecoder {
    tokenizer: Arc<tokenizers::Tokenizer>,
    delimiters: Delimiters,
}

impl TokenDecoder {
    /// A decoder over a shared tokenizer, leaving `delimiters` out of its text.
    pub fn new(tokenizer: Arc<tokenizers::Tokenizer>, delimiters: Delimiters) -> Self {
        Self {
            tokenizer,
            delimiters,
        }
    }

    /// Decode token IDs into text: every token but the delimiters
    /// ([`Delimiters`]) — a reasoning or tool tag kept whatever the tokenizer
    /// flags it.
    pub fn decode(&self, tokens: &[u32]) -> String {
        decode_text(&self.tokenizer, tokens, self.delimiters.ids()).unwrap_or_default()
    }

    /// Decode token IDs into text, every token verbatim, the delimiters too.
    pub fn decode_with_special(&self, tokens: &[u32]) -> String {
        self.tokenizer.decode(tokens, false).unwrap_or_default()
    }

    /// A round's text decoded token by token, each step costing what it adds
    /// ([`TextStream`]) — the delimiters left out, as [`Self::decode`] leaves
    /// them.
    pub fn stream(&self) -> TextStream<'_> {
        TextStream::new(&self.tokenizer, self.delimiters.ids())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use candle_transformers::models::batched_inference::SequenceStats;
    use futures::executor::block_on;
    use futures::StreamExt;

    pub(crate) fn response(text: &str) -> TurnResponse {
        TurnResponse {
            text: text.to_string(),
            answer: TurnText::literal(text),
            token_ids: TokenBuffer::new(),
            stats: TurnStats {
                prefill_ms: 0.0,
                decode_ms: 0.0,
                total_ms: 0.0,
                tokens_generated: 0,
                tokens_per_second: 0.0,
                prefill_token_count: 0,
                turn_prefill_tokens: 0,
                context_tokens: 0,
                finish: Default::default(),
                experience: Vec::new(),
                sequence: SequenceStats::default(),
            },
            seal: None,
        }
    }

    /// A handle whose channel already holds `events` with the sender dropped —
    /// the state a finished turn leaves for a late reader. Every test that
    /// does not need a live sender builds its handle here, so the event shape
    /// is written once.
    fn handle_with(events: Vec<TurnEvent>) -> TurnHandle {
        let (tx, rx) = flume::unbounded();
        for event in events {
            tx.send(event).unwrap();
        }
        TurnHandle::new(rx)
    }

    /// The events one completed turn produces, in order.
    fn one_turn() -> Vec<TurnEvent> {
        vec![
            TurnEvent::Prefill("prompt".into()),
            TurnEvent::PrefillProgress {
                tokens_done: 1,
                tokens_total: 2,
            },
            TurnEvent::Token(7),
            TurnEvent::Done(response("the answer")),
        ]
    }

    /// §5 of `docs/async_wave_submission.md`: a turn awaited with `wait_async`
    /// on a current-thread executor completes with the same response a
    /// blocking `wait` gives — same event handling, same consumption of the
    /// intermediate events.
    #[test]
    fn wait_async_returns_what_a_blocking_wait_returns() {
        let blocking = handle_with(one_turn()).wait().unwrap();
        let awaited = block_on(handle_with(one_turn()).wait_async()).unwrap();
        assert_eq!(blocking.text, "the answer");
        assert_eq!(awaited.text, blocking.text);
    }

    /// The error paths agree too: an `Error` event surfaces as `Err` from
    /// both, and a scheduler that is gone (sender dropped with no `Done`)
    /// reads as `SchedulerGone` from both.
    #[test]
    fn wait_async_agrees_with_wait_on_the_error_paths() {
        let failed = |handle_err: crate::Result<TurnResponse>| match handle_err {
            Err(ConversationError::Channel(msg)) => msg,
            Err(e) => panic!("expected the turn's own error, got {e:?}"),
            Ok(_) => panic!("expected the turn's own error, got a response"),
        };
        let boom = || vec![TurnEvent::Error(ConversationError::Channel("boom".into()))];
        let blocking = failed(handle_with(boom()).wait());
        let awaited = failed(block_on(handle_with(boom()).wait_async()));
        assert_eq!(blocking, "boom");
        assert_eq!(awaited, blocking);

        assert!(matches!(
            handle_with(Vec::new()).wait(),
            Err(ConversationError::SchedulerGone)
        ));
        assert!(matches!(
            block_on(handle_with(Vec::new()).wait_async()),
            Err(ConversationError::SchedulerGone)
        ));
    }

    /// §5: a blocking and an async receiver on the same kind of channel both
    /// see every event, in order.
    #[test]
    fn blocking_and_async_streams_see_every_event_in_order() {
        let ids: Vec<u32> = (0..100).collect();
        let tokens = || ids.iter().map(|&id| TurnEvent::Token(id)).collect();

        let handle = handle_with(tokens());
        let got_blocking: Vec<u32> = handle
            .stream()
            .filter_map(|e| match e {
                TurnEvent::Token(id) => Some(id),
                _ => None,
            })
            .collect();

        let handle = handle_with(tokens());
        let got_async: Vec<u32> = block_on(
            handle
                .stream_async()
                .filter_map(|e| async move {
                    match e {
                        TurnEvent::Token(id) => Some(id),
                        _ => None,
                    }
                })
                .collect(),
        );

        assert_eq!(got_blocking, ids);
        assert_eq!(got_async, ids);
    }

    /// The cancellation signal is the HANDLE's drop, not the future's: the
    /// scheduler stops a decode when its event send fails. Dropping an
    /// unfinished `wait_async` future while the handle lives abandons nothing;
    /// dropping the handle is what closes the channel the scheduler watches.
    /// (`send_turn_with_options_async`'s future owns its handle, so aborting a
    /// task that is awaiting it drops both — the drop IS the cancel.)
    #[test]
    fn dropping_the_handle_not_the_future_closes_the_channel() {
        let (tx, rx) = flume::unbounded();
        let handle = TurnHandle::new(rx);
        {
            let fut = handle.wait_async();
            drop(fut);
        }
        tx.send(TurnEvent::Token(1))
            .expect("the handle is alive, so the scheduler's send still lands");
        drop(handle);
        assert!(
            tx.send(TurnEvent::Token(2)).is_err(),
            "with the handle gone the send must fail — that failure is the \
             scheduler's stop signal"
        );
    }

    fn queued() -> TurnEvent {
        TurnEvent::PrefillQueued {
            ahead_tokens: 1,
            ahead_turns: 1,
            waiting_ms: 1_000,
            ahead_moved: false,
        }
    }

    /// **A turn told only that it waits stalls**: being queued is not moving,
    /// so a turn the card never admits ends its wait — told it waits more
    /// often than the wait polls, so no poll is ever quiet.
    #[test]
    fn a_turn_only_ever_queued_stalls() {
        let (tx, rx) = flume::unbounded();
        let handle = TurnHandle::new(rx);
        let stall = Duration::from_millis(300);
        let feeder = std::thread::spawn(move || {
            while tx.send(queued()).is_ok() {
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        let started = Instant::now();
        let got = handle.wait_moving(&CancelToken::new(), stall);
        assert!(matches!(got, Err(ConversationError::TurnStalled { .. })));
        assert!(started.elapsed() < Duration::from_secs(2));
        drop(handle);
        feeder.join().unwrap();
    }

    /// **A turn that keeps moving never stalls**, however long it runs: tokens
    /// arriving more often than the limit carry it past many limits to its end.
    #[test]
    fn a_turn_that_keeps_moving_never_stalls() {
        let (tx, rx) = flume::unbounded();
        let handle = TurnHandle::new(rx);
        let stall = Duration::from_millis(300);
        let feeder = std::thread::spawn(move || {
            for i in 0..12 {
                tx.send(TurnEvent::Token(i)).unwrap();
                std::thread::sleep(Duration::from_millis(100));
            }
            tx.send(TurnEvent::PrefillProgress {
                tokens_done: 1,
                tokens_total: 2,
            })
            .unwrap();
            std::thread::sleep(Duration::from_millis(100));
            tx.send(TurnEvent::Done(response("finished"))).unwrap();
        });
        let got = handle.wait_moving(&CancelToken::new(), stall).unwrap();
        assert_eq!(got.text, "finished", "ran for ~1.4 s against a 0.3 s limit");
        feeder.join().unwrap();
    }

    /// What moves a turn: a token, a prefill chunk, its end. Being queued and
    /// what it was prefilled with do not.
    #[test]
    fn what_moves_a_turn() {
        assert!(TurnHandle::moves(&TurnEvent::Token(1)));
        assert!(TurnHandle::moves(&TurnEvent::PrefillProgress {
            tokens_done: 0,
            tokens_total: 1
        }));
        assert!(TurnHandle::moves(&TurnEvent::Done(response("x"))));
        assert!(TurnHandle::moves(&TurnEvent::PrefillLayers {
            layers_done: 1,
            layers_total: 40
        }));
        assert!(TurnHandle::moves(&TurnEvent::PrefillQueued {
            ahead_tokens: 1,
            ahead_turns: 1,
            waiting_ms: 1_000,
            ahead_moved: true,
        }));
        assert!(!TurnHandle::moves(&queued()));
        assert!(!TurnHandle::moves(&TurnEvent::Prefill("p".into())));
    }

    /// **A turn waiting behind work that moves never stalls**, however long
    /// it waits: told once a second that a window ran ahead of it, for far
    /// longer than the limit, it carries on to its end.
    #[test]
    fn a_turn_behind_moving_work_never_stalls() {
        let (tx, rx) = flume::unbounded();
        let handle = TurnHandle::new(rx);
        let stall = Duration::from_millis(300);
        let feeder = std::thread::spawn(move || {
            for waited in 0..12u64 {
                tx.send(TurnEvent::PrefillQueued {
                    ahead_tokens: 1,
                    ahead_turns: 1,
                    waiting_ms: waited * 100,
                    ahead_moved: true,
                })
                .unwrap();
                std::thread::sleep(Duration::from_millis(100));
            }
            tx.send(TurnEvent::Done(response("finished"))).unwrap();
        });
        let got = handle.wait_moving(&CancelToken::new(), stall).unwrap();
        assert_eq!(got.text, "finished", "waited ~1.2 s against a 0.3 s limit");
        feeder.join().unwrap();
    }
}
