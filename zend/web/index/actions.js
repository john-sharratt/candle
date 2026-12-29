// The console's actions, images, uploads, helpers and sidebar.
//
// The projection display derivation, the logs buffer, the actions, images,
// files and uploads, shared helpers, and the expanded sidebar with its
// maintenance indicator.

  'use strict';
  // ── projection display derivation (raw core -> display) ─────────────────
  // The timeline dot's color (by span id). Bar-map colors are derived per
  // bucket in buildProjPopover.
  function projDisplay(sp) {
    return { color: PROJ_PALETTE[(sp.id - 1) % PROJ_PALETTE.length] };
  }
  // Compact token count: 1.2k / 18.4k, bare integer below 1000.
  function fmtTok(n) {
    n = n || 0;
    return n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n);
  }

  // Belief score badge for a selected projection member: compact, e.g. "1.3k"
  // for 1325 or "436" for a sub-1k score.
  function fmtScore(n) {
    n = Math.round(n || 0);
    return n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n);
  }

  function logColors(level) {
    return ({
      TRACE: ['#9b8fdf', 'rgba(124,111,207,0.13)'], DEBUG: ['#5e9cd8', 'rgba(78,140,200,0.13)'],
      INFO: ['#38b285', 'rgba(45,154,114,0.14)'], WARN: ['#d4a020', 'rgba(212,160,32,0.14)'],
      ERROR: ['#e05555', 'rgba(224,85,85,0.14)'],
    })[level] || ['#38b285', 'rgba(45,154,114,0.14)'];
  }
  const fileColors = {
    code: ['#6cb39a', 'rgba(108,179,154,0.14)'], log: ['#d4a020', 'rgba(212,160,32,0.14)'],
    doc: ['#6f9ed8', 'rgba(111,158,216,0.14)'], text: ['#9a9490', 'rgba(154,148,144,0.14)'],
    img: ['#e08aa6', 'rgba(224,138,166,0.14)'],
  };

  // ── logs state buffer ────────────────────────────────────────────────────
  const MAX_LOGS = 600;
  let logs = API.seedLogs();
  function addLog(line) {
    if (!line) return;
    // Ring buffer, mutated in place (no per-line copy of the 600-element array).
    logs.push(line);
    if (logs.length > MAX_LOGS) logs.splice(0, logs.length - MAX_LOGS);
    // Incremental DOM: append ONE row to the live list and trim the head, instead
    // of rebuilding all ~600 rows per line — that per-line full rebuild is what
    // made a running stream with the Logs pane open sluggish.
    if (S.logsOpen && logEl && logEl.isConnected) {
      const atBottom = nearBottom(logEl);
      logEl.appendChild(logRow(line));
      while (logEl.childElementCount > MAX_LOGS) logEl.removeChild(logEl.firstChild);
      if (atBottom) logEl.scrollTop = logEl.scrollHeight;
    }
  }

  // ── actions ──────────────────────────────────────────────────────────────
  function selectConv(id) {
    writeHashConv(id);
    // Before the render, so the first frame already shows the conversation
    // loading — not the home page its still-empty history would draw.
    openConv(id);
    // A conversation already hydrated this session gets its dials here: no
    // hydrate will land to do it. A first open adopts them in `hydrateConv`,
    // once the daemon has said what they are.
    const conv = S.conversations.find((c) => c.id === id);
    if (conv) adoptDials(conv.dials);
    setState({ activeId: id, sidebarDrawer: false, convMenuOpen: false, journalEntry: null }, () => { scrollChat(); if (!S.narrow) focusPrompt(); });
    // The journal dock follows the conversation it shows; collapsed, its pill
    // still counts the entries.
    loadJournal();
  }
  // Bring a conversation the page is about to show up to date: a detached
  // reply is picked up again, a conversation never loaded is loaded. Every way
  // of landing on a conversation goes through here — one that went straight to
  // `hydrateIfNeeded` showed a detached reply frozen where the page let go of it.
  function openConv(id) {
    if (S.detached[id]) reattachConv(id);
    else hydrateIfNeeded(id);
  }
  function hydrateIfNeeded(id) {
    const conv = S.conversations.find((c) => c.id === id);
    if (!conv || S.loaded[id]) return;
    S.loaded[id] = true;
    hydrateConv(id, true);
  }
  function retryLoad(id) { S.loaded[id] = false; delete S.loadError[id]; hydrateIfNeeded(id); render(); }
  // Pick a detached reply up again. What the page last saw of it is stale — the
  // daemon kept answering — so the stored conversation replaces it, and the
  // hydrate follows the reply if it is still running (`followIfLive`) or shows
  // it complete if it has finished.
  function reattachConv(id) {
    delete S.detached[id];
    S.conversations = S.conversations.map((c) => c.id === id ? Object.assign({}, c, { streaming: false }) : c);
    S.loaded[id] = true;
    hydrateConv(id, true);
  }
  // A failed turn's button. `resend` sends the same question again into the
  // same bubble: the request never reached the daemon, so it holds nothing of
  // it. `reload` takes the conversation as the daemon stored it.
  function retryTurn(convId, kind) {
    const conv = S.conversations.find((c) => c.id === convId);
    if (!conv || conv.streaming) return;
    const last = conv.history.length - 1;
    if (last < 0 || !conv.history[last].error) return;
    if (kind === 'reload') { S.loaded[convId] = true; hydrateConv(convId); return; }
    const user = conv.history[last - 1];
    if (!user || user.role !== 'user') return;
    conv.history = conv.history.slice(0, last).concat([{ role: 'assistant', content: '', streaming: true, status: '' }]);
    conv.streaming = true;
    render();
    startStream(convId, user.content);
  }
  // Fetch the persisted conversation and replace local history with it — the
  // authoritative per-turn split plus the projection timeline. Used on first
  // open (`first`, via hydrateIfNeeded: the pane shows it loading, and a failure
  // offers a retry) AND after a stream completes: the live view accumulates a
  // whole tool loop into one streaming bubble, so this reconciles it to the
  // real turns without the user having to reload (a failure there keeps the
  // live view it already has).
  //
  // A snapshot is only adopted while it is still the newest one asked for and
  // no turn is streaming. The daemon's history holds sealed turns only, so a
  // snapshot that lands after the next turn was sent lacks that turn's user
  // message and its streaming reply: adopted, it wiped both from the view and
  // left the stream writing into the previous turn until the next hydrate.
  // `send` and `startStream` retire every snapshot in flight (`retireHydrates`).
  // The exchange a turn that failed left on screen: the question and the
  // bubble after it, error and all — what `hydrateConv` keeps when the stored
  // conversation does not hold it.
  function failedExchange(id) {
    const conv = S.conversations.find((c) => c.id === id);
    if (!conv) return null;
    const h = conv.history;
    let q = h.length - 1;
    while (q >= 0 && h[q].role !== 'user') q--;
    if (q < 0) return null;
    return h.slice(q).map((m) => Object.assign({}, m, { streaming: false }));
  }
  // `stored`, with `failed` on the end when the stored conversation does not
  // already end with its question: a turn the engine discarded was never
  // stored, and its question and error are the only record of it.
  function withFailedExchange(stored, failed) {
    if (!failed || !failed.length) return stored;
    let last = stored.length - 1;
    while (last >= 0 && stored[last].role !== 'user') last--;
    if (last >= 0 && stored[last].content === failed[0].content) return stored;
    return stored.concat(failed);
  }
  function hydrateConv(id, first, failed) {
    if (first) { S.hydrating[id] = true; delete S.loadError[id]; }
    const gen = (S.hydrateGen[id] || 0) + 1;
    S.hydrateGen[id] = gen;
    API.getConversation(id).then((full) => {
      delete S.hydrating[id];
      const cur = S.conversations.find((c) => c.id === id);
      if (S.hydrateGen[id] !== gen || (cur && cur.streaming)) { render(); return; }
      const patch = { history: withFailedExchange(full.history || [], failed) };
      if (full.title != null) patch.title = full.title;
      if (full.turn_count != null) patch.turn_count = full.turn_count;
      // Recovered upload events hydrate the files pane (and the inline
      // history tiles ride along in `history` as role:"upload" messages).
      if (full.uploads) patch.files = full.uploads;
      // The dials the daemon holds for this conversation, kept on it so a later
      // re-open adopts them without another fetch.
      if (full.dials) patch.dials = full.dials;
      S.conversations = S.conversations.map((c) => c.id === id ? Object.assign({}, c, patch) : c);
      // Only on the OPEN hydrate. The one that follows a completed turn must
      // leave the dials alone: the user may already have moved one for the turn
      // they are about to send.
      if (first && S.activeId === id) adoptDials(full.dials);
      followIfLive(id, full.live);
      render();
      if (S.activeId === id) scrollChat();
    }).catch((e) => {
      delete S.hydrating[id];
      if (first && S.hydrateGen[id] === gen) { S.loaded[id] = false; S.loadError[id] = (e && e.message) || String(e); }
      render();
    });
  }
  // Discard every snapshot of `id` still in flight: a turn is about to start,
  // and none of them can hold it.
  function retireHydrates(id) {
    S.hydrateGen[id] = (S.hydrateGen[id] || 0) + 1;
  }
  function newConv() {
    // A new conversation starts at the user's own defaults, not at whatever the
    // conversation they just closed was held at.
    S.effortLevel = effortPref();
    S.verbosityLevel = dialPref('zend.verbosity', 2);
    S.toolsLevel = toolsPref();
    S.provenanceLevel = provenancePref();
    writeHashConv(null);
    setState({ activeId: null, promptValue: '', sidebarDrawer: false, convMenuOpen: false }, focusPrompt);
  }
  function archiveConv(id, e) {
    if (e) e.stopPropagation();
    // Archiving is one-way and lossy: the KV cache is discarded and the
    // conversation is compressed to a read-only text record, so it can't be
    // reopened or continued. Confirm via an in-app modal before committing.
    setState({ confirm: {
      title: 'Archive conversation?',
      body: 'It will be compressed to a read-only text record — the KV cache is discarded, so it can’t be reopened or continued. This can’t be undone.',
      confirmLabel: 'Archive',
      danger: true,
      onConfirm: () => doArchiveConv(id),
    } });
  }
  function doArchiveConv(id) {
    // The sync never clears the flag (archiving is one-way), so a refused
    // archive has to put the row back itself — and say so: a row that quietly
    // reappears reads as a button that did nothing, which is all a daemon that
    // was still loading (503) or had faulted ever showed.
    Promise.resolve(API.archiveConversation(id)).catch((err) => {
      S.conversations = S.conversations.map((c) => c.id === id ? Object.assign({}, c, { archived: false }) : c);
      const why = err && err.message ? err.message : String(err);
      setState({ confirm: {
        title: 'Archive failed',
        body: 'The daemon did not archive this conversation, so it is still here: ' + why + '. Try again once it is serving.',
        confirmLabel: 'OK',
        onConfirm: () => setState({ confirm: null }),
      } });
    });
    let conversations = S.conversations.map((c) => c.id === id ? Object.assign({}, c, { archived: true }) : c);
    let activeId = S.activeId;
    if (activeId === id && !S.showArchived) {
      const vis = conversations.filter((c) => !c.archived && (c.turn_count > 0 || c.history.length));
      activeId = vis.length ? vis[0].id : null;
    }
    writeHashConv(activeId);   // keep the URL in sync so a reload doesn't restore the just-archived chat
    S.conversations = conversations;
    // The conversation it lands on may never have been opened: load it, rather
    // than show its empty history as the home page.
    if (activeId) openConv(activeId);
    setState({ activeId, confirm: null, convMenuOpen: false, journalEntry: null }, focusPrompt);
    if (activeId) loadJournal();
  }
  function toggleArchived() {
    const showArchived = !S.showArchived;
    let activeId = S.activeId;
    if (!showArchived) { const a = S.conversations.find((c) => c.id === activeId); if (a && a.archived) activeId = null; }
    writeHashConv(activeId);
    setState({ showArchived, activeId }, focusPrompt);
  }

  function send(text) {
    text = (text || '').trim();
    const images = (S.pendingImages || []).map((p) => p.url);
    if (!text && !images.length) return;
    const conv = activeConv();
    if (conv && conv.streaming) return;
    // Its history has not arrived yet: a send now would read as the first
    // message of an empty conversation (and retitle it).
    if (conv && S.hydrating[conv.id]) return;
    let conversations = S.conversations.slice();
    let activeId = S.activeId;
    let target;
    const titleOf = (t) => t.length > 44 ? t.slice(0, 42) + '…' : t;
    // Resolve the target conversation. `activeId === null` (home) OR a stale
    // activeId whose conversation is no longer in the list (defensive — a sync
    // shouldn't drop the active one, but never hard-crash send if it did) both
    // start a fresh conversation rather than dereferencing `undefined`.
    target = activeId !== null ? conversations.find((c) => c.id === activeId) : null;
    // updated_ms is the listing's most-recently-used rank (the daemon's
    // conv_order), not a clock. Sending is a use, so the conversation takes
    // the top at once; the server ranks it first too, so the next sync agrees.
    const topRank = S.conversations.reduce((m, c) => Math.max(m, c.updated_ms || 0), 0);
    const title = text || 'Image';
    if (!target) {
      const id = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : 'c' + Date.now();
      target = { id, title: titleOf(title), archived: false, updated_ms: topRank + 1, turn_count: 0, history: [], files: [] };
      conversations = [target].concat(conversations);
      activeId = id;
      S.loaded[id] = true;
    } else {
      if (target.history.length === 0) target.title = titleOf(title);
      if (target.updated_ms !== topRank) target.updated_ms = topRank + 1;
    }
    target.history = target.history.concat([
      { role: 'user', content: text, images },
      { role: 'assistant', content: '', streaming: true, status: '' },
    ]);
    target.streaming = true;
    setState({ conversations, activeId, promptValue: '', pendingImages: [] }, () => {
      writeHashConv(activeId);
      scrollChat();
      addLog(API.nextLogLine());
      startStream(activeId, text);
    });
    if (promptEl) promptEl.style.height = 'auto';
  }

  function patchStream(convId, fn) {
    // Mutate the streaming message IN PLACE — the previous version copied the whole
    // conversations array + sliced the full history + Object.assign'd a message on
    // EVERY token (O(history) allocation per token). The render is coalesced to a
    // frame and reads current state, and the streaming bubble is never memoized, so
    // in-place mutation is safe and O(1) per token.
    const c = S.conversations.find((c) => c.id === convId);
    if (!c) return;
    // Patch the STREAMING message and only that one: an inline `role:"upload"`
    // tile (or any event) can land on the tail mid-response, and a finished
    // turn is never a stream's to write into — tokens patched onto the previous
    // reply froze the visible stream and cut that reply's reasoning short. With
    // nothing streaming there is nothing to patch.
    let idx = -1;
    for (let i = c.history.length - 1; i >= 0; i--) { if (c.history[i] && c.history[i].streaming) { idx = i; break; } }
    if (idx < 0) return;
    fn(c.history[idx]);
    scheduleLiveUpdate(convId);
  }
  // Cache the block-count parse by content, so several projections (or a
  // projection + the display render) at the same content don't each re-parse the
  // whole message just to count top-level blocks.
  let _blockCountCache = { content: null, count: 0 };
  function blockCountFor(content) {
    content = content || '';
    if (_blockCountCache.content !== content) {
      const tmp = document.createElement('div');
      tmp.innerHTML = renderContent(content, true, false);
      _blockCountCache = { content: content, count: tmp.children.length };
    }
    return _blockCountCache.count;
  }
  function appendProjection(convId, span) {
    // Mutate the streaming assistant message in place (see `patchStream`).
    const c = S.conversations.find((c) => c.id === convId);
    if (!c) return;
    for (let i = c.history.length - 1; i >= 0; i--) {
      if (c.history[i].role === 'assistant') {
        const m = c.history[i];
        // Freeze the content-block COUNT at this projection's boundary. The bar
        // wraps whole blocks [prev._blockEnd, this._blockEnd) — coarse but stable.
        span._blockEnd = blockCountFor(m.content);
        // Also freeze the raw char offset, so a COMPLETED block that several
        // projections fired inside (a finished think block) can split its bar into
        // proportional sub-bars by char fraction (see applyProjSegments).
        span._charEnd = (m.content || '').length;
        m.spans = (m.spans || []).concat([span]);
        break;
      }
    }
    scheduleLiveUpdate(convId);
  }
  // Stop the reply. The daemon runs a turn on when its stream closes — a
  // reload follows it — so the turn itself is stopped first, on the member
  // running it, and then the stream is let go: aborting the fetch rejects into
  // the adapter's `.catch` → `onDone`, so `streaming` clears and the composer
  // unlocks whether or not the daemon answered.
  function stopStream() {
    if (!(stream && streamConv === S.activeId)) return;
    const convId = streamConv;
    Promise.resolve(API.stopConversation(convId)).catch((err) => {
      console.warn('stop: the daemon did not take it', convId, err);
    });
    try { stream.cancel(); } catch (_) {}
  }
  // `follow`: the reply is already in flight on the daemon (the page reloaded
  // or lost its connection mid-turn) — attach to it instead of sending, and
  // receive it from its first frame through the same handlers.
  function startStream(convId, userText, follow) {
    if (stream) {
      stream.cancel();
      // A reply streaming in another conversation is still running on the
      // daemon: it is let go, not ended, and stays "answering" until it is
      // opened again. The cancelled stream's own end is ignored below.
      if (streamConv !== null && streamConv !== convId) S.detached[streamConv] = true;
    }
    delete S.detached[convId];
    retireHydrates(convId);
    // Set by `onError`, read by `onDone`: a failed turn has nothing persisted to
    // hydrate from, and hydrating would replace the error bubble with an empty
    // conversation — putting us back to a blank failure.
    let failed = false;
    // Set with `failed` when the daemon had the turn: it is still running, or
    // finished and stored, so the page reconnects instead of stopping.
    let reattach = false;
    // The turn itself failed (`onTurnError`), and the stream carried on to its
    // end. A turn the engine discards — a fault it will not seal — is not in
    // the stored conversation at all, so the reload after it must keep the
    // question and the error rather than draw the conversation without them.
    let turnFailed = false;
    // Every handler below answers for THIS stream only. A cancelled stream
    // still reports its end, and the adapter reports a finished one twice
    // (`[DONE]`, then the closed reader): each would otherwise clear the next
    // turn's streaming flag or hydrate over it.
    const token = {};
    streamToken = token;
    let ended = false;
    // Whether this stream has read the journal yet. A conversation's journal
    // can be written at the head of its first round — the entries it opens
    // with — after the page last read it, so the turn's first part reads it
    // again and the collapsed dock's count is right from then on.
    let journalRead = false;
    const own = (fn) => (...args) => { if (!ended && streamToken === token) fn(...args); };
    const conv = S.conversations.find((c) => c.id === convId);
    const opts = { think: S.effortLevel !== 0, effort: S.effortLevel, verbosity: S.verbosityLevel, tools: TOOL_MODE_IDS[clampTools(S.toolsLevel)], provenance: PROVENANCE_IDS[clampProvenance(S.provenanceLevel)] };
    const handlers = ownHandlers(own, {
      // Following a reply that finished before the follow reached the daemon:
      // the stored conversation now holds all of it.
      onGone: () => {
        ended = true;
        releaseStream();
        endStreaming(convId);
        S.loaded[convId] = true;
        hydrateConv(convId);
      },
      onStatus: (s) => patchStream(convId, (m) => { m.status = s; }),
      // The reply's prose: the daemon sends calls and reasoning as parts, so
      // this text holds no markup.
      onToken: (delta) => { patchStream(convId, (m) => { m.content += delta; appendProse(m, delta); m.status = ''; m.prefill = null; }); },
      onProjection: (span) => appendProjection(convId, span),
      // A part of the reply (`zend/src/parts.rs`): reasoning or a call opening,
      // its text or arguments as they decode, its close, its calls running,
      // and each result by its call's id. Superseded by the post-stream hydrate,
      // whose history carries the same parts.
      onPart: (ev) => patchStream(convId, (m) => {
        if (!ev) return;
        if (!journalRead) {
          journalRead = true;
          if (convId === S.activeId) loadJournal();
        }
        applyPart(m, ev);
        if (ev.op === 'result' || ev.op === 'open') m.prefill = null;
        m.status = '';
      }),
      // How far the next turn's input has been read in. After a tool round that
      // is the tools' results, which can be long; the bar under the cards shows
      // it and goes the moment the prefill completes (or the answer starts).
      onPrefill: (p) => patchStream(convId, (m) => {
        m.prefill = (p && p.total > 0 && p.done < p.total) ? { done: p.done, total: p.total } : null;
      }),
      onLog: () => addLog(API.nextLogLine()),
      // The TURN failed, and the stream carries on to its end. The daemon keeps
      // what the turn wrote and why it stopped, so the hydrate after `onDone`
      // brings both back: this is not `failed`, and offers no retry — the
      // question is already stored.
      onTurnError: (msg) => {
        turnFailed = true;
        patchStream(convId, (m) => { m.error = msg; m.status = ''; m.prefill = null; });
        addLog(API.mkLog('ERROR', 'zend::session', 'conv_id=' + convId + ' turn failed: ' + msg));
      },
      // The stream failed rather than finished. Record it on the message so the
      // bubble renders the reason, and log it — a silent failure here was the
      // whole reason a wedged turn looked like an empty answer.
      onError: (msg, info) => {
        failed = true;
        // What the bubble offers next: a request that never reached the daemon
        // is sent again as it was; a turn the daemon started is reloaded from it
        // instead, since sending it again could store the question twice.
        const retry = info && info.reached ? 'reload' : 'resend';
        reattach = retry === 'reload';
        patchStream(convId, (m) => { m.error = msg; m.status = ''; m.retry = retry; });
        addLog(API.mkLog('ERROR', 'zend::http', 'POST /v1/chat/completions conv_id=' + convId + ' stream=failed: ' + msg));
      },
      onDone: () => {
        ended = true;
        releaseStream();
        endStreaming(convId);
        if (failed) {
          // The daemon had the turn and runs it to the end whatever happened to
          // this connection — a phone dropping it, a proxy timing it out. Pick
          // it up again: the stored conversation plus the reply live, from its
          // first frame. A bounded number of times, so a link that drops every
          // stream leaves the error and its button rather than a loop.
          if (reattach && (S.reattempts[convId] || 0) < MAX_REATTACH) {
            S.reattempts[convId] = (S.reattempts[convId] || 0) + 1;
            setTimeout(() => { S.loaded[convId] = true; hydrateConv(convId); }, REATTACH_DELAY_MS);
          }
          return;
        }
        delete S.reattempts[convId];
        // Reconcile the live single-bubble stream to the persisted per-turn
        // structure (real turns + full projection timeline). The daemon commits
        // every turn's events before sending Done, so the fetch sees them.
        S.loaded[convId] = true;
        hydrateConv(convId, false, turnFailed ? failedExchange(convId) : null);
        addLog(API.mkLog('INFO', 'zend::http', 'POST /v1/chat/completions conv_id=' + convId + ' 200 stream=done'));
      },
    });
    stream = follow
      ? API.followConversation(convId, handlers)
      : API.streamChatCompletion(conv, userText, opts, handlers);
    streamConv = convId;
  }
  // The stored conversation says a reply is in flight: show it streaming and
  // follow it. The page holds one stream, and the conversation in view has the
  // claim on it — following this one lets go of another conversation's reply
  // (`startStream` detaches it). A conversation out of view does not take the
  // stream from one that holds it: it is left detached, answering, and its
  // next open follows it.
  function followIfLive(id, live) {
    if (!live) return;
    if (stream && streamConv === id) return;
    const conv = S.conversations.find((c) => c.id === id);
    if (!conv) return;
    conv.history = conv.history.concat([{ role: 'assistant', content: '', streaming: true, status: '' }]);
    conv.streaming = true;
    if (stream && id !== S.activeId) { S.detached[id] = true; return; }
    startStream(id, null, true);
  }
  // The stream has ended: nothing holds it, so the next one opened takes it
  // from no one.
  function releaseStream() {
    stream = null;
    streamConv = null;
  }
  // `handlers` with each one passed through `own`.
  function ownHandlers(own, handlers) {
    const out = {};
    Object.keys(handlers).forEach((k) => { out[k] = own(handlers[k]); });
    return out;
  }
  // `convId`'s turn is over: its bubble stops streaming and its composer
  // unlocks.
  function endStreaming(convId) {
    patchStream(convId, (m) => { m.streaming = false; });
    S.conversations = S.conversations.map((c) => c.id === convId ? Object.assign({}, c, { streaming: false }) : c);
    render();
    // A sealed turn may have started a draft: the journal is read again once
    // the daemon has had a moment to begin it, and followed while it runs
    // (`loadJournal`).
    if (convId === S.activeId) setTimeout(() => { if (S.activeId === convId) loadJournal(); }, JOURNAL_FOLLOW_MS);
  }

  // ── images (docs/flash_next_vision.md §6.1) ──────────────────────────────
  // An image a message shows travels with it, as a data: URL in an image part.
  // Once the turn is stored its text names each image by a marker the daemon
  // wrote, and the bubble draws its thumbnail from GET /v1/images/{id}/thumb;
  // a click opens the original, GET /v1/images/{id}, over the page.
  const IMAGE_EXT = /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i;
  const MAX_PENDING_IMAGES = 4;
  const IMAGE_MARKER = /^\[image ([0-9a-f]{16}) \d+×\d+\]\n/;
  function isImageFile(f) { return (f.type && f.type.indexOf('image/') === 0) || IMAGE_EXT.test(f.name || ''); }
  // Read `files` onto the composer as the next message's images.
  function attachImages(files) {
    const room = MAX_PENDING_IMAGES - (S.pendingImages || []).length;
    files.slice(0, Math.max(room, 0)).forEach((f) => {
      const reader = new FileReader();
      reader.onload = () => {
        S.pendingImages = (S.pendingImages || []).concat([{ name: f.name, url: String(reader.result) }]);
        render();
      };
      reader.readAsDataURL(f);
    });
  }
  function dropPendingImage(i) {
    S.pendingImages = (S.pendingImages || []).filter((_, j) => j !== i);
    render();
  }
  // An image as a message draws it: the picture shown in the strip, and the
  // one opened over the page. A data: URL is both.
  function imageOf(url) { return { thumb: url, full: url }; }
  // A user message's images and its text: the images it was sent with, or the
  // ones its stored text names — each its thumbnail, opening to its original.
  function userParts(m) {
    if (m.images && m.images.length) return { images: m.images.map(imageOf), text: m.content };
    let text = m.content || '';
    const images = [];
    let hit;
    while ((hit = IMAGE_MARKER.exec(text))) {
      images.push({ thumb: '/v1/images/' + hit[1] + '/thumb', full: '/v1/images/' + hit[1] });
      text = text.slice(hit[0].length);
    }
    return { images, text };
  }
  // A row of images at `size` px high. With `onRemove` they are the composer's,
  // each with its remove button; without, each opens its original on a click.
  function imageStrip(images, size, onRemove) {
    return h('div', { style: 'display:flex; flex-wrap:wrap; gap:6px; margin-bottom:0.45rem;' },
      ...images.map((im, i) => h('div', { style: 'position:relative;' },
        h('img', {
          src: im.thumb, alt: 'image ' + (i + 1),
          title: onRemove ? null : 'Open the image',
          onClick: onRemove ? null : () => setState({ imageView: im.full }),
          // An image kept with no thumbnail draws its original instead.
          onError: im.thumb === im.full ? null : (e) => { if (!e.target.dataset.full) { e.target.dataset.full = '1'; e.target.src = im.full; } },
          style: 'display:block; max-height:' + size + 'px; max-width:100%; border-radius:8px; border:1px solid #38342f;' + (onRemove ? '' : ' cursor:zoom-in;'),
        }),
        onRemove ? h('button', { 'aria-label': 'Remove image', title: 'Remove', onClick: () => onRemove(i), style: 'position:absolute; top:3px; right:3px; width:20px; height:20px; border-radius:10px; border:none; background:rgba(0,0,0,0.65); color:#ece8e4; cursor:pointer; font-size:12px; line-height:20px; padding:0;' }, '×') : null)));
  }
  // The opened image, over the page at the largest size that fits it; a click
  // anywhere or Escape closes it.
  function buildImageViewer() {
    return h('div', { class: 'z-modal-ov', onClick: () => setState({ imageView: null }), style: 'position:fixed; inset:0; z-index:480; background:rgba(0,0,0,0.85); display:flex; align-items:center; justify-content:center; padding:24px; cursor:zoom-out;' },
      h('img', { src: S.imageView, alt: 'image', style: 'display:block; max-width:100%; max-height:100%; object-fit:contain; border-radius:6px;' }));
  }

  // ── files / upload ───────────────────────────────────────────────────────
  function startUpload(fileList) {
    if (!fileList.length) return;
    // Images go on the composer, for the next message to show; the rest are
    // the conversation's files.
    const picked = [].slice.call(fileList);
    const pictures = picked.filter(isImageFile);
    if (pictures.length) attachImages(pictures);
    const all = picked.filter((f) => !isImageFile(f));
    if (!all.length) { if (S.dragActive) setState({ dragActive: false }); return; }
    // Uploads only ever target an already-open conversation — `onChatDrop` gates
    // the drop on `canDropFiles()`, so there is no home-screen "conjure a new
    // conversation from the drop" path. Defensive: bail if somehow called with no
    // active conversation rather than uploading into the void.
    const conv = activeConv();
    if (!conv) return;
    // Client-side malware gate: split off blocked types so no bytes leave the
    // browser for them. They still appear in the modal as rejected rows so the
    // user sees exactly what was refused and why. The server re-checks (it's
    // authoritative) via the `file_rejected` event handled below.
    const allowed = [], blockedItems = [];
    all.forEach((f) => {
      const reason = blockedUploadReason(f.name);
      if (reason) blockedItems.push({ fileId: 'blk:' + f.name, name: f.name, totalParts: 0, part: 0, done: false, error: reason });
      else allowed.push(f);
    });
    // Pass the real File objects: the mock reads .name/.size; the live adapter
    // POSTs the bytes as multipart.
    const items = blockedItems.slice();
    // The one engine-bound phase that runs after the bytes land on disk. It
    // stays 'pending' until the server emits its events. Summarisation is a
    // background task — the server never reports it, so there is no stage for it.
    const phases = [
      { key: 'read_file', state: 'pending' },
    ];
    // Per-stage stats shown at the top of the modal, measured live as the
    // upload advances through its stages:
    //   upload    — bytes known client-side, timed from POST to phase-1 end.
    //   ingest    — prefill token count streamed by the server (phase 2).
    // `*Ts` are start instants; `*Ms` freeze the elapsed once the stage ends.
    const stats = {
      bytes: allowed.reduce((a, f) => a + (f.size || 0), 0),
      upTs: Date.now(), upMs: null,
      inTs: null, inMs: null, inTok: 0, inCached: false, inFailed: false,
    };
    const stampUpload = () => { if (stats.upMs == null) stats.upMs = Date.now() - stats.upTs; };
    // Final server-measured throughput (the `stats` SSE event), stamped onto
    // the inline tiles so they render the "in Xs (X t/s, X MB/s)" line and the
    // viewer shows the upload time. `null` until the pipeline reports it.
    let finalStats = null;
    const finish = (metas) => {
      stampUpload();
      if (metas && metas.length) {
        // Stamp the measured throughput onto each tile's metadata (the server
        // persisted the same onto the upload event, so a reload matches).
        if (finalStats) metas.forEach((m) => { m.stats = finalStats; });
        // Drop an inline `upload` event at the end of the live history so the
        // tiles show immediately (the server persists the same event and
        // replays it at this position on reload). The files pane is NOT opened
        // — the inline tile is enough.
        const evt = { role: 'upload', content: '', files: metas };
        S.conversations = S.conversations.map((c) => c.id === conv.id
          ? Object.assign({}, c, { files: (c.files || []).concat(metas), history: (c.history || []).concat([evt]) })
          : c);
      }
      // The upload stream has ended (onAllDone). Any phase still 'running' will
      // never get a 'done' event now (abnormal end — server closed mid-ingest,
      // model unloaded, …), so mark it done rather than leaving the modal open
      // with a frozen spinner. Keep the modal open ONLY if something was
      // rejected, so the user can read the reason.
      phases.forEach((p) => { if (p.state === 'running') p.state = 'done'; });
      if (items.some((it) => it.error)) { render(); return; }
      setState({ upload: null });
    };
    let handle = { cancel: () => {} };
    if (allowed.length) {
      handle = API.uploadFiles(conv.id, allowed, {
        onFileStart: (fileId, name, totalParts) => { items.push({ fileId, name, totalParts, part: 0, done: false, error: null }); render(); },
        onPart: (fileId, partIndex) => { const it = items.find((x) => x.fileId === fileId); if (it) it.part = partIndex + 1; render(); },
        onFileDone: (fileId) => {
          const it = items.find((x) => x.fileId === fileId);
          if (it) { it.part = it.totalParts; it.done = true; }
          // Phase 1 ends when every accepted file has landed — freeze upload time.
          const acc = items.filter((x) => !x.error);
          if (acc.length && acc.every((x) => x.done)) stampUpload();
          render();
        },
        onError: (fileId, message) => { const it = items.find((x) => x.fileId === fileId); if (it) it.error = message; render(); },
        onFileRejected: (name, reason) => { items.push({ fileId: 'srv:' + name, name: name, totalParts: 0, part: 0, done: false, error: reason }); render(); },
        onPhase: (phase, state, extra) => {
          const ph = phases.find((p) => p.key === phase);
          if (ph) {
            if (state === 'progress') { ph.state = 'running'; if (extra) { ph.current = extra.current; ph.total = extra.total; } }
            else ph.state = (state === 'start') ? 'running' : 'done';
          }
          if (phase === 'read_file') {
            if (state === 'start') { stampUpload(); if (stats.inTs == null) stats.inTs = Date.now(); }
            if (extra) {
              if (typeof extra.prefillTokens === 'number') stats.inTok = extra.prefillTokens;
            }
            if (state === 'done') {
              if (stats.inMs == null && stats.inTs != null) stats.inMs = Date.now() - stats.inTs;
              // ingested==true with zero prefilled tokens ⇒ the content was
              // already in the substrate (content-hash dedup) — a legitimate
              // no-op, shown as "already in substrate" rather than a blank stage.
              stats.inCached = !!(extra && extra.ingested) && stats.inTok === 0;
              // A file couldn't be read (usually out of GPU KV VRAM) — surface it
              // as a failed stage rather than a silent "done" with no stats.
              stats.inFailed = !!(extra && extra.failed);
            }
          }
          render();
        },
        onStats: (s) => { finalStats = s; render(); },
        onAllDone: finish,
      });
    } else {
      // Everything was blocked client-side — nothing to send.
      requestAnimationFrame(() => finish([]));
    }
    setState({ upload: { convId: conv.id, items, handle, phases, stats }, dragActive: false });
  }
  function cancelUpload() { if (S.upload && S.upload.handle) S.upload.handle.cancel(); setState({ upload: null }); }
  // Attach-button (mobile) path: the hidden file input's picked files feed the same
  // uploader as drag-and-drop. Reset value so re-picking the same file still fires.
  function onPickFiles(e) {
    const list = (e.target && e.target.files) ? [].slice.call(e.target.files) : [];
    if (list.length) startUpload(list);
    if (e.target) e.target.value = '';
  }

  function openFile(file) {
    setState({ fileView: Object.assign({}, file) });
    if (file.content == null || file.content === '') {
      API.getFileContent(S.activeId, file.id).then((content) => {
        if (S.fileView && S.fileView.id === file.id) { S.fileView = Object.assign({}, S.fileView, { content }); render(); }
      });
    }
  }
  function deleteFile(file) {
    if (!file) return;
    API.deleteFile(S.activeId, file.id);
    S.conversations = S.conversations.map((c) => (c.files && c.files.some((f) => f.id === file.id)) ? Object.assign({}, c, { files: c.files.filter((f) => f.id !== file.id) }) : c);
    setState({ fileView: null });
  }

  function openSubstrate(node, msg) {
    // The panel shows the point's `selection` (what provenance picked AND
    // skipped, per section) beside its context — the glue markers, the section
    // text and the selected turns' bodies — all fetched now, when it opens
    // (`loadSubstrate`); a conversation's history carries its points light.
    // `msg` is the assistant bubble the dot sits on. The conversation part of
    // the materialized context is the real exchanges that precede it — the GUI
    // holds them verbatim (with roles + content), whereas `sel.turns` carries no
    // bodies and tags every sealed turn `assistant`. So render from the GUI
    // history: everything up to (and including) this bubble, the trailing
    // assistant being the response decoded so far.
    let userMsg = null, hist = [];
    const conv = activeConv();
    if (conv && msg && conv.history) {
      const i = conv.history.indexOf(msg);
      let uk = -1;
      for (let k = i - 1; k >= 0; k--) { if (conv.history[k].role === 'user') { userMsg = conv.history[k]; uk = k; break; } }
      hist = conv.history.slice(0, uk >= 0 ? uk : (i >= 0 ? i : 0));
    }
    savedSubstrateScroll = null;   // a fresh open starts at the top, not last session's offset
    // Snapshot the bubble (shallow copy) so the panel is a point-in-time view: the
    // streaming message is now mutated in place (see `patchStream`), so holding a
    // live ref would let the panel's content/spans drift as more tokens arrive.
    setState({ substrateOpen: true, substrateNode: node, substrateLoading: true, substrateError: null, substrateMsg: msg ? Object.assign({}, msg) : null, substrateUserMsg: userMsg, substrateHistory: hist, substrateExpanded: {}, substrateGroupOpen: {}, substrateFiles: [] });
    loadSubstrate(node);
  }
  // Fetch what the panel shows for `node`. A point from a loaded history is
  // light — addressed by (turn, event) and fetched in full with its context; a
  // point streamed live already holds its selection, so only the context is
  // asked for. A reply for a point no longer on screen is dropped.
  function loadSubstrate(node) {
    const conv = activeConv();
    if (!conv || !node) { setState({ substrateLoading: false }); return; }
    const addressed = node.turn != null && node.event != null;
    const req = addressed
      ? API.getProjectionDetail(conv.id, node.turn, node.event).then((d) => ({
          // Keep the bar's own fields (its id and the derived `_tps` & co.); take
          // the selection and spine from the full point.
          full: Object.assign({}, d.span, node, { selection: d.span.selection, materialized: d.span.materialized }),
          ctx: d,
        }))
      // The spine's turns as well as the selection's: a dialogue holds an
      // ingest unit's opening by its face, which the selection names as the
      // unit and the spine — which the cards are drawn from — as the face.
      : API.getProjectionContext(conv.id, ((node.selection && node.selection.turns) || [])
          .concat((node.materialized || []).filter((p) => p.kind === 'turn' && p.turn).map((p) => p.turn)),
          node.placed || [])
          .then((ctx) => ({ full: node, ctx }));
    req.then((r) => {
      if (!S.substrateOpen || S.substrateNode !== node) return;
      setState({ substrateNode: r.full, substrateLoading: false, substrateContent: r.ctx.sectionContent || {}, substrateTurnContent: r.ctx.turnContent || {}, substrateGlue: r.ctx.glue || null, substrateTargetLayer: r.ctx.targetLayer || '', substrateFiles: r.ctx.files || [] });
    }).catch((e) => {
      if (!S.substrateOpen || S.substrateNode !== node) return;
      setState({ substrateLoading: false, substrateError: (e && e.message) || String(e) });
    });
  }

  // ── helpers ────────────────────────────────────────────────────────────
  function focusPrompt() { requestAnimationFrame(() => { if (promptEl) promptEl.focus(); }); }
  function scrollChat() { requestAnimationFrame(() => { if (chatEl) chatEl.scrollTop = chatEl.scrollHeight; }); }
  function scrollLog() { requestAnimationFrame(() => { if (logEl) logEl.scrollTop = logEl.scrollHeight; }); }
  function visibleConvs() {
    return S.conversations
      .filter((c) => (c.turn_count > 0 || c.history.length > 0 || c.id === S.activeId) && (S.showArchived || !c.archived))
      .sort((a, b) => b.updated_ms - a.updated_ms);
  }

  function startResize(which, e) {
    e.preventDefault();
    const startX = e.clientX;
    const startW = which === 'l' ? S.sidebarW : S.logW;
    const invert = which === 'r';
    const min = which === 'l' ? 120 : 160, max = which === 'l' ? 420 : 560;
    setState({ dragging: which });
    const sel = which === 'l' ? '.z-sb' : '.z-logs';
    let lastW = startW;
    // Resize the live node directly during the drag — a `setState` per mousemove
    // would re-render the whole app (re-parsing the transcript) on every pixel.
    const move = (mv) => {
      const dx = (mv.clientX - startX) * (invert ? -1 : 1);
      lastW = Math.max(min, Math.min(max, startW + dx));
      const el = document.querySelector(sel);
      if (el) el.style.width = lastW + 'px';
    };
    // Commit the final width to state (a single render), clearing the drag flag.
    const up = () => { document.removeEventListener('mousemove', move); document.removeEventListener('mouseup', up); document.body.style.cursor = ''; document.body.style.userSelect = ''; setState(which === 'l' ? { sidebarW: lastW, dragging: null } : { logW: lastW, dragging: null }); };
    document.body.style.cursor = 'col-resize'; document.body.style.userSelect = 'none';
    document.addEventListener('mousemove', move); document.addEventListener('mouseup', up);
  }

  // ───────────────────────────────────────────────────────────────────────
  // RENDER
  // ───────────────────────────────────────────────────────────────────────
  function render() {
    const root = document.getElementById('app');
    // A re-render rebuilds the dots, so drop any open hover popover — it would
    // otherwise dangle, anchored to a destroyed dot.
    hideProjPopover();
    if (S.signedOut) {
      promptEl = chatEl = logEl = filesListEl = null;
      root.innerHTML = '';
      root.appendChild(buildSignedOut());
      return;
    }
    if (S.unreachable) {
      promptEl = chatEl = logEl = filesListEl = null;
      root.innerHTML = '';
      root.appendChild(buildUnreachable());
      return;
    }
    // Startup: while the daemon loads the model / builds the substrate, show the
    // loading overlay — plus Logs + Perf so the build can be watched in realtime.
    if (S.boot && S.boot.state === 'connecting') {
      promptEl = chatEl = logEl = filesListEl = null;
      root.innerHTML = '';
      root.appendChild(buildSplash());
      return;
    }
    if (S.boot && zendLine(S.boot).state !== 'ready') {
      // Preserve the log panel's scroll across this full re-render (fired on each
      // status poll): keep the exact position, or stay pinned to the tail if the
      // user was following it — so watching the build isn't jerked to the top.
      const savedLog = logEl ? { top: logEl.scrollTop, stick: nearBottom(logEl) } : null;
      promptEl = chatEl = logEl = filesListEl = null;
      root.innerHTML = '';
      root.appendChild(buildLoadingScreen(S.boot));
      if (S.logsOpen) {
        // Dock the live log panel over the loading overlay (it renders as a
        // self-contained full-height column).
        root.appendChild(h('div', { style: 'position:fixed; top:0; right:0; bottom:0; z-index:520;' }, buildLogs()));
        if (logEl && savedLog) {
          if (savedLog.stick) scrollLog();
          else logEl.scrollTop = savedLog.top;
        }
      }
      root.appendChild(buildTopRight({ loading: true }));
      return;
    }
    const hadFocus = promptEl && document.activeElement === promptEl;
    const caret = hadFocus ? promptEl.selectionStart : null;
    // Capture the exact pre-rebuild scroll so we can put the user back
    // precisely — or pin to the bottom if they were at it, or this is the
    // chat's first drawing of this conversation.
    const chatFollow = !chatEl || chatConvShown !== S.activeId || nearBottom(chatEl);
    if (chatEl) savedChatScroll = chatEl.scrollTop;
    // Same for the substrate modal's scroll body, so expanding a section in place
    // doesn't jump the panel back to the top.
    if (substrateEl) savedSubstrateScroll = substrateEl.scrollTop;
    // And the journal dock's list, which follows its newest entry while the
    // reader is at the bottom, and the journal modal's body.
    if (journalListEl) {
      journalListAtEnd = journalListEl.scrollHeight - journalListEl.scrollTop - journalListEl.clientHeight < 8;
      savedJournalListScroll = journalListEl.scrollTop;
    }
    if (journalEntryEl) savedJournalEntryScroll = journalEntryEl.scrollTop;
    promptEl = chatEl = logEl = filesListEl = substrateEl = journalListEl = journalEntryEl = null;

    // Light is the dark page inverted, its hues turned back; `zlight` marks it
    // so the light-only rules below the stylesheet's `.zlight` heading apply.
    const themeFilter = S.theme === 'light' ? 'invert(1) hue-rotate(180deg) contrast(1.05)' : S.theme === 'vivid' ? 'saturate(1.75) contrast(1.06)' : 'none';
    // The shell is pinned to the visible area. `--zvt`/`--zvh` are the visual
    // viewport's top and height (`fitVisualViewport`), so when a phone keyboard
    // opens the shell shrinks to what is left above it instead of being panned
    // off the top. Without them it is 100dvh (dynamic viewport), not 100vh: on
    // mobile 100vh is the tall viewport with the address bar hidden, which
    // pushes the composer under the browser's bottom bar; the vh line is a
    // fallback for old browsers.
    const layout = h('div', { class: S.theme === 'light' ? 'zlight' : '', style: 'display:flex; position:fixed; left:0; top:var(--zvt,0px); height:100vh; height:var(--zvh,100dvh); width:100vw; overflow:hidden; filter:' + themeFilter + ';' });

    if (!S.sidebarCollapsed && !S.narrow) { layout.appendChild(buildSidebarExpanded()); layout.appendChild(buildResizer('l')); }
    else layout.appendChild(buildSidebarRail());

    layout.appendChild(buildCenter());

    if (S.logsOpen) { layout.appendChild(buildResizer('r')); layout.appendChild(buildLogs()); }

    const overlays = [];
    // Narrow: the conversation list opens as a fixed drawer over the chat (there's
    // no room to dock it), dismissed by tapping the backdrop.
    if (S.narrow && S.sidebarDrawer) {
      overlays.push(h('div', { onClick: () => setState({ sidebarDrawer: false }), style: 'position:fixed; inset:0; z-index:40; background:rgba(0,0,0,0.5);' }));
      overlays.push(buildSidebarExpanded(true));
    }
    if (S.fileView) overlays.push(buildFileViewer());
    if (S.imageView) overlays.push(buildImageViewer());
    if (S.journalEntry && S.journalEntry.convId === S.activeId) overlays.push(buildJournalModal());
    const kept = S.substrateOpen ? substrateOverlay() : null;
    if (kept) overlays.push(kept);
    if (S.upload) overlays.push(buildUploadModal());
    if (S.confirm) overlays.push(buildConfirmModal());

    // Everything is replaced but a kept substrate panel, which stays where it
    // is; the overlays stack by their z-index, not their order.
    Array.from(root.childNodes).forEach((n) => { if (n !== kept) root.removeChild(n); });
    root.insertBefore(layout, root.firstChild);
    overlays.forEach((o) => { if (o.parentNode !== root) root.appendChild(o); });

    if (substrateEl && savedSubstrateScroll != null && substrateEl.scrollTop !== savedSubstrateScroll) substrateEl.scrollTop = savedSubstrateScroll;
    if (journalListEl) journalListEl.scrollTop = journalListAtEnd ? journalListEl.scrollHeight : savedJournalListScroll;
    if (journalEntryEl && savedJournalEntryScroll != null) journalEntryEl.scrollTop = savedJournalEntryScroll;

    if (chatEl) {
      if (chatFollow) chatEl.scrollTop = chatEl.scrollHeight;
      else if (savedChatScroll != null) chatEl.scrollTop = savedChatScroll;
      chatConvShown = S.activeId;
    }
    // After a forced reload, restore the saved scroll once the active
    // conversation's content has hydrated (tall enough to scroll).
    if (chatEl && pendingScroll && String(S.activeId) === String(pendingScroll.conv) && chatEl.scrollHeight > chatEl.clientHeight + 8) {
      chatEl.scrollTop = pendingScroll.scroll;
      pendingScroll = null;
    }
    if (hadFocus && promptEl) { promptEl.focus(); if (caret != null) try { promptEl.setSelectionRange(caret, caret); } catch (_) {} }
    // A memoised bubble's job clocks are as old as its HTML.
    tickJobTimes();
  }

  // ── sidebar (expanded) ──────────────────────────────────────────────────
  function buildSidebarExpanded(drawer) {
    const convs = visibleConvs();
    // Drawer mode (narrow): a fixed overlay sized to the phone rather than a docked
    // column, closed via the collapse button or the backdrop.
    const w = drawer ? Math.min(300, Math.round((typeof window !== 'undefined' ? window.innerWidth : 360) * 0.82)) : S.sidebarW;
    const pos = drawer ? 'position:fixed; top:var(--zvt,0px); left:0; height:var(--zvh,100dvh); z-index:41; box-shadow:0 6px 44px rgba(0,0,0,0.65);' : 'height:100%;';
    const closeSidebar = drawer ? () => setState({ sidebarDrawer: false }) : () => setState({ sidebarCollapsed: true });
    const rows = convs.map((c) => {
      const active = c.id === S.activeId;
      return h('button', {
        onClick: () => selectConv(c.id),
        style: 'position:relative; display:flex; align-items:center; width:100%; padding:0.45rem 0.7rem 0.45rem 0.9rem; border-radius:7px; border:none; background:' + (active ? '#2c3d52' : 'transparent') + '; color:' + (active ? '#d0dae4' : '#7a90a8') + '; font:inherit; font-size:0.8rem; line-height:1.35; cursor:pointer; text-align:left; min-width:0; font-weight:' + (active ? '500' : '400') + '; margin-bottom:1px;',
      },
        h('span', { style: 'position:absolute; left:0; top:20%; bottom:20%; width:2px; border-radius:1px; background:' + (active ? ACCENT : 'transparent') + ';' }),
        h('span', { style: 'flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-style:' + (c.archived ? 'italic' : 'normal') + '; color:' + (c.archived ? '#5a7088' : 'inherit') + ';' }, c.title),
        // Archived is terminal (no restore) — show a static badge, no action.
        c.archived
          ? h('span', { title: 'Archived (read-only)', style: 'flex-shrink:0; font-size:11px; line-height:1; color:#5a7088; margin-left:3px; opacity:0.75;' }, '🗄')
          : h('span', { 'data-act': 'archive', title: 'Archive conversation', onClick: (e) => archiveConv(c.id, e), style: 'flex-shrink:0; width:20px; height:20px; border-radius:4px; color:#8197ad; font-size:14px; line-height:1; cursor:pointer; display:flex; align-items:center; justify-content:center; margin-left:3px; opacity:0.85;' }, '×')
      );
    });
    return h('div', { class: 'zscroll-blue z-sb', style: 'width:' + w + 'px; flex-shrink:0; ' + pos + ' display:flex; flex-direction:column; background:#1e2a3a; color:#c0ccd8;' },
      h('div', { style: 'flex-shrink:0; display:flex; align-items:center; justify-content:space-between; padding:0.9rem 0.8rem 0.75rem; border-bottom:1px solid #2a3848; background:#19222f;' },
        // The brand corner is the estate switcher — the same control, from the
        // same module, as tokera.com and the npcd console. Built fresh on each
        // render because this header re-renders; it holds no state of its own
        // beyond `<details open>`, which is the point of using `<details>`.
        estateSwitcher('zend', { homeHref: '/' }),
        h('div', { style: 'display:flex; align-items:center; gap:5px;' },
          iconBtn('M7 2v10M2 7h10', 'New conversation', newConv, 27),
          iconBtn('M9 2L4 7l5 5', drawer ? 'Close' : 'Collapse sidebar', closeSidebar, 27))),
      h('div', { class: 'zscroll-blue', style: 'flex:1; min-height:0; overflow-y:auto; padding:0 0.4rem 0.5rem;' },
        convs.length ? rows : [h('div', { style: 'padding:1rem 0.9rem; font-size:0.775rem; color:#4a6278;' }, 'No conversations yet.')]),
      // The footer clears the phone's home indicator / gesture bar: the page is
      // `viewport-fit=cover`, so without the inset the checkbox sits under it.
      h('div', { class: 'z-sbfoot', style: 'flex-shrink:0; padding:0.55rem 0.85rem calc(0.65rem + env(safe-area-inset-bottom, 0px)); border-top:1px solid #2a3848; background:#19222f;' },
        h('label', { onClick: toggleArchived, style: 'display:flex; align-items:center; gap:0.45rem; font-size:0.72rem; color:#6a8098; cursor:pointer; user-select:none;' },
          h('span', { style: 'width:13px; height:13px; border-radius:3px; border:1px solid #445870; background:' + (S.showArchived ? ACCENT : 'transparent') + '; display:flex; align-items:center; justify-content:center; color:#fff; font-size:9px;' }, S.showArchived ? '✓' : ''),
          'Show archived'),
        maintenanceIndicator()));
  }
