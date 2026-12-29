// The console's state and how a conversation's content is drawn.
//
// The tiny hyperscript, the page state `S`, the navigation tag, and the
// content renderer: markdown, think blocks, tool calls and job blocks, with
// bodies drawn only when opened.

  'use strict';
  const API = window.ZendAPI;
  const ACCENT = '#c98a3e';
  // Executable / installer / auto-run file types that are never uploaded —
  // kept in sync with the server's `BLOCKED_UPLOAD_EXTS` (conv_files.rs). The
  // server is authoritative; this client-side block just fails fast with a
  // clear message before any bytes leave the browser.
  const BLOCKED_UPLOAD_EXTS = new Set([
    'exe','dll','so','dylib','com','scr','pif','cpl','sys','drv','ocx','o','a','lib','bin','elf','out','ko',
    'msi','msp','msc','cab','dmg','pkg','app','deb','rpm','apk','ipa','appx','appimage','gadget',
    'bat','cmd','vbs','vbe','wsf','wsh','hta','jse','wsc','reg','lnk','scf','inf',
    'jar','class',
  ]);
  function blockedUploadReason(name) {
    // Trim trailing dots/spaces first — Windows strips them on the server side,
    // so `payload.exe.` would materialise as `payload.exe`. Mirror of the
    // authoritative server gate (conv_files::blocked_upload_reason).
    const cleaned = String(name || '').replace(/[.\s]+$/, '');
    const m = /\.([^.]+)$/.exec(cleaned);
    if (m && BLOCKED_UPLOAD_EXTS.has(m[1].toLowerCase())) return 'executable, installer, and auto-run file types are not allowed';
    return null;
  }
  const PROJ_PALETTE = ['#c98a3e', '#6f9ed8', '#6cb39a', '#9b8fdf', '#d08a8a', '#cdb24a'];
  // Below this viewport width the left pane forces to its rail and the
  // projection timeline gutter is hidden, reclaiming horizontal space.
  const NARROW_W = 820;
  // A reply whose stream broke after the daemon took it is picked up again —
  // at most this many times per reply, this long after the break.
  const MAX_REATTACH = 5;
  const REATTACH_DELAY_MS = 1000;
  // At/above this width the chat reserves a right margin so its content stops
  // left of the floating Logs/Files pills instead of running under them.
  const WIDE_W = 1100;

  // ── tiny hyperscript: real event listeners, html via {html} ──────────────
  function h(tag, props) {
    const el = document.createElement(tag);
    props = props || {};
    for (const k in props) {
      const v = props[k];
      if (v == null || v === false) continue;
      if (k === 'style') el.setAttribute('style', v);
      else if (k === 'class') el.className = v;
      else if (k === 'html') el.innerHTML = v;
      else if (k === 'ref' && typeof v === 'function') v(el);
      else if (k.length > 2 && k.slice(0, 2) === 'on' && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
      else if (v === true) el.setAttribute(k, '');
      else el.setAttribute(k, v);
    }
    for (let i = 2; i < arguments.length; i++) {
      const kids = arguments[i];
      (Array.isArray(kids) ? kids : [kids]).forEach((kid) => {
        if (kid == null || kid === false) return;
        el.appendChild(kid.nodeType ? kid : document.createTextNode(String(kid)));
      });
    }
    return el;
  }

  // ── state ────────────────────────────────────────────────────────────────
  const now = Date.now();

  // Composer-dial preference persistence (per-user, browser-local).
  function dialPref(key, dflt) {
    try {
      const v = parseInt(localStorage.getItem(key), 10);
      return Number.isInteger(v) && v >= 0 && v <= 4 ? v : dflt;
    } catch (_) { return dflt; }
  }
  function saveDialPref(key, value) {
    try { localStorage.setItem(key, String(value)); } catch (_) {}
  }
  // The tools modes, by wire id, in dial order — a mode's level is its index.
  const TOOL_MODE_IDS = ['none', 'restricted', 'comprehensive'];
  // Which of those this caller may use, and the one it starts at: from
  // GET /v1/me (`loadAccess`). Until that answers the page assumes the least —
  // the daemon holds a mode above the caller's role to Restricted regardless,
  // so this only decides what the dial offers. `admin` decides whether the
  // Agents pill is offered; the daemon refuses its routes to anyone else.
  const ACCESS = { modes: ['none', 'restricted'], dflt: 'restricted', admin: false };
  function toolsAllowed(level) { return ACCESS.modes.indexOf(TOOL_MODE_IDS[level]) !== -1; }
  function toolsDefaultLevel() { return Math.max(0, TOOL_MODE_IDS.indexOf(ACCESS.dflt)); }
  // The tools level a turn actually uses: the one asked for when this caller
  // may use it, else the caller's default. `S.toolsLevel` holds what was ASKED
  // for — a saved preference, a conversation's recorded dial, or null for none
  // — unclamped, because the role arrives after the first render: clamping on
  // the way in would pin an admin's saved choice to the anonymous default.
  // Everything that shows or sends the level reads it through here.
  function clampTools(level) { return (typeof level === 'number' && toolsAllowed(level)) ? level : toolsDefaultLevel(); }
  function toolsPref() { return dialPref('zend.tools', null); }
  // The provenance settings, by wire id, in dial order — a setting's level is
  // its index. `S.provenanceLevel` holds what was asked for, or null for none;
  // the level a turn uses is read through `clampProvenance`, where none asked
  // for follows the tools dial as the daemon's own default does: memory with
  // tools, balanced without.
  const PROVENANCE_IDS = ['off', 'memory', 'balanced', 'extensive'];
  function clampProvenance(level) {
    if (PROVENANCE_IDS[level]) return level;
    return PROVENANCE_IDS.indexOf(clampTools(S.toolsLevel) > 0 ? 'memory' : 'balanced');
  }
  function provenancePref() { return dialPref('zend.provenanceLevel', null); }
  // Thinking starts at deep.
  function effortPref() { return dialPref('zend.effort', 3); }
  // The dials a conversation was last run at, adopted when it opens so the
  // composer shows what its next turn will actually use. Deliberately NOT
  // written to localStorage: that preference is the starting point for NEW
  // conversations, and opening an old one must not redefine it.
  function adoptDials(d) {
    // A conversation that has never taken a turn records no dials. It opens at
    // the user's OWN defaults — the same starting point `newConv` uses — not at
    // whatever the conversation they just closed happened to be held at, which
    // is what leaving the composer untouched would have shown them.
    if (!d) {
      S.effortLevel = effortPref();
      S.verbosityLevel = dialPref('zend.verbosity', 2);
      S.toolsLevel = toolsPref();
      S.provenanceLevel = provenancePref();
      return;
    }
    if (typeof d.effort === 'number') S.effortLevel = d.effort;
    if (typeof d.verbosity === 'number') S.verbosityLevel = d.verbosity;
    if (typeof d.tools === 'number') S.toolsLevel = d.tools;
    if (typeof d.provenance === 'number') S.provenanceLevel = d.provenance;
  }

  const S = {
    conversations: [],   // filled by the async seed at boot (mock is sync, live fetches)
    toolSchemas: {},     // tool name → argument JSON Schema (zend's entries in GET /v1/tools)
    toolSchemaGen: 0,    // bumped when toolSchemas lands; part of the render-cache key
    activeId: null,
    loaded: {},
    // Off at every load, never remembered: left on in one browser, it kept
    // archived conversations — and each one just archived — in that browser's
    // list with nothing to say why.
    showArchived: false,
    sidebarCollapsed: false,
    sidebarDrawer: false,   // narrow only: the conversation list open as an overlay drawer
    confirm: null,          // in-app confirm dialog: { title, body, confirmLabel, danger, onConfirm }
    hydrating: {},          // conv id → true while its first fetch is in flight (the pane shows it loading)
    hydrateGen: {},         // conv id → the newest history fetch asked for; an older one landing late is dropped
    reattempts: {},         // conv id → reconnects made to a reply whose stream broke; cleared when one finishes
    // conv id → true for a reply still in flight on the daemon that this page is
    // not following. The page follows one reply at a time — the one in view — so
    // another conversation's stream is let go rather than ended; opening it
    // picks the reply up again from the daemon (`reattachConv`).
    detached: {},
    loadError: {},          // conv id → why its first fetch failed (the pane offers a retry)
    convMenuOpen: false,    // the open conversation's actions menu, under its title
    narrow: (typeof window !== 'undefined' && window.innerWidth < NARROW_W),
    wide: (typeof window !== 'undefined' && window.innerWidth >= WIDE_W),
    sidebarW: 220,
    logW: 310,
    dragging: null,
    promptValue: '',
    logsOpen: false,
    // Composer dials are a per-user browser preference (persisted in
    // localStorage, like the theme), so a new conversation starts
    // with the user's last-chosen settings rather than a hardcoded default.
    effortLevel: effortPref(),
    verbosityLevel: dialPref('zend.verbosity', 2),
    toolsLevel: toolsPref(),
    provenanceLevel: provenancePref(),
    openMenu: null,
    theme: (function () { try { return localStorage.getItem('zend.theme') || 'dark'; } catch (_) { return 'dark'; } })(),
    themeMenuOpen: false,
    substrateOpen: false,
    substrateNode: null,
    substrateLoading: false,       // the panel's point / context fetch is in flight
    substrateError: null,          // why that fetch failed
    substrateMsg: null,           // the assistant bubble the panel was opened from (decoded tail)
    substrateUserMsg: null,        // the user message preceding it (the active turn body)
    substrateHistory: [],          // prior conversation messages (verbatim, with roles)
    substrateContent: null,        // name → authored section text (fetched lazily)
    substrateTurnContent: {},      // "group::timeline::index" → { text?, user, assistant, layout } memory-tier body
    substrateTargetLayer: '',      // the dialogue/target layer name (for message prefixes)
    substrateGlue: null,           // dialect framing markers (system/user/assistant start/end)
    substrateGroupOpen: {},        // group key → open? (default closed/collapsed)
    substrateFiles: [],            // the knowledge base's files the open point placed, each under its layer
    substrateExpanded: {},         // section key → expanded (show content)?
    filesOpen: false,
    // The working-journal dock (docs/zend_journal.md §8): the journal of the
    // open conversation as GET …/journal last returned it, keyed by its id so
    // a switch of conversation is never shown another's. The dock sits at the
    // bottom right of the conversation, a pill when collapsed and a short
    // scrolling card when open; which of the two is this browser's choice.
    journalOpen: (function () { try { return localStorage.getItem('zend.journalDock') === 'open'; } catch (_) { return false; } })(),
    journal: null,          // { convId, view } — view is the daemon's JSON
    journalError: null,
    // The entry open in the journal modal: { convId, entry, page, loading,
    // error } — `page` is the turns behind it as journal_read pages them,
    // extended as more is asked for.
    journalEntry: null,
    topMenuOpen: false,   // narrow only: the top-right actions collapsed under a menu button
    dragActive: false,
    lastUploadedId: null,
    fileView: null,
    thinkOpen: {},
    // Which tool cards the reader has opened, keyed conv:msg:toolIndex.
    //
    // A `<details>` keeps its own open state, and that state lives only in the
    // element — so every rebuild dropped it. The card is re-emitted from a
    // string with no `open` attribute by `render()`, by `hydrateConv()`, and,
    // the one that made it look spontaneous, by `liveUpdateStreaming()`: a
    // reader opens a finished tool card while the next tool runs, and the next
    // stream event a few seconds later replaces the bubble's innerHTML and the
    // card shuts. `thinkOpen` already did this for think blocks; tool cards were
    // never wired up. Keyed per card rather than per message, so opening one
    // does not open its siblings.
    toolOpen: {},
    approvals: {},                 // approval id → { pending, grant } | { state, answer } | { error }
    // job handle → { kind, ended, line, conversation, total, size, lines, tail,
    // open, fresh, began, messages, turns, rev } — written through `setJob`.
    jobs: {},
    upload: null,
    // The daemon's background ingestion backlog (GET /v1/status
    // `ingest_backlog`) — `{ processed, total, last_item }`, or null when
    // there is none to show.
    ingestBacklog: null,
    // The calibration runs' progress (GET /v1/status `experience`) —
    // `{ done, owed }`, or null while none is owed.
    experience: null,
    // `connecting` until the daemon first answers (a quiet splash); the startup
    // card only when it reports that it is actually loading.
    boot: { state: 'connecting' },
    // Set while the boot poll has gone unanswered long enough to say so
    // (`unanswered`): `{ reason, since }`. Drawn over the splash or the load
    // card; cleared by the first answer.
    unreachable: null,
  };

  let chatEl = null, logEl = null, promptEl = null, filesListEl = null, substrateEl = null;
  // The one reply stream the page holds. One, whatever number of conversations
  // are answering: a stream keeps its connection for the whole turn, and over
  // plain HTTP/1.1 a browser allows six per origin across every tab, so a
  // stream per conversation starves the status poll and every fetch behind it.
  let stream = null, logUnsub = null, hlTimer = null;
  // Identifies the stream `startStream` last opened; its handlers act only
  // while it is still this one.
  let streamToken = null;
  let streamConv = null;   // the conversation that stream belongs to
  let savedChatScroll = null, savedSubstrateScroll = null;
  // The journal dock's list and the journal modal's body, kept across the
  // full re-render as the chat's scroll is. The list opens at its newest entry.
  let journalListEl = null, journalEntryEl = null;
  let journalListAtEnd = true, savedJournalListScroll = 0, savedJournalEntryScroll = null;
  // Follow the bottom only while the reader is AT the bottom: every update asks
  // where the view is just before it changes the page, and pins to the new
  // bottom only if it was at the old one. A flag set by scroll events could
  // not do this — opening a block above the bottom grows the page without a
  // scroll event, so the flag still said "following" and the next token
  // yanked the reader away from what they had just opened.
  // `chatConvShown` is the conversation the chat last drew: a different one
  // opens at its bottom.
  let chatConvShown = null, logStick = true;
  const nearBottom = (el) => !el || (el.scrollHeight - el.scrollTop - el.clientHeight) < 24;
  // A press inside the chat holds the streaming patch until it is released:
  // the patch rewrites the streaming bubble, and a click whose press and
  // release land on two different copies of a block's header opens nothing.
  let chatPointerDown = false;

  // ── navigation tag ───────────────────────────────────────────────────────
  // The active conversation lives in the URL hash, so a forced reload (after a
  // daemon rebuild) lands the user back on the same conversation. The chat
  // scroll position rides across the reload in sessionStorage.
  function readHashConv() { const m = (location.hash || '').match(/conv=([^&]+)/); return m ? decodeURIComponent(m[1]) : null; }
  function writeHashConv(id) {
    try { const want = id ? ('#conv=' + encodeURIComponent(id)) : ''; if (location.hash !== want) history.replaceState(null, '', location.pathname + location.search + want); } catch (_) {}
  }
  let pendingScroll = (function () { try { const v = sessionStorage.getItem('zend.reload'); sessionStorage.removeItem('zend.reload'); return v ? JSON.parse(v) : null; } catch (_) { return null; } })();
  function saveScrollForReload() { try { sessionStorage.setItem('zend.reload', JSON.stringify({ conv: S.activeId, scroll: chatEl ? chatEl.scrollTop : 0 })); } catch (_) {} }
  // Capture the build on first sighting; force a reload when it changes.
  function checkBuild(st) {
    if (!st || !st.build) return false;
    if (!window.ZEND_BUILD) { window.ZEND_BUILD = st.build; return false; }
    if (st.build !== window.ZEND_BUILD) { saveScrollForReload(); location.reload(); return true; }
    return false;
  }

  function setState(patch, cb) { Object.assign(S, patch); render(); if (cb) cb(); }
  // Streaming updates (tokens / projections) patch ONLY the streaming message's
  // content in place — they never rebuild the whole chat, so the scroller's
  // `scrollTop` is never reset. That's the structural fix for jerky scrolling:
  // with nothing resetting the scroll there's nothing to restore, so the user's
  // scroll is left completely free; we only pin to the bottom when they're
  // already there. Falls back to a full render if the message isn't in the DOM
  // yet (first paint of the turn) or the target conversation isn't on screen.
  let _livePending = false, _liveLast = 0, _liveTimer = null;
  // The live re-parse cost grows with the message length (it re-parses the whole
  // message-so-far), so at 60fps a long reply is quadratic. Cap the full re-parse
  // to ~12fps while streaming — tokens still appear smoothly, at a fraction of the
  // CPU. A trailing timer guarantees the final state renders; onDone re-renders too.
  const LIVE_MIN_MS = 80;
  function _now() { return typeof performance !== 'undefined' ? performance.now() : Date.now(); }
  function scheduleLiveUpdate(convId) {
    if (convId !== S.activeId) return;   // off-screen conversation: state is enough
    if (_livePending) return;
    _livePending = true;
    const run = () => { _livePending = false; _liveLast = _now(); liveUpdateStreaming(); };
    const wait = LIVE_MIN_MS - (_now() - _liveLast);
    if (wait <= 0) requestAnimationFrame(run);
    else { clearTimeout(_liveTimer); _liveTimer = setTimeout(() => requestAnimationFrame(run), wait); }
  }
  function liveUpdateStreaming() {
    // Never rebuild the message DOM out from under an active text selection in
    // the chat — doing so collapses the user's selection mid-copy (and the
    // follow-to-bottom would yank the viewport). The streamed content is held in
    // state, so the next token/projection re-fires this once the selection
    // clears; nothing is lost, the live view just pauses while you select.
    const seln = window.getSelection && window.getSelection();
    if (seln && !seln.isCollapsed && seln.rangeCount && chatEl &&
        chatEl.contains(seln.getRangeAt(0).commonAncestorContainer)) return;
    // The same while a press is held in the chat; its release re-fires this.
    if (chatPointerDown) return;
    const conv = activeConv();
    if (!conv || !chatEl) { render(); return; }
    let idx = -1, m = null;
    for (let i = conv.history.length - 1; i >= 0; i--) {
      if (conv.history[i].role === 'assistant') { idx = i; m = conv.history[i]; break; }
    }
    const row = idx >= 0 && chatEl.querySelector('[data-msg="' + idx + '"]');
    const zmd = row && row.querySelector('.zmd');
    if (!zmd) { render(); return; }   // not laid out yet — fall back to full render
    // What the reader has open in the bubble now is what it keeps: read from
    // the page itself, so a block opened a moment ago — its `toggle` event
    // still queued — is not shut by this rewrite.
    harvestOpen(zmd, conv.id, idx);
    const open = openThinks(conv.id + ':' + idx);
    // Whether the reader is at the bottom, asked before the page changes.
    const follow = nearBottom(chatEl);
    // The hover popover is parented to `<body>` and hidden by the bar's own
    // `mouseleave`. The write below destroys the hovered bar outright, so that
    // event never fires and the popover is left floating at fixed coordinates —
    // over and past the block it described — until the next full `render()`.
    // `render()` hides it for exactly this reason; the streaming patch did not.
    hideProjPopover();
    const before = zmd.offsetHeight;
    zmd.innerHTML = nodeHtml(m, open);
    holdStreamHeight(zmd, m, before);
    restoreToolOpen(zmd, conv.id, idx);
    // The bars are measured against the DOM's current layout, which keeps
    // shifting turn by turn while this message is still streaming — showing
    // them mid-stream means they never line up with what they're pointing
    // at. Skip while active; the completed-turn render below draws them once
    // the layout has settled.
    if (!S.narrow && !m.streaming) applyProjSegments(zmd, m);
    // Keep any live thinking ticker scrolled to its tail so the newest words sit at
    // the right and roll leftward through the fade as more stream in.
    zmd.querySelectorAll('.think-ticker').forEach((t) => { t.scrollLeft = t.scrollWidth; });
    if (follow) chatEl.scrollTop = chatEl.scrollHeight;
  }
  // Note in state which of a bubble's blocks are open on the page.
  function harvestOpen(zmd, convId, idx) {
    const cards = zmd.querySelectorAll('details.tool-call-card');
    for (let i = 0; i < cards.length; i++) S.toolOpen[blockKey(cards[i], convId, idx)] = cards[i].open;
    // Each thinking block under its own key, as the cards are.
    const thinks = zmd.querySelectorAll('details.think-block');
    for (let i = 0; i < thinks.length; i++) S.thinkOpen[blockKey(thinks[i], convId, idx)] = thinks[i].open;
  }
  // **A streaming reply never shrinks.** Its phases swap blocks of different
  // heights — a file being written is drawn in a box up to 18rem tall that
  // folds to a one-line card when the call completes, and a tool round's
  // "Reading tool output" bar comes and goes — and every shrink pulled the
  // page up under the reader before the follow-to-bottom pulled it back. So
  // while it streams, the bubble holds the tallest height it has reached as
  // its minimum, and what comes next fills the space rather than the page
  // jumping to make it. The hold ends with the stream: one settle at the end,
  // not one per phase.
  function holdStreamHeight(zmd, m, before) {
    if (!m.streaming) {
      m.heightFloor = 0;
      zmd.style.minHeight = '';
      return;
    }
    m.heightFloor = Math.max(m.heightFloor || 0, before);
    zmd.style.minHeight = m.heightFloor ? m.heightFloor + 'px' : '';
  }
  function activeConv() { return S.conversations.find((c) => c.id === S.activeId) || null; }

  // ── content rendering (markdown + think + tool calls) ───────────────────
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function mdInline(s) {
    s = esc(s);
    s = s.replace(/`([^`]+)`/g, (m, c) => '<code>' + c + '</code>');
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
    return s;
  }
  // Auto-wrap runs of ASCII-tree / box-drawing lines (├└│─ etc.) in a ```text
  // fence so file trees and diagrams render monospace instead of ragged prose.
  function preprocess(raw) {
    const TREE_LINE = /[├└│┼┤┬┴─╴]|^\s*[|+\\`][-─ ]/;
    const lines = raw.split('\n');
    const out = [];
    let i = 0;
    while (i < lines.length) {
      if (/^```/.test(lines[i])) {
        out.push(lines[i++]);
        while (i < lines.length && !/^```/.test(lines[i])) out.push(lines[i++]);
        if (i < lines.length) out.push(lines[i++]);
        continue;
      }
      if (TREE_LINE.test(lines[i])) {
        const run = [];
        let j = i;
        while (j < lines.length && !/^```/.test(lines[j])) {
          if (TREE_LINE.test(lines[j]) || (lines[j].trim() === '' && run.length > 0)) run.push(lines[j++]);
          else break;
        }
        while (run.length && run[run.length - 1].trim() === '') run.pop();
        if (run.length >= 2) { out.push('```text'); for (const r of run) out.push(r); out.push('```'); i = j; continue; }
      }
      out.push(lines[i++]);
    }
    return out.join('\n');
  }

  // A list item: leading indent, ordered (`1.`) vs unordered (`-`/`*`), content.
  function listItemMatch(line) {
    const m = line.match(/^(\s*)([-*]|\d+\.)\s+(.*)$/);
    return m ? { indent: m[1].length, ordered: /\d/.test(m[2]), content: m[3] } : null;
  }
  // Parse a list (with nested sub-lists) starting at lines[i]. Indentation drives
  // nesting: a deeper-indented item becomes a sub-list inside the preceding item;
  // a shallower item ends this level. Blank lines between items are tolerated.
  // Returns [html, nextIndex].
  function renderListBlock(lines, i) {
    const first = listItemMatch(lines[i]);
    const indent = first.indent, ordered = first.ordered;
    let html = ordered ? '<ol>' : '<ul>';
    while (i < lines.length) {
      if (lines[i].trim() === '') {
        let j = i + 1;
        while (j < lines.length && lines[j].trim() === '') j++;
        const nm = j < lines.length ? listItemMatch(lines[j]) : null;
        if (nm && nm.indent >= indent) { i = j; continue; }
        break;
      }
      const m = listItemMatch(lines[i]);
      if (!m || m.indent < indent) break;
      if (m.indent > indent) {
        const nested = renderListBlock(lines, i);
        html = html.replace(/<\/li>$/, nested[0] + '</li>');
        i = nested[1];
        continue;
      }
      html += '<li>' + mdInline(m.content) + '</li>';
      i++;
    }
    return [html + (ordered ? '</ol>' : '</ul>'), i];
  }

  function renderMd(text) {
    const lines = preprocess(text).split('\n');
    let html = '', i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (/^```/.test(line)) {
        const lang = line.slice(3).trim() || 'text';
        const body = []; i++;
        while (i < lines.length && !/^```/.test(lines[i])) { body.push(lines[i]); i++; }
        i++;
        html += '<div class="code-block"><div class="code-block-header"><span class="code-lang">' + esc(lang.replace(/\s.*/, '')) + '</span><button class="copy-btn">Copy</button></div><pre><code>' + esc(body.join('\n')) + '</code></pre></div>';
        continue;
      }
      if (/^(#{1,3})\s+/.test(line)) {
        const m = line.match(/^(#{1,3})\s+(.*)/);
        html += '<h' + m[1].length + '>' + mdInline(m[2]) + '</h' + m[1].length + '>';
        i++; continue;
      }
      if (listItemMatch(line)) {
        const r = renderListBlock(lines, i);
        html += r[0]; i = r[1];
        continue;
      }
      if (line.trim() === '') { i++; continue; }
      const para = [];
      while (i < lines.length && lines[i].trim() !== '' && !/^```/.test(lines[i]) && !/^\s*[-*]\s+/.test(lines[i]) && !/^\s*\d+\.\s+/.test(lines[i]) && !/^#{1,3}\s+/.test(lines[i])) { para.push(lines[i]); i++; }
      html += '<p>' + mdInline(para.join(' ')) + '</p>';
    }
    return html;
  }
  // A user turn that is purely a tool result, e.g. `<tool_response>{…}</tool_response>`,
  // and its blocks, one per call, in order (`tool-responses.js`).
  const { isToolResponse, toolResponseBlocks, responsesOf } = window.ZendToolResponses;
  // Pull the inner payload out of a `<tool_response>…</tool_response>` turn and
  // classify it (an `error`/`detail` key ⇒ the call failed).
  function toolResponseInfo(content) {
    // Hydrated turns supply `<tool_response>…</tool_response>` text; live `tool`
    // done events stash the raw response object. Normalize to a string first —
    // calling `.trim()` on an object throws and would freeze the live render.
    if (content != null && typeof content !== 'string') content = JSON.stringify(content);
    const m = /<tool_response>([\s\S]*?)<\/tool_response>/.exec(content || '');
    // A round of several calls labels each stored block `[i/n name]` ahead of
    // its body (`format_tool_responses`); the live event carries the body
    // alone. Read past the label, or a stored failure parses as no JSON and its
    // card turns green on the reload.
    const raw = (m ? m[1] : (content || '')).trim().replace(/^\[\d+\/\d+ [^\]\n]+\]\n/, '');
    let obj = null; try { obj = JSON.parse(raw); } catch (_) {}
    const isError = !!(obj && (obj.error || obj.detail));
    return { raw, isError, obj };
  }
  // A one-line account of what a call touched, for the collapsed header: the
  // file or folder it named, then what came back — the excerpt's page and line
  // range for a read, the entry count for a listing. Any other tool shows its
  // first string argument. Either part is empty when there is nothing to say.
  // A read or a listing also names its repository: a workspace holds several,
  // and `src/lib.rs` alone does not say which one's was read.
  function toolSubject(name, args, resp) {
    const repo = (name === 'file_read' || name === 'file_list') && typeof args.repo === 'string' ? args.repo : '';
    let subject = '';
    if (name === 'file_list') {
      // Only file_list gives an empty path a meaning of its own ("the
      // project root") — anything else with an empty path just has an
      // empty subject, handled by the branch below like any other string.
      subject = (typeof args.path === 'string' && args.path) ? args.path : 'project root';
    } else if (typeof args.path === 'string') {
      subject = args.path;
    } else {
      const first = Object.values(args).find((v) => typeof v === 'string' && v);
      if (first) subject = first;
    }
    // What the read asked for, shown even before a response has come back —
    // `file_read` names exactly one of `part`, `lines` or `list`.
    let detail = '';
    if (name === 'file_read') {
      if (typeof args.part === 'string') detail = 'part ' + args.part;
      else if (typeof args.lines === 'string') detail = 'lines ' + args.lines;
      else if (typeof args.list === 'number') detail = 'list ' + args.list;
    }
    // file_read's closing line, once the response lands:
    // "end of repo/path lines 1-198 of 1420 — …" — the lines the read held and
    // the file's length, richer than the call alone.
    const held = resp && name === 'file_read'
      && /end of \S+ lines (\d+(?:-\d+)?) of (\d+) —/.exec(resp.raw);
    if (held) detail = 'lines ' + held[1] + ' of ' + held[2];
    else if (resp && name === 'file_read' && / holds no text — \d+ line\(s\), all blank/.test(resp.raw)) detail = 'empty';
    else if (resp && resp.obj && resp.obj.paging && typeof resp.obj.paging.total === 'number') {
      const p = resp.obj.paging;
      detail = p.total + (p.total === 1 ? ' file' : ' files') + (p.pages > 1 ? ' · page ' + p.page + '/' + p.pages : '');
    }
    return { repo, subject, detail };
  }
  // Every parameter the tool takes: the ones the call passed, in call order,
  // then the ones it left out — dimmed, with the default they took (the schema's
  // `default`, else just "default"). Without a schema (catalog not fetched yet,
  // or a tool it doesn't know) only the passed arguments are listed.
  function toolArgRows(name, args) {
    const show = (v) => (typeof v === 'string' ? v : JSON.stringify(v));
    const row = (k, val, dflt) => '<div class="tool-call-arg' + (dflt ? ' dflt' : '') + '"><span class="tool-call-arg-key">' + esc(k) + '</span><span class="tool-call-arg-sep">:</span><span class="tool-call-arg-val">' + esc(val) + '</span></div>';
    const schema = S.toolSchemas[name];
    const props = (schema && schema.properties) || {};
    const passed = Object.keys(args).map((k) => row(k, show(args[k]), false));
    // A property may be a bare boolean schema (`true`), which has no `default`.
    const hasDefault = (p) => !!p && typeof p === 'object' && 'default' in p;
    const omitted = Object.keys(props).filter((k) => !(k in args)).map((k) =>
      row(k, hasDefault(props[k]) ? show(props[k].default) + ' (default)' : 'default', true));
    return passed.concat(omitted).join('');
  }
  // Argument names that hold where a call writes, not what — shown as the
  // writing box's file, and never themselves the "content" being written.
  const TARGET_KEYS = ['path', 'file_path', 'filename', 'file', 'name'];
  // A call still being decoded. Once it is writing a value other than its
  // target — a file's content, typically thousands of tokens — the text is
  // shown as it arrives, under the tool and the file it is going to, so a long
  // write reads as work in progress rather than a frozen "Calling tool…".
  function pendingCallCard(json) {
    return pendingCard(window.ZendPartialCall ? window.ZendPartialCall.parse(json) : { name: null, args: {}, writing: null });
  }
  // `call` = { name, args, writing }: the writing box while it writes a value
  // other than its target, else a one-line "Calling …" card.
  function pendingCard(call) {
    if (call.writing && TARGET_KEYS.indexOf(call.writing) === -1) return authoringCard(call);
    const label = call.name ? 'Calling ' + esc(call.name) + '…' : 'Calling tool…';
    return '<div class="tool-call-card pending"><div class="tool-call-header"><span class="tool-call-icon">⚙</span><span class="tool-call-name">' + label + '</span></div></div>';
  }
  // The live writing box: the value being written, pinned to its newest lines.
  // Only the tail is drawn — the card is redrawn on every token, and a file can
  // run to tens of thousands of characters.
  function authoringCard(call) {
    const text = call.args[call.writing] || '';
    const key = TARGET_KEYS.find((k) => k !== 'name' && typeof call.args[k] === 'string');
    const target = key ? call.args[key] : '';
    const lines = text ? text.split('\n').length : 0;
    const TAIL = 6000;
    const shown = text.length > TAIL ? text.slice(-TAIL) : text;
    return '<div class="tool-author" aria-live="off">' +
      '<div class="tool-author-head"><span class="tool-author-icon">✎</span>' +
      '<span class="tool-author-label">Writing</span>' +
      (target ? '<span class="tool-author-file">' + esc(target) + '</span>' : '') +
      '<span class="tool-author-meta">' + esc(call.name || 'tool') + ' · ' + esc(call.writing) + ' · ' +
      lines.toLocaleString() + (lines === 1 ? ' line · ' : ' lines · ') + text.length.toLocaleString() + ' chars</span></div>' +
      '<div class="tool-author-body"><pre>' + (text.length > TAIL ? '<span class="tool-author-more">…</span>' : '') +
      esc(shown) + '<span class="tool-author-caret"></span></pre></div></div>';
  }
  // An expandable tool-call block: header (name, what it touched, result
  // badge), then every parameter and — when the matching `<tool_response>` is
  // paired in — the tool output. A call still being decoded is drawn by
  // `pendingCallCard` instead.
  // `tokens`: the output's length in tokens as it sits in the context, when
  // the daemon reported it.
  // `idx` is the card's position among the tool cards of its own message, and
  // becomes its identity for the open state `restoreToolOpen` puts back after a
  // rebuild. It is emitted as `data-tool` rather than resolved to an `open`
  // attribute here, so the memoised HTML string stays independent of who has
  // opened what.
  function toolCard(json, complete, output, running, tokens, idx) {
    if (!complete) return pendingCallCard(json);
    let parsed;
    try { parsed = JSON.parse(json.trim()); } catch (e) { parsed = null; }
    // A call that is not JSON — cut off, or malformed — still names its tool
    // and usually its path in its text; the daemon answers it with an error
    // result, and the card should say which call that error belongs to.
    const textField = (key) => { const m = new RegExp('"' + key + '"\\s*:\\s*"([^"\\\\]+)"').exec(json); return m ? m[1] : null; };
    const name = (parsed && parsed.name) || textField('name') || 'tool call';
    let args = (parsed && (parsed.arguments || parsed.parameters || parsed.params)) || {};
    if (!parsed && textField('path')) args = { path: textField('path') };
    // Some calls carry their arguments as a JSON-encoded string.
    if (typeof args === 'string') { try { args = JSON.parse(args); } catch (_) { args = { arguments: args }; } }
    if (!args || typeof args !== 'object' || Array.isArray(args)) args = {};
    const argsHtml = toolArgRows(name, args);
    // A card spins only while its OWN call is in flight: its tool is named in
    // the running batch AND no result has been paired to it yet. Earlier calls
    // to the same tool in this bubble already hold their results, so they stay
    // resolved instead of spinning along with the newest one.
    const isRunning = !!running && output == null && running.indexOf(name) !== -1;
    const resp = !isRunning && output != null ? toolResponseInfo(output) : null;
    const badge = isRunning
      ? '<span class="tool-call-badge run"><span class="tool-call-spin"></span>running…</span>'
      : resp
        ? '<span class="tool-call-badge ' + (resp.isError ? 'err' : 'ok') + '">' + (resp.isError ? 'error' : 'result') + '</span>'
        : '<span class="tool-call-badge pend">no result</span>';
    const outHtml = resp
      ? '<div class="tool-call-out' + (resp.isError ? ' err' : '') + '"><div class="tool-call-out-label"><span>' + (resp.isError ? 'Error' : 'Output') + '</span>' +
        (tokens != null ? '<span class="tool-call-out-tokens">' + fmtTokens(tokens) + '</span>' : '') +
        '</div><pre class="tool-call-out-body"' + lazyAttr('pre', resp.raw) + '></pre></div>'
      : '';
    const sub = toolSubject(name, args, resp);
    const subHtml = (sub.repo ? '<span class="tool-call-repo">' + esc(sub.repo) + '</span>' : '') +
      (sub.subject ? '<span class="tool-call-subject">' + esc(sub.subject) + '</span>' : '') +
      (sub.detail ? '<span class="tool-call-detail">' + esc(sub.detail) + '</span>' : '');
    return '<details class="tool-call-card" data-tool="' + idx + '">' +
      '<summary class="tool-call-header"><span class="tool-call-icon">⚙</span><span class="tool-call-name">' + esc(name) + '</span>' + subHtml + badge +
      '<svg class="tool-call-chevron" viewBox="0 0 10 10" fill="none"><path d="M3 1l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></summary>' +
      (argsHtml ? '<div class="tool-call-args">' + argsHtml + '</div>' : '') + outHtml + '</details>' +
      (resp ? approvalBox(name, args, resp.raw) : '') +
      (WAITS[name] ? waitWindows(WAITS[name](args)) : (resp && STARTS[name] ? jobBlocks(resp.raw) : ''));
  }
  // ── Job blocks (docs/zend_ui_redesign.md §1.4a) ────────────────────────────
  // A call that starts async work answers its job's handle; the block hangs
  // under that call, collapsed to one line with a moving bar while it runs,
  // and opens onto its output — a log's lines, or a task's own conversation.
  // A call that waits on jobs shows a short live tail of each instead.
  const JOB_HANDLE = /(task:[a-z0-9-]+\/[a-z0-9-]+(?:\.[0-9]+)?|(?:build|deploy):[0-9a-f]{16}:[A-Za-z0-9_-]{10}[AEIMQUYcgkosw048]|cluster:[0-9a-f]{16}:[0-9]{1,10})/g;
  // The calls that start a job, whose answer names it. A listing names many
  // jobs and starts none, so it draws no blocks.
  const STARTS = { service_deploy: 1, repo_job_start: 1, repo_task_start: 1, repo_task_reply: 1, cluster_command: 1 };
  // The calls that wait on jobs, and the handles each waits on.
  const WAITS = {
    job_status: (a) => Array.isArray(a.jobs) ? a.jobs : [],
    job_read: (a) => typeof a.job === 'string' ? [a.job] : [],
  };
  const JOB_ICON = { build: '🔨', deploy: '🚀', cluster: '🔧', task: '👤' };
  // Every distinct handle `raw` names, in order.
  function handlesIn(raw) {
    const seen = [];
    for (const m of (raw || '').matchAll(JOB_HANDLE)) if (seen.indexOf(m[1]) === -1) seen.push(m[1]);
    return seen;
  }
  // Write a job's record. Its `rev` moves only when something its block or
  // wait window draws changes (`job-poll.js`), so a message drawing it
  // redraws only then. Answers whether it moved.
  function setJob(h, patch) {
    const prev = S.jobs[h];
    const next = Object.assign({}, prev, patch);
    const moved = window.ZendJobPoll.visiblyChanged(prev, next);
    next.rev = ((prev && prev.rev) || 0) + (moved ? 1 : 0);
    S.jobs = Object.assign({}, S.jobs, { [h]: next });
    return moved;
  }
  // The jobs a memoised message draws, with the revs it drew them at: its
  // cached HTML holds while each of them does (`nodeHtmlMemo`).
  let jobFrame = null;
  function drew(h) { if (jobFrame) jobFrame.push([h, S.jobs[h].rev]); }
  // Note a job the page now draws, so the poller follows it.
  function followJob(h) {
    if (S.jobs[h]) return;
    setJob(h, { kind: h.split(':')[0], line: '', ended: false, lines: [], tail: [], open: false, began: _now() });
    setTimeout(pollJobs, 0);
  }
  // Each running job's clock, moved in place: what a poll that changed
  // nothing does, and what every render ends with, so cached HTML never shows
  // a stale clock.
  function tickJobTimes() {
    document.querySelectorAll('span.job-time[data-began]').forEach((s) => {
      s.textContent = elapsed(_now() - Number(s.getAttribute('data-began')));
    });
  }
  function elapsed(ms) {
    const s = Math.max(0, Math.round(ms / 1000));
    return s < 90 ? s + ' s' : Math.round(s / 60) + ' min';
  }
  function jobBlocks(raw) {
    return handlesIn(raw).map(jobBlock).join('');
  }
  function jobBlock(h) {
    followJob(h);
    drew(h);
    const j = S.jobs[h];
    const mark = !j.ended ? '<span class="job-bar"></span>'
      : /fail|error|rolled back|lost|cancel/i.test(j.line) ? '<span class="job-end bad">✕</span>' : '<span class="job-end ok">✓</span>';
    // A task is a sub-agent: its block says so, and opens onto its own
    // conversation drawn as the parent's bubbles are.
    const agent = j.kind === 'task';
    const chevron = '<svg class="job-chevron" viewBox="0 0 10 10" fill="none"><path d="M3 1l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    const head = '<div class="job-head" data-job-toggle="' + esc(h) + '">' + chevron +
      '<span class="job-icon">' + (JOB_ICON[j.kind] || '⚙') + '</span>' +
      (agent ? '<span class="job-agent">sub-agent</span>' : '') +
      '<span class="job-name">' + esc(h) + '</span>' +
      '<span class="job-line">' + esc(j.line || 'starting…') + '</span>' +
      (j.ended ? '' : '<span class="job-time" data-began="' + j.began + '">' + elapsed(_now() - j.began) + '</span>') + mark + '</div>';
    const cls = 'job-block' + (agent ? ' agent' : '');
    if (!j.open) return '<div class="' + cls + '" data-job="' + esc(h) + '">' + head + '</div>';
    let body;
    if (agent) {
      const msgs = subAgentMessages(j.messages || []);
      // Drawn with its thinking closed, always: `restoreToolOpen` opens what
      // the reader opened, so no open state is baked into cached HTML.
      body = '<div class="job-conv">' + (msgs.length ? msgs.map((m, i) =>
        '<div class="job-msg ' + m.role + '" data-jmsg="' + i + '">' + (m.role === 'assistant' ? '<div class="zmd">' + nodeHtml(m, '') + '</div>' : esc(m.content || '')) + '</div>').join('') +
        (j.ended ? '' : '<div class="job-working"><span class="zdots"><i></i><i></i><i></i></span>working</div>')
        : '<div class="job-empty">Its conversation is loading…</div>') + '</div>';
    } else {
      body = '<pre class="job-log">' + esc(j.lines.map((l) => l.text).join('\n')) + '</pre>';
    }
    return '<div class="' + cls + ' open" data-job="' + esc(h) + '">' + head + body + '</div>';
  }
  // A sub-agent's conversation as its block draws it: its assistant turns,
  // and the user turns that are not tool results an assistant turn's parts
  // already carry.
  function subAgentMessages(messages) {
    let parted = false;
    return messages.filter((m) => {
      if (m.role === 'assistant') { parted = !!(m.parts && m.parts.length); return true; }
      return m.role === 'user' && !(parted && responsesOf(m));
    });
  }
  // A waited job's newest lines, in a fixed-height window: at most three
  // windows, the rest named in one line.
  function waitWindows(handles) {
    const shown = handles.slice(0, 3);
    const more = handles.length - shown.length;
    return '<div class="job-waits">' + shown.map(waitWindow).join('') +
      (more > 0 ? '<div class="job-wait-more">+' + more + ' more</div>' : '') + '</div>';
  }
  function waitWindow(h) {
    followJob(h);
    drew(h);
    const j = S.jobs[h];
    return '<div class="job-wait" data-job-open="' + esc(h) + '"><div class="job-wait-name">' + esc(h) + (j.ended ? ' · ended' : '') + '</div>' +
      '<pre class="job-wait-tail">' + esc((j.tail || []).map((l) => l.text).join('\n')) + '</pre></div>';
  }
  // Follow every job the page draws: its line until it ends, its log from
  // the line after the last held while it is open, its tail while it runs,
  // and a task's conversation while it is open — each read only when the
  // job's view says it moved (`job-poll.js`). One poll at a time: a call
  // while one is in flight runs once it settles. Visible tabs only.
  let jobPoll = null;
  let jobPolling = false;
  let jobPollAgain = false;
  // Jobs that moved while the chat could not be redrawn under the reader.
  const jobsMoved = new Set();
  function pollJobs() {
    if (jobPolling) { jobPollAgain = true; return; }
    clearTimeout(jobPoll);
    jobPoll = null;
    if (document.hidden) return;
    const live = Object.keys(S.jobs).filter((h) => !S.jobs[h].ended || (S.jobs[h].open && S.jobs[h].fresh));
    if (!live.length) return;
    jobPolling = true;
    const set = (h, patch) => { if (setJob(h, patch)) jobsMoved.add(h); };
    Promise.all(live.map((h) => API.jobView(h).then((v) => {
      const j = S.jobs[h];
      const want = window.ZendJobPoll.reads(j, v);
      set(h, { kind: v.kind, ended: v.ended, line: v.line, conversation: v.conversation, total: v.total, size: v.size });
      const reads = [];
      if (want.includes('tail')) reads.push(API.jobLines(h, { tail: 8 }).then((r) => set(h, { tail: r.lines })));
      if (want.includes('from')) {
        const from = j.lines.length ? j.lines[j.lines.length - 1].n + 1 : 1;
        // A full page means more is held: the next poll reads on.
        reads.push(API.jobLines(h, { from }).then((r) => set(h, { lines: S.jobs[h].lines.concat(r.lines), fresh: r.lines.length >= 200 })));
      }
      if (want.includes('conversation') && v.conversation) {
        reads.push(API.getConversation(v.conversation).then((c) => set(h, { messages: c.history || [], turns: c.turns, fresh: false })));
      }
      return Promise.all(reads);
    }).catch(() => set(h, { line: 'not readable', ended: true })))).finally(() => {
      jobPolling = false;
      redrawJobs();
      if (jobPollAgain) { jobPollAgain = false; pollJobs(); return; }
      if (!document.hidden) jobPoll = setTimeout(pollJobs, 2000);
    });
  }
  // Redraw, in place, the blocks and wait windows of the jobs that moved — a
  // running job's line carries a seconds clock, so most polls move one — and
  // nothing else. Never under a selection or a press in the chat, as the
  // streaming patch holds off: those jobs wait for the next poll.
  function redrawJobs() {
    if (!jobsMoved.size) { tickJobTimes(); return; }
    if (!chatEl) { jobsMoved.clear(); render(); return; }
    const seln = window.getSelection && window.getSelection();
    if (seln && !seln.isCollapsed && seln.rangeCount && chatEl.contains(seln.getRangeAt(0).commonAncestorContainer)) return;
    if (chatPointerDown) return;
    const follow = nearBottom(chatEl);
    const moved = Array.from(jobsMoved);
    jobsMoved.clear();
    const swap = (el, html) => {
      const row = el.closest('[data-msg]');
      const zmd = el.closest('.zmd');
      const idx = row ? Number(row.getAttribute('data-msg')) : -1;
      if (zmd) harvestOpen(zmd, S.activeId, idx);
      const box = document.createElement('div');
      box.innerHTML = html;
      el.replaceWith(box.firstElementChild);
      if (zmd) restoreToolOpen(zmd, S.activeId, idx);
    };
    for (const h of moved) {
      chatEl.querySelectorAll('.job-block[data-job="' + CSS.escape(h) + '"]').forEach((el) => swap(el, jobBlock(h)));
      chatEl.querySelectorAll('.job-wait[data-job-open="' + CSS.escape(h) + '"]').forEach((el) => swap(el, waitWindow(h)));
    }
    tickJobTimes();
    if (follow) chatEl.scrollTop = chatEl.scrollHeight;
  }
  // A call the conversation was not allowed to make alone, held for the
  // person's approval (docs/zen_tool_reach.md §5): its result says
  // `needs_approval <id>`. Drawn open under the card with the call laid out
  // and its two buttons; once settled, what it answered.
  function approvalBox(name, args, raw) {
    const m = /needs_approval ([0-9a-f]{12})/.exec(raw || '');
    if (!m) return '';
    const id = m[1];
    const why = (/was not run — (.*?)\. It is held/.exec(raw) || [])[1] || '';
    const settled = S.approvals && S.approvals[id];
    const call = esc(name) + ' ' + esc(JSON.stringify(args));
    let foot;
    if (!settled) {
      foot = '<div class="approval-acts"><button class="approval-act grant" data-approval="' + id + '" data-grant="1">Approve</button>' +
        '<button class="approval-act refuse" data-approval="' + id + '" data-grant="0">Refuse</button></div>';
    } else if (settled.pending) {
      foot = '<div class="approval-state">' + (settled.grant ? 'Running…' : 'Refusing…') + '</div>';
    } else if (settled.error) {
      foot = '<div class="approval-state err">' + esc(settled.error) + '</div>';
    } else {
      foot = '<div class="approval-state">' + (settled.state === 'granted' ? 'Approved' : 'Refused') + '</div>' +
        (settled.answer ? '<pre class="approval-answer">' + esc(settled.answer) + '</pre>' : '');
    }
    return '<div class="approval" data-approval-box="' + id + '">' +
      '<div class="approval-head">Needs your approval</div>' +
      '<code class="approval-call">' + call + '</code>' +
      (why ? '<div class="approval-why">' + esc(why) + '</div>' : '') + foot + '</div>';
  }
  // A note the turn wrote with `journal_note` (docs/zend_journal.md §5.2): the
  // text of the call, or `null` for any other call. Read from either call
  // syntax — a JSON object, or a function block — and from a call still being
  // written, so the bubble fills as the note is decoded.
  function noteOf(json) {
    const body = json.trim();
    try {
      const p = JSON.parse(body);
      if (p && p.name === 'journal_note') {
        const a = p.arguments || p.parameters || {};
        return typeof a.text === 'string' ? a.text : '';
      }
      return null;
    } catch (_) { /* a function block, or a call still arriving */ }
    if (/^\{\s*"name"\s*:\s*"journal_note"/.test(body)) {
      const m = /"text"\s*:\s*"((?:[^"\\]|\\.)*)/.exec(body);
      if (!m) return '';
      try { return JSON.parse('"' + m[1].replace(/\\$/, '') + '"'); } catch (_) { return m[1]; }
    }
    if (/^<function=journal_note>/.test(body)) {
      const m = /<parameter=text>\n?([\s\S]*?)(?:\n?<\/parameter>|$)/.exec(body);
      return m ? m[1] : '';
    }
    return null;
  }
  // The note as an always-open thought bubble, indented under the call that
  // wrote it, its trail of circles rising from the reasoning above; its
  // `noted` result is never shown.
  function noteBubble(text, complete) {
    return '<div class="note-bubble' + (complete ? '' : ' writing') + '">' +
      '<span class="note-trail" aria-hidden="true"><i></i><i></i><i></i></span>' + esc(text.trim()) + '</div>';
  }
  // The prefill of a tool round's results: tokens read so far of the total, as
  // a count and a bar, in the tool card's chrome.
  function prefillCard(p) {
    const pct = Math.max(0, Math.min(100, Math.floor((p.done / p.total) * 100)));
    // Negative delays put each animation where the clock says it is, so a
    // redraw continues the motion rather than starting it over.
    const t = Math.round(_now());
    const phase = '--zsheen:-' + (t % 1400) + 'ms; --zgear:-' + (t % 2400) + 'ms;';
    return '<div class="tool-prefill" role="progressbar" aria-label="Reading tool output" aria-valuemin="0" aria-valuemax="' + p.total + '" aria-valuenow="' + p.done + '" style="' + phase + '">' +
      '<div class="tool-prefill-head"><span class="tool-call-icon">⚙</span><span class="tool-prefill-label">Reading tool output</span>' +
      '<span class="tool-prefill-count">' + fmtTok(p.done) + ' / ' + fmtTok(p.total) + ' tokens · ' + pct + '%</span></div>' +
      '<div class="tool-prefill-track"><div class="tool-prefill-bar" style="width:' + pct + '%"></div></div></div>';
  }
  const THINK_BRAIN = '<svg class="think-brain" viewBox="0 0 24 24" fill="none" stroke-linecap="round" stroke-linejoin="round">' +
    '<path d="M12.4 18.4C12.5 19.8 12.2 21 12.6 22L13.8 22C14 21 13.8 19.6 14 18.4 15.1 18.8 16.4 18.6 17 17.6 18.4 17.6 19.4 16.3 19.2 14.9 20.3 14.4 20.6 13 19.8 12.1 20.5 11.2 20.4 9.8 19.3 9.4 19.3 7.9 18 6.8 16.5 7 16 5.9 14.6 5.4 13.4 5.9 12.7 5 11.3 5 10.5 5.7 9.6 5.1 8.2 5.4 7.8 6.6 6.4 6.6 5.3 7.8 5.6 9.1 4.5 9.4 4 10.7 4.7 11.7 4 12.5 4.1 13.9 5.1 14.4 5 15.7 5.7 17 7 17.3 7.6 18.5 9.1 19 10.4 18.6 11 18.5 11.8 18.4 12.4 18.4Z" fill="#f3d2bd" stroke="#3f2c25" stroke-width="0.9"/>' +
    '<path d="M10.5 5.7C9.6 5.1 8.2 5.4 7.8 6.6 6.4 6.6 5.3 7.8 5.6 9.1 4.5 9.4 4 10.7 4.7 11.7 4 12.5 4.1 13.9 5.1 14.4 5 15.7 5.7 17 7 17.3 7.6 18.5 9.1 19 10.4 18.6 10.7 14.5 10.6 9.4 10.5 5.7Z" fill="#e8917f" stroke="#3f2c25" stroke-width="0.9"/>' +
    '</svg>';
  // "1,234 tokens" — the reasoning's length as the thinking block shows it.
  function fmtTokens(n) { return Number(n).toLocaleString() + (n === 1 ? ' token' : ' tokens'); }
  // The think blocks of the message keyed `base` that the reader has open, as
  // `|k|…|` over their positions in the message — a string, so the memo and a
  // part's cache compare it by value. Each block keeps its own flag: opening
  // one never opens its siblings.
  function openThinks(base) {
    const pre = base + ':think:';
    let out = '';
    for (const key in S.thinkOpen) if (S.thinkOpen[key] && key.startsWith(pre)) out += '|' + key.slice(pre.length);
    return out ? out + '|' : '';
  }
  // Whether the `k`-th think block of a message is open, in `open` as
  // `openThinks` answers it.
  function thinkOpenAt(open, k) { return !!open && open.indexOf('|' + k + '|') !== -1; }
  // `k` is the block's position among its message's think blocks, the identity
  // its open state is kept under (`blockKey`).
  function renderThink(seg, openSet, k) {
    const open = thinkOpenAt(openSet, k);
    const at = ' data-think="' + k + '"';
    // Still thinking: a header with a ticker of the most recent words, right-
    // pinned so new words roll leftward — faded under the running token count
    // once the daemon reports one. It opens like a finished block does, onto
    // the reasoning so far, kept open as more arrives.
    if (!seg.complete) {
      const text = (seg.body || '').trim();
      const w = text.split(/\s+/).filter(Boolean);
      const tick = esc(w.slice(-24).join(' '));
      const count = seg.tokens != null ? '<span class="think-count" aria-live="off">' + fmtTokens(seg.tokens) + '</span>' : '';
      // Escaped, not parsed: the text so far is redrawn on every patch.
      const body = open ? '<div class="think-body think-live">' + esc(text) + '</div>' : '';
      return '<details class="think-block think-streaming"' + at + (open ? ' open' : '') + '><summary class="think-head">' +
        THINK_BRAIN +
        '<span class="think-label think-pulse">Thinking…</span>' +
        '<div class="think-track' + (count ? ' counted' : '') + '">' + count + '<div class="think-ticker">' + tick + '</div></div>' +
        '<svg class="think-chevron" viewBox="0 0 10 10" fill="none"><path d="M3 1l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>' +
        '</summary>' + body + '</details>';
    }
    // Finished: the collapsible block, labelled with the reasoning's length in
    // tokens (≈ when the turn's reasoning K/V was dropped and the count is an
    // estimate from its prose), or in words where no count is known.
    const words = (seg.body || '').trim().split(/\s+/).filter(Boolean).length;
    const label = 'Thought process · ' + (seg.length
      ? '<span class="think-tokens">' + (seg.length.exact ? '' : '≈') + fmtTokens(seg.length.tokens) + '</span>'
      : words + (words === 1 ? ' word' : ' words'));
    // Drawn now when the block is drawn open; otherwise when it is opened.
    const text = (seg.body || '').trim();
    const body = open ? '<div class="think-body">' + renderMd(text) + '</div>'
      : '<div class="think-body"' + lazyAttr('md', text) + '></div>';
    // Carry the think's raw char range so applyProjSegments can split its bar
    // proportionally when several projections fired inside it.
    const range = (seg.c0 != null) ? ' data-c0="' + seg.c0 + '" data-c1="' + seg.c1 + '"' : '';
    return '<details class="think-block"' + at + range + (open ? ' open' : '') + '>' +
      '<summary class="think-summary">' + THINK_BRAIN +
      '<span class="think-label">' + label + '</span>' +
      '<svg class="think-chevron" viewBox="0 0 10 10" fill="none"><path d="M3 1l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>' +
      '</summary>' + body + '</details>';
  }
  // `think` (optional) carries the reasoning lengths: `lengths[k]` for the k-th
  // completed think block, `live` for the one still open.
  function renderContent(text, streaming, open, toolOutputs, running, think, toolTokens) {
    const segs = [];
    const lengths = (think && think.lengths) || [];
    let thinkNo = 0;
    let rem = text;
    // `offset` is this `<think>…</think>`'s exact char range in the raw text
    // (the regex runs first, on the original `text`), so a completed think can
    // map projection char-offsets onto its own span for proportional sub-bars.
    rem = rem.replace(/<think>([\s\S]*?)<\/think>/g, (m, body, offset) => { const mk = ' SEG:' + segs.length + ' '; segs.push({ kind: 'think', complete: true, body, c0: offset, c1: offset + m.length, length: lengths[thinkNo++] || null }); return mk; });
    rem = rem.replace(/<tool_call>([\s\S]*?)<\/tool_call>/g, (m, json) => { const mk = ' SEG:' + segs.length + ' '; segs.push({ kind: 'tool', complete: true, json }); return mk; });
    let openIdx = rem.lastIndexOf('<think>');
    if (openIdx !== -1) {
      const mk = ' SEG:' + segs.length + ' ';
      // Streaming: the reasoning still arriving. Finished: a reply that stopped
      // inside its reasoning — a turn that failed mid-thought — so the block is
      // drawn as the finished reasoning it is, exactly as an unterminated tool
      // call below becomes a finished card. Dropping it left a turn that only
      // reasoned as an empty bubble, with its failure the only thing to see.
      if (streaming) segs.push({ kind: 'think', complete: false, body: rem.slice(openIdx + 7), tokens: think && think.live != null ? think.live : null });
      else segs.push({ kind: 'think', complete: true, body: rem.slice(openIdx + 7), length: lengths[thinkNo++] || null });
      rem = rem.slice(0, openIdx) + mk;
    }
    openIdx = rem.lastIndexOf('<tool_call>');
    if (openIdx !== -1) {
      const mk = ' SEG:' + segs.length + ' ';
      // Streaming: a still-arriving call → pending card. Completed: the model
      // emitted the call but hit end-of-turn before the closing </tool_call>
      // (its JSON is usually valid) → render it as a finished card anyway, so
      // an unterminated tool-call turn isn't dropped to a blank bubble.
      segs.push({ kind: 'tool', complete: !streaming, json: rem.slice(openIdx + 11) });
      rem = rem.slice(0, openIdx) + mk;
    }
    const parts = rem.split(/ SEG:(\d+) /);
    let html = '';
    let toolIdx = 0;
    let thinkAt = 0;
    for (let i = 0; i < parts.length; i++) {
      if (i % 2 === 0) { if (parts[i]) html += renderMd(parts[i]); }
      else {
        const s = segs[parseInt(parts[i], 10)];
        if (s.kind === 'think') { html += renderThink(s, open, thinkAt++); }
        else {
          // A note keeps its place among the calls, so the results after it
          // still pair with theirs by position.
          const note = noteOf(s.json);
          if (note != null) html += noteBubble(note, s.complete);
          else html += toolCard(s.json, s.complete, toolOutputs ? toolOutputs[toolIdx] : null, running, toolTokens ? toolTokens[toolIdx] : null, toolIdx);
          toolIdx++;
        }
      }
    }
    return html;
  }
  // A reply drawn from its parts (`zend/src/parts.rs`): prose, reasoning and
  // calls, each call carrying its own result. Nothing here reads markup — the
  // daemon split the reply with the rule the grammar closes values on, so a
  // value holding `</tool_call>` or `<think>` stays inside its call.
  // `thinking` labels the k-th reasoning block with its length.
  // A part's HTML, kept on the part while `key` holds — for a part that can no
  // longer change but by what `key` names, so a streaming reply redraws only
  // its live part every frame.
  function cachedPart(p, key, draw) {
    const c = p._html;
    if (c && c.key.length === key.length && c.key.every((k, i) => k === key[i])) return c.html;
    const html = draw();
    p._html = { key, html };
    return html;
  }
  function renderParts(parts, streaming, open, thinking) {
    let html = '';
    let thinkNo = 0;
    let callNo = 0;
    const lengths = Array.isArray(thinking) ? thinking : (thinking ? [thinking] : []);
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      if (p.kind === 'prose') {
        // Only the last prose part still grows.
        if (p.text) html += i < parts.length - 1 ? cachedPart(p, [p.text], () => renderMd(p.text)) : renderMd(p.text);
        continue;
      }
      if (p.kind === 'think') {
        const closed = !streaming || p.closed;
        const k = thinkNo++;
        const length = lengths[k] || (p.counted != null ? { tokens: p.counted, exact: true } : null);
        const think = () => renderThink({ kind: 'think', complete: closed, body: p.text || '', tokens: p.live != null ? p.live : null, length }, open, k);
        const label = length ? length.tokens + (length.exact ? '' : '~') : '';
        // Keyed on this block's own flag, so a sibling opening leaves it cached.
        html += closed ? cachedPart(p, [thinkOpenAt(open, k), label, k], think) : think();
        continue;
      }
      const args = {};
      for (const [name, text] of (p.args || [])) args[name] = text;
      const closed = !streaming || p.closed;
      // A note is its bubble, filled as its text decodes.
      if (p.tool === 'journal_note') { html += noteBubble(args.text || '', closed); callNo++; continue; }
      if (!closed) {
        const writing = p.args && p.args.length ? p.args[p.args.length - 1][0] : null;
        html += pendingCard({ name: p.tool || null, args, writing });
        callNo++;
        continue;
      }
      // A call that failed to parse is drawn as failed, with why, until the
      // round's own answer to it arrives.
      const card = (n) => () => {
        let output = null;
        if (p.result != null) output = typeof p.result === 'string' ? p.result : JSON.stringify(p.result, null, 2);
        else if (p.ok === false) output = JSON.stringify({ error: 'call_failed', detail: p.error || 'the call could not be read' });
        const json = JSON.stringify({ name: p.tool || 'tool call', arguments: args });
        return toolCard(json, true, output, p.running ? [p.tool] : null, p.tokens != null ? p.tokens : null, n);
      };
      const n = callNo++;
      // A card that draws a job block follows its job's revs, which this key
      // cannot see: it is drawn every time.
      const draws = STARTS[p.tool] || WAITS[p.tool];
      html += draws ? card(n)() : cachedPart(p, [p.result, p.running, p.tokens, p.ok, p.error, n, S.toolSchemaGen, S.approvals], card(n));
    }
    return html;
  }
  // A failed turn's notice, with the retry it offers.
  function failedTurnHtml(msg) {
    const act = msg.retry === 'resend' ? 'Try again' : msg.retry === 'reload' ? 'Reload conversation' : '';
    const btn = act ? '<button type="button" class="zerr-act" data-retry="' + msg.retry + '">' + act + '</button>' : '';
    return '<div class="zerr" role="alert"><b>Generation failed.</b> ' + esc(msg.error) + btn + '</div>';
  }
  // The part a streaming reply's `part` event names, by id.
  function partById(m, id) {
    return (m.parts || []).find((p) => p.id === id);
  }
  // Fold one `part` event into a streaming reply's parts.
  function applyPart(m, ev) {
    m.parts = m.parts || [];
    if (ev.op === 'open') { m.parts.push({ kind: ev.kind, id: ev.id, tool: ev.tool || null, text: '', args: [], closed: false }); return; }
    if (ev.op === 'run') { for (const id of ev.ids || []) { const p = partById(m, id); if (p) p.running = true; } return; }
    const p = partById(m, ev.id);
    if (!p) return;
    // A call opens at its `<tool_call>` and names its tool once it is written.
    if (ev.op === 'tool') { p.tool = ev.tool; return; }
    if (ev.op === 'arg') {
      const last = p.args[p.args.length - 1];
      if (last && last[0] === ev.name) last[1] += ev.text; else p.args.push([ev.name, ev.text]);
    } else if (ev.op === 'text') {
      p.text += ev.text || '';
      if (ev.tokens != null) p.live = ev.tokens;
    } else if (ev.op === 'close') {
      // A closed block keeps its last running count as its length until the
      // history's `thinking` labels it.
      p.closed = true; p.ok = ev.ok; p.error = ev.error || null;
      if (p.live != null) p.counted = p.live;
      p.live = null;
    } else if (ev.op === 'result') {
      p.result = ev.result; p.tokens = ev.tokens; p.running = false;
    }
  }
  // A streaming reply's prose delta: the end of its last prose part, or a new one.
  function appendProse(m, text) {
    m.parts = m.parts || [];
    const last = m.parts[m.parts.length - 1];
    if (last && last.kind === 'prose') last.text += text; else m.parts.push({ kind: 'prose', text });
  }
  function nodeHtml(msg, open, toolOutputs, toolTokens) {
    // A reply the daemon gave as parts draws from them alone.
    if (msg.role === 'assistant' && msg.parts && msg.parts.length) {
      let html = renderParts(msg.parts, !!msg.streaming, open, msg.thinking);
      if (msg.error) return html + failedTurnHtml(msg);
      if (msg.streaming && msg.prefill) html += prefillCard(msg.prefill);
      if (msg.streaming) html += '<span class="zcursor"></span>';
      return html;
    }
    // Paired from the history (`toolOutputs`/`toolTokens`), or stashed on the
    // streaming message by the `tool` done events.
    const tokens = toolTokens || msg.toolTokens;
    // A turn that failed says so, in the bubble, whether or not it produced any
    // text first. Without this a failed turn renders as an empty assistant
    // message — indistinguishable from the model having nothing to say.
    const think = { lengths: msg.thinking, live: msg.thinkLive };
    if (msg.error) {
      const body = msg.content ? renderContent(msg.content, false, open, toolOutputs || msg.toolOutputs, null, think, tokens) : '';
      return body + failedTurnHtml(msg);
    }
    if (msg.streaming && !msg.content) {
      // Bouncing dots while waiting; the italic word only appears if the daemon
      // emits a status event (e.g. "retrieving context").
      const status = msg.status ? '<span class="zstatus">' + esc(msg.status) + '</span>' : '';
      return '<span class="zdots"><i></i><i></i><i></i>' + status + '</span>';
    }
    // During streaming `toolOutputs` isn't passed, so fall back to the results
    // stashed on the message by `tool` done events; `runningTools` drives the
    // in-flight spinners.  Both are discarded when the stream hydrates.
    let html = renderContent(msg.content, !!msg.streaming, open, toolOutputs || msg.toolOutputs, msg.runningTools, think, tokens);
    // A tool round's results being read in: drawn after the tool cards while the
    // prefill runs, so the wait before the answer shows its progress.
    if (msg.streaming && msg.prefill && msg.toolOutputs && msg.toolOutputs.length) html += prefillCard(msg.prefill);
    if (msg.streaming) html += '<span class="zcursor"></span>';
    return html;
  }
  // A tool card's identity across rebuilds: the conversation, the message it
  // sits in, and its position among that message's cards. Per card rather than
  // per message, so opening one tool card never opens its siblings — and the
  // think blocks are keyed the same way, by position (`blockKey`).
  function toolOpenKey(convId, msgIdx, toolIdx) {
    return convId + ':' + msgIdx + ':' + toolIdx;
  }
  // A sub-agent's message, drawn inside the job block of the task `handle`:
  // its blocks keep their open state under the task, apart from the parent's.
  function jobMsgKey(handle, i) {
    return 'job:' + handle + ':' + i;
  }
  // The open-state key of a tool card or thinking block, wherever it sits: a
  // parent message's own, or a sub-agent message's inside a job block.
  function blockKey(det, convId, msgIdx) {
    const sub = det.closest('[data-jmsg]');
    const tool = det.classList.contains('tool-call-card') ? ':' + (det.getAttribute('data-tool') || '0') : '';
    // A think block by its position among the message's think blocks: each
    // keeps its own flag, so opening one leaves its siblings shut.
    const think = det.classList.contains('think-block') ? ':think:' + (det.getAttribute('data-think') || '0') : '';
    if (sub) {
      const job = sub.closest('[data-job]');
      return jobMsgKey(job ? job.getAttribute('data-job') : '', sub.getAttribute('data-jmsg')) + tool + think;
    }
    return tool ? toolOpenKey(convId, msgIdx, det.getAttribute('data-tool') || '0') : convId + ':' + msgIdx + think;
  }
  // Put back what the reader had opened, after any rebuild of a bubble.
  //
  // Called wherever `.zmd` innerHTML is written — the full render, and the
  // streaming patch. Synchronous with the write, so the card never paints shut
  // first. A card the reader has not touched has no entry and stays closed.
  //
  // The message index is passed rather than read from an enclosing
  // `[data-msg]`: `buildChat` restores into a `zmd` it has not attached yet —
  // the wrapper carrying `data-msg` is created around it on the next line — so
  // a `closest` here would find nothing and silently restore nothing.
  function restoreToolOpen(zmd, convId, msgIdx) {
    const cards = zmd.querySelectorAll('details.tool-call-card');
    for (let i = 0; i < cards.length; i++) {
      if (S.toolOpen[blockKey(cards[i], convId, msgIdx)]) { cards[i].open = true; fillLazy(cards[i]); }
    }
    // A sub-agent's thinking is drawn inside its parent's memoised bubble,
    // which does not change when the sub-agent's block is opened: put it back.
    const thinks = zmd.querySelectorAll('[data-jmsg] details.think-block');
    for (let i = 0; i < thinks.length; i++) {
      if (S.thinkOpen[blockKey(thinks[i], convId, msgIdx)]) { thinks[i].open = true; fillLazy(thinks[i]); }
    }
  }
  // Memoized `nodeHtml` for FINISHED messages: a full render re-parses the whole
  // transcript's markdown otherwise, so a menu toggle or a 5s sync re-parses every
  // message. A finished message's `content` is a stable string ref → `===` is O(1),
  // so all unchanged bubbles are cache hits and only the changed/streaming one is
  // re-parsed. Streaming messages are never cached (they change every frame).
  function nodeHtmlMemo(msg, open, toolOutputs, toolTokens) {
    if (msg.streaming) return nodeHtml(msg, open, toolOutputs, toolTokens);
    const to = toolOutputs || msg.toolOutputs || null;
    // `toolOut[idx]` is rebuilt each render, so the outputs are compared by
    // value, element by element — never joined into one string first: a page of
    // `file_read` output runs to tens of kilobytes, and joining every message's
    // outputs on every render was a copy of the whole transcript's tool output
    // per frame. The tool-schema generation is part of the key too: cards list
    // their parameters from the catalog, which lands after the first render.
    const toArr = to ? to.slice() : [];
    const c = msg._htmlCache;
    // The reasoning lengths label the think blocks, so they are part of the key.
    const thKey = (msg.thinking || []).map((t) => t.tokens + (t.exact ? '' : '~')).join(',') +
      '|' + (toolTokens || msg.toolTokens || []).join(',');
    // An approval settled under a card redraws its box, so its state is part
    // of the key too.
    const ap = S.approvals || null;
    // A job block under a card redraws as its job moves: the cache holds while
    // every job it drew is at the rev it was drawn at.
    const jobsHold = c && c.jobs.every(([h, rev]) => S.jobs[h] && S.jobs[h].rev === rev);
    if (c && jobsHold && c.content === msg.content && c.parts === msg.parts && c.open === open && sameOutputs(c.to, toArr) && c.thKey === thKey && c.gen === S.toolSchemaGen && c.ap === ap) return c.html;
    const outer = jobFrame;
    jobFrame = [];
    let html, jobs;
    try {
      html = nodeHtml(msg, open, toolOutputs, toolTokens);
    } finally {
      jobs = jobFrame;
      jobFrame = outer;
      if (outer) outer.push(...jobs);
    }
    msg._htmlCache = { content: msg.content, parts: msg.parts, open: open, to: toArr, thKey: thKey, gen: S.toolSchemaGen, ap: ap, jobs: jobs, html: html };
    return html;
  }
  function sameOutputs(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  // ── bodies drawn when opened ─────────────────────────────────────────────
  // A finished tool card's output and a finished thought's body sit inside a
  // collapsed `<details>`, and are drawn only when it opens. Drawn eagerly,
  // every page of every `file_read` and every reasoning trace in the
  // conversation was escaped, parsed and laid out on each render — the whole of
  // what made opening a long conversation slow and heavy — for text nobody had
  // asked to see. The text waits here, keyed by its own content so a rebuilt
  // bubble finds it again and the same text is held once.
  const _lazyBodies = new Map();
  function lazyKey(kind, text) {
    let h = 2166136261;
    for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); }
    return kind + ':' + (h >>> 0).toString(36) + ':' + text.length;
  }
  // The attribute an element carries to be filled with `text` when its
  // `<details>` opens: `kind` 'md' renders markdown, 'pre' escapes it.
  function lazyAttr(kind, text) {
    const key = lazyKey(kind, text);
    _lazyBodies.set(key, text);
    return ' data-lazy="' + key + '"';
  }
  function fillLazy(details) {
    const els = details.querySelectorAll('[data-lazy]');
    for (let i = 0; i < els.length; i++) {
      const el = els[i];
      if (el.closest('details') !== details) continue;
      const key = el.getAttribute('data-lazy');
      const text = _lazyBodies.get(key);
      el.removeAttribute('data-lazy');
      if (text == null) continue;
      el.innerHTML = key.indexOf('md:') === 0 ? renderMd(text) : esc(text);
    }
  }
  // `toggle` does not bubble, so it is caught on the way down.
  document.addEventListener('toggle', (e) => {
    const d = e.target;
    if (d && d.tagName === 'DETAILS' && d.open) fillLazy(d);
  }, true);
