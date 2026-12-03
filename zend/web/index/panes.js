// The prompt, uploads, files, journal dock and overlays.
//
// The prompt's input handling, drag and drop, the upload modal, the files
// pane, the journal dock, and the overlays: the projection popover, the file
// viewer and the substrate panel.

  'use strict';
  function onPromptInput(e) {
    S.promptValue = e.target.value;
    e.target.style.height = 'auto';
    const ht = e.target.scrollHeight;
    e.target.style.height = Math.min(ht, 200) + 'px';
    e.target.style.overflowY = ht > 200 ? 'auto' : 'hidden';
    const conv = activeConv();
    const streaming = !!(conv && conv.streaming);
    const loadingHere = !!(conv && S.hydrating[conv.id]);
    const ready = (S.promptValue.trim().length > 0 || (S.pendingImages || []).length > 0) && !streaming && !loadingHere;
    const box = e.target.parentNode;
    const btn = box.querySelector('button[aria-label="Send"]');
    if (btn) { btn.disabled = !ready; btn.style.opacity = ready ? 1 : 0.3; btn.style.cursor = ready ? 'pointer' : 'default'; }
    const hint = box.querySelector('.z-sendhint');
    if (hint) hint.textContent = streaming ? 'Generating…' : loadingHere ? 'Loading…' : (ready ? '↵ send' : '');
  }
  function onPromptKeyDown(e) { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(S.promptValue); } }

  // ── drag & drop ──────────────────────────────────────────────────────────
  let dragDepth = 0;
  function hasFileDrag(e) { return !!(e.dataTransfer && [].slice.call(e.dataTransfer.types || []).indexOf('Files') !== -1); }
  // File drag-and-drop uploads target an OPEN conversation that is showing its
  // chat — never the home / greeting screen. (Dropping on home used to conjure a
  // new conversation; that path proved unreliable and was removed in favour of
  // the "Read some files" starter card, which opens a conversation first.) We
  // still `preventDefault` on every file drag so a file dropped on the home
  // screen is swallowed rather than opened by the browser.
  function canDropFiles() {
    const c = activeConv();
    return !!(c && (c.history.length || (c.files && c.files.length) || (S.upload && S.upload.convId === c.id)));
  }
  function onChatDragEnter(e) { if (!hasFileDrag(e)) return; e.preventDefault(); if (!canDropFiles()) return; dragDepth += 1; if (!S.dragActive) setState({ dragActive: true }); }
  function onChatDragOver(e) { if (!hasFileDrag(e)) return; e.preventDefault(); try { e.dataTransfer.dropEffect = canDropFiles() ? 'copy' : 'none'; } catch (_) {} }
  function onChatDragLeave(e) { if (!canDropFiles()) return; dragDepth -= 1; if (dragDepth <= 0) { dragDepth = 0; if (S.dragActive) setState({ dragActive: false }); } }
  function onChatDrop(e) { e.preventDefault(); dragDepth = 0; if (!canDropFiles()) { if (S.dragActive) setState({ dragActive: false }); return; } const list = e.dataTransfer ? [].slice.call(e.dataTransfer.files) : []; if (list.length) startUpload(list); else setState({ dragActive: false }); }
  function buildDragOverlay() {
    return h('div', { style: 'position:absolute; inset:14px; z-index:60; border:2px dashed #7a6f60; border-radius:16px; background:rgba(26,23,20,0.86); display:flex; align-items:center; justify-content:center; pointer-events:none;', html:
      '<div style="text-align:center; color:#cfc8c0;"><svg viewBox="0 0 24 24" fill="none" style="width:34px;height:34px;margin-bottom:8px;"><path d="M12 4v11M7 10l5 5 5-5M5 19h14" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg><div style="font-size:0.95rem; font-weight:600;">Drop files to upload</div><div style="font-size:0.76rem; color:#8a8074; margin-top:3px;">to this conversation</div></div>' });
  }

  // ── upload modal ─────────────────────────────────────────────────────────
  // Generic in-app confirm dialog. S.confirm = { title, body, confirmLabel,
  // danger, onConfirm }. Backdrop/Cancel/Escape dismiss; the confirm button is
  // focused so Enter commits.
  function buildConfirmModal() {
    const c = S.confirm;
    const close = () => setState({ confirm: null });
    const warnIcon = '<svg viewBox="0 0 24 24" fill="none" style="width:18px;height:18px;color:' + (c.danger ? '#d67b5c' : '#c98a3e') + ';"><path d="M12 9v4M12 17h.01M10.3 3.9 2.4 18a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    const modal = h('div', { class: 'z-modal', onClick: (e) => e.stopPropagation(), style: 'width:min(440px,95%); display:flex; flex-direction:column; background:#1c1a18; border:1px solid #38342f; border-radius:14px; box-shadow:0 18px 60px rgba(0,0,0,0.6); overflow:hidden;' },
      h('div', { style: 'padding:15px 17px; border-bottom:1px solid #2e2b27; display:flex; align-items:center; gap:10px;' },
        h('span', { html: warnIcon }),
        h('div', { style: 'font-size:0.95rem; font-weight:650; color:#ece8e4;' }, c.title)),
      h('div', { style: 'padding:15px 17px; font-size:0.85rem; line-height:1.55; color:#b8b2ac;' }, c.body),
      h('div', { style: 'padding:11px 17px 15px; display:flex; justify-content:flex-end; gap:9px;' },
        h('button', { onClick: close, style: 'font-size:0.78rem; color:#b8b2ac; background:#232120; border:1px solid #38342f; border-radius:8px; padding:6px 14px; cursor:pointer; font-family:inherit;' }, 'Cancel'),
        h('button', { ref: (el) => el && setTimeout(() => el.focus(), 0), onClick: () => { if (c.onConfirm) c.onConfirm(); }, style: 'font-size:0.78rem; color:#fff; background:' + (c.danger ? '#b4462f' : ACCENT) + '; border:none; border-radius:8px; padding:6px 16px; cursor:pointer; font-family:inherit; font-weight:600;' }, c.confirmLabel || 'Confirm')));
    return h('div', { class: 'z-modal-ov', onClick: close, onKeyDown: (e) => { if (e.key === 'Escape') close(); }, style: 'position:fixed; inset:0; z-index:470; background:rgba(0,0,0,0.62); display:flex; align-items:center; justify-content:center; padding:40px;' }, modal);
  }

  function buildUploadModal() {
    const items = S.upload.items;
    const stats = S.upload.stats || null;
    const phases = S.upload.phases || [];
    const phasesRunning = phases.some((p) => p.state === 'running');
    const settled = (x) => x.done || x.error;
    const filesSettled = items.length && items.every(settled);
    const allSettled = filesSettled && !phasesRunning;
    const anyRejected = items.some((x) => x.error);
    const hasAccepted = items.some((x) => !x.error);
    const now = Date.now();
    const nf = (n) => Math.round(n).toLocaleString();
    const fx = (n, d) => n.toFixed(d);

    // One glyph per stage: a check when done, a live spinner while running, an
    // idle dot before it starts. The modal rebuilds every progress tick
    // (~150ms), which recreates the spinner and would restart its CSS rotation
    // from 0° (a visible jerk) — anchor `animation-delay` to the wall clock so
    // consecutive rebuilds read as one continuous spin.
    const spinDelay = -(now % 700);
    const stepGlyph = (state) => state === 'done'
      ? '<span style="color:#6cb39a;">✓</span>'
      : state === 'error'
        ? '<span style="color:#e0938a;">⚠</span>'
        : (state === 'running'
          ? '<span class="z-upspin" style="display:inline-block;width:11px;height:11px;border:1.5px solid #c98a3e;border-right-color:transparent;border-radius:50%;animation:zspin .7s linear infinite;animation-delay:' + spinDelay + 'ms;"></span>'
          : '<span style="color:#5a5652;">•</span>');

    // Each pipeline stage is ONE row: [glyph] name … [live metric], with a
    // progress bar underneath only while it runs. The stage name carries the
    // verb; the climbing count/rate rides on the right as a readout — so the
    // number never reads as a fixed target being acted on.
    const stageRow = (state, label, metric, barPct) => {
      const running = state === 'running', done = state === 'done';
      const col = state === 'error' ? '#e0938a' : done ? '#cfc8c0' : (running ? '#e2d9cd' : '#7c736a');
      // `barPct === 'indeterminate'` renders a sliding segment — used when a
      // stage is genuinely working but reports no measurable fraction (e.g. the
      // scope prefill lands as one atomic batch, so there's nothing to fill
      // incrementally); a static 0%-wide bar would just read as frozen.
      const trackStyle = 'position:relative; height:6px; margin:2px 0 4px 22px; background:#161412; border:1px solid #2e2b27; border-radius:4px; overflow:hidden;';
      let bar = null;
      if (running && barPct === 'indeterminate') {
        // The modal re-renders (full DOM rebuild) on every progress event, which
        // would restart a CSS animation from frame 0 each time — a rapid flicker
        // near the left edge instead of a slide. Anchor the animation to
        // wall-clock time with a negative delay (same trick as the spinner's
        // `spinDelay`) so each freshly-built element resumes at the current phase.
        const slideDelay = -(now % 1100);
        bar = h('div', { style: trackStyle },
          h('div', { style: 'position:absolute; top:0; bottom:0; width:35%; background:' + ACCENT + '; animation:zslide 1.1s ease-in-out infinite; animation-delay:' + slideDelay + 'ms;' }));
      } else if (running && barPct != null) {
        bar = h('div', { style: trackStyle },
          h('div', { class: 'z-upbar', style: 'position:absolute; top:0; bottom:0; left:0; width:' + barPct + '%; background:' + ACCENT + '; transition:width .15s;' }));
      }
      return h('div', {},
        h('div', { style: 'display:flex; align-items:center; gap:9px; padding:5px 0; font-size:0.8rem; color:' + col + ';' },
          h('span', { style: 'width:13px; display:inline-flex; justify-content:center;', html: stepGlyph(state) }),
          h('span', { style: 'flex:none;' }, label),
          metric ? h('span', { class: 'z-upmetric', style: 'flex:1; text-align:right; font-family:ui-monospace,monospace; font-size:0.7rem; color:#7c736a; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;' }, metric) : null),
        bar);
    };
    // Build a "<qty> <unit>[ in Xs][ · rate]" metric, showing the rate only once
    // enough time has elapsed to be meaningful (avoids a divide-by-near-zero
    // spike on the first tick).
    const metricOf = (qty, unit, doneMs, liveMs, rateUnit) => {
      if (!(qty > 0)) return '';
      const finished = doneMs != null;
      const ms = finished ? doneMs : liveMs;
      const rate = ms > 40 ? qty / (ms / 1000) : null;
      return nf(qty) + ' ' + unit
        + (finished ? ' in ' + fx(ms / 1000, 1) + 's' : '')
        + (rate != null ? ' · ' + nf(rate) + ' ' + rateUnit : '');
    };

    const rf = phases.find((p) => p.key === 'read_file') || { state: 'pending' };

    // Stage 1 — Upload (bytes over the wire). Bar aggregates every accepted
    // file's parts; the MB metric is derived from the known byte total.
    const upState = filesSettled ? 'done' : 'running';
    let upMetric = '';
    if (stats && stats.bytes > 0) {
      const mb = stats.bytes / 1e6;
      const ms = stats.upMs != null ? stats.upMs : (now - stats.upTs);
      const rate = ms > 40 ? mb / (ms / 1000) : null;
      upMetric = fx(mb, 2) + ' MB'
        + (stats.upMs != null ? ' in ' + fx(ms / 1000, 1) + 's' : '')
        + (rate != null ? ' · ' + fx(rate, 1) + ' MB/s' : '');
    }
    let upBar = null;
    if (upState === 'running') {
      const totP = items.reduce((a, it) => a + (it.error ? 0 : (it.totalParts || 0)), 0);
      const donP = items.reduce((a, it) => a + (it.error ? 0 : (it.part || 0)), 0);
      upBar = totP > 0 ? Math.round((donP / totP) * 100) : 0;
    }

    // Stage 2 — Read (scope prefill). This is the last stage the modal shows:
    // summarisation runs in the background and is never surfaced here.
    const readState = (stats && stats.inFailed) ? 'error' : rf.state;
    const inMetric = (stats && stats.inFailed)
      ? 'out of GPU memory — try again'
      : (stats && stats.inCached)
        ? 'already in substrate'
        : metricOf(stats ? stats.inTok : 0, 'tokens',
          stats && stats.inMs != null ? stats.inMs : null,
          stats && stats.inTs ? now - stats.inTs : 0, 't/s');
    // The scheduler reports each scope as it lands, so `rf.current` climbs per
    // scope and the bar fills live. Until the first scope lands (`current === 0`)
    // there's no fraction yet — show a sliding indeterminate bar rather than a
    // frozen 0%; it flips to the real percentage the moment progress starts.
    const inBar = readState !== 'running' ? null
      : (rf.total > 0 && rf.current > 0) ? Math.round((rf.current / rf.total) * 100)
        : 'indeterminate';

    const stageRows = [stageRow(upState, 'Upload', upMetric, upBar)];
    if (hasAccepted) {
      stageRows.push(stageRow(readState, 'Read', inMetric, inBar));
    }

    // Rejected files don't belong to a stage — list them compactly with their
    // reason so the user sees exactly what was refused.
    const rejectedRows = items.filter((x) => x.error).map((it) => h('div', { style: 'margin-top:8px;' },
      h('div', { style: 'display:flex; justify-content:space-between; gap:8px; font-size:0.78rem;' },
        h('span', { style: 'overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:#cfc8c0;' }, it.name),
        h('span', { class: 'z-upstat', style: 'flex:none; font-family:ui-monospace,monospace; font-size:0.72rem; color:#e0938a;' }, 'rejected')),
      h('div', { style: 'margin-top:3px; font-size:0.72rem; color:#c78d84; line-height:1.4;' }, it.error)));

    // Title names the file(s) being uploaded — one name, or "N files".
    const named = items.filter((x) => !x.error);
    const title = named.length === 1 ? named[0].name
      : (named.length > 1 ? named.length + ' files'
        : (anyRejected ? 'Upload blocked' : 'Upload'));

    const body = stageRows.concat(rejectedRows.length
      ? [h('div', { style: 'margin-top:10px; padding-top:10px; border-top:1px solid #2e2b27;' }, rejectedRows)]
      : []);
    const modal = h('div', { class: 'z-modal', onClick: (e) => e.stopPropagation(), style: 'width:min(460px,95%); display:flex; flex-direction:column; background:#1c1a18; border:1px solid #38342f; border-radius:14px; box-shadow:0 18px 60px rgba(0,0,0,0.6); overflow:hidden;' },
      h('div', { style: 'padding:15px 17px; border-bottom:1px solid #2e2b27; display:flex; align-items:center; gap:10px;' },
        h('span', { html: '<svg viewBox="0 0 24 24" fill="none" style="width:18px;height:18px;color:#c98a3e;"><path d="M12 4v11M7 10l5 5 5-5M5 19h14" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>' }),
        h('div', { class: 'z-uptitle', style: 'font-size:0.95rem; font-weight:650; color:#ece8e4; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;' }, title)),
      h('div', { style: 'padding:13px 17px;' }, body),
      h('div', { style: 'padding:11px 17px 15px; display:flex; justify-content:flex-end;' },
        h('button', { class: 'z-upcancel', onClick: allSettled ? () => setState({ upload: null }) : cancelUpload, style: 'font-size:0.78rem; color:#b8b2ac; background:#232120; border:1px solid #38342f; border-radius:8px; padding:6px 14px; cursor:pointer; font-family:inherit;' }, allSettled ? 'Close' : 'Cancel')));
    return h('div', { class: 'z-modal-ov', style: 'position:fixed; inset:0; z-index:460; background:rgba(0,0,0,0.62); display:flex; align-items:center; justify-content:center; padding:40px;' }, modal);
  }

  // ── files pane ───────────────────────────────────────────────────────────
  function buildFilesPane() {
    const conv = activeConv();
    const rawFiles = (conv && conv.files) || [];
    const list = h('div', { class: 'zscroll', ref: (el) => { filesListEl = el; }, style: 'flex:1; min-height:0; overflow-y:auto; padding:6px;' });
    if (!rawFiles.length) list.appendChild(h('div', { style: 'padding:1.6rem 1rem; text-align:center; font-size:0.78rem; color:#6a6258; line-height:1.55;', html: 'No files yet.<br>Drag a file into the conversation to upload.' }));
    rawFiles.forEach((f) => {
      const cols = fileColors[f.kind] || fileColors.text;
      list.appendChild(h('div', { class: 'z-file-row', onClick: () => openFile(f), style: 'display:flex; align-items:center; gap:10px; padding:8px 9px; border-radius:7px; cursor:pointer; background:' + (S.lastUploadedId === f.id ? 'rgba(201,138,62,0.18)' : 'transparent') + '; box-shadow:inset 3px 0 0 ' + (S.fileView && S.fileView.id === f.id ? '#2c3d52' : 'transparent') + '; transition:background .45s;' },
        h('span', { style: 'flex-shrink:0; width:30px; height:30px; border-radius:6px; background:' + cols[1] + '; color:' + cols[0] + '; font-size:9px; font-weight:700; display:flex; align-items:center; justify-content:center; font-family:ui-monospace,monospace;' }, f.ext),
        h('div', { style: 'flex:1; min-width:0;' },
          h('div', { style: 'font-size:0.82rem; color:#ece8e4; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;' }, f.name),
          h('div', { style: 'font-size:0.69rem; color:#7c736a; font-family:ui-monospace,monospace;' }, f.size + ' · ' + f.added))));
    });
    return h('div', { class: 'z-files', style: 'position:absolute; top:0; right:0; bottom:0; width:300px; z-index:37; display:flex; flex-direction:column; background:#1f1c1a; border-left:1px solid #38342f; box-shadow:-10px 0 30px rgba(0,0,0,0.45);' },
      h('div', { style: 'flex-shrink:0; display:flex; align-items:center; justify-content:space-between; padding:13px 14px; border-bottom:1px solid #2e2b27;' },
        h('div', { style: 'display:flex; align-items:baseline; gap:8px;' },
          h('span', { style: 'font-size:0.85rem; font-weight:650; color:#ece8e4;' }, 'Files'),
          h('span', { style: 'font-size:0.7rem; color:#7c736a;' }, '' + rawFiles.length)),
        h('button', { onClick: () => setState({ filesOpen: false }), title: 'Close', style: closeBtnStyle() }, '×')),
      list);
  }

  // ── journal dock ─────────────────────────────────────────────────────────
  // The open conversation's working journal (docs/zend_journal.md §8), docked
  // at the bottom right of the conversation so it costs the chat as little
  // room as it can: collapsed, a pill counting the entries; open, a short card
  // that reads as the prompt does — one line per entry, dated where the day or
  // hour moves, what is still open below — and scrolls. An entry clicked opens
  // the journal modal: its line, everything behind it, and the turns it was
  // written from exactly as the dialogue's journal_read pages them.
  // Read-only: every line is one the daemon cited and checked, so an entry can
  // be forgotten, never edited.
  // How soon after a reply, and how often while a draft or fold runs, the
  // journal is read again.
  const JOURNAL_FOLLOW_MS = 4000;
  let journalFollow = null;
  function setJournalOpen(open) {
    try { localStorage.setItem('zend.journalDock', open ? 'open' : 'closed'); } catch (_) {}
    journalListAtEnd = true;
    setState({ journalOpen: open, topMenuOpen: false });
    if (open) loadJournal();
  }
  function toggleJournal() { setJournalOpen(!S.journalOpen); }
  function loadJournal() {
    const convId = S.activeId;
    if (!convId) return;
    API.getJournal(convId).then((view) => {
      if (S.activeId !== convId) return;
      // Only a journal that changed is drawn again: following a draft reads it
      // every few seconds, and redrawing the page on each read disturbed
      // whatever the reader was doing in it.
      const held = S.journal && S.journal.convId === convId ? S.journal.view : null;
      if (S.journalError || !held || JSON.stringify(held) !== JSON.stringify(view)) {
        setState({ journal: { convId, view }, journalError: null });
      }
      // A draft or fold in flight: read again shortly, until it has ended.
      clearTimeout(journalFollow);
      if (view.drafting) journalFollow = setTimeout(() => { if (S.activeId === convId) loadJournal(); }, JOURNAL_FOLLOW_MS);
    }).catch((e) => {
      if (S.activeId === convId) setState({ journalError: String((e && e.message) || e) });
    });
  }
  // Open entry `e` in the journal modal and fetch the first page of its turns.
  function openJournalEntry(e) {
    const convId = S.activeId;
    savedJournalEntryScroll = null;
    setState({ journalEntry: { convId, entry: e, page: null, loading: true, error: null } });
    API.getJournalTurns(convId, e.id, 1, JOURNAL_PAGE_LINES).then((page) => {
      const je = S.journalEntry;
      if (je && je.convId === convId && je.entry.id === e.id) setState({ journalEntry: Object.assign({}, je, { page, loading: false }) });
    }).catch((err) => {
      const je = S.journalEntry;
      if (je && je.convId === convId && je.entry.id === e.id) setState({ journalEntry: Object.assign({}, je, { loading: false, error: String((err && err.message) || err) }) });
    });
  }
  // The next page of the open entry's turns, appended below what is shown.
  function moreJournalTurns() {
    const je = S.journalEntry;
    if (!je || !je.page || je.loading) return;
    setState({ journalEntry: Object.assign({}, je, { loading: true }) });
    API.getJournalTurns(je.convId, je.entry.id, je.page.to + 1, JOURNAL_PAGE_LINES).then((next) => {
      const now = S.journalEntry;
      if (!now || now.entry.id !== je.entry.id) return;
      const page = { entry: next.entry, from: now.page.from, to: next.to, total: next.total, text: now.page.text + '\n' + next.text };
      setState({ journalEntry: Object.assign({}, now, { page, loading: false }) });
    }).catch((err) => {
      const now = S.journalEntry;
      if (now) setState({ journalEntry: Object.assign({}, now, { loading: false, error: String((err && err.message) || err) }) });
    });
  }
  // Lines one page of an entry's turns holds — journal_read's own default.
  const JOURNAL_PAGE_LINES = 200;
  function forgetJournalEntry(entryId) {
    const convId = S.activeId;
    API.forgetJournalEntry(convId, entryId).then((view) => {
      if (S.activeId === convId) setState({ journal: { convId, view }, journalError: null, journalEntry: null });
    }).catch((e) => setState({ journalError: String((e && e.message) || e) }));
  }
  // A folded entry's period, as a small tag beside its line: a day, week,
  // month or year the journal compressed into one entry.
  function journalPeriodTag(period) {
    if (!period || period === 'step') return null;
    return h('span', { title: 'A ' + period + ' of entries, folded into one', style: 'flex-shrink:0; font-size:0.6rem; font-family:ui-monospace,monospace; padding:0 5px; border-radius:4px; color:#c98a3e; border:1px solid #4a3d2c; line-height:1.5;' }, period);
  }
  // One entry in the dock, as the prompt reads it: the date line above it when
  // the day or hour moved, then its number and its line. Clicking opens it.
  function buildJournalLine(e) {
    const rows = String(e.text || '').split('\n');
    const line = rows.pop() || '';
    const summary = line.replace(/^\S+\s+\d+\s+—\s+/, '') || e.summary || '';
    const out = rows.map((when) => h('div', { style: 'margin:9px 4px 3px; font-size:0.64rem; letter-spacing:0.02em; color:#7c736a; font-family:ui-monospace,monospace;' }, when));
    out.push(h('div', {
      class: 'z-journal-line', role: 'button', tabindex: '0',
      onClick: () => openJournalEntry(e),
      onKeyDown: (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); openJournalEntry(e); } },
      title: 'Open entry ' + e.id + ': what is behind its line, and the turns it was written from',
      style: 'display:flex; gap:7px; align-items:baseline; padding:5px 6px; border-radius:6px; cursor:pointer;',
    },
      h('span', { style: 'flex-shrink:0; min-width:1.6em; font-size:0.7rem; font-weight:650; color:#9a9490; font-variant-numeric:tabular-nums;' }, '#' + e.id),
      h('span', { style: 'flex:1; min-width:0; font-size:0.76rem; color:#d8d2cb; line-height:1.4; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;' }, summary),
      journalPeriodTag(e.period)));
    return out;
  }
  // The journal modal: the entry's line, everything behind it, and the turns it
  // was written from as journal_read pages them — a folded entry's digest for
  // one the calendar folded.
  function buildJournalModal() {
    const je = S.journalEntry;
    const e = je.entry;
    const close = () => setState({ journalEntry: null });
    const label = 'font-size:0.68rem; font-weight:650; letter-spacing:0.03em; text-transform:uppercase; color:#7c736a; margin:0 0 6px;';
    const mono = 'margin:0; padding:11px 13px; border-radius:8px; background:#161412; border:1px solid #2a2724; font-family:ui-monospace,monospace; font-size:12px; line-height:1.6; color:#cdbfae; white-space:pre-wrap; word-break:break-word;';
    const page = je.page;
    const turns = [];
    if (page) {
      turns.push(h('pre', { class: 'z-selectable', style: mono }, page.text));
      turns.push(h('div', { style: 'display:flex; align-items:center; gap:10px; margin-top:7px; font-size:0.7rem; color:#7c736a; font-family:ui-monospace,monospace;' },
        h('span', {}, 'lines ' + page.from + '–' + page.to + ' of ' + page.total),
        page.to < page.total
          ? h('button', { onClick: moreJournalTurns, disabled: je.loading, style: 'margin-left:auto; font-size:0.7rem; color:#b8b2ac; background:#232120; border:1px solid #38342f; border-radius:7px; padding:3px 10px; cursor:pointer; font-family:inherit;' }, je.loading ? 'Loading…' : 'Load ' + Math.min(JOURNAL_PAGE_LINES, page.total - page.to) + ' more')
          : null));
    } else if (je.loading) {
      turns.push(h('div', { style: 'font-size:0.76rem; color:#6a6258;' }, 'Loading…'));
    }
    if (je.error) turns.push(h('div', { style: 'margin-top:6px; font-size:0.74rem; color:#e0938a;' }, je.error));
    const modal = h('div', { class: 'z-modal', onClick: (ev) => ev.stopPropagation(), style: 'width:min(760px,95%); max-height:86vh; display:flex; flex-direction:column; background:#1c1a18; border:1px solid #38342f; border-radius:14px; box-shadow:0 18px 60px rgba(0,0,0,0.6); overflow:hidden;' },
      h('div', { style: 'flex-shrink:0; display:flex; align-items:center; gap:10px; padding:14px 16px; border-bottom:1px solid #2e2b27;' },
        h('div', { style: 'flex:1; min-width:0;' },
          h('div', { style: 'display:flex; align-items:center; gap:8px;' },
            h('span', { style: 'font-size:0.92rem; font-weight:650; color:#ece8e4;' }, 'Entry ' + e.id),
            journalPeriodTag(e.period)),
          h('div', { style: 'font-size:0.71rem; color:#7c736a; font-family:ui-monospace,monospace; margin-top:2px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;' }, e.span || '')),
        h('button', { onClick: () => forgetJournalEntry(e.id), title: 'Forget this entry: it leaves the journal and the conversation\'s prompt', style: 'flex-shrink:0; font-size:0.74rem; color:#b8867f; background:rgba(200,80,80,0.07); border:1px solid rgba(200,80,80,0.2); border-radius:7px; padding:5px 10px; cursor:pointer; font-family:inherit;' }, 'Forget'),
        h('button', { onClick: close, title: 'Close', style: closeBtnStyle() }, '×')),
      h('div', { class: 'zscroll', ref: (el) => { journalEntryEl = el; }, style: 'flex:1; min-height:0; overflow-y:auto; padding:15px 17px; display:flex; flex-direction:column; gap:16px;' },
        h('div', {},
          h('div', { style: label }, 'In the journal'),
          h('div', { class: 'z-selectable', style: 'font-size:0.86rem; color:#ece8e4; line-height:1.5;' }, e.summary || '')),
        h('div', {},
          h('div', { style: label }, 'Behind it'),
          h('pre', { class: 'z-selectable', style: mono }, e.detail || '')),
        h('div', {},
          h('div', { style: label, title: 'Exactly what the conversation reads when it calls journal_read on this entry' }, e.period && e.period !== 'step' ? 'Its digest, as journal_read reads it' : 'The turns it was written from, as journal_read reads them'),
          turns)));
    return h('div', { class: 'z-modal-ov', onClick: close, style: modalOvStyle(430) }, modal);
  }
  // The dock at the bottom right of the conversation. Collapsed it is a pill —
  // the journal's icon, how many entries it holds, a dot while a draft or fold
  // runs — so it costs the chat almost nothing; open it is a short card of the
  // journal as the prompt reads it, newest at the bottom, that scrolls.
  function buildJournalDock() {
    const held = S.journal && S.journal.convId === S.activeId ? S.journal.view : null;
    const entries = held ? (held.entries || []) : [];
    const busy = !!(held && held.drafting);
    const pill = 'display:flex; align-items:center; gap:6px; font-size:0.72rem; color:#cfc8c0; background:#232120; border:1px solid #38342f; border-radius:999px; padding:5px 11px; cursor:pointer; font-family:inherit; box-shadow:0 6px 18px rgba(0,0,0,0.35);';
    const busyDot = busy ? h('span', { title: 'Writing to the journal…', style: 'width:6px; height:6px; border-radius:50%; background:#c98a3e;' }) : null;
    const where = 'position:absolute; right:14px; bottom:12px; z-index:36;';
    if (!S.journalOpen) {
      return h('div', { class: 'z-journal-dock', style: where },
        h('button', { onClick: () => setJournalOpen(true), title: 'Show the journal: what this conversation has written down', style: pill, html: ICON.journal + '<span>&nbsp;Journal' + (entries.length ? ' · ' + entries.length : '') + '</span>' }, busyDot));
    }
    const list = h('div', { class: 'zscroll z-journal-list', ref: (el) => { journalListEl = el; }, style: 'flex:1; min-height:0; overflow-y:auto; padding:2px 6px 8px;' });
    if (S.journalError) list.appendChild(h('div', { style: 'padding:6px; font-size:0.72rem; color:#e0938a;' }, S.journalError));
    if (!held) {
      list.appendChild(h('div', { style: 'padding:1rem; text-align:center; font-size:0.74rem; color:#6a6258;' }, 'Loading…'));
    } else {
      if (!entries.length) list.appendChild(h('div', { style: 'padding:1rem; text-align:center; font-size:0.74rem; color:#6a6258; line-height:1.5;', html: 'Nothing written down yet.<br>The session journals every sixteen turns.' }));
      entries.forEach((e) => buildJournalLine(e).forEach((n) => list.appendChild(n)));
      const open = held.open || [];
      if (entries.length || open.length) {
        list.appendChild(h('div', { style: 'margin:10px 4px 3px; font-size:0.64rem; letter-spacing:0.02em; color:#7c736a; font-family:ui-monospace,monospace;' }, open.length ? 'Still open' : 'Still open: nothing'));
        open.forEach((i) => list.appendChild(h('div', { class: 'z-selectable', style: 'padding:2px 6px; font-size:0.74rem; color:#cfc8c0; line-height:1.4;' }, '#' + i.id + ' ' + i.text)));
      }
    }
    const icon = 'flex-shrink:0; font-size:0.68rem; color:#9a9490; background:transparent; border:1px solid transparent; border-radius:6px; padding:2px 6px; cursor:pointer; font-family:inherit;';
    return h('div', { class: 'z-journal-dock', style: where + ' width:min(300px, calc(100% - 28px)); max-height:min(46vh, 440px); display:flex; flex-direction:column; background:#1f1c1a; border:1px solid #38342f; border-radius:12px; box-shadow:0 12px 34px rgba(0,0,0,0.5); overflow:hidden;' },
      h('div', { style: 'flex-shrink:0; display:flex; align-items:center; gap:6px; padding:8px 8px 7px 12px; border-bottom:1px solid #2e2b27;' },
        h('span', { style: 'display:flex; align-items:center; gap:6px; font-size:0.78rem; font-weight:650; color:#ece8e4;', html: ICON.journal + '<span>Journal</span>' }),
        h('span', { style: 'font-size:0.66rem; color:#7c736a;' }, entries.length ? '' + entries.length : ''),
        busyDot,
        h('span', { style: 'flex:1;' }),
        h('button', { onClick: loadJournal, title: 'Read the journal again', 'aria-label': 'Refresh the journal', style: icon, html: '<svg viewBox="0 0 14 14" fill="none" style="width:11px;height:11px;"><path d="M11.5 7a4.5 4.5 0 1 1-1.3-3.2M11.5 1.8v2.6H8.9" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/></svg>' }),
        h('button', { onClick: () => setJournalOpen(false), title: 'Collapse the journal', 'aria-label': 'Collapse the journal', style: icon, html: '<svg viewBox="0 0 14 14" fill="none" style="width:11px;height:11px;"><path d="M3.5 5.5L7 9l3.5-3.5" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>' })),
      list);
  }

  // The projection popover lives directly on <body>, outside the render tree,
  // so hovering a dot never triggers a full re-render (which would destroy the
  // hovered dot and make the popover flicker). Shown/hidden imperatively.
  let projPopEl = null;
  function hideProjPopover() { if (projPopEl) { projPopEl.remove(); projPopEl = null; } }
  function showProjPopover(sp, anchor) {
    hideProjPopover();
    const r = anchor.getBoundingClientRect();
    // Inherit the hovered bar's actual color so the popover accent matches it
    // (bars are colored by order, not span id).
    projPopEl = buildProjPopover(sp, Math.round(r.top), Math.round(r.right + 12), anchor.style.background);
    document.body.appendChild(projPopEl);
  }

  // ── overlays: proj popover, file viewer, substrate ──────────────────────
  function buildProjPopover(sp, top, left, accent) {
    const headColor = accent || projDisplay(sp).color;
    const buckets = (sp.buckets || []).filter((b) => (b.tokens || 0) > 0);
    const mat = sp.materialized_tokens || buckets.reduce((a, b) => a + (b.tokens || 0), 0) || 1;
    const sub = Math.max(sp.substrate_tokens || 0, mat);
    const colorFor = (i) => PROJ_PALETTE[i % PROJ_PALETTE.length];
    // `_gen`/`_secs`/`_tps` are derived from the point-event sequence in `applyProjSegments`.
    const gen = sp._gen || 0;
    const secs = sp._secs || 0;
    const tps = sp._tps || 0;

    // Stacked bar map: one segment per category, width ∝ tokens. System (first
    // bucket) leftmost, then section groups, then turns — the order the engine
    // emits them.
    const bar = h('div', { style: 'display:flex; height:13px; border-radius:4px; overflow:hidden; background:#161412; border:1px solid #2e2b27;' },
      buckets.length
        ? buckets.map((b, i) => h('div', { title: b.label + ' · ' + fmtTok(b.tokens), style: 'height:100%; width:' + ((b.tokens / mat) * 100) + '%; background:' + colorFor(i) + ';' }))
        : [h('div', { style: 'width:100%; height:100%;' })]);
    // Legend: every category that contributed > 0 tokens.
    const legend = h('div', { style: 'display:flex; flex-wrap:wrap; gap:5px 12px; margin-top:9px;' },
      buckets.map((b, i) => h('div', { style: 'display:flex; align-items:center; gap:6px; font-size:0.7rem; color:#b8b2ac;' },
        h('span', { style: 'width:8px; height:8px; border-radius:2px; background:' + colorFor(i) + '; flex-shrink:0;' }),
        h('span', {}, b.label),
        h('span', { style: 'color:#6a6258; font-family:ui-monospace,monospace;' }, fmtTok(b.tokens)))));

    return h('div', { style: 'position:fixed; top:' + top + 'px; left:' + left + 'px; z-index:300; width:300px; background:#26231f; border:1px solid #4a443e; border-radius:11px; box-shadow:0 10px 34px rgba(0,0,0,0.55); padding:13px 14px; pointer-events:none;' },
      h('div', { style: 'display:flex; align-items:center; gap:7px; margin-bottom:10px;' },
        h('span', { style: 'width:9px; height:9px; border-radius:50%; background:' + headColor + ';' }),
        h('span', { style: 'font-size:0.8rem; font-weight:650; color:#ece8e4;' }, 'Projection'),
        h('span', { style: 'margin-left:auto; font-size:0.68rem; color:#7c736a; font-family:ui-monospace,monospace;' }, sp.step || '')),
      bar,
      legend,
      h('div', { style: 'display:flex; justify-content:space-between; align-items:baseline; margin-top:12px;' },
        h('span', { style: 'font-size:0.72rem; color:#9a9490;' }, 'materialized context'),
        h('span', { style: 'font-size:0.7rem; color:#b8b2ac; font-family:ui-monospace,monospace;' }, fmtTok(mat) + ' / ' + fmtTok(sub) + ' tokens')),
      h('div', { style: 'font-size:0.64rem; color:#5a5652; font-family:ui-monospace,monospace; margin-top:6px;' },
        gen + ' tokens in ' + secs.toFixed(1) + 's (' + Math.round(tps) + ' t/s)'));
  }

  // Lowercased final extension of a filename, or '' if none.
  function fileExt(name) {
    const m = /\.([a-z0-9]+)$/i.exec(String(name || ''));
    return m ? m[1].toLowerCase() : '';
  }
  // Parse one CSV/TSV row respecting `"`-quoted fields (doubled quotes escape).
  function parseDelimLine(line, sep) {
    const out = []; let cur = '', q = false;
    for (let i = 0; i < line.length; i++) {
      const c = line[i];
      if (q) {
        if (c === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else q = false; }
        else cur += c;
      } else if (c === '"') q = true;
      else if (c === sep) { out.push(cur); cur = ''; }
      else cur += c;
    }
    out.push(cur);
    return out;
  }
  // Render the file body element by extension: markdown, JSON, CSV/TSV as a
  // table, everything else as a monospace source view. The source view is the
  // safe default — HTML and the like are shown as text, never executed.
  function renderFileBody(fv) {
    const content = fv.content || '';
    const ext = fileExt(fv.name);
    const mono = (text) => h('pre', { class: 'z-selectable', style: 'margin:0; padding:15px 17px; font-family:ui-monospace,monospace; font-size:12.5px; line-height:1.6; color:#cdbfae; white-space:pre; overflow-x:auto;' }, text);
    if (fv.kind === 'img') {
      return h('div', { style: 'display:flex; align-items:center; justify-content:center; min-height:280px; padding:40px;', html: '<div style="text-align:center; color:#5a5652;"><svg viewBox="0 0 24 24" fill="none" style="width:40px;height:40px;margin-bottom:10px;"><rect x="3" y="4" width="18" height="16" rx="2" stroke="currentColor" stroke-width="1.4"/><circle cx="8.5" cy="9.5" r="1.6" stroke="currentColor" stroke-width="1.4"/><path d="M5 18l5-5 4 3 2-2 3 3" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg><div style="font-size:0.82rem;">Image preview unavailable in this demo</div></div>' });
    }
    if (ext === 'md' || ext === 'markdown') {
      return h('div', { class: 'zmd zfile-render z-selectable', html: renderMd(content) });
    }
    if (ext === 'json') {
      let pretty = content;
      try { pretty = JSON.stringify(JSON.parse(content), null, 2); } catch (_) {}
      return mono(pretty);
    }
    if (ext === 'csv' || ext === 'tsv') {
      const sep = ext === 'tsv' ? '\t' : ',';
      const rows = content.replace(/\r\n/g, '\n').split('\n').filter((l) => l.length > 0);
      if (rows.length) {
        const cells = rows.map((r) => parseDelimLine(r, sep));
        const table = h('table', { class: 'zfile-table' });
        const thead = h('thead'); const htr = h('tr');
        cells[0].forEach((c) => htr.appendChild(h('th', {}, c)));
        thead.appendChild(htr); table.appendChild(thead);
        const tbody = h('tbody');
        for (let i = 1; i < cells.length; i++) {
          const tr = h('tr');
          cells[i].forEach((c) => tr.appendChild(h('td', {}, c)));
          tbody.appendChild(tr);
        }
        table.appendChild(tbody);
        return h('div', { class: 'zfile-render z-selectable', style: 'padding:12px 14px; overflow-x:auto;' }, table);
      }
    }
    return mono(content);
  }

  function buildFileViewer() {
    const fv = S.fileView;
    const cols = fileColors[fv.kind] || fileColors.text;
    const body = renderFileBody(fv);
    const modal = h('div', { class: 'z-modal', onClick: (e) => e.stopPropagation(), style: 'width:min(820px,95%); max-height:86vh; display:flex; flex-direction:column; background:#1c1a18; border:1px solid #38342f; border-radius:14px; box-shadow:0 18px 60px rgba(0,0,0,0.6); overflow:hidden;' },
      h('div', { style: 'flex-shrink:0; display:flex; align-items:center; gap:11px; padding:14px 16px; border-bottom:1px solid #2e2b27;' },
        h('span', { style: 'flex-shrink:0; width:32px; height:32px; border-radius:7px; background:' + cols[1] + '; color:' + cols[0] + '; font-size:9.5px; font-weight:700; display:flex; align-items:center; justify-content:center; font-family:ui-monospace,monospace;' }, fv.ext),
        h('div', { style: 'flex:1; min-width:0;' },
          h('div', { style: 'font-size:0.92rem; font-weight:650; color:#ece8e4; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;' }, fv.name),
          h('div', { style: 'font-size:0.71rem; color:#7c736a; font-family:ui-monospace,monospace; margin-top:2px;' }, fv.size + ' · ' + fv.added),
          // Measured pipeline throughput (when this file came in through the
          // upload pipeline and its stats were persisted) — one line per stage
          // (upload / read; summarisation is a background task and not reported),
          // placed under the size/time line as a subtle accent note.
          ...uploadStatLines(fv.stats).map((line) => h('div', { style: 'font-size:0.7rem; color:#c98a3e; font-family:ui-monospace,monospace; margin-top:3px;' }, line))),
        h('button', { onClick: () => deleteFile(fv), title: 'Delete file', style: 'flex-shrink:0; display:flex; align-items:center; gap:5px; font-size:0.74rem; color:#b8867f; background:rgba(200,80,80,0.07); border:1px solid rgba(200,80,80,0.2); border-radius:7px; padding:5px 10px; cursor:pointer; font-family:inherit;', html: '<svg viewBox="0 0 14 14" fill="none" style="width:11px;height:11px;"><path d="M2.5 3.5h9M5 3.5V2.3h4v1.2M5.6 6v4M8.4 6v4M3.4 3.5l.5 8h6.2l.5-8" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round"/></svg><span>&nbsp;Delete</span>' }),
        h('button', { onClick: () => downloadFile(fv), title: 'Download', style: 'flex-shrink:0; display:flex; align-items:center; gap:5px; font-size:0.74rem; color:#b8b2ac; background:#232120; border:1px solid #38342f; border-radius:7px; padding:5px 10px; cursor:pointer; font-family:inherit;', html: '<svg viewBox="0 0 14 14" fill="none" style="width:11px;height:11px;"><path d="M7 1.5v7M4 6l3 3 3-3M2.5 11.5h9" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/></svg><span>&nbsp;Download</span>' }),
        h('button', { onClick: copyFileView, style: 'flex-shrink:0; font-size:0.74rem; color:#b8b2ac; background:#232120; border:1px solid #38342f; border-radius:7px; padding:5px 11px; cursor:pointer; font-family:inherit;' }, 'Copy'),
        h('button', { onClick: () => setState({ fileView: null }), style: closeBtnStyle() }, '×')),
      h('div', { class: 'zscroll', style: 'flex:1; min-height:0; overflow:auto; background:#161412;' }, body));
    return h('div', { class: 'z-modal-ov', onClick: () => setState({ fileView: null }), style: modalOvStyle(420) }, modal);
  }
  function downloadFile(fv) {
    const blob = new Blob([fv.content || ''], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = fv.name;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function copyFileView(e) { try { navigator.clipboard.writeText((S.fileView && S.fileView.content) || ''); } catch (_) {} flash(e.currentTarget, 'Copied', 'Copy'); }

  // The full materialized context as plain text, reconstructed by CONCATENATING
  // each piece's authored bytes in materialized order — glue markers, section
  // content, turn framing, decoded tail. No trimming and no inserted separators:
  // every separator is itself a materialized piece (dialect markers, and the
  // collection `member_glue` rows the engine emits BETWEEN selected members), so
  // splicing anything in (or stripping anything off) would corrupt the spacing.
  // Backs the projection panel's "Copy all".
  function substrateAllText(node) {
    const sel = (node && node.selection) || { system: [], turns: [] };
    const G = S.substrateGlue, C = S.substrateContent || {};
    const um = S.substrateUserMsg, dm = S.substrateMsg;
    let out = '';
    const add = (s) => { if (s != null) out += s; };
    (sel.system || []).forEach((item) => {
      if (item.kind === 'glue') add(item.content);
      else if (item.kind === 'collection') {
        let first = true;
        item.sections.forEach((s) => {
          if (!s.selected) return;
          if (!first) add(item.member_glue);
          first = false;
          add(C[s.name]);
        });
      }
      else add(C[item.name]);
    });
    const TC = S.substrateTurnContent || {};
    const positions = ((dm && dm.spans) || []).map((s) => s.start_token || 0);
    const maxEnd = Math.max(1, ...positions);
    const here = node && node.start_token != null ? node.start_token : maxEnd;
    const complete = here >= maxEnd;
    const noThink = !!(G && G.no_think && S.effortLevel === 0);
    const msg = (role, content, open, withNoThink, isSummary) => {
      const isUser = role === 'user';
      // Full framing (live turn / fallback): every turn opens `user_start` (a
      // summary has no user half but is still `user_start`-framed) and closes
      // `assistant_end`; intra markers are baked into the body.
      add(isUser || isSummary ? (G && G.user_start) : (G && G.assistant_start));
      if (isUser && withNoThink) add(G.no_think);
      add(content);
      if (!open) add(isSummary ? (G && G.assistant_end) : isUser ? (G && G.user_end) : (G && G.assistant_end));
    };
    // The WHOLE turn as one continuous string (full sealed token range, with the
    // intra-turn boundary baked in) — never split-and-re-glued. Inter-turn glue
    // comes from the spine. Falls back to the old halves only if `text` is absent.
    const turnInner = (t) => {
      const tc = TC[t.group + '::' + t.timeline + '::' + t.index] || {};
      if (tc.text != null) { add(tc.text); return; }
      if (t.kind && t.kind !== 'normal') { add(tc.assistant || tc.user || ''); return; }
      add(tc.user); add(G && G.user_end); add(G && G.assistant_start); add(tc.assistant);
    };
    const materialized = (node && node.materialized) || [];
    if (materialized.length) {
      // Truth: the copied text is the engine's injected spine verbatim — real
      // glue islands (which carry user_start / no_think / assistant_end) plus the
      // sealed turn bodies, in materialized order.
      materialized.forEach((p) => { if (p.kind === 'glue') add(p.text); else if (p.turn) turnInner(p.turn); });
    } else {
      // Pre-spine fallback: reconstruct the inter-turn glue around each
      // continuous full-turn body.
      const reglued = (t) => { add(G && G.user_start); turnInner(t); add(G && G.assistant_end); };
      (sel.turns || []).filter((t) => t.layer && t.layer !== 'dialogue').forEach(reglued);
      (sel.turns || []).filter((t) => (t.layer || 'dialogue') === 'dialogue' && t.index !== 4294967295).forEach(reglued);
    }
    // The live, in-flight turn as one continuous run: user_start (+ /no_think),
    // the user message, the baked role boundary, the assistant decoded-so-far,
    // and assistant_end once complete — matching the panel's single live card.
    if (um || dm) {
      add(G && G.user_start);
      if (noThink) add(G && G.no_think);
      add(um ? um.content : '');
      add(G && G.user_end);
      add(G && G.assistant_start);
      if (dm && dm.role === 'assistant' && (dm.content || '').length) {
        const cut = Math.max(0, Math.min(dm.content.length, Math.round(dm.content.length * here / maxEnd)));
        add(dm.content.slice(0, cut));
      }
      if (complete) add(G && G.assistant_end);
    }
    return out;
  }

  function buildSubstrate() {
    const node = S.substrateNode;
    const sel = (node && node.selection) || { system: [], turns: [] };
    const body = h('div', { class: 'zscroll', ref: (el) => { substrateEl = el; }, style: 'flex:1; min-height:0; overflow-y:auto; padding:13px 15px; background:#161412;' });

    const toggle = (mapKey, key) => {
      const m = Object.assign({}, S[mapKey]); m[key] = !m[key]; setState({ [mapKey]: m });
    };
    const chev = (open) => h('span', { class: 'zsub-chev' + (open ? ' open' : ''), style: 'flex-shrink:0; color:#a89b8a; font-size:10px; width:10px; text-align:center;' }, '▸');

    // One section row: chevron + dot + name + token count, dimmed when
    // provenance skipped it. Clicking expands it to show the authored content
    // (fetched on demand — never stored in the projection event). Content is
    // still loading until the fetch resolves → show a spinner, not stale text.
    const sectionRow = (s, gkey) => {
      const key = gkey + '::' + (s.name || '');
      const open = !!S.substrateExpanded[key];
      const row = h('div', { class: 'zsub-row', onClick: () => toggle('substrateExpanded', key), style: 'cursor:pointer; display:flex; align-items:center; gap:8px; padding:5px 11px 5px 11px; font-size:12px; ' + (s.selected ? 'color:#d8d2cc;' : 'color:#6a6258; opacity:0.6;') },
        chev(open),
        h('span', { style: 'width:6px; height:6px; border-radius:2px; flex-shrink:0; background:' + (s.selected ? '#6cb39a' : '#403b35') + ';' }),
        h('span', { style: 'flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-family:ui-monospace,monospace;' }, s.name || '(unnamed)'),
        s.selected ? null : h('span', { style: 'font-size:9.5px; color:#5a5652; letter-spacing:0.04em; flex-shrink:0;' }, 'SKIPPED'),
        // Belief score for a selected member — the provenance confidence that put
        // it in scope (the same `z × margin` value the substrate stamps). Only
        // shown when selected and non-zero; skipped/zero-belief rows stay clean.
        (s.selected && s.score) ? h('span', { style: 'font-size:10px; color:#6cb39a; font-family:ui-monospace,monospace; flex-shrink:0;' }, fmtScore(s.score)) : null,
        h('span', { style: 'font-size:10.5px; color:#5a5652; font-family:ui-monospace,monospace; flex-shrink:0;' }, fmtTok(s.tokens) + ' tok'));
      const wrap = h('div', {}, row);
      if (open) {
        if (S.substrateContent == null) {
          wrap.appendChild(h('div', { style: 'display:flex; align-items:center; gap:10px; padding:11px 13px 12px 33px; font-size:11px; color:#8a8178; background:#141210; border-top:1px solid #221f1c;' },
            h('span', { class: 'zspin' }), 'loading content…'));
        } else {
          const txt = S.substrateContent[s.name] != null ? S.substrateContent[s.name] : '(no authored content for this section)';
          wrap.appendChild(h('pre', { style: 'margin:0; padding:8px 13px 10px 33px; font-size:11px; line-height:1.5; color:#bdb6ad; background:#141210; white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,monospace; border-top:1px solid #221f1c;' }, txt));
        }
      }
      return wrap;
    };

    // A collapsible group card, collapsed by default. Clicking the header (which
    // highlights on hover and rotates its chevron) toggles its rows.
    const group = (title, sub, accent, gkey, rows) => {
      const open = !!S.substrateGroupOpen[gkey];
      const card = h('div', { style: 'border:1px solid #2e2b27; border-left:3px solid ' + accent + '; border-radius:8px; overflow:hidden; margin:7px 0; background:#1a1816;' },
        h('div', { class: 'zsub-hdr', onClick: () => toggle('substrateGroupOpen', gkey), style: 'cursor:pointer; display:flex; align-items:center; gap:9px; padding:9px 11px; background:#201d1b;' },
          chev(open),
          h('span', { style: 'font-family:ui-monospace,monospace; font-size:12px; color:#ece8e4; font-weight:650;' }, title),
          h('span', { style: 'margin-left:auto; font-size:10.5px; color:#7c736a; font-family:ui-monospace,monospace;' }, sub),
          h('span', { style: 'font-size:9.5px; color:#6a6258; letter-spacing:0.05em; flex-shrink:0;' }, open ? 'HIDE' : 'SHOW')));
      if (open) rows.forEach((r) => card.appendChild(r));
      return card;
    };

    // A glue row — structural template markers (system/tool block envelopes)
    // and the per-turn dialect framing — shown verbatim in materialized order.
    const G = S.substrateGlue;
    // Whitespace-only glue (e.g. the newline BETWEEN selected tools) would render
    // as a blank row; name it instead so the panel reads "newline" rather than
    // showing nothing. Visible markers stay verbatim (trailing newlines trimmed
    // for layout).
    const wsGlueLabel = (s) => {
      if (/^\n+$/.test(s)) return s.length === 1 ? 'newline' : s.length + ' newlines';
      if (/^\t+$/.test(s)) return s.length === 1 ? 'tab' : s.length + ' tabs';
      if (/^ +$/.test(s)) return s.length === 1 ? 'space' : s.length + ' spaces';
      return s.replace(/\t/g, '\\t').replace(/\n/g, '\\n'); // mixed whitespace → escapes
    };
    const glueRow = (text) => {
      const raw = text || '';
      const trimmed = raw.replace(/\n+$/, '');
      const wsOnly = raw !== '' && trimmed.trim() === '';
      const body = wsOnly
        ? h('span', { style: 'opacity:0.6; font-style:italic;' }, wsGlueLabel(raw))
        : trimmed;
      return h('div', { style: 'padding:3px 13px 3px 15px; font-size:10.5px; font-family:ui-monospace,monospace; color:#7d7468; letter-spacing:0.02em; white-space:pre-wrap; word-break:break-word;' },
        h('span', { style: 'color:#9a8f80; margin-right:6px;' }, '⟐'), body);
    };

    // System prompt in materialized order: the engine's structural glue rows
    // (incl. the markers that CLOSE the tool block and system block) interleaved
    // with collapsible content sections and the contributing collection — exactly
    // what the projection emitted. The whole thing is nested in ONE collapsible
    // card, COLLAPSED by default, so the panel opens focused on the conversation;
    // expand it to inspect the full system framing.
    const systemRows = [];
    let sysTokens = 0, sysSel = 0, sysTotal = 0;
    sel.system.forEach((item) => {
      if (item.kind === 'glue') {
        sysTokens += item.tokens || 0;
        systemRows.push(glueRow(item.content));
      } else if (item.kind === 'collection') {
        const picked = item.sections.filter((s) => s.selected).length;
        sysSel += picked; sysTotal += item.sections.length;
        item.sections.forEach((s) => { sysTokens += s.tokens || 0; });
        sysTokens += (item.member_glue_tokens || 0) * Math.max(0, picked - 1);
        const gkey = 'col::' + item.name;
        systemRows.push(group(item.name, picked + ' / ' + item.sections.length + ' selected', '#6f9ed8', gkey, item.sections.map((s) => sectionRow(s, gkey))));
      } else {
        sysTokens += item.tokens || 0; sysSel++; sysTotal++;
        systemRows.push(sectionRow({ name: item.name, tokens: item.tokens, selected: true }, 'sys'));
      }
    });
    if (systemRows.length) {
      const secSub = sysTotal ? sysSel + '/' + sysTotal + ' sections' : 'framing';
      const sysSub = secSub + (sysTokens ? ' · ' + fmtTok(sysTokens) + ' tok' : '');
      body.appendChild(group('system prompt', sysSub, '#6f9ed8', 'system', systemRows));
    }

    // Verbatim body text in a pre-wrap block (preserves every space/newline).
    const bodyPre = (txt) => h('pre', { style: 'margin:0; padding:8px 13px 11px 13px; font-size:11px; line-height:1.5; color:#cdc6bd; background:#141210; white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,monospace; border-top:1px solid #2e2b27;' }, txt);

    // Colorized turn body: a turn is one continuous string (user content, the
    // baked role boundary `user_end`/`assistant_start`, then assistant content).
    // Split on the dialect markers and tint each part — user purple, assistant
    // green, the boundary markers gray — so the roles are legible at a glance.
    const turnBody = (txt) => {
      let t = txt || '';
      const us = (G && G.user_start) || '', nt = (G && G.no_think) || '';
      const ue = (G && G.user_end) || '', as = (G && G.assistant_start) || '';
      // Peel a leading turn-opener glue (user_start, optional /no_think) so it
      // colors gray as glue, not purple as user content.
      let lead = '';
      if (us && t.startsWith(us)) { lead = us; t = t.slice(us.length); if (nt && t.startsWith(nt)) { lead += nt; t = t.slice(nt.length); } }
      let userPart = '', boundary = '', asstPart = t;
      const i = ue ? t.indexOf(ue) : -1;
      if (i !== -1) {
        userPart = t.slice(0, i);
        let bEnd = i + ue.length;
        const k = as ? t.indexOf(as, i) : -1;
        if (k !== -1) bEnd = k + as.length;
        boundary = t.slice(i, bEnd);
        asstPart = t.slice(bEnd);
      }
      const span = (s, color) => s ? h('span', { style: 'color:' + color + ';' }, s) : null;
      return h('pre', { style: 'margin:0; padding:8px 13px 11px 13px; font-size:11px; line-height:1.5; background:#141210; white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,monospace; border-top:1px solid #2e2b27;' },
        span(lead, '#6a6258'), span(userPart, '#a99cd6'), span(boundary, '#6a6258'), span(asstPart, '#7fc6a4'));
    };

    // Render an expanded turn body from its segment-vector LAYOUT (the engine's
    // complete K/V description): each segment colored by role — user purple,
    // assistant green, thinking amber, glue gray — and ETHEREAL segments (glue /
    // thinking with no K/V: the spine-materialized prefix/suffix, a dropped
    // reasoning block) dimmed + italic so "recorded but not in this turn's K/V"
    // is visible at a glance.
    // A marker the DIALECT leaves empty is not an unknown marker. `no_think` is
    // empty on every Qwen3.5/3.8 checkpoint — that family suppresses thinking
    // with the already-closed `<think></think>` block (`no_think_block`), and
    // `Glue`'s contract is that exactly one of the two is non-empty — so `||`
    // fell through to the placeholder and drew a `<no_think>` row for a marker
    // that is not in the prompt at all. The turn's sealed tokens go straight
    // from `<|im_start|>user\n` into the body; nothing was being injected, but
    // the panel said otherwise about the one thing it exists to show verbatim.
    //
    // So: present-but-empty resolves to '' (the caller drops the row), and the
    // `<name>` placeholder is kept for a marker name we genuinely do not know,
    // which is a real signal worth seeing.
    const segMarker = (m) => {
      const t = {
        system_start: (G && G.system_start) || '', user_start: (G && G.user_start) || '',
        assistant_start: (G && G.assistant_start) || '',
        im_end: (G && (G.user_end || G.assistant_end)) || '',
        no_think: (G && G.no_think) || '',
      };
      return m in t ? t[m] : '<' + m + '>';
    };
    // The turn's segment vector, rendered the SAME way the system prompt is:
    // boundary glue as flat `⟐` rows (so it reads identically to the system
    // framing) interleaved with the content blocks — user (purple), thinking
    // (amber), assistant (green). Ethereal segments (glue/thinking with no K/V:
    // the spine-materialized opener/closer, a dropped reasoning block) dim +
    // italicize so "recorded but not in this turn's K/V" reads at a glance.
    const segmentBody = (layout) => {
      const segs = (layout && layout.segments) || [];
      const wrap = h('div', { style: 'background:#141210; border-top:1px solid #2e2b27; padding:5px 0 7px 0;' });
      segs.forEach((s) => {
        const ethereal = s.kv == null;
        if (s.kind === 'glue') {
          const marker = segMarker(s.marker);
          // Empty on this dialect ⇒ the assembler emitted nothing, so neither
          // does the panel. See `segMarker`.
          if (!marker) return;
          const r = glueRow(marker);
          // Ethereal glue (the turn's opener/closer, materialized by the spine)
          // stays legible — italic marks it as "not in this turn's own grid"
          // without washing the text out.
          if (ethereal) { r.style.opacity = '0.78'; r.style.fontStyle = 'italic'; }
          wrap.appendChild(r);
          return;
        }
        const color = s.kind === 'user' ? '#a99cd6' : s.kind === 'thinking' ? '#c9a14a' : '#7fc6a4';
        const text = s.text != null ? s.text : (s.kind === 'assistant' ? '∅' : '');
        wrap.appendChild(h('pre', { style: 'margin:0; padding:4px 13px 5px 26px; font-size:11px; line-height:1.5; color:' + color + '; white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,monospace;' + (ethereal ? ' opacity:0.45; font-style:italic;' : '') }, text));
      });
      return wrap;
    };

    // One ChatML message as a collapsible card — shared by BOTH the memory tiers
    // and the dialogue so they look identical. Header: "<layer> · <role> message"
    // + token estimate, role-accented left border, clean body. The role markers
    // are flat glue rows OUTSIDE the card; the closer is omitted while
    // `opts.open` (a still-decoding assistant).
    // Per-card badges: FOREST KIND (a `SoT`/`SoS` summary node standing in for
    // the turns beneath it) and WHY the projection picked it (provenance /
    // coverage / recency / anchor, or seed / inherited / recent / historical on
    // the rule-based path). Both render inline on the card header so the
    // materialized view shows, in place, when a slot holds a summary instead of
    // the raw turn.
    const tagBadge = (txt, fg, bg) => h('span', { style: 'font-size:8.5px; font-weight:700; letter-spacing:0.04em; padding:1px 6px; border-radius:4px; white-space:nowrap; flex-shrink:0; color:' + fg + '; background:' + bg + ';' }, txt);
    const REASON_NAME = { hard_anchor: 'anchor', provenance_score: 'provenance', recency_decay: 'recency', coverage_fill: 'coverage', refill: 'refill', pending: 'pending', seed: 'seed', inherited: 'inherited', recent: 'recent', historical: 'historical' };
    const kindBadge = (k) => k === 'summary_of_summaries' ? tagBadge('SUMMARY · SoS', '#e8893c', 'rgba(232,137,60,0.18)')
      : k === 'summary_of_turns' ? tagBadge('SUMMARY · SoT', '#d8a23a', 'rgba(216,162,58,0.18)') : null;
    const reasonBadge = (r) => r ? tagBadge('why: ' + (REASON_NAME[r] || r), '#a99cd6', 'rgba(169,156,214,0.15)') : null;

    const pushMsg = (role, content, opts) => {
      opts = opts || {};
      const isUser = role === 'user';
      const isSummary = opts.kind && opts.kind !== 'normal';
      const accent = isSummary ? '#d8a23a' : isUser ? '#9b8fdf' : '#6cb39a';
      const exp = !!S.substrateExpanded[opts.key];
      // INTER-turn markers (user_start / no_think / assistant_end) are the real
      // boundary glue the assembler injects; when `spineGlue` is set they come
      // from the materialized spine (real Glue pieces) and are suppressed here.
      // INTRA-turn markers (user_end before the assistant half, assistant_start
      // opening it) are baked into the turn body and always shown in place. A
      // summary has no user half, so it is `user_start … assistant_end`-framed.
      // `noGlue`: the whole turn is one continuous card — inter-turn glue comes
      // from the materialized spine, intra-turn markers are baked into the body —
      // so the card emits NO glue rows itself.
      const spine = !!opts.spineGlue;
      const noGlue = !!opts.noGlue;
      if (G && !noGlue) {
        const openInter = isUser || isSummary; // user_start (inter) vs assistant_start (intra)
        if (!(spine && openInter)) body.appendChild(glueRow(openInter ? G.user_start : G.assistant_start));
      }
      // `/no_think` glue after `user_start` (inter): prior turns pass their
      // recorded flag, the in-flight turn passes the live effort dial.
      if (isUser && opts.noThink && !spine && !noGlue && G && G.no_think) body.appendChild(glueRow(G.no_think));
      const tok = opts.tokens != null ? fmtTok(opts.tokens) : fmtTok(Math.max(1, Math.round((content || '').length / 4)));
      // A summary is its own thing; a full continuous turn is "turn"; otherwise a
      // single user/assistant half (fallback). `opts.label` overrides.
      const label = (opts.layer ? opts.layer + ' · ' : '') + (opts.label || (isSummary ? 'summary' : role + ' message')) + (opts.suffix || '');
      const wrap = h('div', { style: 'border:1px solid #2e2b27; border-left:3px solid ' + accent + '; border-radius:6px; overflow:hidden; margin:3px 0; background:#1a1816;' },
        h('div', { class: 'zsub-hdr', onClick: () => toggle('substrateExpanded', opts.key), style: 'cursor:pointer; display:flex; align-items:center; gap:8px; padding:7px 11px; background:#201d1b;' },
          chev(exp),
          h('span', { style: 'min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-family:ui-monospace,monospace; font-size:12px; color:#ece8e4; font-weight:600;' }, label),
          kindBadge(opts.kind),
          reasonBadge(opts.reason),
          h('span', { style: 'flex:1;' }),
          h('span', { style: 'font-size:10.5px; color:#7c736a; font-family:ui-monospace,monospace; flex-shrink:0;' }, tok + ' tokens')));
      if (exp) {
        // Truth-first: when the turn carries its stored segment vector, render it
        // verbatim (glue/user/thinking/assistant, real vs ethereal). Only when no
        // vector is present (a turn sealed before the layout existed) do we fall
        // back to colorized / plain body text.
        const hasSegs = opts.layout && opts.layout.segments && opts.layout.segments.length;
        wrap.appendChild(hasSegs ? segmentBody(opts.layout) : opts.colorize ? turnBody(content || '') : bodyPre(content || ''));
      }
      body.appendChild(wrap);
      if (G && !opts.open && !noGlue) {
        const closeInter = isSummary || !isUser; // assistant_end (inter) vs user_end (intra)
        if (!(spine && closeInter)) body.appendChild(glueRow(closeInter ? G.assistant_end : G.user_end));
      }
    };

    const targetLayer = S.substrateTargetLayer || 'dialogue';

    // Lower-layer memory tiers (repo_map, code_reading, …) projected into the
    // window — between the system prompt and the dialogue. Each turn renders as
    // two messages (user + assistant), identical in style to the conversation,
    // prefixed with the originating layer.
    const otherTurns = (sel.turns || []).filter((t) => t.layer && t.layer !== targetLayer)
      .slice().sort((a, b) => ((a.layer || '') + (a.group || '')).localeCompare((b.layer || '') + (b.group || '')) || (a.index || 0) - (b.index || 0));

    // The conversation is rendered from the engine's MATERIALIZED spine (the
    // `assemble_pieces` output carried on the event): real boundary-glue islands
    // interleaved with the sealed turns — memory tiers + dialogue, summaries in
    // place. This is the literal injected order/glue, not a reconstruction.
    const dm = S.substrateMsg, um = S.substrateUserMsg;
    // Projection events are POINTS: each `start_token` is the generated-token
    // position at which that projection was selected (SubmitTurn = 0). A
    // projection governs everything forward until the next event supersedes it,
    // so clicking one shows the decode PREFIX up to its `start_token` — the
    // content whose Q selected it. The decoded turn is never in its own
    // projection (not sealed during decode), so there is no self-inclusion.
    const positions = ((dm && dm.spans) || []).map((s) => s.start_token || 0);
    const maxEnd = Math.max(1, ...positions);
    const here = node && node.start_token != null ? node.start_token : maxEnd;

    // The sealed dialogue turns the projection actually selected (the live,
    // still-decoding turn is NOT one of them — it is rendered from `um`/`dm`
    // below, and the current user message carries index u32::MAX).
    const dialogueTurns = (sel.turns || []).filter((t) => (t.layer || targetLayer) === targetLayer && t.index !== 4294967295);
    const TCd = S.substrateTurnContent || {};
    // Render one materialized turn (memory tier or dialogue) as ONE card. Its body
    // (on expand) is the turn's stored segment vector — user / assistant / thinking
    // with boundary glue rendered INSIDE it (`segmentBody`) — falling back to
    // colorized text when a turn has no vector. `noGlue`: the card emits no glue
    // rows of its own; all glue lives inside the segment vector.
    const renderTurn = (t) => {
      const tc = TCd[t.group + '::' + t.timeline + '::' + t.index] || {};
      const isSummary = t.kind && t.kind !== 'normal';
      const full = tc.text != null ? tc.text
        : (isSummary ? (tc.assistant || tc.user || '') : ((tc.user || '') + (tc.assistant || '')));
      pushMsg('assistant', full, { layer: t.layer || targetLayer, key: 'conv::' + t.group + '::' + t.timeline + '::' + t.index, kind: t.kind, reason: t.reason, noGlue: true, colorize: true, layout: tc.layout, label: isSummary ? 'summary' : 'turn', tokens: t.tokens });
    };
    // The knowledge base's files this point placed, each in its own layer's
    // place — a file `code_reading` read, a folder `repo_map` listed — ahead of
    // the dialogue, in the order they sit. They are spliced into the system
    // prompt, but they are what those layers contribute, so they are drawn as
    // the layers' cards rather than inside the system block.
    (S.substrateFiles || []).forEach((f) => {
      const spans = (f.lines || []).map((l) => l.first === l.last ? String(l.first) : l.first + '–' + l.last).join(', ');
      const what = f.folder ? 'folder ' + f.path : 'file ' + f.path + (spans ? ' · lines ' + spans : '');
      pushMsg('assistant', f.text || '', { layer: f.layer || 'files', key: 'file::' + f.key, noGlue: true, label: what, tokens: f.tokens });
    });
    const materialized = (node && node.materialized) || [];
    if (materialized.length) {
      // Walk the injected spine for turn ORDER; each turn renders its own glue in
      // place. Every turn here is genuine attended CONTEXT — the turn being decoded
      // is drawn separately below as the decoded-turn card (from `um`/`dm`) and is
      // never in the spine, since projection events are emitted during decode
      // before the turn seals. So there is nothing to skip.
      materialized.forEach((p) => {
        if (p.kind === 'turn' && p.turn) renderTurn(p.turn);
      });
    } else {
      // Fallback for event records predating the materialized spine.
      otherTurns.forEach(renderTurn);
      dialogueTurns.forEach((t) => renderTurn({ ...t, layer: targetLayer }));
    }
    // The turn THIS event decoded — user prompt (the attended query) + the assistant
    // text that was actually IN SCOPE when provenance last selected, clipped there.
    // A mid-decode reprojection carries that point directly in `here`. The post-seal
    // "answer" event is stamped t=full, but its selection was computed from the
    // decode as of the LAST mid-decode re-scan — so for it we clip at that point
    // (or at nothing for a short turn that never re-scanned mid-decode), giving the
    // SAME clipped "decoding" view every other projection shows, never the whole
    // finished turn. Drawn below the attended context (it is this decode's output).
    if (um || dm) {
      // This projection is a point at `here` (its `start_token`): show the decode
      // PREFIX up to there — the content whose Q selected this context. The
      // SubmitTurn event (`here == 0`) clips to nothing, since the turn opens
      // against it before decoding a single token. `maxEnd` is the last
      // projection's position, so the char mapping is approximate past it.
      const clipTok = here;
      const clen = (dm && dm.content) ? dm.content.length : 0;
      const clipCut = Math.max(0, Math.min(clen, Math.round(clen * clipTok / maxEnd)));
      const scoped = (dm && dm.role === 'assistant') ? dm.content.slice(0, clipCut) : '';
      const liveNoThink = !!(G && G.no_think && S.effortLevel === 0);
      const lead = G ? (G.user_start + (liveNoThink && G.no_think ? G.no_think : '')) : '';
      const liveText = lead + (um ? um.content : '') + (G ? (G.user_end + G.assistant_start) : '') + scoped;
      pushMsg('assistant', liveText, { layer: targetLayer, key: 'conv::live', noGlue: true, colorize: true, label: 'turn', suffix: ' · decoding', open: true });
    }

    const waiting = S.substrateLoading || !!S.substrateError;
    const empty = !waiting && !sel.system.length && !(sel.turns || []).length && !um && !dm;
    const stateBox = 'flex:1; min-height:160px; display:flex; align-items:center; justify-content:center; gap:10px; padding:30px; font-size:0.82rem; background:#161412; text-align:center;';
    const content = S.substrateLoading
      ? h('div', { role: 'status', style: stateBox + ' color:#8a8178;' }, h('span', { class: 'zspin' }), 'Loading this projection…')
      : S.substrateError
        ? h('div', { role: 'alert', style: stateBox + ' flex-direction:column; color:#d99a8f;' },
            h('div', {}, 'This projection didn’t load. ' + S.substrateError),
            h('button', { onClick: () => { setState({ substrateLoading: true, substrateError: null }); loadSubstrate(S.substrateNode); }, style: 'font-size:0.76rem; color:#ece8e4; background:#232120; border:1px solid #38342f; border-radius:7px; padding:5px 12px; cursor:pointer; font-family:inherit;' }, 'Try again'))
        : empty
          ? h('div', { style: 'flex:1; padding:30px; color:#7c736a; font-size:0.85rem; background:#161412;' }, 'No selection recorded for this projection.')
          : body;
    const modal = h('div', { class: 'z-modal', onClick: (e) => e.stopPropagation(), style: 'width:min(880px,95%); max-height:86vh; display:flex; flex-direction:column; background:#1c1a18; border:1px solid #38342f; border-radius:14px; box-shadow:0 18px 60px rgba(0,0,0,0.6); overflow:hidden;' },
      h('div', { style: 'flex-shrink:0; display:flex; align-items:flex-start; gap:12px; padding:15px 17px; border-bottom:1px solid #2e2b27;' },
        h('div', { style: 'flex:1; min-width:0;' },
          h('div', { style: 'font-size:0.95rem; font-weight:650; color:#ece8e4;' }, 'Projection selection'),
          h('div', { style: 'font-size:0.73rem; color:#7c736a; font-family:ui-monospace,monospace; margin-top:3px; word-break:break-word;' }, !node ? '' : ((node.step || '') + ' · materialized ' + fmtTok(node.materialized_tokens) + ' / ' + fmtTok(node.substrate_tokens) + ' tokens' + (node._tps ? ' · ' + Math.round(node._tps) + ' t/s' : '')))),
        (empty || waiting) ? null : h('button', { onClick: (e) => copyText(substrateAllText(node), e.currentTarget, 'Copied', 'Copy all'), style: 'flex-shrink:0; font-size:0.74rem; color:#b8b2ac; background:#232120; border:1px solid #38342f; border-radius:7px; padding:5px 11px; cursor:pointer; font-family:inherit;' }, 'Copy all'),
        h('button', { onClick: () => setState({ substrateOpen: false }), style: closeBtnStyle() }, '×')),
      content);
    return h('div', { class: 'z-modal-ov', onClick: () => setState({ substrateOpen: false }), style: modalOvStyle(400) }, modal);
  }
  // The substrate panel as last built, and what it was built from. The page
  // re-renders on every status poll, job poll and stream update, and an
  // expanded turn is thousands of lines: rebuilt — and laid out again — each
  // time, it kept the main thread busy enough that scrolling it stalled. It is
  // rebuilt only when what it shows changes, and `render` leaves it in the
  // page, so its layout and its scroll are kept.
  let _substrate = { inputs: null, el: null, body: null };
  function substrateOverlay() {
    const inputs = [S.substrateNode, S.substrateExpanded, S.substrateGroupOpen, S.substrateContent,
      S.substrateTurnContent, S.substrateLoading, S.substrateError, S.substrateMsg, S.substrateUserMsg,
      S.substrateGlue, S.substrateTargetLayer, S.substrateFiles, S.effortLevel];
    const same = _substrate.inputs && inputs.every((v, i) => v === _substrate.inputs[i]);
    if (!same) {
      const el = buildSubstrate();
      _substrate = { inputs, el, body: substrateEl };
    }
    substrateEl = _substrate.body;
    return _substrate.el;
  }
