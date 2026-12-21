// The logs pane, the first paint, the global handlers and the boot.
//
// The logs pane, the startup and model-loading overlay polled from
// `GET /v1/status`, the page's global handlers, and the boot that seeds the
// conversations and starts the polls.

  'use strict';
  // ── logs pane ────────────────────────────────────────────────────────────
  // One log row — extracted so `addLog` can append a single row incrementally.
  function logRow(l) {
    const cc = logColors(l.level);
    return h('div', { style: 'display:grid; grid-template-columns:54px 42px 1fr; gap:0 0.4rem; padding:0.12rem 0.65rem; align-items:center; min-width:0;' },
      h('span', { style: 'color:#4a4540; white-space:nowrap; overflow:hidden; user-select:none; font-size:10px;' }, l.ts),
      h('span', { style: 'font-size:9px; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; white-space:nowrap; padding:0.15em 0.4em; border-radius:3px; text-align:center; color:' + cc[0] + '; background:' + cc[1] + ';' }, l.level),
      h('span', { style: 'min-width:0; word-break:break-word; white-space:pre-wrap;', html: '<span style="color:#56504a;">' + esc(l.target) + '</span><span style="color:#2a2724;"> › </span><span style="color:#c0bbb6;">' + esc(l.msg) + '</span>' }));
  }
  function buildLogs() {
    const listEl = h('div', { class: 'zscroll-log', ref: (el) => { logEl = el; }, style: "flex:1; min-height:0; overflow-y:auto; font-family:'Cascadia Code','Fira Code','JetBrains Mono',Consolas,monospace; font-size:11px; line-height:1.55; padding:0.3rem 0;" });
    logs.forEach((l) => listEl.appendChild(logRow(l)));
    return h('div', { class: 'z-logs', style: 'flex-shrink:0; width:' + S.logW + 'px; height:100%; display:flex; flex-direction:column; background:#0f0e0d; overflow:hidden;' },
      h('div', { style: 'flex-shrink:0; display:flex; align-items:center; justify-content:space-between; padding:0.9rem 0.75rem 0.75rem; border-bottom:1px solid #252220; background:#0f0e0d;' },
        h('span', { style: 'font-size:0.78rem; font-weight:650; color:#5a5450; letter-spacing:0.06em; text-transform:uppercase;' }, 'Logs'),
        h('div', { style: 'display:flex; align-items:center; gap:0.55rem;' },
          (function () {
            const st = (typeof window !== 'undefined' && window.__ZEND_LOG_WS__) || 'ok';
            const col = st === 'ok' ? '#34d399' : st === 'wait' ? '#d4a020' : '#e05555';
            const title = st === 'ok' ? 'connected' : st === 'wait' ? 'connecting…' : 'disconnected — reconnecting';
            return h('span', { title, style: 'width:7px; height:7px; border-radius:50%; background:' + col + '; box-shadow:0 0 5px ' + col + '66;' });
          })(),
          h('button', { onClick: () => { logs = []; renderLogsOnly(); }, style: 'font-size:0.68rem; color:#5a5652; background:none; border:1px solid #252220; border-radius:4px; padding:0.12rem 0.45rem; cursor:pointer; font-family:inherit;' }, 'Clear'),
          h('button', { onClick: () => setState({ logsOpen: false }), title: 'Hide logs', style: 'display:flex; align-items:center; gap:4px; font-size:0.68rem; color:#9a9490; background:none; border:1px solid #3a3530; border-radius:4px; padding:0.12rem 0.5rem; cursor:pointer; font-family:inherit;', html: '<svg viewBox="0 0 12 12" fill="none" style="width:9px;height:9px;"><path d="M4 2l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg><span>&nbsp;Hide</span>' }))),
      listEl);
  }
  function renderLogsOnly() {
    if (!S.logsOpen) return;
    const old = document.querySelector('.z-logs');
    if (!old || !old.parentNode) { render(); return; }
    if (logEl) logStick = nearBottom(logEl);
    old.parentNode.replaceChild(buildLogs(), old);  // buildLogs reassigns logEl via ref
    if (logStick) scrollLog();
  }

  // ── small shared bits ────────────────────────────────────────────────────
  function iconBtn(path, title, onClick, size) {
    const s = size || 27;
    return h('button', { title, onClick, style: 'width:' + s + 'px; height:' + s + 'px; border-radius:' + (s > 30 ? 8 : 6) + 'px; border:1px solid #334455; background:transparent; color:' + (s > 30 ? '#8ba0b6' : '#6a8098') + '; cursor:pointer; display:flex; align-items:center; justify-content:center; flex-shrink:0;', html: '<svg viewBox="0 0 14 14" fill="none" style="width:' + Math.round(s * 0.45) + 'px;height:' + Math.round(s * 0.45) + 'px;"><path d="' + path + '" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>' });
  }
  function closeBtnStyle() { return 'flex-shrink:0; width:28px; height:28px; display:flex; align-items:center; justify-content:center; font-size:15px; color:#7c736a; background:none; border:1px solid #38342f; border-radius:7px; cursor:pointer; padding:0;'; }
  // No backdrop blur: the chat behind a modal keeps streaming, and a blurred
  // backdrop is recomposited on every frame it changes, which made a long
  // modal's scroll stutter.
  function modalOvStyle(z) { return 'position:fixed; inset:0; z-index:' + z + '; background:rgba(0,0,0,0.7); display:flex; align-items:center; justify-content:center; padding:40px;'; }
  // Zen's mark: the same image the page's icon is.
  function zenLogo(sz) {
    return '<img src="/favicon.png" alt="Zen" width="' + sz + '" height="' + sz + '" style="flex-shrink:0;display:block;">';
  }
  function flash(btn, on, off) { if (btn) { btn.textContent = on; setTimeout(() => { btn.textContent = off; }, 1400); } }
  // Robust clipboard copy. navigator.clipboard.writeText rejects ASYNC (a bare
  // try/catch won't trap it and the button would lie "Copied"), so we await it
  // and fall back to a hidden-textarea execCommand. Flashes only on success.
  function copyText(text, btn, on, off) {
    const done = (ok) => { if (ok && btn) flash(btn, on || 'Copied', off || (btn.textContent || 'Copy')); };
    const fallback = () => {
      try {
        const ta = document.createElement('textarea');
        ta.value = text; ta.setAttribute('readonly', '');
        ta.style.position = 'fixed'; ta.style.top = '-1000px'; ta.style.opacity = '0';
        document.body.appendChild(ta); ta.select();
        const ok = document.execCommand('copy'); document.body.removeChild(ta);
        return ok;
      } catch (_) { return false; }
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => done(true), () => done(fallback()));
    } else {
      done(fallback());
    }
  }

  // zend's own line in the host's `/v1/status`: its state, its load, its
  // substrate maintenance and its ingest backlog. The host serves zend beside
  // other tenants, so the top level speaks for the process, not for zend.
  // zend's line in a status. A member whose cluster is short of quorum stays
  // `ready` — it is the one serving — and carries `quorum_wait`
  // (host::endpoints::quorum_wait): its routes that commit wait until another
  // member joins, so the page shows that wait as its loading card rather than
  // opening onto a chat whose every action hangs.
  function zendLine(st) {
    const line = (st && st.tenants && st.tenants.zend) || {};
    return (line.state === 'ready' && line.quorum_wait)
      ? Object.assign({}, line, { state: 'loading', loading: line.quorum_wait })
      : line;
  }

  // ── first paint, and the startup / model-loading overlay (GET /v1/status) ─
  // Before the daemon has answered, the page is arriving, not starting: a
  // quiet mark and "Getting ready…", faded in only if the wait outlasts a
  // moment. The startup card below is for a daemon that says it is loading.
  function buildSplash() {
    return h('div', { class: 'z-splash', role: 'status', 'aria-live': 'polite' },
      h('div', { class: 'z-splash-mark', html: zenLogo(40) }),
      h('div', {}, 'Getting ready…'));
  }
  // The boot poll has gone unanswered (`unanswered`): the gateway is down, or
  // the route to it is. The poll keeps retrying behind this card on its own
  // backoff, and the first answer takes it down — the gateway's reconnecting
  // page, in the page: the next attempt counts down on the bar
  // (`tickUnreachable`), and nothing asks the reader to nurse it.
  function buildUnreachable() {
    const u = S.unreachable;
    const card = h('div', { class: 'z-load-card', role: 'alert' },
      h('div', { class: 'z-load-eyebrow' }, 'Can’t reach Zen'),
      h('div', { class: 'z-load-row' },
        spinner(),
        h('span', { class: 'z-load-cur', 'data-retry-msg': '' }, retryMessage(u))),
      h('div', { class: 'z-load-track' },
        h('div', { class: 'z-load-bar', 'data-retry-bar': '', style: 'width:' + retryPercent(u) + '%' })),
      h('div', { class: 'z-load-detail', 'data-unreachable': '' }, unreachableDetail(u)));
    return h('div', { style: 'position:fixed; inset:0; background:#1c1917; display:flex; align-items:center; justify-content:center; z-index:500;' }, card);
  }
  // The session expired while the page was open (`zend:signed-out`, raised by
  // the live adapter on a 401): every call that needs it fails, so the page
  // says so and signs in again through the gateway, back to where it was,
  // rather than showing an empty sidebar and a chat that will not start.
  function buildSignedOut() {
    const back = location.pathname + location.search + location.hash;
    const card = h('div', { class: 'z-load-card', role: 'alert' },
      h('div', { class: 'z-load-eyebrow' }, 'Signed out'),
      h('div', { class: 'z-load-row' },
        h('span', { class: 'z-load-cur' }, 'Your sign-in has expired.')),
      h('div', { class: 'z-load-detail' },
        'Zen needs you signed in to read and start conversations. Sign in again to carry on where you were.'),
      h('a', {
        href: '/auth/login?next=' + encodeURIComponent(back),
        style: 'display:inline-block; margin-top:14px; padding:8px 16px; border-radius:8px; background:#d6a35c; color:#1c1917; font-weight:600; text-decoration:none;',
      }, 'Sign in again'));
    return h('div', { style: 'position:fixed; inset:0; background:#1c1917; display:flex; align-items:center; justify-content:center; z-index:500;' }, card);
  }
  window.addEventListener('zend:signed-out', () => {
    S.signedOut = true;
    render();
  });
  // The countdown to the poll's next attempt, as the gateway's page words it.
  function retryMessage(u) {
    const left = u && u.retryAt ? Math.ceil((u.retryAt - Date.now()) / 1000) : 0;
    return left > 0 ? 'Reconnecting in ' + left + 's…' : 'Reconnecting…';
  }
  // How far through the wait for the next attempt the poll is.
  function retryPercent(u) {
    if (!u || !u.retryAt || !u.retryMs) return 100;
    const done = 1 - (u.retryAt - Date.now()) / u.retryMs;
    return Math.round(Math.min(1, Math.max(0, done)) * 100);
  }
  // Moves the countdown along between attempts, in place: a redraw would
  // restart the card's spinner four times a second.
  function tickUnreachable() {
    if (!S.unreachable) return;
    const msg = document.querySelector('[data-retry-msg]');
    const bar = document.querySelector('[data-retry-bar]');
    if (msg) msg.textContent = retryMessage(S.unreachable);
    if (bar) bar.style.width = retryPercent(S.unreachable) + '%';
  }
  setInterval(tickUnreachable, 250);
  function unreachableDetail(u) {
    const mins = Math.floor((Date.now() - u.since) / 60000);
    return u.reason + (mins >= 1 ? ' Unanswered for ' + mins + ' min.' : '');
  }
  // A further miss updates the line in place: a full redraw would restart the
  // card's spinner and bar on every attempt.
  function patchUnreachable() {
    const el = document.querySelector('[data-unreachable]');
    if (el) el.textContent = unreachableDetail(S.unreachable);
    else render();
  }
  function buildLoadingScreen(boot) {
    const ld = zendLine(boot).loading || { label: 'Loading model', progress: 0, completed: [] };
    const pct = Math.round((ld.progress || 0) * 100);
    // Completed steps arrive by id (`self_check`) with their text beside them
    // (`completed_labels`, one for one), which is what the list prints.
    const labels = ld.completed_labels || [];
    const completed = (ld.completed || []).map((step, i) => h('li', {}, labels[i] || step));
    // The shared engine is built once every tenant of the process has arrived;
    // until then the list ends on whom this load is waiting for.
    for (const t of (ld.waiting_for || [])) completed.push(h('li', { class: 'z-load-wait' }, 'Waiting for ' + t));
    // Absolute readout beside the bar: "137 / 1,000 files · 14%". Only shown when
    // the step reports a discrete count (a unit + a known total); otherwise just
    // the percent, since a scaled-fraction counter has no meaningful "N / M".
    const done = ld.progressed || 0, total = ld.total || 0, unit = ld.unit || '';
    const countTxt = (unit && total > 0)
      ? (done.toLocaleString() + ' / ' + total.toLocaleString() + ' ' + unit + ' · ' + pct + '%')
      : (pct + '%');
    // A stopping process shows its drain on this same card (`current:
    // "draining"`, host::endpoints::status) — headed as what it is.
    const stopping = ld.current === 'draining';
    // A member short of quorum shows its wait on this card too (`current:
    // "quorum"`, host::endpoints::quorum_wait).
    const waiting = ld.current === 'quorum';
    const card = h('div', { class: 'z-load-card' },
      h('div', { class: 'z-load-eyebrow' },
        stopping ? 'Stopping' : waiting ? 'Waiting for the cluster' : 'Starting up'),
      h('div', { class: 'z-load-row' },
        spinner(),
        // Show the specific current action prominently (e.g. "Scanning
        // repository", "Reading code") — the phase-level detail when the step
        // reports one, falling back to the step label otherwise.
        h('span', { class: 'z-load-cur' }, ld.detail || ld.label || 'Loading model')),
      h('div', { class: 'z-load-track' }, h('div', { class: 'z-load-bar', style: 'width:' + pct + '%;' })),
      h('div', { style: 'margin-top:7px; font-size:0.72rem; color:#8a817a; font-family:ui-monospace,monospace; font-variant-numeric:tabular-nums;' }, countTxt),
      completed.length ? h('ul', { class: 'z-load-list' }, completed) : null,
      // Keep the step category as the sub-label once the action line shows the
      // phase, so the grouping ("Ingesting workspace") stays visible.
      h('div', { class: 'z-load-detail' }, ld.detail ? (ld.label || '') : ''));
    return h('div', { style: 'position:fixed; inset:0; background:#1c1917; display:flex; align-items:center; justify-content:center; z-index:500;' }, card);
  }

  // ── global handlers ──────────────────────────────────────────────────────
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (S.imageView) setState({ imageView: null });
    else if (S.themeMenuOpen) setState({ themeMenuOpen: false });
    else if (S.convMenuOpen) setState({ convMenuOpen: false });
    else if (S.topMenuOpen) setState({ topMenuOpen: false });
    else if (S.openMenu) setState({ openMenu: null });
    else if (S.fileView) setState({ fileView: null });
    else if (S.journalEntry) setState({ journalEntry: null });
    else if (S.substrateOpen) setState({ substrateOpen: false });
    else if (S.filesOpen) setState({ filesOpen: false });
    else if (S.journalOpen) setJournalOpen(false);
  });
  // Keep focus in the composer when clicking inert chrome, but NEVER
  // suppress the default on interactive controls or on selectable text —
  // `preventDefault` on mousedown cancels the browser's text selection, so
  // suppressing it everywhere made chat/file content impossible to select
  // and copy.
  document.addEventListener('mousedown', (e) => {
    const t = e.target;
    if (t && t.closest && t.closest('textarea, input, select, [contenteditable], button, a, label, [data-act], .z-selectable')) return;
    e.preventDefault();
  });
  document.addEventListener('click', (e) => {
    const retry = e.target.closest && e.target.closest('.zerr-act');
    if (retry) { retryTurn(S.activeId, retry.getAttribute('data-retry')); return; }
    // A job block opens and closes on its head; a wait window opens the
    // block of the job it shows.
    const jt = e.target.closest && (e.target.closest('[data-job-toggle]') || e.target.closest('[data-job-open]'));
    if (jt) {
      const h = jt.getAttribute('data-job-toggle') || jt.getAttribute('data-job-open');
      const j = S.jobs[h];
      if (j) {
        const open = jt.hasAttribute('data-job-open') ? true : !j.open;
        // Opened, it has not been read since: the next poll reads it.
        setJob(h, { open, fresh: open });
        render();
        pollJobs();
        if (jt.hasAttribute('data-job-open')) {
          const block = document.querySelector('.job-block[data-job="' + CSS.escape(h) + '"]');
          if (block) block.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        }
      }
      return;
    }
    // An approval is settled by this click alone — the person's own request —
    // and what the call answered is sent to the conversation as their next
    // message, so the model hears the outcome of what it asked for.
    const act = e.target.closest && e.target.closest('.approval-act');
    if (act) {
      const id = act.getAttribute('data-approval');
      const grant = act.getAttribute('data-grant') === '1';
      const mark = (v) => { S.approvals = Object.assign({}, S.approvals, { [id]: v }); render(); };
      mark({ pending: true, grant });
      API.settleApproval(id, grant).then((res) => {
        mark({ state: res.state, answer: res.answer || '' });
        send(grant
          ? 'Approved ' + id + ': `' + res.tool + '` ran, and answered:\n' + (res.answer || '')
          : 'Refused ' + id + ': do not run `' + res.tool + '`.');
      }).catch((err) => mark({ error: String(err && err.message || err) }));
      return;
    }
    const btn = e.target.closest && e.target.closest('.copy-btn');
    if (!btn) return;
    const cb = btn.closest('.code-block'); const code = cb && cb.querySelector('code');
    if (code) { try { navigator.clipboard.writeText(code.innerText); } catch (_) {} btn.textContent = 'Copied!'; setTimeout(() => { btn.textContent = 'Copy'; }, 1600); }
  });
  // A press in the chat holds the streaming patch (`liveUpdateStreaming`);
  // its release lets the patch catch up at once.
  document.addEventListener('pointerdown', (e) => {
    if (chatEl && chatEl.contains(e.target)) chatPointerDown = true;
  }, true);
  const chatPointerUp = () => {
    if (!chatPointerDown) return;
    chatPointerDown = false;
    const c = activeConv();
    if (c && c.history.some((m) => m.streaming)) scheduleLiveUpdate(S.activeId);
  };
  document.addEventListener('pointerup', chatPointerUp, true);
  document.addEventListener('pointercancel', chatPointerUp, true);
  document.addEventListener('toggle', (e) => {
    const det = e.target;
    if (det && det.classList && det.classList.contains('think-block')) {
      const turn = det.closest('[data-msg]');
      if (turn) { const key = blockKey(det, S.activeId, turn.getAttribute('data-msg')); S.thinkOpen = Object.assign({}, S.thinkOpen, { [key]: det.open }); }
    }
    // The same for a tool card, which had no such record and so lost its open
    // state to every rebuild — including the streaming patch that runs while
    // the reader is looking at it. A sub-agent's card is keyed under its task.
    if (det && det.classList && det.classList.contains('tool-call-card')) {
      const turn = det.closest('[data-msg]');
      if (turn) {
        const key = blockKey(det, S.activeId, turn.getAttribute('data-msg'));
        S.toolOpen = Object.assign({}, S.toolOpen, { [key]: det.open });
      }
    }
    // No reposition needed: the bar gutter is align-self:stretch, so when a
    // think block expands/collapses the bars re-flow by CSS % automatically.
  }, true);
  // The on-screen keyboard. iOS Safari keeps the layout viewport — and dvh — at
  // full height when the keyboard opens and pans the visible area down to the
  // focused composer, which scrolls the top of the app (the rail with the
  // conversation list, the header) off-screen. The shell follows the visual
  // viewport instead: its top tracks the visible area and its height is what the
  // keyboard leaves. Android resizes the layout viewport itself
  // (`interactive-widget=resizes-content`), so there the figures agree. Under a
  // pinch-zoom the visual viewport is the zoomed region, not a keyboard, so the
  // shell keeps its full size.
  function fitVisualViewport() {
    const vv = window.visualViewport;
    if (!vv) return;
    const root = document.documentElement.style;
    if (Math.abs((vv.scale || 1) - 1) > 0.01) {
      root.removeProperty('--zvh');
      root.removeProperty('--zvt');
      return;
    }
    root.setProperty('--zvh', vv.height + 'px');
    root.setProperty('--zvt', vv.offsetTop + 'px');
    // iOS also scrolls the document to reveal the input, overflow:hidden or not.
    if (window.scrollY !== 0) window.scrollTo(0, 0);
  }
  if (window.visualViewport) {
    window.visualViewport.addEventListener('resize', fitVisualViewport);
    window.visualViewport.addEventListener('scroll', fitVisualViewport);
    fitVisualViewport();
  }
  window.addEventListener('resize', () => {
    const narrow = window.innerWidth < NARROW_W;
    const wide = window.innerWidth >= WIDE_W;
    if (narrow !== S.narrow || wide !== S.wide) setState({ narrow, wide });
  });

  // ── boot ─────────────────────────────────────────────────────────────────
  // Poll GET /v1/status until the daemon is ready (showing the loading overlay
  // while the model loads), then do the async-tolerant initial load: the mock
  // seeds synchronously, the live adapter fetches GET /v1/conversations. Either
  // way we pick an active conversation (prefer hydrated, else first) + hydrate.
  //
  // The log stream (`/ws/logs`) is any signed-in caller's, so the boot screen's
  // log panel opens it only once one is known — see `loadAccess` — rather than
  // retrying a refused socket for the life of the page.

  // `prefetched` is a list request already in flight (the first load asks for
  // it alongside the status); without one, or if it failed, ask now.
  function initConversations(prefetched) {
    const listed = prefetched
      ? prefetched.then((list) => list || API.seedConversations(now))
      : Promise.resolve(API.seedConversations(now));
    listed.then((list) => {
      S.conversations = list || [];
      const hashId = readHashConv();
      // Restore ONLY the conversation the user actually had open (carried in the
      // URL hash) — never auto-select one otherwise. A reload with nothing open,
      // or with everything archived, lands on the new-conversation home page
      // instead of jumping into some chat. The hash still has to point at a
      // *visible* conversation (respects the "show archived" toggle), which is also
      // how a daemon-rebuild auto-reload returns you to the chat you were in.
      const visible = (c) => !!c && (S.showArchived || !c.archived);
      const hashConv = hashId && S.conversations.find((c) => String(c.id) === String(hashId) && visible(c));
      S.activeId = hashConv ? hashConv.id : null;
      if (S.activeId) {
        const a = S.conversations.find((c) => c.id === S.activeId);
        S.loaded[S.activeId] = !!(a && a.history && a.history.length);
        // A restored conversation carries its own dials into the composer, the
        // same as one opened by hand. When the seed arrived with its history
        // there is no hydrate to do it, and the seed is also the only place the
        // dials can come from; when there is a hydrate, it adopts them once the
        // daemon has said what they are.
        if (a) adoptDials(a.dials);
      }
      // Before the first render, so a restored conversation shows loading.
      if (S.activeId && !S.loaded[S.activeId]) hydrateIfNeeded(S.activeId);
      // A restored conversation's journal, so the dock counts its entries and
      // opens on them if it was left open.
      if (S.activeId) loadJournal();
      render();
      focusPrompt();
      window.__ZEND_READY__ = true;
    }).catch((e) => {
      if (window.console) console.error('seedConversations failed', e);
      render();
      window.__ZEND_READY__ = true;
    });
  }

  // The tool catalog's argument schemas, fetched once the daemon is ready (it
  // answers 503 while loading). Cards render with just the passed arguments
  // until these land.
  function loadToolSchemas() {
    Promise.resolve(API.getToolSchemas()).then((s) => {
      S.toolSchemas = s || {};
      S.toolSchemaGen++;
      render();
    }).catch(() => {});
  }

  // What this caller may do (GET /v1/me): which tools modes the dial offers and
  // where it starts, and whether the log stream is theirs to read. `/v1/me`
  // needs no loaded model, so this runs at boot. The held tools level is left
  // as asked; the redraw shows it clamped to the role.
  const ADMIN_ROLES = { admin: 1, creator: 1 };
  function loadAccess() {
    Promise.resolve(API.getMe()).then((me) => {
      if (me && me.role !== 'unauthenticated' && !logUnsub) {
        logUnsub = API.subscribeLogs((line) => addLog(line));
      }
      if (me && ADMIN_ROLES[me.role] && !ACCESS.admin) {
        ACCESS.admin = true;
        render();
      }
      if (!me || !Array.isArray(me.tool_modes)) return;
      ACCESS.modes = me.tool_modes;
      ACCESS.dflt = me.default_tools || 'restricted';
      render();
    }).catch(() => {});
  }
  loadAccess();

  // Boot/reload state. `reloadPolling` is true while pollStatus owns the screen
  // (initial load OR a detected daemon reload), so periodicSync stays out of the
  // way. `lastStartedAt` tracks the daemon's start stamp to detect restarts.
  // `resumeDirty` is set when a real answer said zend was not ready, so coming
  // back reloads the conversations even if the process start did not change.
  // A fetch that merely failed does not: the chat is still the one on screen.
  let lastStartedAt = null;
  let reloadPolling = false;
  let resumeDirty = false;
  let statusMisses = 0;
  let statusGen = 0;
  let statusAbort = null;
  let syncTimer = null;
  // The boot poll's own retry, and how many boot polls in a row went
  // unanswered (`unanswered`). One timer, so a tab coming back replaces the
  // pending retry rather than adding a second chain.
  let bootTimer = null;
  let bootFailures = 0;
  // The sidebar's own refresh floor: `refreshConversationList` stays on a
  // 5s cadence even when the status poll itself speeds up for the ingest
  // bar below — the conversation list hasn't started changing any faster
  // just because files are being indexed.
  let lastListSync = 0;
  const LOADING_BOOT = (label) => ({ state: 'loading', tenants: { zend: { state: 'loading', loading: { label, progress: 0, completed: [] } } } });
  // Status-poll cadence: 5s at rest; 1s while a background ingestion backlog
  // is draining, so the bar under the chat climbs continuously instead of in
  // five-second steps — the cadence `pollStatus` already uses on this same
  // endpoint during boot.
  const SYNC_IDLE_MS = 5000, SYNC_BUSY_MS = 1000;
  const isAbort = (e) => !!(e && e.name === 'AbortError');
  // One status fetch at a time. Hiding the page aborts the one in flight:
  // the browser would fail it on the way back, and that failure is not zend
  // going away.
  function trackStatus() {
    if (statusAbort) statusAbort.abort();
    statusAbort = new AbortController();
    return statusAbort.signal;
  }

  // `prefetchedList`: see `initConversations`. Only the first poll has one — a
  // list fetched while the daemon was still loading would be empty.
  function pollStatus(prefetchedList) {
    clearTimeout(bootTimer);
    if (document.hidden) return;
    const gen = ++statusGen;
    const signal = trackStatus();
    Promise.resolve(API.getStatus(signal)).then((st) => {
      if (gen !== statusGen) return;
      checkBuild(st);   // capture the build id on first sighting
      if (st && st.started_at_ms) answered();
      if (zendLine(st).state === 'ready') {
        statusMisses = 0;
        const first = lastStartedAt == null;
        const restarted = !first && st.started_at_ms && st.started_at_ms !== lastStartedAt;
        if (st.started_at_ms != null) lastStartedAt = st.started_at_ms;
        reloadPolling = false;
        S.boot = null;
        // A backlog is most likely right after startup: take it from the
        // poll that unlocked the chat, so the bar is there on the first real
        // paint instead of up to a cadence later.
        S.ingestBacklog = zendLine(st).ingest_backlog || null;
        S.experience = zendLine(st).experience || null;
        S.readingCascade = zendLine(st).reading_cascade || null;
        // The chat is already on screen and this is the same process: put it
        // back. Re-fetching every conversation here is the freeze after a
        // status blip.
        if (first || restarted || resumeDirty) {
          if (!first) S.loaded = {};
          resumeDirty = false;
          initConversations(prefetchedList);
          loadToolSchemas();
        } else {
          render();
        }
      } else if (st && st.started_at_ms) {
        resumeDirty = true;
        S.boot = st;
        render();
        bootTimer = setTimeout(pollStatus, 1000);
      } else {
        unanswered(null, null);
      }
    }).catch((e) => {
      if (gen !== statusGen || isAbort(e)) return;
      unanswered(e && e.name, e && e.message);
    });
  }
  // A boot poll nobody answered. The splash, or the load card already
  // showing, stays up through the first few (`bootRetry`) — a missed fetch
  // does not replace it with "Reconnecting". Past those, the page says it
  // cannot reach the server instead of waiting on an answer that a gateway
  // which is down will never send.
  function unanswered(name, message) {
    bootFailures++;
    const next = bootRetry(bootFailures);
    if (next.unreachable) {
      const reason = unreachableReason(name, message);
      const first = !S.unreachable;
      S.unreachable = {
        reason,
        since: (S.unreachable && S.unreachable.since) || Date.now(),
        // The attempt the card counts down to (`tickUnreachable`).
        retryAt: Date.now() + next.delay,
        retryMs: next.delay,
      };
      if (first) render();
      else patchUnreachable();
    }
    bootTimer = setTimeout(pollStatus, next.delay);
  }
  // A daemon answered: whatever the boot poll goes on to draw, it is not the
  // unreachable card.
  function answered() {
    bootFailures = 0;
    S.unreachable = null;
  }

  // Server-authoritative sidebar sync (live only): pick up the titler's label,
  // archive changes from elsewhere, new/removed conversations. The mock has no
  // server to sync against, so this is a no-op there.
  function refreshConversationList() {
    if (window.ZEND_BACKEND_ACTIVE !== 'live') return;
    Promise.resolve(API.seedConversations(now)).then((list) => {
      if (!Array.isArray(list)) return;
      // Entries the server no longer knows are dropped — but never the
      // in-flight stream or a fresh local draft the user is still composing.
      const merged = window.ZendConversationMerge.mergeConversations(S.conversations, list, S.activeId);
      S.conversations = merged.convs;
      for (const id of merged.dropped) delete S.loaded[id];
      if (merged.mutated) render();
    }).catch(() => {});
  }

  // Continuous status poll after ready: detect daemon restarts / model reloads
  // and keep the sidebar in sync. A poll that does not get an answer is not
  // a reload — see `decideStatus`.
  function periodicSync() {
    if (reloadPolling || document.hidden) return;
    const gen = ++statusGen;
    const signal = trackStatus();
    return Promise.resolve(API.getStatus(signal)).then((st) => {
      if (gen !== statusGen || document.hidden) return;
      if (checkBuild(st)) return;   // build changed -> reloading
      const decision = decideStatus({
        hidden: false,
        aborted: false,
        misses: statusMisses,
        zendState: zendLine(st).state || '',
        startedAt: Number(st.started_at_ms) || 0,
        lastStartedAt,
      });
      if (decision === 'miss') { statusMisses++; return; }
      if (decision === 'reconnect') {
        statusMisses = 0;
        reloadPolling = true;
        S.boot = LOADING_BOOT('Reconnecting');
        render();
        pollStatus();
        return;
      }
      if (decision === 'reload') {
        // Daemon is mid-reload (restart / model reload). Drop back to the
        // loading overlay and hand off to pollStatus until it's ready again.
        statusMisses = 0;
        resumeDirty = true;
        reloadPolling = true;
        S.boot = st || LOADING_BOOT('Reloading model');
        S.loaded = {};
        render();
        pollStatus();
        return;
      }
      if (decision === 'restart') {
        statusMisses = 0;
        lastStartedAt = st.started_at_ms;
        S.loaded = {};
        initConversations();   // daemon restarted — reload from scratch
        return;
      }
      statusMisses = 0;
      if (st.started_at_ms != null) lastStartedAt = st.started_at_ms;
      // Segmented redo-log maintenance indicator (sidebar footer).
      const m = zendLine(st).maintenance || null;
      const prevM = JSON.stringify(S.maintenance || null);
      if (JSON.stringify(m) !== prevM) S.maintenance = m;
      // The background-ingestion bar under the chat, from the same poll.
      // Presence changes the layout (the chat gives up the strip's height),
      // so appearing or clearing needs the full rebuild; a counter tick does
      // not.
      S.ingestBacklog = zendLine(st).ingest_backlog || null;
      // The calibration runs, which go once the ingest has drained, have a
      // bar of their own in its place (`experienceView`).
      S.experience = zendLine(st).experience || null;
      // The reading calibration's pass, behind the questions' calibration
      // (`readingCascadeView`).
      S.readingCascade = zendLine(st).reading_cascade || null;
      // The sidebar keeps its own 5s cadence even when the status poll runs
      // at 1s for the backlog bar: it is a second endpoint per tick, and
      // the conversation list has not started changing any faster.
      if (Date.now() - lastListSync >= SYNC_IDLE_MS) { lastListSync = Date.now(); refreshConversationList(); }
      // `patchIngestBar` rebuilds when a strip appears, clears or changes kind.
      if (JSON.stringify(m) !== prevM) render();
      else patchIngestBar();
    }).catch((e) => {
      if (gen !== statusGen || document.hidden || isAbort(e)) return;
      const decision = decideStatus({
        hidden: false,
        aborted: false,
        misses: statusMisses,
        zendState: '',
        startedAt: 0,
        lastStartedAt,
      });
      if (decision === 'miss') { statusMisses++; return; }
      statusMisses = 0;
      reloadPolling = true;
      S.boot = LOADING_BOOT('Reconnecting');
      render();
      pollStatus();
    });
  }

  render();      // the first paint: the quiet "Getting ready" splash
  reloadPolling = true;   // the initial poll owns the screen until the daemon is ready
  // Ask for the status and the conversation list together. On the usual load
  // the daemon is already up, so the list is in hand the moment the status
  // says so: one round trip to the first real paint, not two in a row.
  const firstList = Promise.resolve(API.seedConversations(now)).catch(() => null);
  pollStatus(firstList);
  // One status poll in flight at a time: the next tick is scheduled when the
  // last settles, so a slow daemon can never stack requests, and the wait is
  // chosen fresh each time from `S.ingestBacklog` as THAT tick left it — a
  // backlog that appears speeds the next tick up immediately rather than a
  // cadence later. The one exception is the very first call: `pollStatus`'s
  // own result (which is what actually sets `S.ingestBacklog` for the first
  // time) hasn't landed yet at this synchronous point, so guessing from it
  // here would default to the slow cadence even when a backlog already
  // exists. Forcing the first tick to the busy cadence costs one redundant
  // early poll at rest, and correctly picks up a real backlog within 1s
  // instead of stalling on it for up to `SYNC_IDLE_MS`.
  // While the page is hidden the chain stops. A background tab's timers are
  // held for seconds to minutes and its fetches fail on the way back; polling
  // through that is what painted the loading card over a live chat.
  function scheduleSync(delay) {
    clearTimeout(syncTimer);
    if (document.hidden) return;
    const wait = delay != null ? delay : (S.ingestBacklog ? SYNC_BUSY_MS : SYNC_IDLE_MS);
    syncTimer = setTimeout(() => { Promise.resolve(periodicSync()).then(scheduleSync, scheduleSync); }, wait);
  }
  function onPageHidden() {
    clearTimeout(syncTimer);
    statusGen++;
    if (statusAbort) statusAbort.abort();
    // Nobody is looking at the jobs either.
    clearTimeout(jobPoll);
    jobPoll = null;
  }
  function onPageShown() {
    statusMisses = 0;
    if (reloadPolling) pollStatus();
    scheduleSync(0);
    pollJobs();
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) onPageHidden();
    else onPageShown();
  });
  // `pageshow` also fires on the first load. Only a back-forward cache
  // restore is a return to a page whose timers were discarded.
  window.addEventListener('pageshow', (ev) => { if (ev.persisted && !document.hidden) onPageShown(); });
  scheduleSync(SYNC_BUSY_MS);
