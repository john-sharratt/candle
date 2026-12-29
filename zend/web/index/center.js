// The conversation column, the ingest bar and the composer.
//
// The center column that draws the open conversation, the ingest backlog
// bar above it, and the composer below it.

  'use strict';
  // Segmented redo-log maintenance indicator for the sidebar footer (§11): the
  // segment count, plus a live pulse + the op label for a few seconds after a
  // drop/compact/combine. `null` (skipped by `h`) until the daemon reports it.
  function maintenanceIndicator() {
    const m = S.maintenance;
    if (!m) return null;
    const running = !!m.running;
    // "Recently completed" highlight for a few seconds after an op — but not
    // while another is running (the spinner takes precedence).
    const recent = !running && m.last_op_unix && (Date.now() / 1000 - m.last_op_unix) < 8;
    const active = running || recent;
    const segs = m.segments + ' segment' + (m.segments === 1 ? '' : 's');
    // While running, the spinner conveys the activity; once done, the label
    // carries the past-tense op name next to a ✓.
    const label = running ? segs : segs + (recent && m.last_op ? ' · ' + m.last_op : '');
    // Icon: a real spinning ⟳ during the op, ✓ just after, ▦ idle.
    const icon = running
      ? h('span', { style: 'display:inline-block; animation: zspin .8s linear infinite;' }, '⟳')
      : h('span', {}, recent ? '✓' : '▦');
    return h('div', {
      title: running
        ? 'Redo-log maintenance running…'
        : (m.last_op ? ('Last maintenance: ' + m.last_op) : 'Redo-log maintenance idle'),
      style: 'display:flex; align-items:center; gap:0.4rem; font-size:0.7rem; margin-top:0.5rem; user-select:none; color:' + (active ? ACCENT : '#5a7088') + ';',
    },
      icon,
      h('span', { style: 'overflow:hidden; text-overflow:ellipsis; white-space:nowrap;' }, label));
  }
  function buildSidebarRail() {
    const convs = visibleConvs();
    return h('div', { class: 'z-rail', style: 'width:56px; flex-shrink:0; height:100%; display:flex; flex-direction:column; align-items:center; gap:7px; padding:0.7rem 0; background:#1e2a3a; color:#c0ccd8; border-right:1px solid #2a3848;' },
      iconBtn('M2 4h12M2 8h12M2 12h12', 'Expand sidebar', () => setState(S.narrow ? { sidebarDrawer: true } : { sidebarCollapsed: false }), 34),
      iconBtn('M7 2v10M2 7h10', 'New conversation', newConv, 34),
      h('div', { style: 'width:24px; height:1px; background:#2a3848; flex-shrink:0; margin:1px 0 2px;' }),
      h('div', { class: 'zscroll-blue', style: 'flex:1; min-height:0; width:100%; overflow-y:auto; display:flex; flex-direction:column; align-items:center; gap:6px;' },
        convs.map((c) => {
          const active = c.id === S.activeId;
          return h('button', { title: c.title, onClick: () => selectConv(c.id), style: 'flex-shrink:0; width:36px; height:36px; border-radius:9px; border:1.5px solid ' + (active ? ACCENT : '#2a3848') + '; background:' + (active ? '#2c3d52' : '#223141') + '; color:' + (active ? '#e6edf4' : '#8ba0b6') + '; font:inherit; font-size:0.86rem; font-weight:650; cursor:pointer; display:flex; align-items:center; justify-content:center;' },
            ((c.title || '?').trim().charAt(0) || '#').toUpperCase());
        })));
  }
  function buildResizer(which) {
    const isL = which === 'l';
    const w = S.dragging === which ? 2 : 1;
    const col = S.dragging === which ? (isL ? '#4a7aaa' : ACCENT) : (isL ? '#2a3848' : '#3a3530');
    return h('div', { class: isL ? 'z-rsz-l' : 'z-rsz-r', onMouseDown: (e) => startResize(which, e), style: 'flex-shrink:0; width:5px; height:100%; cursor:col-resize; position:relative; background:transparent; z-index:20;' },
      h('div', { style: 'position:absolute; left:2px; top:0; bottom:0; width:' + w + 'px; background:' + col + ';' }));
  }

  // ── center column ────────────────────────────────────────────────────────
  function buildCenter() {
    const conv = activeConv();
    // Show the conversation view (not the home/empty state) as soon as the
    // conversation has any content OR is the target of an in-progress upload.
    // This also gates file drag-and-drop (`canDropFiles`): uploads are only
    // accepted once the chat view is showing, never on the home/greeting screen.
    const uploadingHere = !!(conv && S.upload && S.upload.convId === conv.id);
    // Opened but not fetched yet (or the fetch failed): the conversation's own
    // pane — its title, and a loading state or a retry — never the home page
    // its still-empty history would otherwise draw.
    const pending = !!(conv && conv.history.length === 0 && (S.hydrating[conv.id] || S.loadError[conv.id]));
    const isEmpty = !conv
      || (!pending && conv.history.length === 0 && !(conv.files && conv.files.length) && !uploadingHere);
    const body = pending ? (S.loadError[conv.id] ? buildConvLoadError(conv) : buildConvLoading())
      : isEmpty ? buildEmptyState() : buildChat(conv);
    const inner = h('div', { style: 'flex:1; min-width:0; display:flex; flex-direction:column; overflow:hidden; position:relative;' },
      isEmpty ? null : buildConvHeader(conv), body);

    const dropZone = h('div', {
      class: 'z-dropzone',
      onDragEnter: onChatDragEnter, onDragOver: onChatDragOver, onDragLeave: onChatDragLeave, onDrop: onChatDrop,
      style: 'flex:1; min-height:0; display:flex; position:relative;',
    });
    if (S.themeMenuOpen) dropZone.appendChild(h('div', { onClick: () => setState({ themeMenuOpen: false }), style: 'position:absolute; inset:0; z-index:31;' }));
    dropZone.appendChild(buildAppearance());
    dropZone.appendChild(inner);
    dropZone.appendChild(buildTopRight());
    if (S.filesOpen) dropZone.appendChild(buildFilesPane());
    // The journal docks on a conversation that is showing, never on the home
    // page or a conversation still loading.
    if (!isEmpty && !pending) dropZone.appendChild(buildJournalDock());
    if (S.dragActive) dropZone.appendChild(buildDragOverlay());

    return h('div', { class: 'z-center', style: 'flex:1; min-width:0; display:flex; flex-direction:column; overflow:hidden; background:#1c1917;' },
      dropZone, buildIngestBar(), buildComposer());
  }

  // The open conversation's header: its title, which is also the button for
  // the conversation's own actions. On a desktop those sit on the sidebar row
  // too; on a phone the sidebar is folded away, so this is where they are.
  function buildConvHeader(conv) {
    const open = S.convMenuOpen;
    const btn = h('button', { class: 'z-convtitle' + (open ? ' open' : ''), title: conv.title, 'aria-haspopup': 'menu', 'aria-expanded': open ? 'true' : 'false', onClick: () => setState({ convMenuOpen: !open }) },
      conv.archived ? h('span', { class: 'z-convbadge' }, 'Archived') : null,
      h('span', { class: 't' }, conv.title || 'Conversation'),
      h('span', { style: 'display:flex; color:#8a8074;', html: ICON.chevron }));
    const wrap = h('div', { style: 'position:relative; display:flex; min-width:0; max-width:100%;' }, btn);
    if (open) {
      wrap.appendChild(h('div', { onClick: () => setState({ convMenuOpen: false }), style: 'position:fixed; inset:0; z-index:39;' }));
      wrap.appendChild(buildConvMenu(conv));
    }
    return h('div', { class: 'z-convhead' }, wrap);
  }
  function buildConvMenu(conv) {
    const item = conv.archived
      ? h('div', { class: 'z-convmenu-note' }, 'Archived — a read-only record. It can’t be reopened or continued.')
      : h('button', { class: 'z-convmenu-item danger', role: 'menuitem', onClick: () => { S.convMenuOpen = false; archiveConv(conv.id); } },
          h('span', { style: 'display:flex;', html: ICON.archive }), 'Archive conversation');
    return h('div', { class: 'z-convmenu', role: 'menu' }, h('div', { class: 'z-convmenu-label' }, 'This conversation'), item);
  }
  // A conversation opened but not fetched yet: its title is already in the
  // header, and this holds the pane until the history lands.
  function buildConvLoading() {
    return h('div', { class: 'z-convload', role: 'status', 'aria-live': 'polite' },
      spinner(), 'Loading conversation…');
  }
  // A spinner already part-way round, by the clock: a negative delay puts the
  // turn where the one it replaces had got to, so a redraw continues the
  // motion rather than starting it over.
  function spinner() {
    return h('div', { class: 'z-spin', style: '--zspin:-' + (Math.round(_now()) % 900) + 'ms;' });
  }
  function buildConvLoadError(conv) {
    return h('div', { class: 'z-convload', role: 'alert' },
      h('div', { style: 'color:#e0b0a6; font-weight:600;' }, 'This conversation didn’t load.'),
      h('div', { style: 'max-width:28rem; font-size:0.78rem; color:#7c736a; word-break:break-word;' }, S.loadError[conv.id]),
      h('button', { onClick: () => retryLoad(conv.id), style: 'height:32px; padding:0 0.9rem; border-radius:8px; border:none; background:' + ACCENT + '; color:#fff; font:inherit; font-size:0.8rem; font-weight:600; cursor:pointer;' }, 'Try again'));
  }

  function buildAppearance() {
    const meta = { dark: ['Dark', '#1c1917'], light: ['Light', '#efe6d6'], vivid: ['Vivid', ACCENT] };
    const wrap = h('div', { style: 'position:absolute; top:12px; left:12px; z-index:32;' },
      h('button', { onClick: () => setState({ themeMenuOpen: !S.themeMenuOpen }), title: 'Appearance', style: 'display:flex; align-items:center; gap:7px; height:30px; padding:0 0.55rem 0 0.5rem; border-radius:8px; border:1px solid #50493f; background:#2e2a26; color:#cfc8c0; cursor:pointer; font:inherit; font-size:0.74rem; font-weight:600; box-shadow:0 8px 20px rgba(0,0,0,0.5);' },
        h('span', { style: 'width:13px; height:13px; border-radius:50%; background:' + meta[S.theme][1] + '; border:1px solid rgba(255,255,255,0.18);' }),
        meta[S.theme][0],
        h('span', { html: '<svg viewBox="0 0 10 10" fill="none" style="width:8px;height:8px;color:#8a8074;"><path d="M2 3.5l3 3 3-3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>' })));
    if (S.themeMenuOpen) {
      wrap.appendChild(h('div', { style: 'position:absolute; top:calc(100% + 6px); left:0; min-width:144px; background:#26231f; border:1px solid #4a443e; border-radius:9px; box-shadow:0 10px 28px rgba(0,0,0,0.55); padding:4px;' },
        ['light', 'dark', 'vivid'].map((k) => h('button', {
          onClick: () => { try { localStorage.setItem('zend.theme', k); } catch (_) {} setState({ theme: k, themeMenuOpen: false }); },
          style: 'display:flex; align-items:center; gap:9px; width:100%; padding:7px 9px; border:none; background:' + (S.theme === k ? 'rgba(201,138,62,0.16)' : 'transparent') + '; color:' + (S.theme === k ? ACCENT : '#cfc8c0') + '; border-radius:6px; cursor:pointer; font:inherit; font-size:0.78rem; text-align:left;' },
          h('span', { style: 'width:12px; height:12px; border-radius:50%; background:' + meta[k][1] + '; border:1px solid rgba(255,255,255,0.2);' }), meta[k][0]))));
    }
    return wrap;
  }

  function buildEmptyState() {
    const hr = new Date().getHours();
    const greeting = 'Good ' + (hr < 12 ? 'Morning' : hr < 17 ? 'Afternoon' : 'Evening') + '.';
    const cards = [
      { title: 'Explore codebase', sub: 'Architecture overview and key components', prompt: 'Give me a tour of the codebase — main crates, key files, and how everything connects.' },
      { title: 'Find weak spots', sub: 'Fragile code, edge cases, tech debt', prompt: 'What are the most fragile or risky areas in the current implementation?' },
      { title: 'Review changes', sub: 'Critique the latest work on this branch', prompt: 'Review the most recent commits and flag anything that looks incomplete or risky.' },
      { title: "What's next", sub: 'Highest-leverage next steps', prompt: 'What should I work on next for the most meaningful progress on this project?' },
    ];
    // Files can only be uploaded into an open conversation (drag-and-drop into the
    // chat), so priming a fresh conversation is the entry point for a read-these-
    // files session: this card opens one, and the user then drags the files in.
    const fileCard = {
      title: 'Read some files',
      sub: 'Start a session, then drag files into the chat to have them read',
      prompt: "I'm about to share some files for you to read and get familiar with. Let me know when you're ready and I'll upload them.",
    };
    const fileIcon = '<svg viewBox="0 0 24 24" fill="none" style="width:20px;height:20px;flex-shrink:0;color:#c9a25a;"><path d="M14 3v5h5M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5z" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    return h('div', { style: 'flex:1; min-height:0; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:2.25rem; padding:0 2.5rem 3rem;' },
      h('div', { style: 'display:flex; flex-direction:column; align-items:center; gap:1.25rem;' },
        h('div', { html: zenLogo(52) }),
        h('h1', { style: 'font-size:1.9rem; font-weight:600; letter-spacing:-0.4px; text-align:center; color:#ece8e4;' }, greeting)),
      h('div', { style: 'display:grid; grid-template-columns:1fr 1fr; gap:0.5rem; width:100%; max-width:500px;' },
        cards.map((card) => h('button', { onClick: () => send(card.prompt), style: 'display:flex; flex-direction:column; gap:0.3rem; background:#26231f; border:1px solid #252220; border-radius:10px; padding:0.9rem 1rem; cursor:pointer; text-align:left;' },
          h('span', { style: 'font-size:0.84rem; font-weight:600; color:#ece8e4;' }, card.title),
          h('span', { style: 'font-size:0.76rem; color:#9a9490; line-height:1.4;' }, card.sub))),
        h('button', { onClick: () => send(fileCard.prompt), style: 'grid-column:1 / -1; display:flex; flex-direction:row; align-items:center; gap:0.7rem; background:#26231f; border:1px solid #252220; border-radius:10px; padding:0.9rem 1rem; cursor:pointer; text-align:left;' },
          h('span', { style: 'display:flex; align-items:center;', html: fileIcon }),
          h('span', { style: 'display:flex; flex-direction:column; gap:0.3rem;' },
            h('span', { style: 'font-size:0.84rem; font-weight:600; color:#ece8e4;' }, fileCard.title),
            h('span', { style: 'font-size:0.76rem; color:#9a9490; line-height:1.4;' }, fileCard.sub)))));
  }

  function buildChat(conv) {
    // Non-narrow: the projection-bar gutter is an inline flex sibling of each
    // message (not an absolute overlay), so the scroller only needs a small
    // left pad; the gutter itself supplies the rest of the left offset.
    const leftPad = S.narrow ? '2rem' : '1.5rem';
    // When wide, keep content left of the top-right Logs/Files pills (~112px).
    const rightPad = S.wide ? '8rem' : '2rem';
    const scroller = h('div', { class: 'zscroll zscroll-wide z-chatscroll', ref: (el) => { chatEl = el; }, style: 'display:flex; flex-direction:column; flex:1; min-height:0; overflow-y:auto; padding:2rem ' + rightPad + ' 0.5rem ' + leftPad + '; position:relative;' });
    // Pair each tool result with the call it answers: a user turn that is a bare
    // <tool_response> is the OUTPUT of the most recent assistant turn's tool
    // call, not a chat bubble of its own — fold it into that call's card (in
    // call order) and hide the raw bubble.
    // A round of several calls answers with one `<tool_response>` block per
    // call, in call order: each block pairs with its own card, along with its
    // length in tokens (`tool_tokens`, one per block).
    const toolOut = {};
    const toolTok = {};
    const skipMsg = {};
    conv.history.forEach((m, i) => {
      // Parsed once per message, so a render pairs the same block strings and
      // the cards' memo compares them by identity.
      const blocks = responsesOf(m);
      if (blocks) {
        for (let j = i - 1; j >= 0; j--) {
          if (conv.history[j].role === 'assistant') {
            (toolOut[j] = toolOut[j] || []).push(...blocks);
            (toolTok[j] = toolTok[j] || []).push(...blocks.map((_, k) => (m.tool_tokens || [])[k]));
            break;
          }
        }
        skipMsg[i] = true;
      }
    });
    conv.history.forEach((m, idx) => {
      if (skipMsg[idx]) return;
      if (m.role === 'upload') {
        if (m.files && m.files.length) scroller.appendChild(buildUploadTiles(m.files));
        return;
      }
      if (m.role === 'user') {
        const parts = userParts(m);
        scroller.appendChild(h('div', { class: 'z-turn z-selectable', style: 'display:flex; flex-direction:row-reverse; gap:0.85rem; margin-bottom:2rem; padding-left:3rem;' },
          h('div', { class: 'z-userbubble', style: 'background:#2f2c29; border:1px solid #252220; border-radius:16px 16px 3px 16px; padding:0.65rem 1.05rem; white-space:pre-wrap; word-break:break-word; line-height:1.6;' },
            parts.images.length ? imageStrip(parts.images, 220, null) : null,
            parts.text),
          turnCopyBtn(m, 'right:0;')));
      } else {
        const open = openThinks(conv.id + ':' + idx);
        // A streaming reply keeps the height it has reached (`holdStreamHeight`)
        // across a full render as well as across its own live patches.
        const floor = m.streaming && m.heightFloor ? ' min-height:' + m.heightFloor + 'px;' : '';
        const zmd = h('div', { class: 'zmd', style: 'flex:1; min-width:0; word-break:break-word; line-height:1.7;' + floor, html: nodeHtmlMemo(m, open, toolOut[idx], toolTok[idx]) });
        // Draw the projection bars by measuring the inline anchors — deferred to
        // the next frame because `zmd` isn't in the document yet (the scroller is
        // attached by the caller after buildChat returns), and getBoundingClientRect
        // needs it laid out. The live-stream path measures an already-attached
        // node, so it calls applyProjSegments synchronously. Skipped for the
        // turn still streaming — its layout keeps shifting token by token, so
        // the bars would never stay aligned with what they're marking; it
        // gets its bars once it finishes and this runs again as a settled turn.
        restoreToolOpen(zmd, conv.id, idx);
        if (!S.narrow && !m.streaming) applyProjSegments(zmd, m);
        scroller.appendChild(h('div', { 'data-msg': idx, class: 'z-turn z-selectable', style: 'display:flex; margin-bottom:2rem; padding-right:2rem;' }, zmd,
          turnCopyBtn(m, 'right:2rem;')));
      }
    });
    return scroller;
  }

  // An inline row of file tiles for an `upload` history event — one tile per
  // file, tiled left-aligned when several were dropped together. Clicking a
  // tile opens the files pane and that specific file. The tile carries the
  // file metadata (id/name/ext/kind/size/added) the viewer needs, so opening
  // fetches the content by id like any files-pane click.
  function buildUploadTiles(files) {
    const tiles = files.map((f) => {
      const cols = fileColors[f.kind] || fileColors.text;
      return h('button', { class: 'z-uptile', title: 'Open ' + f.name,
        // The inline tile is the entry point — clicking it opens the document
        // viewer directly (the files side-pane stays closed).
        onClick: () => openFile(f),
        style: 'display:flex; align-items:center; gap:8px; max-width:240px; background:#26231f; border:1px solid #38342f; border-radius:9px; padding:7px 10px; cursor:pointer; font-family:inherit; text-align:left;' },
        h('span', { style: 'flex-shrink:0; width:26px; height:26px; border-radius:6px; background:' + cols[1] + '; color:' + cols[0] + '; font-size:8.5px; font-weight:700; display:flex; align-items:center; justify-content:center; font-family:ui-monospace,monospace;' }, f.ext),
        h('span', { style: 'flex:1; min-width:0; display:flex; flex-direction:column; gap:1px;' },
          h('span', { style: 'font-size:0.78rem; color:#ece8e4; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;' }, f.name),
          h('span', { style: 'font-size:0.66rem; color:#7c736a; font-family:ui-monospace,monospace;' }, f.size || '')));
    });
    const row = h('div', { style: 'display:flex; flex-wrap:wrap; gap:8px; margin-bottom:5px; padding-right:2rem;' }, tiles);
    // A single batch-level throughput line under the tiles when the pipeline
    // measured it (persisted with the event, so it survives a reload).
    const st = files.length ? files[0].stats : null;
    const statLines = uploadStatLines(st);
    const statLine = statLines.length
      ? h('div', { class: 'z-uptile-stat', style: 'font-size:0.68rem; color:#7c736a; font-family:ui-monospace,monospace; margin-bottom:2rem;' }, statLines.join(' · '))
      : h('div', { style: 'margin-bottom:2rem;' });
    return h('div', {}, row, statLine);
  }

  // The upload's measured pipeline stages, each as its own
  // "<verb> <qty> in <Xs> (<rate>)" line — upload (bytes / MB/s) and read
  // (prefill tokens / t/s). Summarisation is a background task and is
  // deliberately NOT reported here. Returns [] when no stats were measured. The
  // file viewer shows them stacked; the inline tile joins them with " · ".
  function uploadStatLines(st) {
    if (!st) return [];
    const fx1 = (n) => n.toFixed(1);
    const lines = [];
    if (st.bytes > 0) {
      const mb = st.bytes / 1e6;
      const s = (st.uploadMs || 0) / 1000;
      const rate = (st.uploadMs > 0) ? ' (' + fx1(mb / s) + ' MB/s)' : '';
      lines.push('Uploaded ' + fx1(mb) + ' MB' + (s > 0 ? ' in ' + fx1(s) + 's' : '') + rate);
    }
    if (st.ingestTokens > 0) {
      const s = (st.ingestMs || 0) / 1000;
      const rate = (st.ingestMs > 0) ? ' (' + Math.round(st.ingestTokens / s).toLocaleString() + ' t/s)' : '';
      lines.push('Read ' + st.ingestTokens.toLocaleString() + ' tokens' + (s > 0 ? ' in ' + fx1(s) + 's' : '') + rate);
    }
    return lines;
  }

  // A hover-revealed "Copy" button for a whole turn (user or assistant),
  // pinned to a corner of the turn row via `posStyle` (e.g. 'right:0;'). It
  // copies the turn's raw text — the assistant's markdown source, not the
  // rendered HTML — so pasted content stays plain and faithful. `msg` is the
  // history entry (read at click time, so a turn copied mid-stream copies
  // whatever has decoded so far, never a stale build-time snapshot).
  function turnCopyBtn(msg, posStyle) {
    const icon = '<svg viewBox="0 0 14 14" fill="none"><rect x="4.4" y="4.4" width="7.6" height="7.6" rx="1.3" stroke="currentColor" stroke-width="1.1"/><path d="M9.5 4.4V3.1A1.1 1.1 0 0 0 8.4 2H3.1A1.1 1.1 0 0 0 2 3.1v5.3A1.1 1.1 0 0 0 3.1 9.5h1.3" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    return h('button', { class: 'z-turn-copy', style: posStyle, title: 'Copy message',
      onClick: (e) => {
        e.stopPropagation();
        try { navigator.clipboard.writeText(msg.content || ''); } catch (_) {}
        const lbl = e.currentTarget.querySelector('span');
        if (lbl) { lbl.textContent = 'Copied'; setTimeout(() => { lbl.textContent = 'Copy'; }, 1400); }
      },
      html: icon + '<span>Copy</span>' });
  }

  // The palette color a projection bar uses, keyed by its ORDER in the message
  // (not its span id): adjacent bars always land on consecutive, contrasting
  // palette entries, and the mapping is stable across streaming → finalize so
  // colors don't shift. Shared with the popover so its accent matches the bar.
  function projBarColor(order) { return PROJ_PALETTE[order % PROJ_PALETTE.length]; }

  // Wrap each projection's run of content blocks in an IN-FLOW segment carrying
  // a thin colored bar. The bar is an absolutely-positioned child of the wrapper
  // (top:0 -> bottom:0), so it spans from the start of the projection's first
  // block to the end of its last, both ends pinned to in-flow text. It reflows
  // with the content on every render, resize and think-toggle, with NO
  // measurement and nothing that can drift.
  //
  // Block membership is frozen per projection: `_blockEnd` is the content-block
  // count captured (layout-free) the instant each projection fired (see
  // appendProjection). Projection i owns blocks [prev._blockEnd, this._blockEnd);
  // blocks past the last boundary are the not-yet-projected tail (no bar).
  // Reloaded conversations have no `_blockEnd`, so boundaries fall back to a
  // token-fraction of the block count (stable, since reloaded content is static).
  //
  // Sub-block refinement: a COMPLETED think block that several projections fired
  // inside splits its single bar into stacked %-height sub-bars by char fraction
  // (`_charEnd` vs the think's own data-c0/c1 range). The percentages are CSS,
  // not measured pixels, so they reflow with the block on resize/think-toggle and
  // never drift — and only completed blocks split, so the live bar never shrinks.
  function applyProjSegments(zmd, m) {
    const spans = (m.spans || []).slice().sort((a, b) => (a.start_token || 0) - (b.start_token || 0));
    if (!spans.length) return;
    const isCursor = (el) => el.classList && el.classList.contains('zcursor');
    // Blocks the projection count never saw, so they must not be indexed as if
    // it had. `blockCountFor` counts `renderContent` alone; `nodeHtml` appends
    // the prefill card and the error notice after it, and a `_blockEnd` frozen
    // against the smaller universe then points past its own block.
    const isExtra = (el) => el.classList
      && (el.classList.contains('tool-prefill') || el.classList.contains('zerr'));
    const all = Array.from(zmd.children);
    const cursor = all.find(isCursor);
    // Held aside, NOT dropped: this function rebuilds `zmd` from `blocks`, so
    // anything filtered out and not put back is destroyed — which for `.zerr`
    // means a failed turn losing the only thing that says it failed. Both are
    // trailing elements (`nodeHtml` appends them after the content), so they go
    // back after the segments and before the cursor.
    const extras = all.filter(isExtra);
    const blocks = all.filter((el) => !isCursor(el) && !isExtra(el));
    if (!blocks.length) {
      return;
    }
    // Projections are POINTS at `start_token`; projection i governs `[start_i,
    // start_{i+1})`. Its bar therefore ends at the NEXT projection's position (the
    // last runs to the end). `maxTok` approximates the turn's total by the last
    // projection's position, so the tail past it maps coarsely.
    const maxTok = Math.max(1, ...spans.map((s) => s.start_token || 0));
    const boundTok = (i) => (i + 1 < spans.length ? (spans[i + 1].start_token || 0) : maxTok);
    // **Frozen bounds are used only while they still describe this block list.**
    //
    // `_blockEnd` is recorded per projection while the turn streams, against the
    // block count at that moment. The count can then SHRINK: `onDone` re-renders
    // with `streaming` false, which folds an unterminated `<think>` into one
    // finished block and an unterminated `<tool_call>` into one finished card. Every frozen
    // bound is then past the end, `projOf` finds its first candidate for every
    // block, and one bar is stretched over the whole bubble.
    //
    // Clamping each bound to `blocks.length` does NOT fix that, which is worth
    // stating because it looks like it should: `projOf` only ever asks
    // `boundary(i) > bi` for `bi < blocks.length`, so a bound at the length and a
    // bound past it answer identically for every block. The bounds have to be
    // abandoned, not trimmed — and all of them together, since a mix of frozen
    // and estimated bounds is not a partition of anything.
    const stale = spans.some((s) => s._blockEnd != null && s._blockEnd > blocks.length);
    const boundary = (i) => (!stale && spans[i]._blockEnd != null)
      ? spans[i]._blockEnd
      : Math.round(boundTok(i) / maxTok * blocks.length);
    const projOf = (bi) => { for (let i = 0; i < spans.length; i++) { if (boundary(i) > bi) return i; } return -1; };
    // Points → intervals: stash each projection's governed length + throughput on
    // the span so the hover popover and panel header (which see one span at a time)
    // can show t/s. `seconds` is elapsed-since-decode-start; the delta to the next
    // event's `seconds` times the token delta gives the interval's t/s.
    spans.forEach((s, i) => {
      const nextSec = (i + 1 < spans.length) ? (spans[i + 1].seconds || 0) : (s.seconds || 0);
      s._gen = Math.max(0, boundTok(i) - (s.start_token || 0));
      s._secs = Math.max(0, nextSec - (s.seconds || 0));
      s._tps = s._secs > 0 ? s._gen / s._secs : 0;
    });

    // A COMPLETED think block carries its raw char range (data-c0/c1). If two or
    // more projections fired inside it, return one sub-bar per overlapping
    // projection sized by char fraction; else null — the block keeps a single
    // whole-block bar. Needs `_charEnd` (live decode); reloaded turns lack it, so
    // they stay coarse. Incomplete (still-decoding) thinks have no range, so they
    // never split — that's what keeps the active bar from shrinking.
    // A block that owns its bar outright: it is a unit the reader sees as one
    // thing, so a bar shared with the prose around it reads as overflowing it.
    const ownSegment = (el) => el.classList && (
      el.classList.contains('think-block') || el.classList.contains('think-streaming')
      || el.classList.contains('tool-call-card') || el.classList.contains('tool-author'));
    const clen = Math.max(1, (m.content || '').length);
    const subBars = (el) => {
      if (!(el.dataset && el.dataset.c0 != null)) return null;
      const c0 = +el.dataset.c0, c1 = +el.dataset.c1, total = Math.max(1, c1 - c0);
      const out = [];
      let prev = 0;
      for (let i = 0; i < spans.length; i++) {
        // Exact char offset frozen at decode (`_charEnd`), or — for hydrated
        // turns — a projection-governed offset: the next point's `start_token`
        // (`boundTok`) mapped proportionally into the char range.
        // The content is static post-hydrate, so this is stable (no shrink).
        const ce = spans[i]._charEnd != null
          ? spans[i]._charEnd
          : Math.round((boundTok(i) / maxTok) * clen);
        const lo = Math.max(c0, prev), hi = Math.min(c1, ce);
        prev = ce;
        if (hi > lo) out.push({ i: i, pct: (hi - lo) / total * 100 });
      }
      return out.length > 1 ? out : null;
    };
    const barFor = (sp, idx) => h('div', {
      class: 'z-projbar',
      onMouseEnter: (e) => { e.currentTarget.style.filter = 'brightness(1.4)'; showProjPopover(sp, e.currentTarget); },
      onMouseLeave: (e) => { e.currentTarget.style.filter = 'none'; hideProjPopover(); },
      onClick: () => { hideProjPopover(); openSubstrate(sp, m); },
      style: 'position:absolute; left:0; width:5px; border-radius:3px; background:' + projBarColor(idx) + '; cursor:pointer; transition:filter .12s;',
    });

    const frag = document.createDocumentFragment();
    const segs = [];
    let gi = 0;
    while (gi < blocks.length) {
      // A splittable completed think gets its own segment with stacked %-height
      // sub-bars — CSS-relative, so they reflow on resize/think-toggle with no
      // measurement and don't drift.
      const split = subBars(blocks[gi]);
      if (split) {
        const seg = h('div', { style: 'position:relative; padding-left:1.15rem;' });
        let cum = 0;
        split.forEach((part) => {
          const bar = barFor(spans[part.i], part.i);
          bar.style.top = 'calc(' + cum + '% + 1px)';
          bar.style.height = 'calc(' + part.pct + '% - 2px)';
          seg.appendChild(bar);
          cum += part.pct;
        });
        seg.appendChild(blocks[gi]);
        blocks[gi].style.marginBottom = '0';
        segs.push(seg);
        frag.appendChild(seg);
        gi += 1;
        continue;
      }
      // Otherwise a run of consecutive same-owner blocks shares one whole-run bar
      // (top→bottom). The run stops at a splittable think so it gets its own seg.
      const a = projOf(gi);
      let gj = gi;
      // A run never crosses a think block or a tool card, whether or not that
      // block can be split into sub-bars.
      //
      // `subBars` returns null for anything without a `data-c0/c1` range, and
      // only a COMPLETED think block carries one — a streaming think has none,
      // and a tool card never has one at all. So while the model was thinking,
      // the live block was absorbed into the run of whatever projection owned
      // the prose around it, and that run's single top-to-bottom bar visibly ran
      // past the block at both ends. It came right on its own once the turn
      // settled, because the finished think then split and took its own segment
      // — which is exactly the "fine once everything finishes" in the report.
      do { gj++; } while (
        gj < blocks.length && projOf(gj) === a
        && !subBars(blocks[gj]) && !ownSegment(blocks[gj]) && !ownSegment(blocks[gj - 1])
      );
      const seg = h('div', { style: 'position:relative; padding-left:1.15rem;' });
      if (a >= 0) {
        const bar = barFor(spans[a], a);
        bar.style.top = '1px';
        bar.style.bottom = '1px';
        seg.appendChild(bar);
      }
      for (let k = gi; k < gj; k++) seg.appendChild(blocks[k]);
      blocks[gj - 1].style.marginBottom = '0';
      segs.push(seg);
      frag.appendChild(seg);
      gi = gj;
    }
    for (let si = 0; si < segs.length - 1; si++) segs[si].style.marginBottom = '0.6rem';
    // In the same gutter as every segment, so the prefill card and the error
    // notice line up with the blocks above them instead of sitting a bar's width
    // to their left. They carry no bar of their own — no projection governs
    // them, which is why they are out of `blocks` in the first place.
    if (extras.length) {
      const tail = h('div', { style: 'padding-left:1.15rem;' });
      for (let i = 0; i < extras.length; i++) tail.appendChild(extras[i]);
      frag.appendChild(tail);
    }
    if (cursor) frag.appendChild(cursor);
    zmd.innerHTML = '';
    zmd.appendChild(frag);
  }

  // SVG glyphs for the top-right actions (share the pill/menu-item chrome).
  const ICON = {
    logs: '<svg viewBox="0 0 14 14" fill="none" style="width:11px;height:11px;"><path d="M1.5 3.5h11M1.5 7h11M1.5 10.5h7" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>',
    files: '<svg viewBox="0 0 14 14" fill="none" style="width:11px;height:12px;"><path d="M3 1.2h4.4l3 3v8.6H3z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/><path d="M7.2 1.4v3h3" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/></svg>',
    perf: '<svg viewBox="0 0 14 14" fill="none" style="width:12px;height:12px;"><path d="M1.5 1.5v11h11M4 9l2.5-3 2 2L12 4" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    substrate: '<svg viewBox="0 0 14 14" fill="none" style="width:12px;height:12px;"><path d="M7 1.2 12.5 4 7 6.8 1.5 4 7 1.2ZM1.5 7 7 9.8 12.5 7M1.5 10 7 12.8 12.5 10" stroke="currentColor" stroke-width="1.1" stroke-linejoin="round"/></svg>',
    project: '<svg viewBox="0 0 14 14" fill="none" style="width:12px;height:12px;"><path d="M1.8 7h6.4M6.2 4.2 9 7l-2.8 2.8M10.5 2.5v9" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    agents: '<svg viewBox="0 0 14 14" fill="none" style="width:12px;height:12px;"><rect x="1.3" y="2" width="11.4" height="8" rx="1.3" stroke="currentColor" stroke-width="1.2"/><path d="M3.6 4.8 5.3 6 3.6 7.2M6.6 7.4h3M4.5 12h5" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    menu: '<svg viewBox="0 0 16 16" fill="none" style="width:15px;height:15px;"><circle cx="8" cy="3" r="1.4" fill="currentColor"/><circle cx="8" cy="8" r="1.4" fill="currentColor"/><circle cx="8" cy="13" r="1.4" fill="currentColor"/></svg>',
    chevron: '<svg viewBox="0 0 10 10" fill="none" style="width:9px;height:9px;"><path d="M2 3.5l3 3 3-3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    archive: '<svg viewBox="0 0 14 14" fill="none" style="width:13px;height:13px;"><path d="M1.8 2.4h10.4v2.7H1.8zM2.8 5.1v6.5h8.4V5.1M5.6 7.5h2.8" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    journal: '<svg viewBox="0 0 14 14" fill="none" style="width:12px;height:12px;"><path d="M3 1.4h7.6v11.2H3z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/><path d="M5.2 4.4h3.4M5.2 6.8h3.4M5.2 9.2h2" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg>',
  };

  // The top-right action set. `href` opens a new tab (external page); otherwise
  // `onClick` flips app state. `logs` is an admin's, and present only while the
  // log panel is closed.
  function topActions() {
    const conv = activeConv();
    const filesCount = (conv && conv.files) ? conv.files.length : 0;
    return [
      ACCESS.admin && !S.logsOpen && { key: 'logs', label: 'Logs', icon: ICON.logs, title: 'Show logs', onClick: () => setState({ logsOpen: true, topMenuOpen: false }) },
      { key: 'files', label: 'Files', icon: ICON.files, active: S.filesOpen, badge: filesCount || null, title: 'Conversation files', onClick: () => setState({ filesOpen: !S.filesOpen, topMenuOpen: false }) },
      conv && { key: 'journal', label: 'Journal', icon: ICON.journal, active: S.journalOpen, title: 'What this conversation has written down', onClick: toggleJournal },
      { key: 'perf', label: 'Perf', icon: ICON.perf, href: '/perf', title: 'Wave & pressure telemetry' },
      { key: 'substrate', label: 'Substrate', icon: ICON.substrate, href: '/substrate', title: 'Substrate inspector' },
      { key: 'project', label: 'Project', icon: ICON.project, href: '/project', title: 'Project a query against the substrate' },
      ACCESS.admin && { key: 'agents', label: 'Agents', icon: ICON.agents, href: '/agents', title: 'The machines commands run on — what each is running, live' },
    ].filter(Boolean);
  }

  function actionEl(a, style) {
    const kids = [
      h('span', { style: 'display:flex;', html: a.icon }),
      h('span', {}, ' ' + a.label),
      a.badge ? h('span', { style: 'font-size:0.66rem; color:#9a9490;' }, ' ' + a.badge) : null,
    ];
    if (a.href) {
      // Same-window navigation to a standalone page (Perf / Substrate) — these
      // pages carry their own "back to zen" link, mirroring the substrate view.
      return h('a', { href: a.href, title: a.title, style: style + ' text-decoration:none;' }, kids);
    }
    return h('button', { onClick: a.onClick, title: a.title, style: style }, kids);
  }

  function buildTopRight(opts) {
    opts = opts || {};
    let actions = topActions();
    // On the loading screen there is no conversation yet — expose only Logs and
    // Perf, so the substrate build can be watched in realtime. They float ABOVE
    // the full-screen loading overlay (z 500) and the docked logs panel (z 520).
    if (opts.loading) actions = actions.filter((a) => a.key === 'logs' || a.key === 'perf');
    const z = opts.loading ? 540 : 30;
    const pos = opts.loading ? 'position:fixed' : 'position:absolute';
    // Mobile / narrow: collapse everything behind a single menu button so the
    // pills don't eat the (already tight) horizontal space.
    if (S.narrow) {
      const wrap = h('div', { style: pos + '; top:14px; right:14px; z-index:' + z + '; display:flex; flex-direction:column; align-items:flex-end; gap:8px;' });
      // Open: a click anywhere else closes it. The backdrop sits under the
      // button and the menu, inside this layer, over everything below.
      if (S.topMenuOpen) wrap.appendChild(h('div', { onClick: () => setState({ topMenuOpen: false }), style: 'position:fixed; inset:0; z-index:-1;' }));
      wrap.appendChild(h('button', { onClick: () => setState({ topMenuOpen: !S.topMenuOpen }), title: 'More', 'aria-expanded': S.topMenuOpen ? 'true' : 'false', style: menuBtnStyle(S.topMenuOpen), html: ICON.menu }));
      if (S.topMenuOpen) {
        const menu = h('div', { style: 'display:flex; flex-direction:column; gap:4px; padding:5px; border-radius:10px; border:1px solid #50493f; background:#2b2723; box-shadow:0 12px 30px rgba(0,0,0,0.72), 0 3px 8px rgba(0,0,0,0.5);' });
        actions.forEach((a) => menu.appendChild(actionEl(a, menuItemStyle(a.active))));
        wrap.appendChild(menu);
      }
      return wrap;
    }
    // Desktop: the vertical column of pills.
    const wrap = h('div', { style: pos + '; top:14px; right:20px; z-index:' + z + '; display:flex; flex-direction:column; gap:8px; align-items:flex-end;' });
    actions.forEach((a) => wrap.appendChild(actionEl(a, pillStyle(a.active))));
    return wrap;
  }
  function pillStyle(activeOn) {
    return 'display:flex; align-items:center; justify-content:flex-start; gap:0.4rem; width:98px; height:30px; padding:0 0.7rem; border-radius:8px; border:1px solid ' + (activeOn ? '#6a6258' : '#50493f') + '; background:' + (activeOn ? '#37322d' : '#2e2a26') + '; color:' + (activeOn ? '#ece8e4' : '#cfc8c0') + '; cursor:pointer; font:inherit; font-size:0.74rem; font-weight:600; box-shadow:0 12px 30px rgba(0,0,0,0.72), 0 3px 8px rgba(0,0,0,0.5);';
  }
  function menuItemStyle(activeOn) {
    return 'display:flex; align-items:center; justify-content:flex-start; gap:0.5rem; width:130px; height:32px; padding:0 0.7rem; border-radius:7px; border:none; background:' + (activeOn ? '#37322d' : 'transparent') + '; color:' + (activeOn ? '#ece8e4' : '#cfc8c0') + '; cursor:pointer; font:inherit; font-size:0.78rem; font-weight:600;';
  }
  function menuBtnStyle(activeOn) {
    return 'display:flex; align-items:center; justify-content:center; width:36px; height:32px; border-radius:8px; border:1px solid ' + (activeOn ? '#6a6258' : '#50493f') + '; background:' + (activeOn ? '#37322d' : '#2e2a26') + '; color:' + (activeOn ? '#ece8e4' : '#cfc8c0') + '; cursor:pointer; box-shadow:0 12px 30px rgba(0,0,0,0.72), 0 3px 8px rgba(0,0,0,0.5);';
  }

  // ── ingest backlog bar ───────────────────────────────────────────────────
  // The daemon's background ingestion queue (repo map + code reading, plus
  // uploads, which share the same pool) draining while the app is up and
  // usable — not the startup overlay, which is a separate full-page gate for
  // a daemon that is not ready yet. `null` (skipped by `h`, so the chat takes
  // the height straight back) whenever the daemon reports no backlog:
  // appearing and disappearing is the node being in the tree or not, like
  // every other show/hide in this file.
  //
  // `total` climbs while the queue drains — a file changed mid-pass is more
  // work, not a miscount — so the fill can slip backwards. That is the truth
  // of the queue and is left visible; the readout on the right is what
  // REMAINS, which is the number that only ever means one thing.
  //
  // The calibration sweep that follows the reading (`calibrating`: its units
  // still to go) shares the bar. The sweep costs many times the reading — a
  // file's questions decoded — so the strip names it: `Calibrating` when it is
  // all that is left, and its own count beside the rest while others run.
  const INGEST_ITEM_MAX = 56;
  function ingestView(b) {
    const total = b.total || 0;
    // `processed` is clamped so a poll that catches a grown total late can
    // never render a fill past 100% or a negative remainder.
    const processed = Math.min(b.processed || 0, total);
    const remaining = Math.max(0, total - processed);
    const calibrating = Math.min(b.calibrating || 0, remaining);
    const only = (n) => n > 0 && n === remaining;
    const beside = (n, what) => (n > 0 && !only(n) ? ' · ' + n.toLocaleString() + ' ' + what : '');
    const item = b.last_item || '';
    return {
      total, processed,
      pct: total > 0 ? Math.round((processed / total) * 100) : 0,
      label: only(calibrating) ? 'Calibrating' : 'Indexing',
      left: remaining.toLocaleString() + ' left' + beside(calibrating, 'calibrating'),
      item,
      // A path's tail (the file) identifies it; its head is repeated
      // boilerplate — clamp from the left. The CSS ellipsis then handles
      // whatever the row still can't fit.
      itemTxt: item.length > INGEST_ITEM_MAX ? '…' + item.slice(-(INGEST_ITEM_MAX - 1)) : item,
    };
  }
  // The calibration runs (`experience`: `{ done, owed }`) go once the ingest
  // has drained, so their strip takes the ingest's place when it is gone: the
  // runs finished since the daemon started against those still owed. Each is
  // a whole conversation over the knowledge base, so it is named as runs, not
  // as indexing.
  function experienceView(e) {
    const done = e.done || 0;
    const owed = e.owed || 0;
    const total = done + owed;
    return {
      total, processed: done,
      pct: total > 0 ? Math.round((done / total) * 100) : 0,
      label: 'Experience runs',
      left: owed.toLocaleString() + ' left',
      item: '',
      itemTxt: '',
    };
  }
  // Which strip the bottom of the page shows, if any: `{ kind, v }`.
  function bottomBar() {
    if (S.ingestBacklog) return { kind: 'ingest', v: ingestView(S.ingestBacklog) };
    if (S.experience) return { kind: 'experience', v: experienceView(S.experience) };
    return null;
  }
  function barAria(kind, v) {
    return 'Workspace ' + v.label.toLowerCase() + ' backlog';
  }
  function buildIngestBar() {
    const bar = bottomBar();
    if (!bar) return null;
    const v = bar.v;
    // Narrow: the count alone, against the fill. There is no room for a path
    // on a phone, and the eyebrow would cost more width than it explains.
    return h('div', { id: 'zend-ingest', class: 'z-ingest', 'data-kind': bar.kind, style: 'padding:0.3rem ' + (S.narrow ? '0.85rem' : '2rem') + ' 0.35rem;' },
      S.narrow ? null : h('span', { class: 'z-ingest-label' }, v.label),
      h('div', { class: 'z-ingest-track', role: 'progressbar', 'aria-label': barAria(bar.kind, v), 'aria-valuemin': '0', 'aria-valuemax': String(v.total), 'aria-valuenow': String(v.processed) },
        h('div', { class: 'z-ingest-fill', style: 'width:' + v.pct + '%;' })),
      S.narrow ? null : h('span', { class: 'z-ingest-item', title: v.item || null }, v.itemTxt),
      h('span', { class: 'z-ingest-count' }, v.left));
  }
  // A counter tick with the bar already on screen: move the fill and the
  // labels in place rather than rebuilding the page. A full render every
  // second would tear the chat down under a selection the user is mid-copy
  // — the same reason streamed tokens patch their own bubble
  // (`liveUpdateStreaming`) — and nothing outside this strip reads the
  // backlog. Falls back to a full render if the strip isn't in the DOM
  // (it just appeared or disappeared), exactly as the streaming patch does.
  // A strip of a different kind than the one on screen (the backlog ended
  // under a draining replay, a tool read began) is a layout change: rebuilt.
  function patchIngestBar() {
    const want = bottomBar();
    const bar = document.getElementById('zend-ingest');
    if (!want && !bar) return;
    if (!want || !bar || bar.getAttribute('data-kind') !== want.kind) { render(); return; }
    const v = want.v;
    const track = bar.querySelector('.z-ingest-track');
    track.setAttribute('aria-valuemax', String(v.total));
    track.setAttribute('aria-valuenow', String(v.processed));
    track.setAttribute('aria-label', barAria(want.kind, v));
    bar.querySelector('.z-ingest-fill').style.width = v.pct + '%';
    bar.querySelector('.z-ingest-count').textContent = v.left;
    const label = bar.querySelector('.z-ingest-label');
    if (label) label.textContent = v.label;
    const item = bar.querySelector('.z-ingest-item');
    if (item) { item.textContent = v.itemTxt; item.setAttribute('title', v.item); }
  }

  // ── composer ─────────────────────────────────────────────────────────────
  function buildComposer() {
    const conv = activeConv();
    const inputArchived = !!(conv && conv.archived);
    const wrap = h('div', { class: 'z-composer-wrap', style: 'flex-shrink:0; position:relative; padding:0 ' + (S.narrow ? '0.85rem' : '2rem') + ' calc(1.5rem + env(safe-area-inset-bottom)); background:#1c1917;' },
      h('div', { style: 'position:absolute; top:-2rem; left:0; right:0; height:2rem; background:linear-gradient(to bottom, transparent, #1c1917); pointer-events:none;' }));
    if (inputArchived) {
      wrap.appendChild(h('div', { style: 'text-align:center; color:#5a5652; font-size:0.85rem; font-style:italic; padding:0.9rem 1rem; border:1px dashed #38342f; border-radius:14px; background:rgba(35,33,32,0.6);' }, 'This conversation is archived.'));
      return wrap;
    }
    const streaming = !!(conv && conv.streaming);
    const loadingHere = !!(conv && S.hydrating[conv.id]);
    const pending = S.pendingImages || [];
    const ready = (S.promptValue.trim().length > 0 || pending.length > 0) && !streaming && !loadingHere;
    const sendHint = streaming ? 'Generating…' : loadingHere ? 'Loading…' : (ready ? '↵ send' : '');

    const ta = h('textarea', {
      id: 'zend-prompt', rows: '1', placeholder: 'Message…   ↵ to send · ⇧↵ for newline', autocomplete: 'off', spellcheck: 'true',
      ref: (el) => { promptEl = el; el.value = S.promptValue; },
      onInput: onPromptInput, onKeyDown: onPromptKeyDown,
      style: 'width:100%; background:none; border:none; outline:none; color:#ece8e4; font:inherit; font-size:0.95rem; resize:none; min-height:24px; max-height:200px; line-height:1.55; overflow-y:hidden; padding:0.15rem 0 0.4rem;',
    });
    // While a response streams, the button becomes a Stop control (always
    // enabled) so a wedged or unwanted generation can be cancelled — the
    // conversation is never left permanently locked. Otherwise it's the Send
    // button, enabled only when there's text to send.
    const sendBtn = streaming
      ? h('button', { 'aria-label': 'Stop', title: 'Stop generating', onClick: stopStream, style: 'flex-shrink:0; width:34px; height:34px; border-radius:9px; border:none; background:#3a352f; color:#e2d9cd; cursor:pointer; display:flex; align-items:center; justify-content:center; padding:0;', html: '<svg viewBox="0 0 16 16" fill="currentColor"><rect x="4" y="4" width="8" height="8" rx="1.5"/></svg>' })
      : h('button', { 'aria-label': 'Send', onClick: () => send(S.promptValue), disabled: !ready, style: 'flex-shrink:0; width:34px; height:34px; border-radius:9px; border:none; background:' + ACCENT + '; color:#fff; cursor:' + (ready ? 'pointer' : 'default') + '; display:flex; align-items:center; justify-content:center; opacity:' + (ready ? 1 : 0.3) + '; padding:0;', html: '<svg viewBox="0 0 16 16" fill="none" style="width:14px;height:14px;"><path d="M8 13V3M3 8l5-5 5 5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>' });

    // Touch devices can't drag-and-drop, so an attach button drives a hidden file
    // input (the desktop drop zone stays). The button closes over its own input.
    const fileInput = h('input', { type: 'file', multiple: true, onChange: onPickFiles, style: 'display:none;' });
    const attachBtn = h('button', { 'aria-label': 'Attach files', title: 'Attach files', onClick: () => fileInput.click(), style: 'flex-shrink:0; width:32px; height:32px; border-radius:9px; border:1px solid #38342f; background:#232120; color:#8a8074; cursor:pointer; display:flex; align-items:center; justify-content:center; padding:0;', html: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="width:15px;height:15px;"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>' });

    const box = h('div', { class: 'z-composer', style: 'display:flex; flex-direction:column; background:#232120; border:1px solid #38342f; border-radius:16px; padding:0.7rem 0.7rem 0.55rem 1rem; box-shadow:0 2px 14px rgba(0,0,0,0.28);' },
      pending.length ? imageStrip(pending.map((p) => imageOf(p.url)), 72, dropPendingImage) : null,
      ta,
      h('div', { style: 'display:flex; align-items:center; justify-content:space-between; gap:0.5rem; margin-top:0.3rem;' },
        h('div', { style: 'display:flex; align-items:center; gap:0.4rem; flex-wrap:wrap;' },
          h('span', { class: 'z-dial-label', style: 'font-size:0.72rem; color:#6a625a;' }, 'think'),
          buildDial('effort'),
          h('span', { class: 'z-dial-label', style: 'font-size:0.72rem; color:#6a625a;' }, 'answer'),
          buildDial('verbosity'),
          h('span', { class: 'z-dial-label', style: 'font-size:0.72rem; color:#6a625a;' }, 'tools'),
          buildDial('tools'),
          h('span', { class: 'z-dial-label', style: 'font-size:0.72rem; color:#6a625a;' }, 'provenance'),
          buildDial('provenance')),
        h('div', { style: 'display:flex; align-items:center; gap:0.55rem;' },
          h('span', { class: 'z-sendhint', style: 'font-size:0.72rem; color:#5a5652; white-space:nowrap;' }, sendHint),
          attachBtn,
          sendBtn,
          fileInput)));
    wrap.appendChild(box);
    return wrap;
  }

  const HAMMER_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" style="width:12px;height:12px;">' +
    '<path d="m15 12-8.5 8.5a2.12 2.12 0 1 1-3-3L12 9"/>' +
    '<path d="M17.64 15 22 10.64"/>' +
    '<path d="m20.91 11.7-1.25-1.25c-.6-.6-.93-1.4-.93-2.25v-.86L16.01 4.6a5.56 5.56 0 0 0-3.94-1.64H9l.92.82A6.18 6.18 0 0 1 12 8.4v1.56l2 2h.86c.85 0 1.65.33 2.25.93l1.25 1.25"/></svg>';
  // Compact glyphs for the narrow (mobile) dials — icon-only, tap to open the menu.
  const GLYPH_BRAIN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" style="width:16px;height:16px;"><path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/></svg>';
  const GLYPH_LINES = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" style="width:16px;height:16px;"><path d="M4 6h16M4 12h16M4 18h10"/></svg>';
  const GLYPH_BOOK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" style="width:16px;height:16px;"><path d="M12 6.5C10 5 7 4.5 3.5 5v13.5c3.500-.5 6.500 0 8.500 1.500 2-1.500 5-2 8.500-1.500V5C17 4.500 14 5 12 6.500Z"/><path d="M12 6.500V20"/></svg>';
  const DIALS = {
    effort: { label: 'Thinking effort', names: ['Off', 'Quick', 'Balanced', 'Deep', 'Exhaustive'], subs: ['no thinking', 'a moment', 'a quicker answer', 'careful reasoning', 'leave nothing out'], key: 'effortLevel', pref: 'zend.effort', ticksGrow: true, glyph: GLYPH_BRAIN },
    verbosity: { label: 'Response length', names: ['Terse', 'Concise', 'Standard', 'Detailed', 'Comprehensive'], subs: ['a line or two', 'just essentials', 'balanced detail', 'full explanation', 'exhaustive depth'], key: 'verbosityLevel', pref: 'zend.verbosity', ticksGrow: false, glyph: GLYPH_LINES },
    // `allowed` limits the menu to the levels this caller may use, and `clamp`
    // turns the level asked for into the one a turn will use (GET /v1/me).
    tools: { label: 'Tools', names: ['None', 'Restricted', 'Comprehensive'], subs: ['no tools', 'files and git reads', 'every tool'], key: 'toolsLevel', pref: 'zend.tools', ticksGrow: false, icon: HAMMER_SVG, glyph: HAMMER_SVG, zeroable: true, allowed: toolsAllowed, clamp: clampTools },
    // `opensLeft`: the last dial of a phone's row, whose menu would run off its edge.
    provenance: { opensLeft: true, label: 'Provenance', names: ['Off', 'Memory', 'Balanced', 'Extensive'], subs: ['this conversation only', 'and your journals', 'memory + key files', 'the most files, kept fresh'], key: 'provenanceLevel', pref: 'zend.provenanceLevel', ticksGrow: false, glyph: GLYPH_BOOK, zeroable: true, clamp: clampProvenance },
  };
  function buildDial(which) {
    const d = DIALS[which];
    const lvl = d.clamp ? d.clamp(S[d.key]) : S[d.key];
    const open = S.openMenu === which;
    const onToggle = () => setState({ openMenu: open ? null : which });
    let btn;
    if (S.narrow) {
      // Icon-only on mobile — tap to open the picker. Accent when the mode is on
      // (any non-Off level), dim when off; the level name lives in the tooltip.
      btn = h('button', { onClick: onToggle, title: d.label + ': ' + d.names[lvl], style: 'display:inline-flex; align-items:center; justify-content:center; width:34px; height:30px; border-radius:8px; border:1px solid ' + (open ? '#6a6258' : '#38342f') + '; background:' + (open ? '#2a2622' : '#1c1a18') + '; color:' + (lvl > 0 ? '#c9a26a' : '#6a625a') + '; cursor:pointer; padding:0;', html: d.glyph });
    } else {
      const ticks = [];
      // `zeroable` dials (e.g. Tools) show one fewer bar than levels and light
      // `lvl` of them, so level 0 lights none; ordinary dials show one bar per
      // level and light through the current one (level 0 still lights the first).
      const nBars = d.zeroable ? d.names.length - 1 : d.names.length;
      for (let i = 0; i < nBars; i++) {
        const lit = d.zeroable ? i < lvl : i <= lvl;
        const ht = d.ticksGrow ? (4 + i * 1.8) : 10;
        ticks.push(h('span', { style: 'width:2.5px; height:' + ht + 'px; border-radius:1px; background:' + (lit ? ACCENT : '#3a352f') + ';' }));
      }
      const kids = [];
      if (d.icon) kids.push(h('span', { html: d.icon, style: 'display:inline-flex; align-items:center; color:#a89a86;' }));
      kids.push(h('span', { style: 'display:inline-flex; align-items:' + (d.ticksGrow ? 'flex-end' : 'center') + '; gap:1.5px; height:11px;' }, ticks));
      kids.push(d.names[lvl]);
      btn = h('button', { onClick: onToggle, title: d.label, style: 'display:inline-flex; align-items:center; gap:0.42rem; height:27px; padding:0 0.62rem; border-radius:8px; border:1px solid #38342f; background:#1c1a18; color:#cfc8c0; cursor:pointer; font:inherit; font-size:0.74rem; font-weight:500;' },
        ...kids);
    }
    const wrap = h('span', { style: 'position:relative; z-index:50;' }, btn);
    if (open) {
      wrap.appendChild(h('div', { style: 'position:absolute; bottom:calc(100% + 7px); ' + (S.narrow && d.opensLeft ? 'right:-32px' : 'left:0') + '; min-width:200px; background:#26231f; border:1px solid #4a443e; border-radius:10px; box-shadow:0 -10px 30px rgba(0,0,0,0.55); padding:5px;' },
        h('div', { style: 'font-size:0.62rem; text-transform:uppercase; letter-spacing:0.07em; color:#7c736a; padding:5px 8px 4px;' }, d.label),
        d.names.map((name, i) => (d.allowed && !d.allowed(i)) ? null : h('button', { onClick: () => { saveDialPref(d.pref, i); setState({ ['' + d.key]: i, openMenu: null }); }, style: 'display:flex; align-items:center; gap:9px; width:100%; padding:7px 9px; border:none; background:' + (i === lvl ? 'rgba(201,138,62,0.16)' : 'transparent') + '; color:' + (i === lvl ? ACCENT : '#cfc8c0') + '; border-radius:6px; cursor:pointer; font:inherit; font-size:0.78rem; text-align:left; white-space:nowrap;' },
          h('span', { style: 'width:7px; height:7px; border-radius:50%; background:' + (i === lvl ? ACCENT : '#3a352f') + ';' }),
          h('span', { style: 'flex:1;' }, name),
          h('span', { style: 'font-size:0.66rem; color:#7c736a;' }, d.subs[i])))));
    }
    return wrap;
  }
