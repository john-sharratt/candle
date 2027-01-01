/* Live implementation — talks to the daemon's /v1 surface, and to the two
 * push streams under /ws. */

import { subscribe } from '/common/lib/ws.js';
import { isEnvelope, memberStatus, pick } from '/common/lib/aggregate.js';

/* Through a clustered gateway, an instrument every member answers comes back
 * as an envelope of their answers (`common/lib/aggregate.js`). npcd's group
 * has one member until another machine joins it, and that member's answer is
 * the cast's. An envelope no member answered is a gateway timeout. */
function oneMember(body) {
  if (!isEnvelope(body)) return body;
  const one = pick(body, null).body;
  if (one === null) {
    throw Object.assign(new Error('no npcd member answered'), { error: 'deadline', status: 504 });
  }
  return one;
}

async function j(path, opts) {
  return raw(path, opts).then(oneMember);
}

/* `j` without the unwrap, for the answers that choose among members by what
 * they hold. */
async function raw(path, opts) {
  const r = await fetch(path, {
    headers: { 'content-type': 'application/json' },
    ...opts,
    body: opts && opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!r.ok) {
    let e = { error: 'http_' + r.status, detail: r.statusText };
    try { e = await r.json(); } catch (_) {}
    // Carry the status as well as the body. Some failures are told apart by
    // code (`name_taken`) and some only by status, and a caller that has to
    // re-fetch to learn which is a caller that will not bother.
    throw Object.assign(new Error(e.detail || e.error), e, { status: r.status });
  }
  return r.status === 204 ? null : r.json();
}

/* Read one of the daemon's NDJSON streams: one JSON object per line, every
 * stream ending in exactly one terminal `done` or `error` line.
 *
 * NDJSON over `fetch` rather than `EventSource`, because `EventSource` can only
 * issue a GET and every generation route here takes a body. The parsing
 * difference is one `split`.
 *
 * Shared by every streaming call rather than written per route. The two hard
 * parts — a chunk boundary landing mid-line or mid-character, and a stream that
 * closes cleanly without its terminal line — are subtle enough that a second
 * copy would be a second chance to get them wrong, and the failures are quiet
 * ones: a mangled character, or a truncated answer treated as the whole thing.
 *
 * `what` names the stream in the "ended early" message, since by then there is
 * no status and no error line to say what was being waited on.
 */
async function ndjson(path, body, onEvent, what) {
  const r = await fetch(path, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
  /* A refusal that happened before the stream opened is an ordinary status with
   * a JSON body — thrown like any other call's, so a caller branches on
   * `status` rather than on where in the response the failure appeared. */
  if (!r.ok) {
    let e = { error: 'http_' + r.status, detail: r.statusText };
    try { e = await r.json(); } catch (_) {}
    throw Object.assign(new Error(e.detail || e.error), e, { status: r.status });
  }

  const reader = r.body.getReader();
  const dec = new TextDecoder();
  /* A chunk boundary lands wherever the network puts it, which is regularly
   * mid-line and occasionally mid-character. `stream: true` holds a partial
   * UTF-8 sequence back rather than emitting a replacement character, and `buf`
   * holds the partial line. */
  let buf = '';
  let done = null;
  const take = (line) => {
    if (!line.trim()) return;
    let ev;
    try { ev = JSON.parse(line); } catch (_) { return; }
    if (ev.event === 'error') throw Object.assign(new Error(ev.detail || ev.error), ev);
    if (ev.event === 'done') done = ev;
    else if (onEvent) onEvent(ev);
  };
  for (;;) {
    const { value, done: eof } = await reader.read();
    if (eof) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split('\n');
    buf = lines.pop();
    for (const line of lines) take(line);
  }
  /* Flush both buffers at EOF. The daemon terminates every line, so the
   * remainder is normally empty — but a body that ended without its final
   * newline would otherwise lose the one line that carries the whole result,
   * and the failure would look like a dropped connection rather than a parsing
   * rule. */
  buf += dec.decode();
  take(buf);
  /* No terminal line means the connection dropped mid-job. Silence is not
   * success here: without this a caller would keep whatever arrived and treat a
   * truncated answer — or no answer at all — as the result. */
  if (!done) throw new Error(`${what} ended before it finished`);
  return done;
}

const qs = (o) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(o || {})) if (v != null && v !== '') p.set(k, v);
  const s = p.toString();
  return s ? '?' + s : '';
};

export const LiveAPI = {
  getStatus:    () => raw('/v1/status').then((b) => memberStatus(b, 'npcd')),

  /* No sign-in or sign-out here. The gateway owns both — its `/auth/*` is
   * served ahead of site routing on every hostname, and the cookie it issues is
   * on `.tokera.com`, which is what makes one sign-in carry to code. and bot.
   * The daemon only ever reports who the gateway says you are. */
  getMe:          () => j('/v1/me'),
  getProfile:     () => j('/v1/me/profile'),
  putProfile:     (b) => j('/v1/me/profile', { method: 'PUT', body: b }),
  getProfileHistory: () => j('/v1/me/profile/history'),
  getProfileRevision: (n) => j(`/v1/me/profile/history/${n}`),
  restoreProfile: (n) => j(`/v1/me/profile/restore/${n}`, { method: 'POST' }),
  putUniqueName:  (n) => j('/v1/me/unique-name', { method: 'PUT', body: { unique_name: n } }),
  /* The caller's own Discord account. A code is sent to a character's bot in
   * a DM, which links whoever sent it; the read says whether that happened. */
  linkDiscord:    () => j('/v1/me/discord/link', { method: 'POST' }),
  getDiscordLink: () => j('/v1/me/discord'),
  unlinkDiscord:  () => j('/v1/me/discord', { method: 'DELETE' }),

  listNpcs:  (f) => j('/v1/npc' + qs(f)),
  getNpc:    (id) => j(`/v1/npc/${id}`),
  createNpc: (b) => j('/v1/npc', { method: 'POST', body: b }),
  patchNpc:  (id, b) => j(`/v1/npc/${id}`, { method: 'PATCH', body: b }),
  deleteNpc: (id) => j(`/v1/npc/${id}`, { method: 'DELETE' }),
  setTags:   (id, tags) => j(`/v1/npc/${id}/tags`, { method: 'PUT', body: { tags } }),
  setHidden: (id, hidden) => j(`/v1/npc/${id}/hidden`, { method: 'PUT', body: { hidden } }),
  /* A suspended character takes no turn of any kind until it is resumed. One
   * answers with the character as it now stands; all of them — every
   * character the caller may manage, the whole cast for an admin — with
   * `{suspended, changed}`. Resuming all of them resumes only those that
   * suspending all of them suspended. */
  setSuspended:    (id, suspended) => j(`/v1/npc/${id}/suspend`, { method: 'POST', body: { suspended } }),
  setAllSuspended: (suspended) => j('/v1/npcs/suspend', { method: 'POST', body: { suspended } }),
  /* Admin: every living character with its owner, the accounts one can be
   * handed to, and the caller's own id — `{me, accounts, npcs}`. */
  getOwners: () => j('/v1/npcs/owners'),
  /* Admin: hand a character to another account by its public id (`u_…`). */
  setOwner:  (id, ownerId) => j(`/v1/npc/${id}/owner`, { method: 'PUT', body: { owner_id: ownerId } }),

  perceive:  (id, events) => j(`/v1/npc/${id}/perceive`, { method: 'POST', body: { events } }),

  getBeliefs:       (id) => j(`/v1/npc/${id}/beliefs`),
  authorBelief:     (id, b) => j(`/v1/npc/${id}/beliefs/${b.belief_id}`, { method: 'PUT', body: b }),
  deleteBelief:     (id, bid) => j(`/v1/npc/${id}/beliefs/${bid}`, { method: 'DELETE' }),
  getRelationships: (id) => j(`/v1/npc/${id}/relationships`),
  setRelationship:  (id, r) => j(`/v1/npc/${id}/relationships/${r.entity_id}`, { method: 'PUT', body: r }),
  getAgency:        (id) => j(`/v1/npc/${id}/agency`),
  getMemory:        (id, q) => j(`/v1/npc/${id}/memory` + qs(q)),
  getModulation:    (id) => j(`/v1/npc/${id}/modulation`),
  setModulation:    (id, m) => j(`/v1/npc/${id}/modulation`, { method: 'PUT', body: m }),

  getSubstrate: (id) => j(`/v1/npc/${id}/substrate`),
  getLayer:     (id, layer, q) => j(`/v1/npc/${id}/substrate/layer/${layer}` + qs(q)),
  getProjection:(id, tick) => j(`/v1/npc/${id}/projection` + (tick ? '/' + tick : '')),
  getMonitor:   (id, w) => j(`/v1/npc/${id}/monitor` + qs({ window: w })),

  // Messaging a character on its handset.
  //
  // The same threads the characters use between themselves, not a private pipe
  // to a mind: what is posted here lands in the world, the character is told
  // about it by the ordinary perception sweep, and it answers with the ordinary
  // `message` act. So a reply arrives on the character's own schedule — there
  // is nothing to stream, and polling the thread is the honest shape.
  getMessages:  (id) => j(`/v1/npc/${id}/message`),
  sendMessage:  (id, text) => j(`/v1/npc/${id}/message`, { method: 'POST', body: { text } }),

  // The character's own Discord bot. Its owner makes the bot in the Developer
  // Portal and hands the token over once; the daemon checks it, names and
  // pictures the bot as the character, and keeps it sealed. The token never
  // comes back — the read is `{connected}` and, when connected, which bot it is
  // and the link that invites it to a server.
  getDiscord:        (id) => j(`/v1/npc/${id}/discord`),
  connectDiscord:    (id, token) => j(`/v1/npc/${id}/discord`, { method: 'PUT', body: { token } }),
  disconnectDiscord: (id) => j(`/v1/npc/${id}/discord`, { method: 'DELETE' }),

  listInteractions: (id) => j(`/v1/npc/${id}/interaction`),
  openInteraction:  (id, spec) => j(`/v1/npc/${id}/interaction`, { method: 'POST', body: spec }),
  getInteraction:   (ix) => j(`/v1/interaction/${ix}`),
  inject:           (ix, p) => j(`/v1/interaction/${ix}/inject`, { method: 'POST', body: p }),
  endInteraction:   (ix) => j(`/v1/interaction/${ix}`, { method: 'DELETE' }),

  /* `since` is the last tick this console already has. Without it the daemon
   * starts every attachment from the character's newest tick, so re-opening a
   * conversation you wandered away from silently loses everything it did while
   * you were gone. */
  streamInteraction(ix, handlers, since) {
    const es = new EventSource(
      `/v1/interaction/${ix}/stream` + (since ? `?since=${encodeURIComponent(since)}` : ''));
    const bind = (n, fn) => es.addEventListener(n, (e) => { try { fn(JSON.parse(e.data)); } catch (_) {} });
    bind('open', handlers.onOpen || (() => {}));
    bind('act', handlers.onAct || (() => {}));
    bind('act_rendered', handlers.onActRendered || (() => {}));
    bind('tick', handlers.onTick || (() => {}));
    bind('narration', handlers.onNarration || (() => {}));
    bind('state', handlers.onState || (() => {}));
    es.onerror = () => { if (handlers.onError) handlers.onError({ error: 'stream_closed' }); };
    return { cancel: () => es.close() };
  },

  /* `q` is the filter box, and it goes to the SERVER rather than narrowing a
   * list the browser already holds. A hidden world is not sent at all until a
   * whole word of `q` names it, so filtering here would have nothing to reveal
   * — and a list the client narrows is a list the client was first sent whole. */
  /* `reveal` asks the daemon to include hidden documents. It is a request, not
   * a grant: the daemon honours it only for an admin, so sending it from
   * anywhere else changes nothing. */
  listWorlds:    (q, reveal) => j('/v1/world' + qs({ q, reveal: reveal ? 1 : '' })),
  getWorld:      (w) => j(`/v1/world/${w}`),
  setWorld:      (w, c) => j(`/v1/world/${w}`, { method: 'PUT', body: c }),
  setWorldTime:  (w, t) => j(`/v1/world/${w}/time`, { method: 'PUT', body: t }),
  /* The world's own Discord server (docs/npcd_discord.md §4.4): a Creator's. */
  getWorldDiscord:   (w) => j(`/v1/world/${w}/discord`),
  setWorldDiscord:   (w, s) => j(`/v1/world/${w}/discord`, { method: 'PUT', body: s }),
  clearWorldDiscord: (w) => j(`/v1/world/${w}/discord`, { method: 'DELETE' }),
  /* `q` as for `listWorlds`: a hidden personality is not sent until a whole
   * word of it names one, so the filter has to reach the server. */
  listPersonalities: (q, reveal) =>
    j('/v1/personality' + qs({ q, reveal: reveal ? 1 : '' })),
  getPersonality:    (a) => j(`/v1/personality/${a}`),
  /* A PUT replaces the whole document — the daemon rewrites
   * `personalities/<a>.yaml` from the body. Send the object you read back, not
   * the fields you changed. */
  setPersonality:    (a, c) => j(`/v1/personality/${a}`, { method: 'PUT', body: c }),

  /* A personality's authored life — the ladder in `npcd/src/lifegen`.
   *
   * `getLife` answers `{plan: null}` for a character that has never been
   * seeded, which is ordinary rather than an error: the page renders the seed
   * form instead of a failure. Every other call here needs a plan to exist.
   *
   * `setLifeNode` marks the node edited — sticky, so a later regeneration of an
   * ancestor leaves it alone — and everything below it stale. `generateLife`
   * with `redo` is the only way to overwrite an edited node, which is what
   * makes the stickiness real rather than advisory. */
  getLifeCatalog: () => j('/v1/life/catalog'),
  getLife:        (w) => j(`/v1/life/${w}`),
  setLifeSeed:    (w, seed) => j(`/v1/life/${w}/seed`, { method: 'PUT', body: seed }),
  setLifeNode:    (w, key, c) => j(`/v1/life/${w}/node/${key}`, { method: 'PUT', body: c }),
  /* One stratum, rewritten by the co-resident narrator rather than by the
   * ladder. Returns the prose itself, not a job — a guest drain is one
   * indivisible stop-the-world event, so there is nothing useful to poll. */
  narrateLifeNode: (w, key, o) =>
    j(`/v1/life/${w}/node/${key}/narrate`, { method: 'POST', body: o || {} }),
  addLifeDay:     (w, d) => j(`/v1/life/${w}/day`, { method: 'POST', body: d }),
  removeLifeDay:  (w, date) => j(`/v1/life/${w}/day/${date}`, { method: 'DELETE' }),
  /* The operator authors these and generation injects them; the model never
   * writes one. See `npcd/src/lifegen/consequence.rs`. */
  setLifeConsequences: (w, date, cs) =>
    j(`/v1/life/${w}/day/${date}/consequences`, { method: 'PUT', body: cs }),
  generateLife:   (w, body) => j(`/v1/life/${w}/generate`, { method: 'POST', body }),
  getLifeJob:     (w) => j(`/v1/life/${w}/job`),
  cancelLife:     (w) => j(`/v1/life/${w}/cancel`, { method: 'POST' }),

  getTurn:     (id, layer, turn) => j('/v1/npc/' + id + '/substrate/turn/' + layer + '/' + turn),
  probe:       (id, text) => j('/v1/npc/' + id + '/project', { method: 'POST', body: { text } }),
  getWorldCollections:     (w) => j('/v1/world/' + w + '/collections'),
  getPersonalityCollections: (a) => j('/v1/personality/' + a + '/collections'),
  /* Push streams. Both hand back `{close}`; a caller that forgets to call it
   * leaks a socket that keeps reconnecting after its page is gone. */
  /* The host's one stream carries every tenant's lines, each naming its
   * tenant; this console shows npcd's and the engine's, which name none. */
  subscribeLogs: (onLine, onState) => subscribe('/ws/logs', {
    onMessage: (line) => { if (!line || !line.tenant || line.tenant === 'npcd') onLine(line); },
    onState,
  }),
  subscribeEvents: (onEvent, onState) => subscribe('/ws/events', { onMessage: onEvent, onState }),

  /* Every tenant's catalog comes back, each tool naming its tenant, with what a
   * tenant says of its catalog as a whole under `tenants.<name>`. This console
   * reads npcd's, in the shape it always had. */
  listTools: () => j('/v1/tools').then((o) => ({
    ...(((o && o.tenants) || {}).npcd || {}),
    tools: ((o && o.tools) || []).filter((t) => t.tenant === 'npcd'),
  })),
  calibrateTools: () => j('/v1/tools/calibrate?tenant=npcd', { method: 'POST' }),
  listCommands:   () => j('/v1/commands'),

  /* Pulse — the cast's tick loop, as an instrument.
   *
   * `pulse()` with no npc_id is the whole cast, which is the view's default and
   * the reason it exists: the interesting bugs are about which character ticked
   * when, and that is invisible one character at a time. */
  pulse:       (o) => j('/v1/pulse' + qs(o || {})),
  /* The census takes the same query the feed does, and dropping it was not
   * harmless: the route reads `all` to decide an admin's scope, so the toggle
   * filtered the stream and left the cast list showing every character in the
   * estate. The two panels then disagreed on screen with nothing saying which
   * was right. */
  pulseCensus: (o) => j('/v1/pulse/census' + qs(o || {})),
  /* Where every body is standing, room by room.
   *
   * The one question the feed and the window between them cannot answer. Two
   * characters talking and two characters two floors apart produce the same
   * shape of feed; only this says which it was. */
  pulseWorld: () => j('/v1/pulse/world'),
  /* Send an event into a character's inbox. `line` is the operator's raw input,
   * `/`-prefixed or not — the daemon parses it, because the daemon is the only
   * thing that can be authoritative about which commands exist. */
  pulseInject: (id, line) => j('/v1/npc/' + id + '/pulse', { method: 'POST', body: { line } }),
  /* The verbatim tail a character is carrying into its next decode. The
   * counterpart of the feed: the feed is what happened, this is what is still
   * held — and the difference between them is how you tell "it forgot" from "it
   * never perceived that". */
  npcWindow: (id) => j('/v1/npc/' + id + '/window'),
  /* What the character would be given if it decoded now, its latest turns among
   * it word for word — `lib/turns.js` reads them. `all` lets an admin read a
   * character they do not own; from anybody else the daemon ignores it. It
   * waits for a turn being decoded, so it answers once that turn is over. */
  npcPrompt: (id) => j('/v1/npc/' + id + '/prompt-tokens?all=true'),
  /* What the character's `scan` tells it: `prose` word for word, and `survey`,
   * the data it was written from. */
  npcScan: (id) => j('/v1/npc/' + id + '/scan'),
  /* The character's current mission, or the last it finished: the ask, the steps
   * with their ticks, the answer it is building and the report that closed it. */
  npcMission: (id) => j('/v1/npc/' + id + '/mission'),
  /* The character's journal: the entries it has kept, which of them its next
   * prompt carries, what it has left open, and how each recent draft ended. */
  getJournal: (id) => j('/v1/npc/' + id + '/journal'),
  /* Draft now over every turn not yet written up, rather than waiting for the
   * cadence. The outcome shows up in the journal's `drafts`. */
  draftJournal: (id) => j('/v1/npc/' + id + '/journal/draft', { method: 'POST' }),
  /* Forget one entry: out of the character's prompt, its conversation and the
   * record a restart rebuilds from. Answers the journal as it now reads. */
  forgetJournalEntry: (id, entry) => j('/v1/npc/' + id + '/journal/' + entry, { method: 'DELETE' }),

  /* The command table's operations: each an objective carried out as a draft by
   * one Maker and a review by another. Every world's, newest first. */
  operations: () => j('/v1/pulse/operations'),
  /* Rename an operation, restate its objective, or rewrite the brief of its
   * mission still waiting at the table. Answers the operation as it now reads. */
  editOperation: (wid, oid, body) =>
    j('/v1/pulse/operations/' + encodeURIComponent(wid) + '/' + oid, { method: 'PATCH', body }),
  cancelOperation: (wid, oid, why) =>
    j('/v1/pulse/operations/' + encodeURIComponent(wid) + '/' + oid + '/cancel',
      { method: 'POST', body: why ? { why } : {} }),
  /* Send an operation to a step of its workflow, in a new round: a running one
   * leaves what it waited on, a finished one is reopened there. */
  stepOperation: (wid, oid, step) =>
    j('/v1/pulse/operations/' + encodeURIComponent(wid) + '/' + oid + '/step',
      { method: 'POST', body: { step } }),
  /* Offer a publish that is waiting on git at once, rather than when its
   * wait is over. */
  retryOperation: (wid, oid) =>
    j('/v1/pulse/operations/' + encodeURIComponent(wid) + '/' + oid + '/retry',
      { method: 'POST', body: {} }),
  /* The document an operation wrote, as its store holds it —
   * `{path, where, words, text}`, `where` being `record` when the record
   * already says it and `operation` while it holds unpublished work — or a 404
   * when neither has it. */
  operationDocument: (wid, oid) =>
    j('/v1/pulse/operations/' + encodeURIComponent(wid) + '/' + oid + '/document'),
  /* Put a document already on the record through the table's reading and a
   * Maker's review. */
  reviewDocument: (path) => j('/v1/pulse/operations', { method: 'POST', body: { path } }),
  /* Open or shut the command table. Open calls the cast to it. */
  commandTable: (open) => j('/v1/pulse/command-table', { method: 'POST', body: { open } }),

  /* The authored corpus.
   *
   * `id` is an ADDRESS — `canon/ammo/bolt` — not a path. Nothing here knows
   * where the mind keeps its files, which extension a section uses, or that
   * there is a filesystem at all; the daemon owns all of it. An empty id is the
   * corpus itself, which lists its sections.
   *
   * `world` is optional and narrows by that world's own filters — `selects` for
   * the canon topics, `excludes` for the section categories, its cast for the
   * characters. The daemon applies it, so anything a world excludes is never
   * sent and there is nothing here to leak by forgetting to filter. */
  mindList:  (id, world) => j('/v1/mind/list' + qs({ id, world })),
  /* The canon topics a world admits — history, technology, factions — with how
   * many pages each holds.
   *
   * A listing of `canon` under that world's lens, not a route of its own: the
   * daemon already applies `selects` on the way down, so this is the same
   * answer the mind browser gets and there is no second filter to disagree with
   * it. It exists as a named method because "what does this world know" is a
   * question the world page asks, and spelling it out at the call site there
   * would put the address `canon` in a file that should not know one. */
  getWorldKnowledge: async (world) =>
    (await j('/v1/mind/list' + qs({ id: 'canon', world }))).children || [],
  mindEntry: (id, world) => j('/v1/mind/entry' + qs({ id, world })),
  /* The same entry as fields rather than as text, so it can be edited without
   * knowing YAML. Answers `not_fields` for a document that is not a mapping —
   * a canon page is prose, and prose has no fields — and the console falls back
   * to the text editor for those.
   *
   * A save patches the values into the document already on disk, so the
   * authoring comments above each key survive. That is the whole reason this
   * is not "parse, edit, write out again": 701 of the 712 section files carry
   * comments, and a re-serialise would delete every one. */
  mindFields: (id, world) => j('/v1/mind/fields' + qs({ id, world })),
  saveMindFields: (id, values, world) =>
    j('/v1/mind/fields' + qs({ id, world }), { method: 'PUT', body: { values } }),
  /* `isNew` refuses to land on something that already exists, which is what
   * separates "add" from "save" — a create that overwrote somebody's work would
   * do it with no error to say so. */
  saveMindEntry: (id, text, world, isNew) =>
    j('/v1/mind/entry' + qs({ id, world, new: isNew ? 1 : '' }), { method: 'PUT', body: { text } }),
  deleteMindEntry: (id, world) =>
    j('/v1/mind/entry' + qs({ id, world }), { method: 'DELETE' }),

  /* An admin's drafts. Over a mind under git every write above — a world, a
   * personality, an entry, a life — is a draft of the caller's own until they
   * publish it; `{keeps_drafts, drafts: [{path, removed}]}`, `keeps_drafts`
   * false over a mind folder that is not a git repository, where a write is
   * what stands. */
  getDrafts: () => j('/v1/mind/drafts'),
  /* Land them on the record: `{published, paths}`, `published` the commit or
   * null when they said nothing new. 409 `conflicts` names the documents the
   * record moved under; 503 `unreachable` when git cannot be reached. */
  publishDrafts: () => j('/v1/mind/publish', { method: 'POST', body: {} }),
  /* Bring the record's newer text in, each overlap marked in the document:
   * `{synced, conflicts}`. */
  syncDrafts: () => j('/v1/mind/sync', { method: 'POST', body: {} }),
  discardDrafts: () => j('/v1/mind/drafts', { method: 'DELETE' }),

  /* A portrait: the raw image as the body, not a multipart form. There is one
   * file and no other fields, so an envelope would be ceremony around a byte
   * string — and the daemon decides the format from the bytes anyway, so the
   * `Content-Type` here is a courtesy rather than a claim it trusts. */
  /* `origin` is `uploaded` (a file chosen from disk) or `generated` (bytes the
   * create step drew through the image guest before there was a character to
   * attach them to). It decides whether a later draw may replace this portrait,
   * so generated bytes filed as uploaded would be permanent. */
  async putPortrait(id, file, origin) {
    const r = await fetch(`/v1/npc/${id}/portrait${origin ? `?origin=${origin}` : ''}`, {
      method: 'PUT',
      headers: { 'content-type': file.type || 'application/octet-stream' },
      body: file,
    });
    if (!r.ok) {
      let e = { error: 'http_' + r.status, detail: r.statusText };
      try { e = await r.json(); } catch (_) {}
      throw Object.assign(new Error(e.detail || e.error), e, { status: r.status });
    }
    return r.json();
  },

  /* A name, written against the world's own `setting` summary. Short enough
   * that it lands while the author is still reading the world they picked, and
   * it is what `generateDescription` is then handed — so the name field and the
   * prose agree about who this is. */
  generateName: (b) => j('/v1/generate/name', { method: 'POST', body: b || {} }),

  generateDescription: (b) => j('/v1/generate/description', { method: 'POST', body: b || {} }),

  /* The same generation, arriving as it is written.
   *
   * A description is a second or two on the resident model, decoded at about
   * reading speed beside the cast. `onEvent` is called with each line as it
   * lands — `{event:'token', text}` per fragment — and the promise resolves
   * with the terminal `done`.
   *
   * NDJSON over `fetch`, not `EventSource`: `EventSource` can only issue a GET,
   * and this request has a body. The parsing difference is one `split`.
   *
   * The `done` line carries the whole description, so a caller shows fragments
   * while waiting and then takes the final text — the streamed preview can end a
   * character or two off where tokenizer cleanup revised something already
   * shown. */
  generateDescriptionStream(b, onEvent) {
    return ndjson('/v1/generate/description/stream', b, onEvent, 'the description');
  },

  /* Draw an image. NDJSON for the same reason the description is, with one
   * difference worth naming: prose streams its *result*, an image streams only
   * its progress. A picture is mush until the final denoise step and is not
   * pixels at all until the decoder runs, so `onEvent` gets `step` lines with
   * `{done, total, what}` and the picture arrives whole in the terminal line.
   *
   * `onEvent` is optional — a caller that only wants the image passes nothing
   * and reads this exactly like the blocking call it replaced. */
  generateImage(b, onEvent) {
    return ndjson('/v1/image/generate', b, onEvent, 'the draw');
  },

  /* Separate a picture from its background, giving back a PNG with alpha.
   *
   * A plain POST rather than a stream: it is one forward through a
   * salient-object network — a fraction of a second — so there is no interior
   * progress worth reporting, unlike a draw's denoise steps. It is a guest job
   * like any other, so it waits for a drain. */
  cutout: (b) => j('/v1/image/cutout', { method: 'POST', body: b }),
  listImageModels:     () => j('/v1/image/models'),
  /* Draw a portrait from the character's own description. There is no prompt
   * argument on purpose — the description is the prompt, so the two cannot
   * drift apart. Blocks for the length of the drain; the daemon answers with
   * the character's record, exactly as the upload route does. */
  generatePortrait: (id, o) =>
    j(`/v1/npc/${id}/portrait/generate`, { method: 'POST', body: o || {} }),
  getImageQueue:       () => j('/v1/image/queue'),
  imageUrl:            (id) => `/v1/image/${id}`,
};
