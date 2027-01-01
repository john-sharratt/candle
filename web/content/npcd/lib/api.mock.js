/* Pure client-side mock. `?mock=1` runs the whole GUI with no daemon.
 *
 * It must be able to reach the states that are easy to design wrong (§41):
 * a hidden NPC found only by tag, an act whose narration lags, an image job
 * stalled on VRAM, a description edit regenerating a portrait, a user with no
 * worlds. `?empty=1` gives the zero-NPC first-run state; `?loggedout=1` the
 * landing page. */

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/// Threads the mock is holding, by character. See `getMessages`: a conversation
/// has to accumulate across calls or the tab looks right and shows nothing.
const mockThreads = {};

/// Characters' Discord bots, by character. See `getDiscord`.
const mockBots = {};

/// Each world's Discord server. See `getWorldDiscord`.
const mockWorldServers = {};

/// The caller's Discord link. See `linkDiscord`.
const mockLink = { linked: null, pending: null };
const flag = (k) => { try { return new URLSearchParams(location.search).has(k); } catch (_) { return false; } };
const EMPTY = flag('empty');

const pad2 = (n) => String(n).padStart(2, '0');
/** Seconds-since-midnight to the HH:MM:SS the log pane renders. */
const clock = (s) => `${pad2(Math.floor(s / 3600) % 24)}:${pad2(Math.floor(s / 60) % 60)}:${pad2(s % 60)}`;

const forgottenEntries = new Set();

/* The steps of the workflows the mock's operations run on, as the view gives
 * them. */
const STORY_STEPS = [
  { name: 'write', table: false }, { name: 'fix', table: false }, { name: 'read', table: true },
  { name: 'review', table: false }, { name: 'reread', table: true }, { name: 'canon', table: false },
  { name: 'publish', table: false },
];
const LIFE_STEPS = STORY_STEPS;

/* The command table's operations, as `/v1/pulse/operations` serves them: one
 * whose publish waits on git, one waiting for its review, one published, one
 * failed. */
const mockOps = [
  {
    id: 4, name: 'Operation Quiet Harbour', objective: 'Tell what The Salvation passes over: "The Last Tally"',
    workflow: 'story', steps: STORY_STEPS, step: 'publish', state: 'running', finished: false, round: 0, send_backs: 0,
    generator: 'untold', target: 'era:layers/eras/the-salvation.md',
    document: 'layers/stories/the-last-tally.md', carrying: null, carrying_name: null,
    history: [
      { step: 'write', by: 'm1', by_name: 'Wren', outcome: null, to: 'read', notes: 'Written.' },
      { step: 'read', by: 'table', by_name: 'the table', outcome: 'sound', to: 'review', notes: "The table's verdict: sound." },
      { step: 'review', by: 'm2', by_name: 'Pax', outcome: 'pass', to: 'reread', notes: 'Read it against the era.' },
      { step: 'reread', by: 'table', by_name: 'the table', outcome: 'sound', to: 'canon', notes: "The table's verdict: sound." },
      { step: 'canon', by: 'm3', by_name: 'Tess', outcome: 'pass', to: 'publish', notes: 'It agrees with the Salvation.' },
    ],
    why: null, waiting_brief: null, published: null,
    retry: { at_ms: Date.now() + 1000 * 60 * 24, why: 'remote origin could not be reached: connection refused' },
  },
  {
    id: 3, name: 'Operation Grey Bearing', objective: 'Tell what The Tower Age passes over: "The Weight of the Deep"',
    workflow: 'story', steps: STORY_STEPS, step: 'review', state: 'running', finished: false, round: 0, send_backs: 0,
    generator: 'untold', target: 'era:layers/eras/the-tower-age.md',
    document: 'layers/stories/the-weight-of-the-deep.md', carrying: null, carrying_name: null,
    history: [
      { step: 'write', by: 'm3', by_name: 'Tess', outcome: null, to: 'read', notes: 'Wrote the scene at the shaft.' },
      { step: 'read', by: 'table', by_name: 'the table', outcome: 'mend', to: 'review',
        notes: "The table's verdict: to be mended — the faults below can be put right in place.\n\nWhat it found wrong: \"He has been here so long that the concept of sky has become abstract\" restates the mood of the paragraph before it." },
    ],
    why: null, waiting_brief: 'Operation Grey Bearing — Tell what The Tower Age passes over.\n\nAnother Maker drafted it…',
    published: null, retry: null,
  },
  {
    id: 2, name: 'Operation Ashen Ledger', objective: "Creed's life, 2950-03-12: The Silence Between Orders",
    workflow: 'life-event', steps: LIFE_STEPS, step: null, state: 'succeeded', finished: true, round: 0, send_backs: 0,
    generator: 'life-event', target: 'life:creed-the-loyal-soldier',
    document: 'layers/life/creed-the-loyal-soldier/2950-03-12 The Silence Between Orders.md',
    carrying: null, carrying_name: null,
    history: [
      { step: 'write', by: 'm1', by_name: 'Wren', outcome: null, to: 'read', notes: 'Written in the second person, as the rest of the life.' },
      { step: 'read', by: 'table', by_name: 'the table', outcome: 'sound', to: 'review', notes: "The table's verdict: sound." },
      { step: 'review', by: 'm2', by_name: 'Pax', outcome: 'pass', to: 'reread', notes: 'Read it against the era; mended one repeated line.' },
      { step: 'reread', by: 'table', by_name: 'the table', outcome: 'sound', to: 'canon', notes: "The table's verdict: sound." },
      { step: 'canon', by: 'm3', by_name: 'Tess', outcome: 'pass', to: 'publish', notes: 'It agrees with the Tower Age.' },
      { step: 'publish', by: 'm1', by_name: 'Wren', outcome: null, to: 'done', notes: 'Landed in the record.' },
    ],
    why: null, waiting_brief: null, published: '4e9c85523c820b6359da78e9ae6a25ee6e5c8276', retry: null,
  },
  {
    id: 1, name: 'Operation Iron Lantern', objective: "Verdi's life, 2937: The First Zenling",
    workflow: 'life-event', steps: LIFE_STEPS, step: null, state: 'failed', finished: true, round: 3, send_backs: 3,
    generator: 'life-event', target: 'life:verdi-the-decay-enthusiast',
    document: 'layers/life/verdi-the-decay-enthusiast/2937 The First Zenling.md',
    carrying: null, carrying_name: null,
    history: [
      { step: 'write', by: 'm2', by_name: 'Pax', outcome: null, to: 'read', notes: 'Written.' },
      { step: 'read', by: 'table', by_name: 'the table', outcome: 'fail', to: 'review', notes: "The table's verdict: failing." },
      { step: 'review', by: 'm3', by_name: 'Tess', outcome: 'reject', to: 'fix', notes: 'Told in the first person throughout; the life is in the second.' },
    ],
    why: 'sent back 3 times', waiting_brief: null, published: null, retry: null,
  },
];
const WORLD_EPOCH =Date.UTC(2187, 5, 14, 6, 14);
const worldMs = () => WORLD_EPOCH + (Date.now() % 3600000) * 60;

/* The refusal a fixture owes for work that genuinely needs a card.
 *
 * Shaped exactly like the daemon's `503 no_engine`, so a page handles one case
 * rather than two. The alternative — answering `{ok: true}` — is the failure
 * this whole fixture was rewritten to stop: somebody believing they had saved
 * something that nothing anywhere holds. */
const noEngine = (what) => Object.assign(new Error(`this is the fixture — it cannot ${what}`), {
  error: 'no_engine', detail: `this is the fixture — it cannot ${what}`, status: 503,
});

/* Narrow a listing by the console's filter box.
 *
 * A substring match, which is looser than the daemon's whole-word rule — and
 * that difference is deliberate rather than an oversight. The daemon's rule
 * exists to stop a HIDDEN document being discovered by typing letters and
 * watching; nothing in this fixture is hidden, so there is nothing here for it
 * to protect and a substring is what a person expects a filter to do. */
const narrow = (rows, q, fields) => {
  const t = (q || '').trim().toLowerCase();
  if (!t) return rows;
  return rows.filter((r) => fields(r).some((f) => String(f || '').toLowerCase().includes(t)));
};

const mk = (id, name, arch, archName, state, pending, band, overlap, hb, hidden, tags, desc) => ({
  npc_id: id, name, world_id: 'ardh', personality_id: arch, personality_name: archName, state,
  tick: { heartbeat_ms: hb, last_tick_ms: Date.now() - pending * 900 - 400, pending_events: pending, salience_gate: 0.42 },
  monitor: { overlap, band }, owner_id: 'u_8812', access: 'owner',
  hidden, tags, portrait: null, persona: { description: desc, origin: 'generated' },
  live_interactions: state === 'active' ? 2 : 0,
  created_ms: Date.now() - 86400000 * 12, updated_ms: Date.now() - 4000,
});

const NPCS = EMPTY ? [] : [
  mk('10237749914772934281', 'Varek', 'loyal-soldier', 'Loyal Soldier', 'active', 3, 'healthy', 0.19, 30000, false, ['campaign-2', 'north'],
    'Fifty-three, a former staff sergeant who now runs the night shift on a loading dock. Precise about time to the point of rudeness. Comfortable giving orders, uneasy in conversations with no clear purpose.'),
  mk('10237749914772934282', 'Ilse', 'merchant', 'Merchant', 'active', 0, 'healthy', 0.11, 120000, false, ['campaign-2', 'market'],
    'Late thirties, runs a stall she inherited and has quietly doubled. Friendly in a way that is also a negotiation. Remembers every price anyone ever quoted her.'),
  mk('10237749914772934283', 'Hess', 'commander', 'Commander', 'ticking', 11, 'fixated', 0.38, 5000, false, ['campaign-2', 'north', 'command'],
    'Sixty, career officer, recently passed over. Speaks in complete paragraphs. Has started reading disloyalty into ordinary delays.'),
  mk('10237749914772934284', 'Bramble', 'gardener', 'Gardener', 'asleep', 0, 'healthy', 0.08, 300000, false, ['ambient'],
    'Seventy-one, keeps the allotment behind the church. Cheerful, digressive, and occasionally stops mid-sentence when something reminds him of the campaign.'),
  mk('10237749914772934285', 'Sable', 'drifter', 'Drifter', 'idle', 0, 'healthy', 0.14, 90000, true, ['moonlight'],
    'Thirties, no fixed trade, arrives places slightly before she is expected. Answers questions with questions.'),
  mk('10237749914772934286', 'Toll-keeper', 'drifter', 'Drifter', 'suspended', 0, 'healthy', 0.05, 600000, false, ['north'],
    'Ageless in the way of people who sit in booths. Has opinions about everyone who crosses, and shares them for a fee.'),
];

const ALL_MODES = ['physical', 'instant_message'];
// Something you can only make out by being there to see it.
const VIS = ['physical'];

const act = (id, tick, tool, intent, args, obs) =>
  ({ t: 'act', d: { act_id: id, tick, tool, intent, args, observable_in: obs, committed: true, rendered: null } });
const rend = (id, text) => ({ t: 'act_rendered', d: { act_id: id, rendered: { text } } });

const SCRIPT = [
  act('a_88210', 411, 'face', 'check the eastern line', { dir: 'east' }, VIS),
  act('a_88211', 411, 'speak', 'acknowledge Wren, stay watchful', { to: 'Wren' }, ALL_MODES),
  rend('a_88210', 'He glances east.'),
  rend('a_88211', 'Quiet, so far.'),
  { t: 'tick', d: { tick: 411, acts: 2 } },
  { t: 'narration', d: { narration_id: 'n_5511', tick: 411, covers_acts: ['a_88210', 'a_88211'],
    text: 'He straightens as you approach, shears still in hand. "Quiet, so far," he says, and glances east.' } },
  act('a_88212', 412, 'observe', 'read the eastern line', { target: 'eastern_line' }, VIS),
  act('a_88213', 412, 'speak', 'break off, the line is buckling', { to: 'Wren' }, ALL_MODES),
  act('a_88214', 412, 'move_to', 'get to the ridge', { to: 'ridge_east' }, VIS),
  act('a_88215', 412, 'broadcast_strategy', 'the northern road matters more than the ridge', {}, []),
  rend('a_88212', 'He squints east.'),
  rend('a_88213', '…hold on.'),
  rend('a_88214', 'He starts moving.'),
  { t: 'scene_image', d: { image_id: 'scene_1', prompt: 'the ridge at dusk, from where you are standing' } },
  { t: 'tick', d: { tick: 412, acts: 4 } },
  { t: 'narration', d: { narration_id: 'n_5512', tick: 412, covers_acts: ['a_88212', 'a_88213', 'a_88214'],
    text: 'You ask what he sees; before he can answer he is already moving as the eastern line buckles. Somewhere below, a horn.' } },
];

const PERSONAS = [
  'Fifty-three, a former staff sergeant who now runs the night shift on a loading dock. Precise about time to the point of rudeness. Comfortable giving orders, uneasy in conversations with no clear purpose.',
  'Early forties, teaches secondary maths and referees on weekends. Explains things in numbered steps whether or not you asked. Cannot let a wrong claim stand, which has cost him two friendships.',
  'Sixty-eight, retired from a job she will not name. Watches the street from a first-floor window and knows the delivery schedule of every van on it. Kind to strangers, guarded with neighbours.',
  'Twenty-nine, works nights in a hospital laundry and paints in the mornings. Speaks quietly and rarely first. Notices what people do with their hands.',
];
let personaIdx = 0;

const MEM = [
  'The mill road washed out; the crossing moved a mile north and nobody told the garrison.',
  'Hess countermanded the rotation twice in one week, then denied the second order.',
  'Ilse would not take coin for the tobacco, which meant she wanted something later.',
  'A horn from the eastern slope, twice — the signal for ground given, not for contact.',
  'The recruit from the coast asked why the fallback was never written down.',
];

const T = (name, category, description, source, calibrated, modes) =>
  ({ name, category, description, source, calibrated, modes: modes || ALL_MODES, writes_layers: ['action'] });
const C = (name, group, summary, emits, properties, required) =>
  ({ name, group, summary, emits, aliases: [], parameters: { type: 'object', properties }, required });

/* ── the mind, in miniature ───────────────────────────────────────────────────
 *
 * Keyed by address. A node with `doc` is a mapping and opens as fields; one
 * with `text` is prose and opens as text; one with neither is a place you walk
 * into. `notes` are the author's comments — the thing the field form shows
 * beside each input — and `stubborn` marks the one document that refuses a
 * field-by-field save, so the console's `cannot_patch` path is reachable.
 *
 * The root's children are the sections, which is why they have no parent in
 * their address. */
const MIND = {
  canon: { title: 'Canon' },
  'canon/ammo': {
    title: 'Ammo',
    blurb: 'What the guns eat, and what it costs',
    text: '# Ammo\n\nEvery round is machined, and nobody in the cities machines rounds any more.\n',
  },
  'canon/ammo/bolt': {
    title: 'Bolt',
    text: '# Bolt\n\nA hand-loaded slug. Cheap, loud, and it will jam a rail gun if you are\ndesperate enough to try it.\n',
  },
  'canon/ammo/slug': {
    title: 'Slug',
    text: '# Slug\n\nThe standard round. Scarce enough that a full magazine is a statement.\n',
  },
  responses: { title: 'Responses' },
  'responses/accept_then_move_on': {
    title: 'Accept then move on',
    blurb: 'accept',
    notes: {
      template: 'The frozen structural mode — its KV is loaded; the model decodes the NEXT turn into this once the section is selected.',
      examples: 'Provenance lead-ins — the context that PRODUCES the next (accepting) reply. FIXED SHAPE: 4 turns, user → assistant → user → assistant. Final assistant turn is the decode point.',
    },
    doc: {
      id: 'accept_then_move_on',
      category: 'accept',
      description: 'Accepting what the interlocutor offered, admitted, or refused, then letting the moment close without extracting more.',
      template: 'Accept what the interlocutor just offered, admitted, refused, or decided, and let the\nmoment close without demanding more.\n\nTone: settled, unhurried, generous, unbothered.\n',
      examples: [
        {
          note: 'Late apology, no toll charged for it.',
          turns: [
            { role: 'user', content: '"I\'m late — sorry, the train—" I stop myself, exhaling.\n' },
            { role: 'assistant', content: 'A small tip of their head, already unbothered — the seat beside them is patted once, an answer in itself.\n' },
            { role: 'user', content: '"Thank you for not making me grovel through the whole excuse."\n' },
            { role: 'assistant', thinking: 'They will take the thanks lightly and steer straight into the evening, so lateness never becomes a debt you owe.\n' },
          ],
        },
        {
          note: 'A boundary named plainly, respected without probing.',
          turns: [
            { role: 'user', content: '"Can we just— not talk about my ex tonight."\n' },
            { role: 'assistant', content: "The subject drops the instant it's named; their attention simply resettles on you.\n" },
          ],
        },
      ],
    },
  },
  'responses/admit_then_explain': {
    title: 'Admit then explain',
    blurb: 'admit',
    // The one that cannot be patched, so the console's refusal has something to
    // refuse. A real one is a document whose edit failed its own read-back.
    stubborn: true,
    doc: {
      id: 'admit_then_explain',
      category: 'admit',
      description: 'Owning the thing first, without the explanation doing the owning.',
      tags: ['fault', 'repair'],
      template: 'Say the thing you did. Then, and only then, say why.\n',
      examples: [],
    },
  },
  settings: { title: 'Settings' },
  // The projection schema is a collection *and* an entry: it reads whole, and
  // its layers are addressable underneath it. Two of the nine, with the shape
  // the real ones have — a nested budget, a summarisation prompt, and a list of
  // selection groups.
  'settings/projection': {
    title: 'Projection schema',
    text: 'default_policy:\n  preset: high_recall_scope\n\nlayers:\n  # ── World ──\n  - name: world\n    window: 8000\n',
  },
  'settings/projection/world': {
    title: 'World',
    blurb: 'the only cross-timeline layer',
    notes: { description: 'Ingested from the canon topics a world admits.' },
    doc: {
      name: 'world',
      description: 'Shared knowledge about the setting — places, factions, history.\n\nTHE ONLY CROSS-TIMELINE LAYER: one tree across every conversation.\n',
      window: 8000,
      score_threshold: 0.3,
      gather_scope: 'shared',
      decode_priority: 'low',
      ingest_unit: 'documents',
      budget: { priority: 70, max_percent: 20, adaptive: { gain: 2.0, max_percent: 40 } },
      summary: {
        turns: {
          max_tokens: 384,
          scope: 'union',
          assistant: {
            system_prompt: 'You compress documents about a world into one faithful digest.\n',
            user_prompt: 'Digest the documents above, keeping every name exactly.\n',
          },
        },
      },
      groups: [{ id: 'canon', selection: { kind: 'top_k', k: 6 }, budget: { priority: 100 } }],
    },
  },
  'settings/projection/beliefs': {
    title: 'Beliefs',
    doc: {
      name: 'beliefs',
      description: 'What the character holds to be true about the world and itself.\n',
      window: 4000,
      score_threshold: 0.4,
      gather_scope: 'conversation',
      decode_priority: 'normal',
      ingest_unit: 'beliefs',
      budget: { priority: 90, max_percent: 15 },
      groups: [{ id: 'held', selection: { kind: 'top_k', k: 5 }, budget: { priority: 100 } }],
    },
  },
};

/* The keys with a fixed vocabulary, mirroring the daemon's — and, like it,
 * offered only where the value is already one of them. */
const MIND_CHOICES = {
  gather_scope: ['conversation', 'shared'],
  decode_priority: ['low', 'normal', 'high'],
  on_corrupt_turn: ['drop_turn', 'drop_conversation'],
  kind: ['conversation', 'top_k'],
};

const mindNode = (id) => (id ? MIND[id] : { title: 'The mind' });
const mindChildren = (id) => {
  const prefix = id ? id + '/' : '';
  return Object.keys(MIND).filter(
    (k) => k.startsWith(prefix) && !k.slice(prefix.length).includes('/') && k !== id,
  );
};
/* A document as the text it would be stored as. Rough on purpose: the mock's
 * job is to give the text editor something real-shaped to open, not to be a
 * second YAML writer that can disagree with the daemon's. */
const mindText = (node) => {
  if (!node) return '';
  if (node.text != null) return node.text;
  if (!node.doc) return '';
  return Object.entries(node.doc)
    .map(([k, v]) => (typeof v === 'string' && v.includes('\n')
      ? `${k}: |\n${v.replace(/\n$/, '').split('\n').map((l) => '  ' + l).join('\n')}\n`
      : `${k}: ${JSON.stringify(v)}\n`))
    .join('');
};
const mindLabel = (key) => {
  const s = key.replace(/[_-]/g, ' ');
  return s.charAt(0).toUpperCase() + s.slice(1);
};
const mindKind = (key, v) => {
  if (typeof v === 'string') {
    if ((MIND_CHOICES[key] || []).includes(v)) return 'choice';
    return v.includes('\n') || v.length > 90 ? 'text' : 'line';
  }
  if (typeof v === 'number') return 'number';
  if (typeof v === 'boolean') return 'bool';
  if (Array.isArray(v)) {
    if (!v.length || v.every((i) => typeof i === 'string')) return 'list';
    if (v.every((i) => i && Array.isArray(i.turns))) return 'conversations';
    if (v.every((i) => i && typeof i === 'object')) return 'rows';
  }
  if (v && typeof v === 'object' && Object.keys(v).length) return 'group';
  return 'raw';
};

/* One field, the same shape the daemon sends — including the nesting, so the
 * recursive controls are reachable with no daemon. */
const mindField = (key, value, notes) => {
  const kind = mindKind(key, value);
  return {
    key,
    label: mindLabel(key),
    kind,
    value,
    note: (notes || {})[key] || null,
    readonly: key === 'id' || key === 'name',
    yaml: kind === 'raw' ? JSON.stringify(value, null, 2) : null,
    choices: kind === 'choice' ? MIND_CHOICES[key] : null,
    fields: kind === 'group'
      ? Object.entries(value).map(([k, v]) => mindField(k, v))
      : null,
    rows: kind === 'rows'
      ? value.map((row) => Object.entries(row).map(([k, v]) => mindField(k, v)))
      : null,
  };
};
/* The same shape the live client throws, so a caller branching on `e.error`
 * cannot tell the two apart. */
const mindErr = (error, detail, status) =>
  Object.assign(new Error(detail), { error, detail, status: status || 404 });

/* The admin's unpublished drafts, by path: whether the draft removes it. */
const MOCK_DRAFTS = new Map();
const drafted = (path, removed = false) => MOCK_DRAFTS.set(path, removed);

export const MockAPI = {
  /* The host's shape: the process's line at the top, npcd's own under
   * `tenants.npcd` — which is what `app.js` waits on. */
  async getStatus() {
    await sleep(60);
    return { state: 'ready', detail: '', started_at_ms: Date.now() - 3600000,
      build: 'npcd-mock', engine_connected: true, loading: null,
      model: { name: 'Qwen3.6-35B-A3B-AntiLoop', quant: 'Q4_K_M' },
      tenants: { npcd: { state: 'ready', loading: null, maintenance: null } } };
  },
  async getMe() {
    if (flag('loggedout')) return { role: 'unauthenticated' };
    return { role: 'creator', user_id: 'u_8812', unique_name: 'Wren', display: 'Johnathan',
      email: 'you@example.com',
      // No `npc_count` — see §8.3. A total of everything you own is the figure
      // that gives your hidden characters away.
      provider: 'google',
      profile: { description: 'Reads people quickly, talks slowly. Ex-surveyor, so tends to describe places by their edges.',
        gender: 'Male', history: 'Grew up on the coast. Came inland for work and stayed.',
        turn_index: 7, revision: 3 } };
  },
  async getProfile() { return (await this.getMe()).profile; },
  async putProfile(b) { return { ...(await this.getProfile()), ...b, revision: 4 }; },
  async putUniqueName(n) { return { ...(await this.getMe()), unique_name: n }; },
  /* Enough of them to exercise the chooser rather than a list of two: with
   * hundreds, anything that renders every revision at once is the wrong shape. */
  async getProfileHistory() {
    const live = await this.getProfile();
    const revs = [{ revision: live.revision, live: true, tombstoned_ms: null,
      preview: live.description.slice(0, 90) }];
    for (let r = live.revision - 1; r >= 0; r--) {
      revs.push({ revision: r, live: false,
        tombstoned_ms: Date.now() - (live.revision - r) * 36e5,
        preview: `Earlier wording, revision ${r}. Ex-surveyor; talks slowly.` });
    }
    return { revisions: revs };
  },
  async getProfileRevision(n) {
    const live = await this.getProfile();
    if (n === live.revision) return live;
    return { ...live, revision: n, tombstoned_ms: Date.now() - 36e5,
      description: `Earlier wording, revision ${n}. Ex-surveyor; talks slowly.` };
  },
  async restoreProfile(n) {
    const old = await this.getProfileRevision(n);
    return { ...old, revision: (await this.getProfile()).revision + 1, tombstoned_ms: null };
  },

  async listNpcs(f = {}) {
    await sleep(40);
    const tag = (f.tag || '').trim().toLowerCase();
    const items = NPCS.filter((n) => {
      // §8.3 — the entire discretion rule. Without a tag filter hidden NPCs are
      // omitted; with one they match like anything else.
      if (tag) { if (!n.tags.some((t) => t.toLowerCase().includes(tag))) return false; }
      else if (n.hidden) return false;
      if (f.state && f.state !== 'any' && n.state !== f.state) return false;
      if (f.world_id && n.world_id !== f.world_id) return false;
      if (f.q && !n.name.toLowerCase().includes(String(f.q).toLowerCase())) return false;
      return true;
    });
    return { items, next_cursor: null, has_more: false };
  },
  async getNpc(id) {
    const n = NPCS.find((x) => x.npc_id === id);
    if (!n) throw Object.assign(new Error('no such NPC'), { error: 'npc_not_found' });
    return n;
  },
  async createNpc(b) {
    const n = mk(String(Date.now()), b.name || 'New character', b.personality_id || 'loyal-soldier', 'Loyal Soldier',
      'idle', 0, 'healthy', 0.1, 60000, false, [], b.persona_description || '');
    NPCS.push(n); return n;
  },
  async patchNpc(id, b) { const n = await this.getNpc(id); Object.assign(n, b); return n; },
  async deleteNpc(id) { const i = NPCS.findIndex((x) => x.npc_id === id); if (i >= 0) NPCS.splice(i, 1); return null; },
  async setTags(id, tags) { (await this.getNpc(id)).tags = tags; return { ok: true }; },
  async setHidden(id, hidden) { (await this.getNpc(id)).hidden = hidden; return { ok: true }; },
  /* As the daemon does it: one character's Resume puts back what suspending
   * the whole cast found it in, or `idle`; resuming the whole cast resumes
   * only those that suspending it suspended. */
  async setSuspended(id, suspended) {
    const n = await this.getNpc(id);
    if ((n.state === 'suspended') !== suspended) {
      n.state = suspended ? 'suspended' : (n.suspended_from || 'idle');
      delete n.suspended_from;
    }
    return n;
  },
  async setAllSuspended(suspended) {
    const moved = NPCS.filter((n) => (suspended
      ? n.state !== 'suspended' && n.state !== 'tombstoned'
      : n.state === 'suspended' && n.suspended_from));
    moved.forEach((n) => {
      if (suspended) { n.suspended_from = n.state; n.state = 'suspended'; }
      else { n.state = n.suspended_from; delete n.suspended_from; }
    });
    return { suspended, changed: moved.length };
  },
  async getOwners() {
    await sleep(40);
    return {
      me: 'u_8812',
      accounts: [
        { user_id: 'u_8812', unique_name: 'wren', display: 'Johnathan', email: 'you@example.com' },
        { user_id: 'u_31c0', unique_name: 'boss', display: '', email: 'tests@example.com' },
      ],
      npcs: NPCS.map((n) => ({ npc_id: n.npc_id, name: n.name, world_id: n.world_id, owner_id: n.owner_id })),
    };
  },
  async setOwner(id, ownerId) { const n = await this.getNpc(id); n.owner_id = ownerId; return n; },
  async perceive(_id, events) { return { accepted: events.length, tick_scheduled: true, preempted: false }; },

  async getBeliefs() {
    return { beliefs: [
      { belief_id: 'hess_word', statement: 'Hess is a man of his word', confidence: 0.72, threshold: 0.85,
        disconfirmation: 0.30, origin: 'authored', under_pressure: true,
        history: [
          { at_world_ms: worldMs() - 86400000 * 40, confidence: 0.95 },
          { at_world_ms: worldMs() - 86400000 * 20, confidence: 0.93 },
          { at_world_ms: worldMs() - 86400000 * 5, confidence: 0.81 },
          { at_world_ms: worldMs(), confidence: 0.72 }] },
      { belief_id: 'north_road', statement: 'The northern road is passable in winter', confidence: 0.95,
        threshold: 0.60, disconfirmation: 0, origin: 'evidence', under_pressure: false, history: [] },
      { belief_id: 'orders', statement: 'An order given badly is still an order', confidence: 0.90,
        threshold: 0.95, disconfirmation: 0.05, origin: 'generated', under_pressure: false, history: [] },
    ] };
  },
  async authorBelief() { return { ok: true }; },
  async deleteBelief() { return null; },
  async getRelationships() {
    return { relationships: [
      { entity_id: 'hess', display: 'Commander Hess', trust: 0.6, affect: 0.2, familiarity: 0.9,
        last_contact_world_ms: worldMs() - 3600000, notes: 'Chain of command.' },
      { entity_id: 'ilse', display: 'Ilse', trust: 0.1, affect: 0.4, familiarity: 0.35,
        last_contact_world_ms: worldMs() - 86400000, notes: 'Sells him tobacco. Overcharges; both know it.' },
      { entity_id: 'wren', display: 'Wren', trust: 0.0, affect: 0.05, familiarity: 0.1,
        last_contact_world_ms: worldMs() - 600000, notes: 'New. Asks direct questions, which he respects.' },
    ] };
  },
  async setRelationship() { return { ok: true }; },
  async getAgency() {
    return { agency: [
      { strategy_id: 'hold_ridge', statement: 'Hold the eastern ridge until relieved', state: 'active',
        parent_id: null, children: ['watch_rotation', 'fallback_named'], salience: 0.88,
        progress_notes: ['Rotation set', 'Fallback to the mill agreed'] },
      { strategy_id: 'watch_rotation', statement: 'Keep a two-hour watch rotation', state: 'active',
        parent_id: 'hold_ridge', children: [], salience: 0.51, progress_notes: [] },
      { strategy_id: 'fallback_named', statement: 'Name a fallback before dark', state: 'finished',
        parent_id: 'hold_ridge', children: [], salience: 0.12, progress_notes: ['The mill'] },
    ] };
  },
  async getMemory() {
    return { items: Array.from({ length: 24 }, (_, i) => ({
      turn: 4412 - i, world_ms: worldMs() - i * 3600000, text: MEM[i % MEM.length], tokens: 120 + (i % 7) * 30 })),
      has_more: true };
  },
  async getModulation() { return { affect: -0.2, threat: 0.66, curiosity: 0.3 }; },
  async setModulation() { return { ok: true }; },

  async getSubstrate() {
    return { engine_connected: true, layers: [
      { layer: 'perception', conversation_count: 3, turn_count: 41, window: 16000 },
      { layer: 'action', conversation_count: 3, turn_count: 212, window: 16000 },
      { layer: 'agency', conversation_count: 1, turn_count: 6, window: 4000 },
      { layer: 'relationships', conversation_count: 2, turn_count: 14, window: 4000 },
      { layer: 'beliefs', conversation_count: 1, turn_count: 9, window: 4000 },
      { layer: 'memory', conversation_count: 38, turn_count: 4412, window: 8000 },
      { layer: 'interaction', conversation_count: 3, turn_count: 88, window: 16000 },
      { layer: 'environment', conversation_count: 2, turn_count: 24, window: 6000 },
      { layer: 'world', conversation_count: 11, turn_count: 88, window: 8000 },
      { layer: 'dreams', conversation_count: 3, turn_count: 42, window: 4000 },
    ] };
  },
  async getLayer(_id, layer) {
    const P = {
      perception: ['A horn, twice, from the eastern slope.', 'Wind off the ridge; the light going amber.',
        'The line east of the mill gives ground.', 'Movement in the treeline — two, maybe three.'],
      action: ['speak → "Quiet, so far."', 'face → east', 'move_to → ridge_east', 'observe → eastern_line'],
      memory: MEM, world: ['The crown courier has not come in eleven days.', 'Tolls on the north road doubled after the thaw.'],
      environment: ['The light goes amber and the wind drops.', 'Rain starts, fine and cold, from the west.'],
      dreams: ['You are crossing the muster hall and the floor gives like wet sand.',
        'Nobody else notices; they walk on it the way they always have.',
        'You keep your weight on your heels, and the board under you tilts toward the door.'],
    }[layer] || ['…'];
    return { layer, more: false, engine_connected: true, conversations: Array.from({ length: 3 }, (_, c) => ({
      timeline: 9000 - c, name: `npc-7-${layer}-${9000 - c}`,
      metadata: layer === 'dreams' ? { 'dream.assumption': 'that the floor will hold' } : {},
      turns: P.map((line) => ({ user: layer === 'dreams' ? 'Something you dreamt:' : 'What do you notice?', assistant: line })),
    })) };
  },
  async getProjection(_id, tick = 412) {
    return { tick: Number(tick), budget: { total: 16000, used: 15214 },
      system_prompt: { mood: 'tense', mood_spiked_at: Number(tick) - 3, template: 'battlefield_urgency',
        sections: ['identity_anchor', 'situation', 'concerns'] },
      layers: [
        { layer: 'perception', gathered: 8, available: 41, tokens: 4120, top_score: 0.94 },
        { layer: 'action', gathered: 5, available: 212, tokens: 2010, top_score: 0.81 },
        { layer: 'beliefs', gathered: 3, available: 9, tokens: 812, top_score: 0.88 },
        { layer: 'relationships', gathered: 2, available: 14, tokens: 540, top_score: 0.77 },
        { layer: 'agency', gathered: 1, available: 6, tokens: 260, top_score: 0.69 },
        { layer: 'memory', gathered: 11, available: 4412, tokens: 3180, top_score: 0.72 },
        { layer: 'world', gathered: 4, available: 88, tokens: 1290, top_score: 0.66 }],
      dropped: [{ layer: 'memory', turns: 6, reason: 'budget' }, { layer: 'world', turns: 9, reason: 'threshold' }] };
  },
  async getMonitor(_id, w = 100) {
    return { band: 'healthy', thresholds: { fixated: 0.35, runaway: 0.55 },
      overlap: Array.from({ length: w }, (_, i) => {
        const t = i / w;
        return { tick: 312 + i, value: +(0.12 + 0.1 * Math.abs(Math.sin(t * 6)) + 0.06 * t).toFixed(3) };
      }) };
  },

  /* Messaging a character on its handset.
   *
   * Kept in the mock so the console's Messages tab renders standalone. The
   * thread is held in memory here rather than invented per call, because the
   * one thing this page has to look right is a conversation *accumulating* —
   * a mock that returned a fresh pair of lines every poll would show the tab
   * working while hiding the only behaviour it has.
   */
  async getMessages(id) {
    mockThreads[id] = mockThreads[id] || [
      { from: 'Wren', text: 'Are you at a terminal, and what are you working on?' },
      { from: 'Maker-01', text: 'The third era. Two entries disagree about the same spring.' },
    ];
    return { messages: mockThreads[id], in_a_world: true, with: 'Maker-01', as: 'Wren' };
  },
  async sendMessage(id, text) {
    mockThreads[id] = mockThreads[id] || [];
    mockThreads[id].push({ from: 'Wren', text });
    return { sent: text, from: 'Wren', to: 'Maker-01', waiting_for_them: 1, can_reply: true };
  },

  /* The character's own Discord bot, held per character so connecting and
   * disconnecting show on the next read. A token the mock is handed is
   * "rejected" when it has no dots, the shape of a token pasted wrong, and
   * one that starts `nocontent.` connects a bot whose Message Content
   * intent is off, so the panel's line for that can be seen. */
  async getDiscord(id) {
    return mockBots[id] || { connected: false };
  },
  async connectDiscord(id, token) {
    await sleep(300);
    if (!String(token || '').includes('.')) {
      throw Object.assign(new Error('Discord rejected the token'),
        { error: 'discord_token_rejected', detail: 'Discord rejected the token', status: 400 });
    }
    const n = await this.getNpc(id);
    const intentOff = String(token).startsWith('nocontent.');
    mockBots[id] = {
      connected: true, application_id: '1300000000000000001', user_id: '1300000000000000002',
      username: n.name, connected_ms: Date.now(),
      invite_url: 'https://discord.com/oauth2/authorize?client_id=1300000000000000001&scope=bot&permissions=805424208',
      status: intentOff ? 'needs_content_intent' : 'online',
      ...(intentOff ? {} : { world: 'Life' }),
    };
    return mockBots[id];
  },
  async disconnectDiscord(id) {
    delete mockBots[id];
    return { connected: false };
  },

  /* The caller's own Discord link. A code the mock hands out links itself a
   * few seconds later, as if it had been sent to the bot, so the Profile
   * page's polling has something to find. */
  async linkDiscord() {
    await sleep(200);
    const code = String(Math.floor(Math.random() * 1e6)).padStart(6, '0');
    mockLink.pending = setTimeout(() => {
      mockLink.linked = { linked: true, username: 'wren', linked_ms: Date.now() };
    }, 4000);
    return { code, expires_ms: Date.now() + 10 * 60 * 1000, bots: ['Zen'] };
  },
  async getDiscordLink() {
    return mockLink.linked || { linked: false };
  },
  async unlinkDiscord() {
    clearTimeout(mockLink.pending);
    mockLink.linked = null;
    return { linked: false };
  },

  async listInteractions(id) {
    const base = { npc_id: id, interlocutor: { kind: 'operator', id: 'u_8812', display: 'Wren' }, state: 'live' };
    return { interactions: [
      { ...base, interaction_id: '4471028855119', mode: 'physical', idle_timeout_secs: 300,
        idle_remaining_secs: 252, act_count: 14, narration_count: 5, opened_world_ms: worldMs() - 900000 },
      { ...base, interaction_id: '4471028855120', mode: 'instant_message', idle_timeout_secs: 86400,
        idle_remaining_secs: 84200, act_count: 6, narration_count: 3, opened_world_ms: worldMs() - 3600000 },
    ] };
  },
  async openInteraction(id, spec) {
    return { interaction_id: String(Date.now()), npc_id: id, mode: spec.mode, state: 'live',
      interlocutor: spec.interlocutor || { kind: 'operator', id: 'u_8812', display: 'Wren' },
      idle_timeout_secs: 300, idle_remaining_secs: 300, act_count: 0, narration_count: 0,
      opened_world_ms: worldMs() };
  },
  async getInteraction(ix) {
    return { interaction_id: ix, npc_id: NPCS[0] ? NPCS[0].npc_id : '1', mode: 'physical', state: 'live',
      interlocutor: { kind: 'operator', id: 'u_8812', display: 'Wren' },
      idle_timeout_secs: 300, idle_remaining_secs: 252, act_count: 14, narration_count: 5,
      opened_world_ms: worldMs() - 900000 };
  },
  async inject() { return { ok: true }; },
  async endInteraction() { return null; },

  streamInteraction(ix, hh) {
    let i = 0, stop = false;
    if (hh.onOpen) hh.onOpen({ interaction_id: ix, mode: 'physical' });
    (async () => {
      while (!stop && i < SCRIPT.length) {
        const f = SCRIPT[i++];
        const fn = { act: hh.onAct, act_rendered: hh.onActRendered, tick: hh.onTick,
          narration: hh.onNarration, scene_image: hh.onSceneImage }[f.t];
        if (fn) fn({ ...f.d, world_ms: worldMs(), at_ms: Date.now() });
        await sleep(f.t === 'narration' ? 1000 : 620);
      }
    })();
    return { cancel: () => { stop = true; } };
  },

  // `q` narrows the listing, as the daemon's does. Nothing in this fixture is
  // `hidden`, so the whole-word reveal has nothing to reveal here — what the
  // argument buys is that the console's filter box is not dead against the
  // mock, which is the kind of difference that gets mistaken for a bug.
  async listWorlds(q) {
    const all = EMPTY ? [] : [{ world_id: 'ardh', name: 'Ardh', public: false,
      setting: 'A kingdom of hill villages on a northern frontier, three years after a war nobody won. Roads are unsafe after dark. The crown is distant and the garrisons are underpaid.',
      npc_count: NPCS.length, time: { world_ms: worldMs(), scale: 60, paused: false, year_offset: 217 },
      zoom_bands: ['strategic', 'regional', 'tactical', 'local'],
      templates: { responses: 'override', moods: 'default' } }];
    return { worlds: narrow(all, q, (x) => [x.world_id, x.name]) };
  },
  async getWorld(w) { return (await this.listWorlds()).worlds.find((x) => x.world_id === w); },
  async setWorld(w) { drafted(`worlds/${w}.yaml`); return { ok: true }; },
  async setWorldTime(w) { drafted(`worlds/${w}.yaml`); return { ok: true }; },
  async getWorldDiscord(w) {
    const listeners = Object.entries(mockBots).map(([id, b]) => ({
      listener: id, name: (NPCS.find((n) => n.npc_id === id) || {}).name || id, bot: b.username,
      invite_url: b.invite_url, servers: [{ guild_id: '600', name: 'Life' }],
    }));
    return { guild: mockWorldServers[w] || null, listeners };
  },
  async setWorldDiscord(w, s) {
    if (!mockBots[s.listener]) {
      const e = new Error('the listener needs a Discord bot of its own');
      e.detail = e.message;
      throw e;
    }
    mockWorldServers[w] = { guild_id: s.guild_id, name: 'Life', listener: s.listener };
    return { guild: mockWorldServers[w] };
  },
  async clearWorldDiscord(w) { delete mockWorldServers[w]; return { guild: null }; },
  async listPersonalities(q) {
    // Ids are slugs and the anchor is `anchor`, matching
    // `personalities/<id>.yaml`. Both were invented shapes — numbered rows and
    // a `core_identity` field that existed only on the wire — and a console
    // exercised against them is a console tested against nothing real.
    const P = (id, name, anchor, npc_count, doctrine_version, doctrine) => ({
      personality_id: id, name, anchor, npc_count, doctrine_version, doctrine,
      personality: {
        voice: 'Short sentences. Rank and role before names. Silence rather than a guess.',
        processing: 'Weight direct observation over second-hand intel. Distrust a plan with no named fallback.',
        under_pressure: 'Get narrower, not louder. Reduce the problem until one action is obviously next.',
      },
    });
    const all = [
      P('loyal-soldier', 'Loyal Soldier', 'Betrayal is unforgivable. Orders are a contract, not a request.', 3, 4,
        'Flank at 2:1 or not at all. Cross open ground only with a fallback named.'),
      P('merchant', 'Merchant', 'Every exchange is a relationship. Price is memory made numeric.', 1, 2,
        'Never the first number.'),
      P('commander', 'Commander', 'Position is read before people are. Loyalty is assessed, not assumed.', 1, 3,
        'Name a fallback before committing.'),
      P('gardener', 'Gardener', 'Things grow at their own rate. Patience is not passivity.', 1, 1,
        'Prune in the cold.'),
      P('drifter', 'Drifter', 'Attachment is a cost. Observation is free.', 2, 1,
        'Leave before asked.'),
    ];
    return { personalities: narrow(all, q, (x) => [x.personality_id, x.name]) };
  },
  async getPersonality(a) { return (await this.listPersonalities()).personalities.find((x) => x.personality_id === a); },
  async setPersonality(a) { drafted(`personalities/${a}.yaml`); return { ok: true }; },

  /* An admin's drafts: every save above lands here until it is published, the
   * way it does over a mind under git. */
  async getDrafts() {
    await sleep(40);
    return {
      keeps_drafts: true,
      drafts: [...MOCK_DRAFTS].map(([path, removed]) => ({ path, removed })),
    };
  },
  async publishDrafts() {
    await sleep(300);
    const paths = [...MOCK_DRAFTS.keys()];
    MOCK_DRAFTS.clear();
    return { published: paths.length ? '9f1c2a7e4b' : null, paths };
  },
  async syncDrafts() {
    await sleep(120);
    return { synced: 'up_to_date', conflicts: [] };
  },
  async discardDrafts() {
    await sleep(60);
    MOCK_DRAFTS.clear();
    return null;
  },

  /* The life ladder.
   *
   * The catalog is a real copy of the daemon's authoring table rather than an
   * invention, because the console builds its consequence form from it — a
   * fixture with different tool names would exercise a form that could never
   * be saved against the real thing.
   *
   * Every life here is UNSEEDED. That is the honest fixture: the interesting
   * half of this page is generation, which needs a card, and a mock plan full
   * of invented prose would put a life on screen that no daemon wrote and that
   * nothing could regenerate. The seed form is what the mock can truthfully
   * show. */
  async getLifeCatalog() {
    const T = (name, writes, description, params, required, example) =>
      ({ name, writes, description, params, required, example });
    return {
      tools: [
        T('form_belief', 'beliefs',
          'A conviction this episode produced, in the character\'s own voice.',
          ['statement', 'confidence', 'threshold'], ['statement'],
          '{"name":"form_belief","arguments":{"statement":"Hess burned the east granary","confidence":0.9}}'),
        T('form_relationship', 'relationships',
          'Someone this episode put into the character\'s life, and how they stand afterwards.',
          ['entity_id', 'display', 'trust', 'affect', 'familiarity', 'notes'], ['entity_id'],
          '{"name":"form_relationship","arguments":{"entity_id":"prof-lim","display":"Professor Lim"}}'),
        T('revise_relationship', 'relationships',
          'A relationship this episode moved. Only the named dials change.',
          ['entity_id', 'trust', 'affect', 'familiarity', 'notes'], ['entity_id'],
          '{"name":"revise_relationship","arguments":{"entity_id":"hess","trust":-0.7}}'),
        T('leave_intent', 'agency',
          'A standing intention this episode left the character with.',
          ['intent', 'until'], ['intent'],
          '{"name":"leave_intent","arguments":{"intent":"finish the doctorate on her own terms"}}'),
      ],
      cadences: [
        { value: 'quiet', label: 'quiet', instruction: 'Mark defining days sparingly.' },
        { value: 'even', label: 'even', instruction: 'Spread the defining days across the whole life.' },
        { value: 'early', label: 'formed early', instruction: 'Concentrate them in the first third.' },
        { value: 'late', label: 'formed late', instruction: 'Let the last third carry them.' },
        { value: 'punctuated', label: 'punctuated', instruction: 'Long flat runs broken by tight clusters.' },
      ],
      phases: [
        { value: 'story', label: 'Writing the life story', unit: 'story' },
        { value: 'years', label: 'Laying out the years', unit: 'years' },
        { value: 'months', label: 'Writing the months', unit: 'months' },
        { value: 'days', label: 'Writing the defining days', unit: 'days' },
      ],
    };
  },
  async getLife(who) { return { who, plan: null }; },
  /* The writes report the absence rather than pretending. A fixture that
   * answered `{ok:true}` would leave somebody believing they had seeded a life
   * that no daemon has. */
  async setLifeSeed() { throw noEngine('write a life'); },
  async setLifeNode() { throw noEngine('edit a life'); },
  async narrateLifeNode() { throw noEngine('narrate a life'); },
  async addLifeDay() { throw noEngine('add a day'); },
  async removeLifeDay() { throw noEngine('remove a day'); },
  async setLifeConsequences() { throw noEngine('set consequences'); },
  async generateLife() { throw noEngine('generate a life'); },
  async getLifeJob() { return null; },
  async cancelLife() { throw noEngine('cancel a generation'); },

  async getTurn(_id, layer, turn) {
    const US = '<|im_start|>user\n', IE = '<|im_end|>\n', AS = '<|im_start|>assistant\n';
    const bodies = {
      perception: ['A horn, twice, from the eastern slope.', 'Wind off the ridge; the light going amber.',
        'The line east of the mill gives ground.', 'Movement in the treeline — two, maybe three.'],
      action: ['speak → "Quiet, so far."', 'face → east', 'move_to → ridge_east', 'observe → eastern_line'],
      beliefs: ['Hess countermanded the rotation twice, then denied the second order. Disconfirmation on "a man of his word" now 0.30 of a 0.85 threshold.',
        'The northern road held through the thaw. Confidence unchanged at 0.95.',
        'An order given badly is still an order — nothing this week tested it.',
        'No new evidence bearing on any standing belief.'],
      memory: MEM, world: ['The crown courier has not come in eleven days.', 'Tolls on the north road doubled after the thaw.'],
    }[layer] || ['The light goes amber and the wind drops.'];
    const user = layer === 'action' ? 'tick 412' : 'Scope';
    const assistant = bodies[turn % bodies.length];
    const ul = Math.max(1, Math.round(user.length / 4)), al = Math.max(1, Math.round(assistant.length / 4));
    // `kv: null` = ethereal — recorded, but not in this turn's own K/V grid.
    const segments = [
      { kind: 'glue', marker: 'user_start', kv: null },
      { kind: 'user', text: user, kv: { offset: 0, len: ul } },
      { kind: 'glue', marker: 'im_end', kv: { offset: ul, len: 2 } },
      { kind: 'glue', marker: 'assistant_start', kv: { offset: ul + 2, len: 3 } },
    ];
    if (layer === 'action') {
      segments.push({ kind: 'thinking', kv: null,
        text: 'The line is giving. Say the reassuring thing, then move — she can follow or not.' });
    }
    segments.push({ kind: 'assistant', text: assistant, kv: { offset: ul + 5, len: al } });
    segments.push({ kind: 'glue', marker: 'im_end', kv: null });
    return { layer, turn, user, assistant, tokens: ul + al,
      text: US + user + IE + AS + assistant, layout: { segments } };
  },
  async probe(_id, text) {
    const q = (text || '').trim();
    const qn = q.length;
    let seed = 1; for (let i = 0; i < q.length; i++) seed += q.charCodeAt(i);
    const jit = (k) => ((seed * k) % 97) / 97;
    const T = (kind, layer, label, base, k, tokens, body) => {
      const score = Math.round((base + jit(k) * 380) * Math.min(1.6, 1 + qn / 220));
      return { kind, layer, label, score, tokens, selected: score > 520, text: body };
    };
    const tiles = [
      T('turn', 'perception', 'A horn, twice, from the eastern slope.', 940, 3, 96,
        'The signal for ground given, not for contact. Second in an hour.'),
      T('belief', 'beliefs', 'Hess is a man of his word', 880, 5, 128,
        'confidence 0.72 · disconfirmation 0.30 / 0.85 — under pressure'),
      T('summary', 'memory', 'summary #412 (compresses turns 388–411)', 720, 7, 180,
        'The week the rotation was countermanded twice; the fallback was never written down.'),
      T('relationship', 'relationships', 'Commander Hess', 610, 11, 84,
        'trust +0.60 · affect +0.20 · familiarity 0.90 — chain of command'),
      T('section', 'system', 'mood · tense', 540, 13, 104,
        'Clipped. Attention divided — part of you is elsewhere, and it shows in what you leave unfinished.'),
      T('turn', 'action', 'move_to → ridge_east', 430, 17, 64, 'intent: get to the ridge before the line folds'),
      T('section', 'system', 'response · battlefield_urgency', 380, 19, 128,
        'Answer in short, load-bearing sentences. Lead with the thing that changes what they do next.'),
      T('turn', 'world', 'The crown courier has not come in eleven days.', 210, 23, 72,
        'World fact, shared across every character in Ardh.'),
    ].sort((a, b) => b.score - a.score);
    await sleep(90);
    return { query_tokens: Math.ceil(qn / 4), budget: { total: 16000, would_use: 15214 }, tiles };
  },

  async getWorldCollections() {
    const S = (id, category, tokens, examples, template) => ({ id, category, tokens, examples, template });
    return { collections: [
      { name: 'response', folder: 'responses/', rule: 'named(selector: response) · locked',
        locked: false, source: 'world override',
        description: 'The structural mode of a reply. Selected once at interaction start by top-k provenance match, then frozen for the entire decode.',
        sections: [
          S('battlefield_urgency', 'combat', 128, 3, 'Answer in short, load-bearing sentences. Lead with the thing that changes what they do next. No preamble.'),
          S('military_briefing', 'combat', 142, 3, 'Situation, then assessment, then recommendation, in that order. Name uncertainties explicitly.'),
          S('merchant_negotiation', 'social', 156, 4, 'Never name the first number. Acknowledge what they want before saying what it costs.'),
          S('casual_conversation', 'social', 118, 3, "Follow the other person's thread. Volunteer detail only when asked or genuinely surprising."),
          S('whispered_conspiracy', 'social', 134, 2, 'Short clauses. Assume you may be overheard. Say the dangerous part last and least directly.'),
          S('storytelling', 'social', 148, 3, 'Set the scene before the event. One concrete sensory anchor per beat, never the same one twice.'),
        ] },
      { name: 'mood', folder: 'moods/', rule: 'named(selector: mood) · spiking',
        locked: false, source: 'defaults',
        description: 'Event-driven and threshold-gated, not drifting. Holds its register until provenance scores a different one above the spike threshold at a barrier, then snaps.',
        sections: [
          S('confident', 'affect', 96, 2, 'Certain, unhurried. Declaratives. No hedging.'),
          S('tense', 'affect', 104, 2, 'Clipped. Attention divided — part of you is elsewhere, and it shows in what you leave unfinished.'),
          S('grieving', 'affect', 112, 2, 'Slower. Ordinary things take effort to name.'),
          S('analytical', 'affect', 98, 2, 'Structure first. Enumerate before you conclude.'),
          S('guarded', 'affect', 101, 2, 'Answer the question asked and no more.'),
        ] },
      { name: 'situation', folder: 'situations/', rule: 'top-k 2', locked: false, source: 'defaults',
        description: 'The current mission, strategy and perception state, surfaced only when relevant.',
        sections: [
          S('under_orders', 'framing', 88, 1, 'You have a standing order and a named fallback.'),
          S('unsupervised', 'framing', 84, 1, 'Nobody is watching. What you do now is yours.'),
        ] },
    ] };
  },
  async getPersonalityCollections() {
    const S = (id, category, tokens, examples, template) => ({ id, category, tokens, examples, template });
    return { collections: [
      { name: 'identity_anchor', folder: 'identities/<name>/anchor.yaml', rule: 'always-visible',
        locked: true, source: 'personality',
        description: 'The always-on compressed self. Structurally resident — it never competes for the gather budget, because it is the prefix the budget is read inside.',
        sections: [S('anchor', 'identity', 186, 0,
          'You are a soldier before you are anything else. An order is a contract. Betrayal is not a setback, it is a category.')] },
      { name: 'identity', folder: 'identities/<name>/*.yaml', rule: 'top-k 3',
        locked: true, source: 'personality',
        description: 'Detail facets of the same self, surfaced only when relevant to the exchange.',
        sections: [
          S('voice', 'identity', 132, 2, 'Short sentences. Rank and role before names. Silence rather than a guess.'),
          S('processing', 'identity', 148, 2, 'Weight direct observation over second-hand intel. Distrust a plan with no named fallback.'),
          S('history', 'identity', 164, 1, 'Twenty years in, three campaigns, one of them the kind nobody writes down.'),
          S('under_pressure', 'identity', 121, 2, 'Get narrower, not louder. Reduce the problem until one action is obviously next.'),
        ] },
      { name: 'doctrine', folder: 'doctrine.yaml', rule: 'always-visible',
        locked: false, source: 'personality · evolves',
        description: 'The one part of the shared layer designed to change. Aggregated from strategic learning across every NPC of this type, then published as a version.',
        sections: [S('current', 'doctrine', 142, 0, 'Flank at 2:1 or not at all. Cross open ground only with a fallback named.')] },
    ] };
  },
  /* ── the authored corpus ──────────────────────────────────────────────────
   *
   * A miniature mind: two sections, a topic with an overview and entries under
   * it, and one response section with the shape the real ones have. Enough that
   * the browser, the text editor, the field form and the conversation editor
   * are all reachable with no daemon — including the two refusals the console
   * branches on, `not_fields` and `cannot_patch`, which are the paths a mock
   * that only ever succeeds would leave untested.
   *
   * Addresses, never paths, exactly as the daemon has it: nothing here knows
   * where a file would live or which extension it would take. */
  async mindList(id) {
    await sleep(60);
    const node = mindNode(id);
    if (!node) throw mindErr('not_found', 'no such place');
    return {
      id: id || '',
      title: node.title,
      has_text: node.doc != null || node.text != null,
      scoped: false,
      children: mindChildren(id).map((cid) => {
        const c = MIND[cid];
        const count = mindChildren(cid).length;
        return {
          id: cid,
          title: c.title,
          // Anything holding something is a collection, whether or not it also
          // has text of its own — a canon topic has both, and so does the
          // projection schema.
          kind: count ? 'collection' : 'entry',
          count,
          chars: mindText(c).length,
          has_text: c.doc != null || c.text != null,
          blurb: c.blurb || null,
        };
      }),
    };
  },

  /* A portrait upload, accepted and forgotten. The fixture has no store, so it
   * gives back an id shaped like a real one — enough for the create flow to
   * finish without a daemon, which is what `?mock=1` is for. */
  /* `origin` rides with the bytes, as it does live: the create step draws a
   * portrait through the image guest and sends it here, and it has to be
   * recorded as generated or the character could never be redrawn. */
  async putPortrait(id, file, origin) {
    await sleep(120);
    if (!file || !/^image\//.test(file.type || '')) {
      throw Object.assign(new Error('that is not an image'), { error: 'not_an_image' });
    }
    return {
      npc_id: id,
      portrait: { image_id: '00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff.png', origin: origin || 'uploaded' },
    };
  },

  async getWorldKnowledge() {
    await sleep(60);
    return (await this.mindList('canon')).children;
  },

  async mindEntry(id) {
    await sleep(60);
    const node = mindNode(id);
    if (!node || (node.doc == null && node.text == null)) {
      throw mindErr('not_found', 'nothing written here');
    }
    const text = mindText(node);
    return { id, title: node.title, text, chars: text.length };
  },

  async saveMindEntry(id, text, world, isNew) {
    await sleep(90);
    let node = mindNode(id);
    // `isNew` refuses to land on something that already exists, which is what
    // separates an add from a save.
    if (isNew) {
      if (node) throw mindErr('name_taken', 'something is already called that', 409);
      const name = id.split('/').pop();
      node = MIND[id] = { title: name.charAt(0).toUpperCase() + name.slice(1).replace(/[_-]/g, ' ') };
    }
    if (!node) throw mindErr('not_found', 'no such place');
    // Saving text over a document that has fields drops the field view, which
    // is what editing the file itself means.
    delete node.doc;
    node.text = text;
    drafted(id);
    return { id, title: node.title };
  },

  async deleteMindEntry(id) {
    await sleep(90);
    const node = mindNode(id);
    if (!node) throw mindErr('not_found', 'no such place');
    delete node.doc;
    delete node.text;
    drafted(id, true);
    return null;
  },

  async mindFields(id) {
    await sleep(60);
    const node = mindNode(id);
    if (!node) throw mindErr('not_found', 'no such place');
    if (!node.doc) {
      throw mindErr('not_fields', 'this document is not a set of fields, so it opens as text', 422);
    }
    return {
      id,
      title: node.title,
      fields: Object.entries(node.doc).map(([key, value]) =>
        mindField(key, value, node.notes)),
    };
  },

  async saveMindFields(id, values) {
    await sleep(90);
    const node = mindNode(id);
    if (!node || !node.doc) throw mindErr('not_found', 'no such place');
    if (node.stubborn) {
      throw mindErr(
        'cannot_patch',
        'this document could not be edited field by field without rewriting it',
        409,
      );
    }
    node.doc = { ...values };
    drafted(id);
    return { id, title: node.title };
  },

  /* Push streams, on a timer. Same contract as the live socket — backlog
   * first, then one frame at a time, and a handle that stops it — so the pane
   * has no idea which side it is talking to. */
  subscribeLogs(onLine, onState) {
    const l = (ts, level, target, msg) => ({ ts, level, target, msg });
    const backlog = [
      l('06:14:02', 'INFO', 'npcd', 'npcd ready — mock backend, no engine loaded'),
      l('06:14:02', 'INFO', 'npcd::api', 'router mounted: 45 routes'),
      l('06:14:03', 'DEBUG', 'substrate', '9 layers declared, 3 collections resolved'),
      l('06:14:09', 'INFO', 'scheduler', 'wave slice 2000ms · admission window 4'),
      l('06:14:11', 'DEBUG', 'tick', 'npc …4281 gate 0.42 → tick scheduled'),
      l('06:14:11', 'TRACE', 'projection', 'gather: 34 turns, 15214/16000 tok, 6 dropped (budget)'),
      l('06:14:12', 'INFO', 'narrator', 'rendered a_88211 in 214ms'),
      l('06:14:14', 'WARN', 'image', 'queue depth 2 — waiting for VRAM headroom'),
      l('06:14:19', 'DEBUG', 'tick', 'npc …4283 preempted (salience 0.91)'),
      l('06:14:20', 'WARN', 'monitor', 'npc …4283 overlap 0.38 → band=fixated'),
      l('06:14:22', 'INFO', 'scheduler', 'batch composition: 3 npcs / decode'),
      l('06:14:26', 'ERROR', 'image', 'job_img_1 abandoned: relief exhausted before slot claim'),
      l('06:14:31', 'DEBUG', 'persistence', 'checkpoint written · 41 records · 812 KiB'),
    ];
    const more = [
      ['DEBUG', 'tick', 'npc …4281 gate 0.42 → tick scheduled'],
      ['TRACE', 'projection', 'gather: 31 turns, 14880/16000 tok, 4 dropped (budget)'],
      ['INFO', 'narrator', 'rendered a_88211 in 197ms'],
      ['DEBUG', 'persistence', 'checkpoint written · 38 records · 764 KiB'],
      ['WARN', 'monitor', 'npc …4283 overlap 0.39 → band=fixated'],
      ['INFO', 'scheduler', 'batch composition: 3 npcs / decode'],
      ['DEBUG', 'tick', 'npc …4285 idle → heartbeat deferred 90s'],
      ['ERROR', 'image', 'job_img_2 abandoned: relief exhausted before slot claim'],
    ];
    backlog.forEach(onLine);
    if (onState) onState('live');
    let n = 0;
    const t = setInterval(() => {
      const [level, target, msg] = more[n % more.length];
      const s = 6 * 3600 + 14 * 60 + 34 + (++n) * 3;
      onLine(l(clock(s), level, target, msg));
    }, 1400);
    return { close: () => clearInterval(t) };
  },

  subscribeEvents(onEvent, onState) {
    const ids = ['1', '3', '4', '6'].map((k) => '1023774991477293428' + k);
    if (onState) onState('live');
    let n = 0;
    const t = setInterval(() => {
      const id = ids[++n % ids.length];
      onEvent(n % 3 === 0
        ? { type: 'npc.tick', npc_id: id, pending_events: n % 7, state: 'ticking' }
        : { type: 'npc.monitor', npc_id: id, overlap: 0.11 + (n % 5) * 0.04,
            band: n % 5 === 4 ? 'fixated' : 'healthy' });
    }, 2600);
    return { close: () => clearInterval(t) };
  },

  async listTools() {
    return { uncalibrated: 1, tools: [
      T('speak', 'speech', 'Say something. Carries intent, not words — the narrator renders it.', 'generic', true),
      T('send_image', 'messaging', 'Send a picture to a named interlocutor. Messaging modes only.', 'generic', true, ['instant_message']),
      T('move_to', 'movement', 'Move to a named location.', 'generic', true),
      T('face', 'movement', 'Turn to face a direction or entity.', 'generic', true),
      T('follow', 'movement', 'Follow an entity.', 'generic', true),
      T('flee', 'movement', 'Break contact and withdraw.', 'generic', true),
      T('gesture', 'gesture', 'Perform a visible gesture.', 'generic', true),
      T('express', 'gesture', 'Show an expression.', 'generic', true),
      T('observe', 'attention', 'Direct attention at something.', 'generic', true),
      T('listen', 'attention', 'Attend to sound.', 'generic', true),
      T('inspect', 'attention', 'Examine an object closely.', 'generic', true),
      T('greet', 'social', 'Acknowledge someone.', 'generic', true),
      T('offer', 'social', 'Offer something.', 'generic', true),
      T('refuse', 'social', 'Decline.', 'generic', true),
      T('threaten', 'social', 'Make a threat.', 'generic', true),
      T('note_concern', 'internal', 'Record a concern. No observable trace.', 'generic', true),
      T('set_intent', 'internal', 'Set a standing intent.', 'generic', true),
      T('broadcast_strategy', 'internal', 'Write upward to the strategy layer.', 'generic', true),
      T('wait', 'meta', 'Do nothing this tick.', 'generic', true),
      T('end_interaction', 'meta', 'Close the interaction.', 'generic', true),
      T('open_gate', 'extension', 'Open a named gate in the world.', 'extension', false),
    ] };
  },
  async calibrateTools() { return { job_id: 'job_cal_1', tools: ['open_gate'] }; },

  /* Pulse. The fixture's job here is to exercise the view's shapes — a
   * preempted tick beside a quiet one, a character mid-batch, a fade counter
   * that is not zero — because those are the states that are hard to reach on a
   * live daemon exactly when you are trying to lay the page out. */
  async pulse(o) {
    const ticks = [
      { npc_id: 1, tick: 41, at_ms: 610000, world_ms: 51_840_000, cause: 'quiet',
        perceived: ['Time passes quietly. Nothing demands you.'], acts: [],
        heartbeat_ms: 120000, inbox_after: 0, ms_ago: 96_000 },
      { npc_id: 2, tick: 42, at_ms: 612400, world_ms: 51_842_000, cause: 'pending',
        perceived: ['Hess says to you: "Where is the ledger?"'], acts: [],
        heartbeat_ms: 32000, inbox_after: 0, ms_ago: 41_000 },
      { npc_id: 1, tick: 43, at_ms: 615100, world_ms: 51_845_000, cause: 'preempted',
        perceived: ['You are hurt: a crossbow bolt through the left shoulder, badly',
                    'You overhear someone nearby say: "That is the one."'],
        acts: [], heartbeat_ms: 4000, inbox_after: 0, ms_ago: 2_100 },
    ];
    const id = o && o.npc_id;
    return { ticks: id ? ticks.filter((t) => t.npc_id === Number(id)) : ticks,
             ready: true, population: 2 };
  },
  /* Takes the feed's query, as the live one does: the route reads `npc_id` and
   * `all`, so a mock that ignored them would show the console behaving in a way
   * the daemon does not. */
  async pulseCensus(o) {
    const characters = [
      { npc_id: 1, readiness: 'preempted', inbox_depth: 2, heartbeat_ms: 4000,
        ticks: 43, events_seen: 51, window_turns: 24, window_cap: 24, faded: 118, day: 3,
        acted_ms_ago: 2_400 },
      { npc_id: 2, readiness: 'quiet', inbox_depth: 0, heartbeat_ms: 120000,
        ticks: 12, events_seen: 12, window_turns: 6, window_cap: 24, faded: 0, day: 3,
        acted_ms_ago: 96_000 },
    ];
    const id = o && o.npc_id;
    return { ready: true, may_see_all: true, showing_all: !!(o && o.all),
             names: { 1: 'Perrin Vastwood', 2: 'Wyneth Vayne' },
             characters: id ? characters.filter((c) => c.npc_id === Number(id)) : characters };
  },
  /* Two characters in one room and one elsewhere, because the interesting
   * shape is company: a room with two people in it is the case the panel
   * exists to make visible. */
  async pulseWorld() {
    return {
      may_see_all: true,
      moments: [{ world_id: 'battle-cities', moments: 1204, paused: false }],
      bound: { 'npc-1': '1', 'npc-2': '2' },
      worlds: [{
        world_id: 'battle-cities',
        bodies: 2,
        rooms: [
          { area: 'vault-command', area_name: 'the command level', node: 'command-room',
            name: 'the command room', kind: 'work',
            who: [{ body: 'npc-1', name: 'Perrin Vastwood', holding: null, going_to: null },
                  { body: 'npc-2', name: 'Wyneth Vayne', holding: null, going_to: 'anteroom' }] },
          { area: 'vault-command', area_name: 'the command level', node: 'anteroom',
            name: 'the anteroom', kind: 'social', who: [] },
          { area: 'vault-casting', area_name: 'the casting level', node: 'band-one',
            name: 'band one', kind: 'work', who: [] },
        ],
      }],
    };
  },
  /* A turn that thinks, one that only acts, and one that only speaks. */
  async npcPrompt(_id) {
    const turn = (index, text) => ({ kind: 'turn', name: 'primary_conversation', timeline: 7, index, text });
    return { token_count: 0, pieces: [
      { kind: 'section', name: 'system_open', text: '<|im_start|>system\n' },
      turn(0, '<|im_start|>user\nHess says to you: "Where is the ledger?"<|im_end|>\n'
        + '<|im_start|>assistant\n<think>\nHe should not have it before the count is done.\n</think>\n\n'
        + '<tool_call>\n{"name": "refuse", "arguments": {"intent": "handing over the ledger"}}\n</tool_call><|im_end|>\n'),
      turn(1, '<|im_start|>user\n<tool_response>\nYou refuse.\n</tool_response>\n\nThe room is quiet.<|im_end|>\n'
        + '<|im_start|>assistant\n<think>\n\n</think>\n\n'
        + '<tool_call>\n{"name": "run", "arguments": {"command": "std/wait.py --most 20m", "background": true}}\n</tool_call><|im_end|>\n'),
      turn(2, '<|im_start|>user\nYou are hurt: a crossbow bolt through the left shoulder.<|im_end|>\n'
        + '<|im_start|>assistant\n<think>\n\n</think>\n\nEnough. Hold the door.<|im_end|>\n'),
    ] };
  },
  async npcWindow(_id) {
    return {
      cap: 24, faded: 118, empty: false,
      turns: [
        { speaker: 'world', at_ms: 51_840_000, replaces: null,
          text: 'Hess says to you: "Where is the ledger?"' },
        { speaker: 'npc', at_ms: 51_840_400, replaces: null,
          text: '→ refuse — handing over the ledger' },
        { speaker: 'world', at_ms: 51_845_000, replaces: null,
          text: 'You are hurt: a crossbow bolt through the left shoulder, badly' },
      ],
    };
  },
  async npcMission(_id) {
    return {
      on_mission: true,
      mission: {
        prompt: 'Go to the foundry and scan the breaker panel. Find out what state it is in, then come back to the table in the muster hall and report exactly what you read.',
        open: true,
        origin: { kind: 'lodged', by: 'operator' },
        todo: [
          { text: 'go to the foundry', done: true, outcome: 'achieved', reports: false },
          { text: 'scan the breaker panel and read its state', done: true, outcome: 'thwarted', reports: false },
          { text: 'go back to the table and report it', done: false, outcome: null, reports: true },
        ],
        answer: null,
        report: null,
      },
    };
  },
  async npcScan(_id) {
    const address = 'http://local/tower/bridge-console~0';
    const needs = [
      { name: 'action', ty: 'string', required: true, about: 'what the tower does' },
      { name: 'x', ty: 'integer', required: false, about: 'grid column to relocate to' },
    ];
    const survey = {
      stations: [{
        name: 'bridge console', address,
        state: ['standing', 'shields down'],
        verbs: [{ address: address + '/command_tower', verb: 'command_tower', needs }],
        can: ['relocate', 'raise shields'],
        reading: { tower: { posture: 'standing', shields: false } },
      }],
      threads: ['Pax: 1 unread.'],
      lately: 'Pax came in.',
    };
    return {
      survey,
      prose: 'Here you can work:\n- Bridge console: standing, shields down. You can `invoke` `' +
        address + '/command_tower` (needs action) — the tower can relocate, raise shields.\n' +
        'To act on one, `invoke` its address.\nOn your phone:\n- ' + survey.threads[0] +
        '\nTo read them, `read`.\nLately: Pax came in.',
    };
  },
  async getJournal(_id) {
    const day = 86_400_000;
    const at = (d, hh, mm) => d * day + (hh * 60 + mm) * 60_000;
    const entries = [
      { id: 1, from_turn: 2, to_turn: 17, from_ms: at(3, 9, 5), to_ms: at(3, 9, 40),
        span: '[14 Jun 2187, 09:05–09:40]',
        claims: [
          { text: 'Hess asked me where the ledger is.', cite: [4], kind: 'heard', perishable: true, typed: null, corrected: false },
          { text: 'I refused and kept the ledger.', cite: [5], kind: 'did', perishable: false, typed: null, corrected: false },
        ],
        intend: ['Hide the ledger before Hess comes back'],
        opened: [{ id: 1, text: 'Hess knows the ledger exists' }], resolved: [] },
      { id: 2, from_turn: 18, to_turn: 33, from_ms: at(3, 10, 2), to_ms: at(3, 10, 31),
        span: '[14 Jun 2187, 10:02–10:31]',
        claims: [
          { text: 'A crossbow bolt hit my left shoulder.', cite: [21], kind: 'observed', perishable: true, typed: null, corrected: false },
          { text: 'Hess is armed and will not stop at asking.', cite: [21], kind: 'inferred', perishable: true, typed: null, corrected: false },
          { text: 'I am in the anteroom.', cite: [24], kind: 'observed', perishable: true,
            typed: { subject: 'me', attribute: 'location', value: 'anteroom' }, corrected: true },
        ],
        intend: ['Get to the infirmary', 'Tell Wyneth what Hess did'],
        opened: [{ id: 2, text: 'Who else knows about the ledger?' }], resolved: [1] },
    ];
    const kept = entries.filter((e) => !forgottenEntries.has(e.id));
    return {
      written: 2, in_prompt: kept.map((e) => e.id), covered_to: 33, looked_to: 33,
      drafting: false,
      open: [{ id: 2, text: 'Who else knows about the ledger?' }],
      entries: kept,
      drafts: [
        { from_turn: 18, to_turn: 33, turns: 16, took_ms: 4210, result: 'wrote', detail: null, entry: 2, rounds: 1,
          checks: [{ claim: 'I am in the anteroom.', verdict: 'corrected', kind: 'observed' }] },
        { from_turn: 2, to_turn: 17, turns: 16, took_ms: 3120, result: 'wrote', detail: null, entry: 1, rounds: 1, checks: [] },
      ],
    };
  },
  async forgetJournalEntry(id, entry) {
    if (![1, 2].includes(Number(entry)) || forgottenEntries.has(Number(entry))) {
      throw Object.assign(new Error('no such entry'), { error: 'no_such_entry', status: 404 });
    }
    forgottenEntries.add(Number(entry));
    return this.getJournal(id);
  },

  async operations() {
    return { worlds: { 'battle-cities': mockOps } };
  },
  async editOperation(_wid, oid, body) {
    const op = mockOps.find((o) => o.id === Number(oid));
    if (!op) throw Object.assign(new Error('no such operation'), { error: 'no_operation', status: 404 });
    if (body.name != null) op.name = body.name;
    if (body.objective != null) op.objective = body.objective;
    if (body.brief != null) {
      if (!op.waiting_brief) {
        throw Object.assign(new Error('its mission is not waiting at the table, so its brief is set'),
          { error: 'bad_edit', status: 422 });
      }
      op.waiting_brief = body.brief;
    }
    return op;
  },
  async cancelOperation(_wid, oid, why) {
    const op = mockOps.find((o) => o.id === Number(oid));
    if (!op || op.finished) throw Object.assign(new Error('not running'), { error: 'not_running', status: 409 });
    Object.assign(op, { state: 'cancelled', step: null, finished: true, why: why || 'called off by an operator', waiting_brief: null });
    return { cancelled: op.id };
  },
  async stepOperation(_wid, oid, step) {
    const op = mockOps.find((o) => o.id === Number(oid));
    if (!op) throw Object.assign(new Error('no such operation'), { error: 'no_operation', status: 404 });
    if (!op.steps.some((s) => s.name === step)) {
      throw Object.assign(new Error(`the workflow \`${op.workflow}\` has no step \`${step}\``),
        { error: 'not_moved', status: 409 });
    }
    Object.assign(op, { step, state: 'running', finished: false, why: null, waiting_brief: null, round: op.round + 1 });
    return { operation: op.id, step };
  },
  async retryOperation(_wid, oid) {
    const op = mockOps.find((o) => o.id === Number(oid));
    if (!op || !op.retry) {
      throw Object.assign(new Error('that operation has no publish waiting to be tried again'),
        { error: 'not_waiting', status: 409 });
    }
    op.retry = null;
    return { operation: op.id, offered: true };
  },
  async operationDocument(_wid, oid) {
    const op = mockOps.find((o) => o.id === Number(oid));
    if (!op || op.state === 'failed' || (op.step === 'write' && !op.history.length)) {
      throw Object.assign(
        new Error('neither the record nor the operation holds the document — it was never committed, or the operation\'s work was discarded'),
        { error: 'no_document', status: 404 });
    }
    const text = `# ${op.name}\n\nThe draft ${op.name} wrote, as it stands.`;
    return {
      path: op.document,
      where: op.published ? 'record' : 'operation',
      words: text.split(/\s+/).length,
      text,
    };
  },
  async reviewDocument(path) {
    const id = mockOps.reduce((m, o) => Math.max(m, o.id), 0) + 1;
    const workflow = /^layers\/life\//.test(path) ? 'life-event' : /^layers\/stories\//.test(path) ? 'story' : 'correction';
    mockOps.unshift({
      id, name: 'Operation Grey Bearing', objective: 'Review ' + path, workflow, steps: STORY_STEPS,
      step: 'read', state: 'running', finished: false, round: 0, send_backs: 0,
      generator: 'operator', target: 'doc:' + path, document: path, carrying: null, carrying_name: null,
      history: [], why: null, waiting_brief: null,
    });
    return { path, workflow, opened: [{ world: 'battle-cities', operation: id }] };
  },
  async commandTable(open) {
    return { open, called: open ? 3 : 0 };
  },
  async draftJournal(_id) {
    throw Object.assign(new Error('nothing new to draft'), { error: 'nothing_to_draft', status: 409 });
  },
  async pulseInject(id, line) {
    if (line.startsWith('/') && !/^\/(say|overhear|see|notice|map|hurt|urgent|wake|sleep)\b/.test(line)) {
      throw Object.assign(new Error('no command `' + line.split(/\s/)[0].slice(1) + '`'),
        { error: 'bad_command', status: 400 });
    }
    return { delivered: true, command: line.startsWith('/') ? line.slice(1).split(/\s/)[0] : 'say',
             salience: 0.6, preempts: /^\/(hurt|urgent|wake)\b/.test(line),
             prose: line.replace(/^\/\w+\s*/, '') };
  },
  async listCommands() {
    return { commands: [
      C('say', 'narration', 'Speak as yourself', 'interaction_event', { text: { type: 'string', description: 'What you say' } }, ['text']),
      C('act', 'narration', 'Perform a physical action', 'interaction_event', { action: { type: 'string', description: 'What you do' } }, ['action']),
      C('scene', 'narration', 'Describe the environment', 'environment_event', { description: { type: 'string' } }, ['description']),
      C('cue', 'narration', 'Force the NPC to act (it does not deliberate)', 'interaction_event', { character: { type: 'string' }, action: { type: 'string' } }, ['action']),
      C('beat', 'narration', 'Steer the narration. Operator-only; never shown to a participant.', 'interaction_event', { description: { type: 'string' } }, ['description']),
      C('damage', 'combat', 'Apply damage to the NPC', 'perception', {
        amount: { type: 'integer', minimum: 1, maximum: 100, description: 'Hit points' },
        source: { type: 'string', description: 'What caused it' },
        location: { type: 'string', enum: ['head', 'torso', 'left_arm', 'right_arm', 'leg'] },
        severity: { type: 'number', minimum: 0, maximum: 1, default: 0.5 } }, ['amount']),
      C('danger', 'combat', 'Raise the perceived threat level', 'perception', { level: { type: 'number', minimum: 0, maximum: 1 } }, ['level']),
      C('daybreak', 'world', 'Advance the world clock to dawn', 'environment_event', {}, []),
      C('weather', 'world', 'Change the weather', 'environment_event', {
        kind: { type: 'string', enum: ['clear', 'rain', 'fog', 'snow', 'storm'] },
        intensity: { type: 'number', minimum: 0, maximum: 1, default: 0.5 } }, ['kind']),
      C('enter', 'world', 'Someone enters the scene', 'perception', { who: { type: 'string' }, from: { type: 'string' } }, ['who']),
      C('give', 'social', 'Hand the NPC an object', 'perception', { item: { type: 'string' }, from: { type: 'string' } }, ['item']),
      C('open_gate', 'extension', 'Open a named gate (registered by the game)', 'environment_event', { gate_id: { type: 'string' } }, ['gate_id']),
    ] };
  },

  /* Named before described, as the daemon does. The list cycles rather than
   * repeating one fixture, because the create step's whole point is that a
   * second press gives a different character. */
  async generateName(b) {
    await sleep(400);
    const names = ['Ursula Ved', 'Aelis Maelstrom', 'Hess Corran', 'Tam Sorrel', 'Ivo Renn'];
    return {
      name: names[personaIdx % names.length],
      seed: 5150 + personaIdx,
      world_id: (b && b.world_id) || '',
      personality_id: (b && b.personality_id) || '',
    };
  },

  async generateDescription() { await sleep(650); return { description: PERSONAS[personaIdx++ % PERSONAS.length], seed: 88213 + personaIdx }; },

  /* Streamed like the daemon streams it, at roughly the rate it decodes.
   *
   * Word by word rather than all at once: the mock is what the create page's
   * appearance is developed against, and a mock that resolved instantly would
   * make a layout that jumps as text arrives look fine right up until it met a
   * real card. The load pause is short because the real one is — the model swap
   * measures ~0.3s. */
  async generateDescriptionStream(b, onEvent) {
    const description = PERSONAS[personaIdx++ % PERSONAS.length];
    if (onEvent) onEvent({ event: 'loading' });
    await sleep(300);
    const parts = description.match(/\S+\s*/g) || [];
    for (const part of parts) {
      await sleep(28);
      if (onEvent) onEvent({ event: 'token', text: part });
    }
    return { event: 'done', description, tokens: parts.length, seed: 88213 + personaIdx,
             world_id: (b && b.world_id) || '', personality_id: (b && b.personality_id) || '' };
  },

  /* The daemon's shape: progress while it draws, then the bytes. Not a job to
   * poll — it used to answer a queued job id, which nothing ever polled. A 2x2
   * PNG stands in for the draw so the create step's preview has something real
   * to paint.
   *
   * The steps are emitted on the same schedule the real guest reports them —
   * `steps` denoise units against a total of `steps + 1`, then the decode — so a
   * bar built against this mock is a bar that behaves live. Getting that wrong
   * is how a progress UI ends up looking right in development and jumping from
   * 0 to 100 against the daemon. */
  async generateImage(b, onEvent) {
    // A reference draw runs a fraction of the budget, so the mock reports a
    // fraction of the steps — a bar built against a mock that always ran the
    // full count would look right here and jump against the daemon.
    const hold = b && b.reference ? Math.min(0.95, b.reference_hold ?? 0.45) : 0;
    const asked = (b && b.steps) || 8;
    const steps = hold > 0 ? Math.max(Math.min(8, asked), Math.round(asked * (1 - hold))) : asked;
    const total = steps + 1;
    if (onEvent) onEvent({ event: 'loading' });
    await sleep(400);
    if (hold > 0) {
      if (onEvent) onEvent({ event: 'step', done: 0, total, what: 'reading the reference' });
      await sleep(200);
    }
    for (let done = 1; done <= steps; done++) {
      await sleep(90);
      if (onEvent) onEvent({ event: 'step', done, total, what: 'denoising' });
    }
    if (onEvent) onEvent({ event: 'step', done: steps, total, what: 'decoding' });
    await sleep(500);
    // The size and seed come back as asked, because the Images page reads them
    // off the response rather than off its own request — a mock that answered a
    // fixed 2×2 made the caption disagree with the controls and the "reuse
    // seed" button repeat a number nothing had drawn.
    return {
      event: 'done',
      width: (b && b.width) || 512,
      height: (b && b.height) || 512,
      seed: b && b.seed != null ? b.seed : 4242,
      png_base64:
        'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAF0lEQVR4nGP8z8Dwn4GBgYGJAQ0'
        + 'AACPPAQhKfeMLAAAAAElFTkSuQmCC',
    };
  },
  /* Lifting a background. The mock hands the picture straight back, because
   * there is nothing to flood-fill in a 2×2 placeholder — what it exercises is
   * the page's own path: the button, the checkerboard, and the toggle back. */
  async cutout(b) {
    await sleep(400);
    return { png_base64: b.png_base64, width: 512, height: 512, lifted: 0.71 };
  },

  /* The shape the daemon answers with: one co-resident image guest, or none.
   * It used to offer three checkpoints with `loaded: false` on all of them,
   * which is a picker over things that could not be picked — the daemon has
   * never had a model *catalogue*, it has a guest that is configured or is not.
   * `vram_gib` is null for the same reason it is on the live route: the guest
   * claims span ground per drain, sized from the jobs in it. */
  async listImageModels() {
    return { models: [{
      id: 'guest-image',
      display: 'Z-Image-Turbo (co-resident)',
      vram_gib: null,
      loaded: true,
      default: true,
    }], resident_between_drains: false };
  },
  async generatePortrait(id) {
    await sleep(1400);
    return { ...(await this.getNpc(id)), portrait: { image_id: 'ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100.png', origin: 'generated', seed: 42 } };
  },
  async getImageQueue() { return { depth: 2, position: 1, state: 'waiting_for_vram', next_run_eta: null }; },
  imageUrl: () => null,
};
