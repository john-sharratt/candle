// The set's controls, for the admins: only what makes sense as the night
// stands is shown. What cannot be taken back is asked about first.

import { ask, el, say, text } from '/dj/files/dom.js';

let waiting = false;
let at = null;
let night = null;

async function press(body) {
  if (waiting) return;
  waiting = true;
  draw();
  const came = await ask('set', 'POST', body);
  if (came) say(came.said);
  waiting = false;
  draw();
}

// Ask before doing: `fields` are read by their names when they say yes.
function sure(title, why, yes, body, ...fields) {
  const box = el('dialog', { class: 'card sure' });
  const form = el('form', { method: 'dialog', onsubmit: () => {
    press({ ...body, ...Object.fromEntries(new FormData(form)) });
  } },
  el('h2', {}, title), el('p', { class: 'why' }, why), ...fields,
  el('div', { class: 'row' },
    el('button', { type: 'button', class: 'quiet', onclick: () => box.close() }, 'Cancel'),
    el('button', { class: 'button' }, yes)));
  box.append(form);
  box.addEventListener('close', () => box.remove());
  document.body.append(box);
  box.showModal();
}

function source() {
  return el('label', {}, 'Songs from', el('select', { name: 'source' },
    el('option', { value: 'tidal' }, 'TIDAL'), el('option', { value: 'spotify' }, 'Spotify')));
}

function stereo() {
  if (!night.stereo) return 'The stereo is not answering.';
  return night.stereo.on
    ? `The stereo is ON at ${night.stereo.db} dB: this will be heard.`
    : 'The stereo is in standby and stays that way: nothing will be heard until someone turns it on.';
}

const BUTTONS = {
  open: ['Open rekordbox', () => press({ do: 'open' })],
  start: ['Start ZenJ', () => sure('Start the set?', `ZenJ takes the decks for the real night. ${stereo()}`, 'Start', { do: 'start' }, source()), 'button'],
  rehearse: ['Rehearse…', () => sure('Rehearse the night?', `ZenJ plays the night from the time you pick, as if it were New Year’s Eve. ${stereo()}`, 'Rehearse', { do: 'rehearse' },
    el('label', {}, 'From', el('input', { type: 'time', name: 'from', value: '20:00', required: true })), source())],
  skip: ['Skip to next', () => press({ do: 'skip' }), 'button'],
  another: ['Pick another next', () => press({ do: 'another' })],
  back: ['Give back to ZenJ', () => press({ do: 'back' }), 'button'],
  lend: ['Take over', () => press({ do: 'lend' })],
  again: ['Restart set', () => sure('Restart the set?', 'Everything counts as not played yet. This song plays on, and mixes into the new first one.', 'Restart', { do: 'again' })],
  stop: ['Stop', () => sure('Stop the music?', 'Both decks stop at once and ZenJ lets go of them.', 'Stop', { do: 'stop' }), 'stop'],
};

// Which buttons the night `n` has a use for.
function useful(n) {
  if (!n.rekordbox) return ['open'];
  const stop = n.decks.some((d) => d.playing) || n.rehearsal ? ['stop'] : [];
  if (n.lent) return ['back', 'stop'];
  if (n.hands === 'human') return ['start', 'rehearse', ...stop];
  return ['skip', 'another', 'lend', 'again', 'stop'];
}

function draw() {
  if (!at || !night) return;
  const use = useful(night);
  for (const [name, b] of Object.entries(at.buttons)) {
    b.hidden = !use.includes(name);
    b.disabled = waiting || ((name === 'skip' || name === 'another') && !night.next);
  }
  text(at.busy, waiting ? 'One moment…' : '');
}

export const controls = {
  show() {
    const buttons = Object.fromEntries(Object.entries(BUTTONS).map(
      ([name, [label, onclick, kind]]) => [name, el('button', { class: kind, onclick, hidden: true }, label)]));
    at = { buttons, busy: el('p', { class: 'why', role: 'status' }) };
    return el('section', { class: 'card controls' },
      el('p', { class: 'eyebrow' }, 'The set'),
      el('div', { class: 'row' }, ...Object.values(buttons)), at.busy);
  },
  hear(n) {
    night = n;
    draw();
  },
};
