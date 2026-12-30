// The set's controls, for the admins: only what makes sense as the night
// stands is shown. What cannot be taken back is asked about first.

import { ask, el, say, text } from '/files/dom.js';
import { stereo } from '/files/stereo.js';

let waiting = false;
let at = null;
let night = null;

async function press(body) {
  if (waiting) return;
  waiting = true;
  if (body.do === 'skip') say('Skipping…');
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

function house() {
  const heard = night.aloud ? 'The stereo is on: this will be heard.' : 'The stereo stays off: hear it with Listen live, or switch the stereo on.';
  return `The TV comes on, the lights follow the music and rekordbox opens. ${heard} Stop puts everything back.`;
}

const BUTTONS = {
  open: ['Open rekordbox', () => press({ do: 'open' })],
  start: ['Start ZenJ', () => sure('Start the set?', `ZenJ plays the real night. ${house()}`, 'Start', { do: 'start' }, source()), 'button'],
  rehearse: ['Rehearse…', () => sure('Rehearse the night?', `ZenJ plays the night from the time you pick, as if it were New Year’s Eve. ${house()}`, 'Rehearse', { do: 'rehearse' },
    el('label', {}, 'From', el('input', { type: 'time', name: 'from', value: '20:00', required: true })), source())],
  resume: ['Play on', () => press({ do: 'resume' }), 'button'],
  pause: ['Pause', () => press({ do: 'pause' })],
  skip: ['Skip to next', () => press({ do: 'skip' }), 'button'],
  another: ['Pick another next', () => press({ do: 'another' })],
  back: ['Give back to ZenJ', () => press({ do: 'back' }), 'button'],
  lend: ['Take over', () => press({ do: 'lend' })],
  again: ['Restart set', () => sure('Restart the set?', 'Everything counts as not played yet. This song plays on, and mixes into the new first one.', 'Restart', { do: 'again' })],
  stop: ['Stop', () => sure('Stop the set?', 'Both decks stop at once. The lights, the TV and the stereo go back as they were, and rekordbox closes.', 'Stop', { do: 'stop' }), 'stop'],
};

const BUSY = {
  starting: 'Starting: the TV, the lights and rekordbox are being made ready.',
  stopping: 'Putting the house back as it was.',
};

// Which buttons the night `n` has a use for.
function useful(n) {
  if (n.set === 'starting') return ['stop'];
  if (n.set === 'stopping') return [];
  const stop = n.set === 'on' || n.decks.some((d) => d.playing) || n.rehearsal ? ['stop'] : [];
  if (!n.rekordbox) return ['start', 'rehearse', 'open', ...stop];
  if (n.paused) return ['resume', 'stop'];
  if (n.lent) return ['back', ...(n.live ? ['pause'] : []), 'stop'];
  if (n.hands === 'human') return ['start', 'rehearse', ...stop];
  return ['skip', 'another', ...(n.live ? ['pause'] : []), 'lend', 'again', 'stop'];
}

function draw() {
  if (!at || !night) return;
  const use = useful(night);
  for (const [name, b] of Object.entries(at.buttons)) {
    b.hidden = !use.includes(name);
    b.disabled = waiting || ((name === 'skip' || name === 'another') && !night.next);
  }
  text(at.busy, waiting ? 'One moment…' : BUSY[night.set] || (night.paused ? 'Paused.' : coming(night)));
}

// The mix about to begin or under way, in words, counted down: a skip is seen
// to be on its way.
function coming(n) {
  const from = n.mix && n.decks.find((d) => d.number === n.mix.from);
  if (!from || typeof from.beat !== 'number' || !from.bpm) return '';
  const s = Math.ceil(((n.mix.start - from.beat) * 60) / from.bpm);
  if (s > 20) return '';
  return s > 0 ? `The next song comes in, in ${s} s.` : 'The next song is coming in.';
}

export const controls = {
  show() {
    const buttons = Object.fromEntries(Object.entries(BUTTONS).map(
      ([name, [label, onclick, kind]]) => [name, el('button', { class: kind, onclick, hidden: true }, label)]));
    at = { buttons, busy: el('p', { class: 'why', role: 'status' }) };
    return el('section', { class: 'card controls' },
      el('p', { class: 'eyebrow' }, 'The set'),
      el('div', { class: 'row' }, ...Object.values(buttons), stereo.show()), at.busy);
  },
  hear(n) {
    night = n;
    draw();
    stereo.hear(n);
  },
};
