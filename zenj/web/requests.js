// The songs asked for, and, for a contributor, the search that asks for one.

import { ask, el, say } from '/dj/files/dom.js';
import { may } from '/dj/files/app.js';

let at = {};
let last = '';
let typing;

async function search() {
  const q = at.query.value.trim();
  if (q.length < 2) {
    at.hits.replaceChildren();
    return;
  }
  const hits = await ask(`songs?q=${encodeURIComponent(q)}`);
  if (!hits || !at.query || at.query.value.trim() !== q) return;
  const row = (h) => el('li', {},
    el('div', {}, el('b', {}, h.title), el('span', {}, h.artist)),
    h.played
      ? el('span', { class: 'chip' }, 'played')
      : el('button', { onclick: (e) => want(h, e.currentTarget) }, 'Ask'));
  at.hits.replaceChildren(...(hits.length ? hits.map(row) : [el('li', { class: 'why' }, 'Nothing by that in tonight’s library.')]));
}

async function want(h, button) {
  button.disabled = true;
  if (await ask('requests', 'POST', { id: h.id })) {
    say(`${h.title}: ZenJ will work it into the mix.`);
    at.query.value = '';
    at.hits.replaceChildren();
  } else button.disabled = false;
}

export const requests = {
  show(root, n) {
    last = '';
    at = { list: el('ul', { class: 'songs' }) };
    if (may(n, 'contributor')) {
      at.hits = el('ul', { class: 'songs hits' });
      at.query = el('input', {
        type: 'search', placeholder: 'A song or an artist', 'aria-label': 'Search tonight’s songs',
        maxlength: '100', autocomplete: 'off',
        oninput: () => { clearTimeout(typing); typing = setTimeout(search, 250); },
      });
      root.append(el('section', { class: 'card' }, el('h2', {}, 'Ask for a song'), at.query, at.hits));
    } else {
      root.append(el('section', { class: 'card' }, el('h2', {}, 'Want to ask for a song?'),
        el('p', { class: 'why' }, 'Find John or Yen: they can let you.')));
    }
    root.append(el('section', { class: 'card' }, el('h2', {}, 'In the queue'), at.list));
  },

  hear(n) {
    const now = JSON.stringify(n.requests);
    if (now === last) return;
    last = now;
    const row = (r) => el('li', {},
      el('div', {}, el('b', {}, r.title), el('span', {}, r.artist)),
      el('span', { class: 'by' }, r.by),
      r.mine || may(n, 'admin')
        ? el('button', { class: 'quiet', 'aria-label': `Let ${r.title} go`, onclick: () => ask(`requests/${r.id}`, 'DELETE') }, 'Remove')
        : null);
    at.list.replaceChildren(...(n.requests.length
      ? n.requests.map(row)
      : [el('li', { class: 'why' }, 'Nobody has asked for anything yet.')]));
  },

  hide() {
    clearTimeout(typing);
    at = {};
  },
};
