// Who has signed in, for the admins, who say which of them come in and which
// may ask for songs.

import { ask, el } from '/files/dom.js';

let list = null;
let asking = null;

async function place(p, role, button) {
  button.disabled = true;
  draw(await ask('people', 'POST', { id: p.id, role }));
  button.disabled = false;
}

function buttons(p) {
  const to = (role, says, props = {}) => el('button', { ...props, onclick: (e) => place(p, role, e.currentTarget) }, says);
  if (p.role === 'admin') return [el('span', { class: 'chip' }, 'admin')];
  if (p.role === 'waiting') return [to('viewer', 'Let in', { class: 'button' })];
  const asks = p.role === 'contributor';
  return [
    to(asks ? 'viewer' : 'contributor', asks ? 'May ask for songs' : 'Let them ask for songs', { 'aria-pressed': String(asks) }),
    to('waiting', 'Remove', { 'aria-label': `Remove ${p.name}` }),
  ];
}

function draw(all) {
  if (!all || !list) return;
  list.replaceChildren(...all.map((p) => el('li', {},
    el('div', {}, el('b', {}, p.name || 'Someone'), el('span', {}, p.email)),
    ...buttons(p))));
}

export const people = {
  show(root) {
    asking = null;
    list = el('ul', { class: 'songs people' });
    root.append(el('section', { class: 'card' }, el('h2', {}, 'Who is here'),
      el('p', { class: 'why' }, 'Someone new waits until you let them in to look and listen. Remove sends them back to waiting.'), list));
  },
  // Read again whenever more or fewer wait.
  hear(n) {
    if (n.asking === asking) return;
    asking = n.asking;
    ask('people').then(draw);
  },
  hide() { list = null; },
};
