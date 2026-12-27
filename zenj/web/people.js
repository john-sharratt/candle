// Who has signed in, for the admins, who say which of them may ask for songs.

import { ask, el } from '/dj/files/dom.js';

let list;

function draw(all) {
  if (!all || !list) return;
  const row = (p) => el('li', {},
    el('div', {}, el('b', {}, p.name || 'Someone'), el('span', {}, p.email)),
    p.role === 'admin'
      ? el('span', { class: 'chip' }, 'admin')
      : el('button', {
        'aria-pressed': String(p.role === 'contributor'),
        onclick: async () => draw(await ask('people', 'POST', { id: p.id, contributor: p.role !== 'contributor' })),
      }, p.role === 'contributor' ? 'May ask for songs' : 'Let them ask for songs'));
  list.replaceChildren(...all.map(row));
}

export const people = {
  show(root) {
    list = el('ul', { class: 'songs' });
    root.append(el('section', { class: 'card' }, el('h2', {}, 'Who is here'),
      el('p', { class: 'why' }, 'Everyone can look. Let someone ask for songs with the button beside them.'), list));
    ask('people').then(draw);
  },
  hide() { list = null; },
};
