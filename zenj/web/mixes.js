// The sets recorded, for the admins to take away.

import { ask, el } from '/files/dom.js';

let list = null;
let timer;

function size(bytes) {
  return bytes < 1e9 ? `${Math.max(1, Math.round(bytes / 1e6))} MB` : `${(bytes / 1e9).toFixed(1)} GB`;
}

// `mix 2026-12-31 14-00-00.flac` began on that day, at that time.
function began(name) {
  const m = /^mix (\d+)-(\d+)-(\d+) (\d+)-(\d+)/.exec(name);
  if (!m) return name;
  const at = new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]);
  return at.toLocaleString([], { weekday: 'long', day: 'numeric', month: 'long', hour: 'numeric', minute: '2-digit' });
}

async function look() {
  clearTimeout(timer);
  const all = await ask('mixes');
  if (!list) return;
  if (all) {
    const row = (r) => el('li', {},
      el('div', {}, el('b', {}, began(r.name)),
        el('span', {}, r.recording ? `${size(r.bytes)} so far, still recording` : size(r.bytes))),
      el('a', { class: 'button', href: `/api/mixes/${encodeURIComponent(r.name)}`, download: r.name },
        r.recording ? 'Download so far' : 'Download'));
    list.replaceChildren(...(all.length ? all.map(row) : [el('li', { class: 'why' }, 'Nothing is recorded yet.')]));
  }
  timer = setTimeout(look, 10000);
}

export const mixes = {
  show(root) {
    list = el('ul', { class: 'songs' });
    root.append(el('section', { class: 'card' }, el('h2', {}, 'The sets, recorded'),
      el('p', { class: 'why' }, 'Every set is recorded from its start to its stop, in full quality (FLAC, about half a GB an hour). One still being recorded can be taken as far as it has come.'), list));
    look();
  },
  hide() {
    clearTimeout(timer);
    list = null;
  },
};
