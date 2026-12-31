// What the television shows, switched by the admins: ZenJ's scenes, or Battle
// Cities behind them. It stands until the night's hours next change it.

import { ask, el, say } from '/files/dom.js';

let game = null;
let scenes = null;
let waiting = false;

function draw(on) {
  game.setAttribute('aria-pressed', String(!on));
  scenes.setAttribute('aria-pressed', String(on));
}

async function press(to) {
  if (waiting) return;
  waiting = true;
  draw(to);
  const came = await ask('tv', 'POST', { scenes: to });
  if (came) say(to ? 'The TV goes to the ZenJ visuals.' : 'The TV goes to Battle Cities.');
  waiting = false;
}

export const tv = {
  show() {
    game = el('button', { onclick: () => press(false) }, 'Battle Cities');
    scenes = el('button', { onclick: () => press(true) }, 'ZenJ visuals');
    return el('div', { class: 'tv', role: 'group', 'aria-label': 'On the TV' }, el('span', {}, 'On the TV'), game, scenes);
  },
  hear(n) {
    if (game && !waiting) draw(n.tv_scenes);
  },
};
