// The stereo's switch, for the admins. A set plays with it off until it is
// switched on here.

import { ask, el, say } from '/files/dom.js';

let button = null;
let waiting = false;
let on = false;

function draw() {
  if (!button) return;
  button.disabled = waiting;
  button.setAttribute('aria-pressed', String(on));
  if (waiting) button.textContent = 'Stereo: one moment…';
  else button.textContent = on ? '🔊 Turn the stereo off' : '🔇 Turn the stereo on';
}

async function press() {
  waiting = true;
  draw();
  const came = await ask('stereo', 'POST', { on: !on });
  if (came) {
    on = !on;
    say(came.said);
  }
  waiting = false;
  draw();
}

export const stereo = {
  show() {
    button = el('button', { onclick: press });
    draw();
    return button;
  },
  hear(n) {
    if (!waiting) on = n.aloud;
    draw();
  },
};
