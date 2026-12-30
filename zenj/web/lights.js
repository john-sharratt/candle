// The lights over the house's floor, each in the colour its bulb is told this
// instant, and, for an admin, the modes and the stereo's volume.

import { ask, el, fit, say, text } from '/files/dom.js';
import { may } from '/files/app.js';
import { stereo as sound } from '/files/stereo.js';

const STANDS = {
  on: 'Following the music', off: 'Off', dim: 'Dim', bright: 'Bright', house: 'The house’s own',
};
const MODES = { off: 'Off', dim: 'Dim', bright: 'Bright', on: 'Party' };

let at = {};
let floor = null;
let source = null;
let colours = [];
let trying = null;

function bounds(f) {
  const xs = [];
  const ys = [];
  const put = (x, y) => { xs.push(x); ys.push(y); };
  for (const w of f.walls) { put(...w.from); put(...w.to); }
  for (const l of f.lights) put(...l.at);
  if (!xs.length) return null;
  const pad = f.walls.length ? 30 : 160;
  const [x, y] = [Math.min(...xs) - pad, Math.min(...ys) - pad];
  return { x, y, w: Math.max(...xs) + pad - x, h: Math.max(...ys) + pad - y };
}

async function plan() {
  clearTimeout(trying);
  floor = (await ask('floor')) || null;
  if (!at.canvas) return;
  at.empty.hidden = Boolean(floor && floor.lights.length);
  if (!floor) trying = setTimeout(plan, 10000);
}

function outline(g, o) {
  g.beginPath();
  if (o.rect) g.roundRect(o.rect[0], o.rect[1], o.rect[2], o.rect[3], 6);
  else g.arc(o.circle[0], o.circle[1], o.circle[2], 0, Math.PI * 2);
}

async function set(to) {
  if ((await ask('lights', 'POST', { to })) !== undefined) say(`Lights: ${MODES[to].toLowerCase()}.`);
}

// The stereo follows the slider as it is dragged: one ask at a time, each for
// where the slider is by then, so it is never sent through a queue of places
// the slider has left.
let turning = false;
let wanted = null;
async function turn(db) {
  wanted = db;
  if (turning) return;
  turning = true;
  while (wanted !== null) {
    const to = wanted;
    wanted = null;
    at.held = Date.now();
    await ask('stereo', 'POST', { db: to });
  }
  turning = false;
}

export const lights = {
  show(root, n) {
    colours = [];
    at = {
      canvas: el('canvas', { class: 'floor', role: 'img', 'aria-label': 'The lights over the floor' }),
      empty: el('p', { class: 'empty' }, 'The house has not said where its lights are yet.'),
      stands: el('b'),
    };
    const side = el('aside', { class: 'side' });
    const card = el('section', { class: 'card' }, el('p', { class: 'eyebrow' }, 'Lights'), at.stands);
    if (may(n, 'admin')) {
      at.modes = Object.fromEntries(Object.entries(MODES).map(
        ([to, name]) => [to, el('button', { onclick: () => set(to) }, name)]));
      card.append(el('div', { class: 'switch' }, ...Object.values(at.modes)));
    }
    side.append(card);
    at.sound = el('p', { class: 'why' });
    const stereo = el('section', { class: 'card' }, el('p', { class: 'eyebrow' }, 'Stereo'), at.sound);
    if (may(n, 'admin')) {
      stereo.append(sound.show());
      at.db = el('output', { class: 'big' });
      at.volume = el('input', {
        type: 'range', min: '-80', step: '0.5', 'aria-label': 'Volume in decibels',
        oninput: () => {
          at.held = Date.now();
          text(at.db, `${at.volume.value} dB`);
          turn(Number(at.volume.value));
        },
      });
      stereo.append(at.db, at.volume);
    }
    side.append(stereo);
    root.append(el('div', { class: 'house' }, at.canvas, at.empty), side);
    plan();
    source = new EventSource('/api/lights');
    source.onmessage = (m) => {
      const next = JSON.parse(m.data);
      // Lights heard of after the floor was asked for: it is asked for again.
      if (next.length && !floor) plan();
      colours = next;
    };
  },

  hear(n) {
    text(at.stands, n.lights ? STANDS[n.lights] : 'Not listening');
    for (const [to, b] of Object.entries(at.modes || {})) {
      b.disabled = !n.lights;
      b.setAttribute('aria-pressed', String(n.lights === to));
    }
    if (at.volume) sound.hear(n);
    const s = n.stereo;
    text(at.sound, !s ? 'Not answering' : s.on ? `On${s.input ? `, playing ${s.input}` : ''}${s.db === null ? '' : ` at ${s.db} dB`}` : 'In standby');
    if (at.volume) {
      at.volume.hidden = at.db.hidden = !s || !s.on;
      if (s && !(at.held > Date.now() - 4000)) {
        at.volume.max = String(s.loudest);
        if (s.db !== null) at.volume.value = String(s.db);
        text(at.db, s.on && s.db !== null ? `${s.db} dB` : '–');
      }
    }
  },

  draw() {
    const c = at.canvas;
    fit(c);
    const g = c.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalCompositeOperation = 'source-over';
    g.clearRect(0, 0, c.width, c.height);
    const box = floor && bounds(floor);
    if (!box) return;
    const scale = Math.min(c.width / box.w, c.height / box.h);
    g.setTransform(scale, 0, 0, scale,
      (c.width - box.w * scale) / 2 - box.x * scale, (c.height - box.h * scale) / 2 - box.y * scale);
    g.lineWidth = 2;
    for (const o of floor.items) {
      outline(g, o);
      g.fillStyle = 'rgba(56, 51, 45, .55)';
      g.strokeStyle = 'rgba(148, 140, 132, .35)';
      g.fill();
      g.stroke();
    }
    g.globalCompositeOperation = 'lighter';
    floor.lights.forEach((l, i) => {
      const rgb = colours[i];
      if (!rgb) return;
      const [x, y] = l.at;
      const colour = (a) => `rgba(${rgb.join(',')}, ${a})`;
      // The pool it throws, out ahead of it when it is turned.
      const turn = l.bearing === null ? null : ((l.bearing - 90) * Math.PI) / 180;
      const [px, py] = turn === null ? [x, y] : [x + Math.cos(turn) * 75, y + Math.sin(turn) * 75];
      const pool = g.createRadialGradient(px, py, 0, px, py, 210);
      pool.addColorStop(0, colour(0.75));
      pool.addColorStop(0.35, colour(0.28));
      pool.addColorStop(1, colour(0));
      g.fillStyle = pool;
      g.fillRect(px - 210, py - 210, 420, 420);
    });
    g.globalCompositeOperation = 'source-over';
    g.lineCap = 'round';
    for (const w of floor.walls) {
      const [style, wide] = {
        glass: ['rgba(150, 205, 235, .7)', 4], door: ['#c98a3e', 4], opening: ['rgba(148,140,132,.25)', 2],
      }[w.kind] || ['#948c84', 8];
      g.strokeStyle = style;
      g.lineWidth = wide;
      g.beginPath();
      g.moveTo(...w.from);
      g.lineTo(...w.to);
      g.stroke();
    }
    floor.lights.forEach((l, i) => {
      g.beginPath();
      g.arc(l.at[0], l.at[1], 11, 0, Math.PI * 2);
      g.fillStyle = colours[i] ? `rgb(${colours[i].join(',')})` : '#2e2a26';
      g.fill();
      g.strokeStyle = 'rgba(255,255,255,.6)';
      g.lineWidth = 2;
      g.stroke();
    });
  },

  hide() {
    clearTimeout(trying);
    if (source) source.close();
    source = null;
    at = {};
  },
};
