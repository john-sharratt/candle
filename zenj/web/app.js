// The page: one stream from ZenJ, one view at a time, and the glow behind
// all of them. A view is `{ show(root, night), hear?(night), draw?(beat), hide?() }`.

import { estateSwitcher } from '/common/lib/estate.js';
import { Beat } from '/files/clock.js';
import { fit, text } from '/files/dom.js';
import { home } from '/files/home.js';
import { decks } from '/files/decks.js';
import { lights } from '/files/lights.js';
import { visuals } from '/files/visuals.js';
import { requests } from '/files/requests.js';
import { mixes } from '/files/mixes.js';
import { people } from '/files/people.js';

const VIEWS = { home, decks, lights, visuals, requests, mixes, people };
const ADMINS = ['mixes', 'people'];
const RANK = { viewer: 0, contributor: 1, admin: 2 };
const FRAME = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 250 : 0;

document.getElementById('brand').append(estateSwitcher('zenj', { homeHref: '#home' }));

const root = document.getElementById('view');
const beat = new Beat();
let night = null;
let on = null;

export function may(n, role) {
  return RANK[n.you.role] >= RANK[role];
}

function route() {
  if (!night) return;
  // What follows a slash is the view's own: `#visuals/tunnel`.
  let name = location.hash.slice(1).split('/')[0];
  if (!VIEWS[name] || (ADMINS.includes(name) && !may(night, 'admin'))) name = 'home';
  if (on === VIEWS[name]) return;
  if (on && on.hide) on.hide();
  on = VIEWS[name];
  root.replaceChildren();
  root.className = name;
  document.body.dataset.view = name;
  for (const a of document.querySelectorAll('#nav a')) {
    if (a.hash === `#${name}`) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
  on.show(root, night, beat);
  if (on.hear) on.hear(night);
  root.scrollTop = 0;
}

function hear(n) {
  const first = !night;
  const role = night && night.you.role;
  night = n;
  beat.hear(n.music);
  if (first) {
    document.getElementById('gate').hidden = true;
    document.getElementById('nav').hidden = false;
    document.getElementById('you').hidden = false;
  }
  text(document.getElementById('you-name'), n.you.name);
  for (const a of document.querySelectorAll('#nav [data-for]')) a.hidden = !may(n, a.dataset.for);
  // Made a contributor while looking: the view is drawn again with what they
  // may now do.
  if (!first && role !== n.you.role && on) {
    if (on.hide) on.hide();
    on = null;
  }
  if (!on) route();
  else if (on.hear) on.hear(n);
}

// A page that is not looked at holds no stream open.
let source = null;
let again = null;
function listen() {
  clearTimeout(again);
  if (source || document.hidden) return;
  source = new EventSource('/api/live');
  source.onmessage = (m) => {
    document.body.classList.remove('lost');
    hear(JSON.parse(m.data));
  };
  source.onerror = async () => {
    document.body.classList.add('lost');
    source.close();
    source = null;
    // A stream does not say why it was refused; the floor does.
    const res = await fetch('/api/floor').catch(() => null);
    if (res && res.status === 401) document.getElementById('gate').hidden = false;
    else again = setTimeout(listen, 3000);
  };
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden && source) {
    source.close();
    source = null;
  } else listen();
});

const aura = document.getElementById('aura');
const ink = aura.getContext('2d');
function glow(b) {
  fit(aura, 0.5);
  const { width: w, height: h } = aura;
  ink.globalCompositeOperation = 'source-over';
  ink.fillStyle = '#0d0a09';
  ink.fillRect(0, 0, w, h);
  ink.globalCompositeOperation = 'lighter';
  const r = Math.max(w, h) * 0.6;
  beat.hues().forEach((hue, i) => {
    const a = b.beat * 0.035 + (i * Math.PI * 2) / 3;
    const [x, y] = [w * (0.5 + 0.42 * Math.cos(a)), h * (0.5 + 0.42 * Math.sin(a * 0.8))];
    const g = ink.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, `hsla(${hue}, 70%, 45%, ${0.1 + 0.1 * b.strength + 0.07 * b.pulse})`);
    g.addColorStop(1, `hsla(${hue}, 70%, 30%, 0)`);
    ink.fillStyle = g;
    ink.fillRect(0, 0, w, h);
  });
}

let drawn = 0;
function frame(t) {
  requestAnimationFrame(frame);
  if (t - drawn < FRAME) return;
  drawn = t;
  const b = beat.now();
  document.documentElement.style.setProperty('--pulse', b.pulse.toFixed(3));
  if (document.body.dataset.view !== 'visuals') glow(b);
  if (on && on.draw) on.draw(b, beat);
}

// Signing in and out go by another host, which is told the whole address to
// come back to: a path alone would be read as that host's own.
function there(way) {
  return `/auth/${way}?next=${encodeURIComponent(location.origin + location.pathname + location.hash)}`;
}
for (const way of ['login', 'logout']) {
  const link = document.getElementById(way);
  link.href = there(way);
  link.addEventListener('click', () => { link.href = there(way); });
}

window.addEventListener('hashchange', route);
listen();
requestAnimationFrame(frame);
