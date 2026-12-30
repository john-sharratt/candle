// Home: Zen's globe on the beat, what plays, what is next, and the count to
// midnight.

import { artwork, ask, clock, el, fit, safeArt, say, text } from '/files/dom.js';
import { listen } from '/files/listen.js';
import { controls } from '/files/set.js';

const HANDS = { zenj: 'ZenJ is mixing', assist: 'ZenJ is helping', human: 'A human is mixing' };

let at = {};

export function onAir(n) {
  return n.decks.find((d) => d.on_air) || n.decks.find((d) => d.playing) || null;
}

function toMidnight(s) {
  if (s <= 0) return s > -3600 ? 'Happy New Year!' : '';
  const [h, m] = [Math.floor(s / 3600), Math.floor((s % 3600) / 60)];
  if (h >= 24) return `${Math.floor(h / 24)} days ${h % 24} h to midnight`;
  if (h > 0) return `${h} h ${m} min to midnight`;
  return `${m}:${String(s % 60).padStart(2, '0')} to midnight`;
}

const SAID = { up: 'more likely from now on.', down: 'not mixed again.' };

// A thumb pressed: the vote on the song on air, or taken back when it is the
// one it has.
async function vote(thumb) {
  const { song, given } = at.vote;
  const to = given === thumb ? null : thumb;
  const came = await ask('votes', 'POST', { song, vote: to });
  if (came) say(`${came.title}: ${to ? SAID[to] : 'no vote.'}`);
}

export const home = {
  show(root, n) {
    at = {
      rings: el('canvas', { class: 'rings', 'aria-hidden': 'true' }),
      globe: el('img', { class: 'globe', src: '/files/zen.png', alt: 'Zen' }),
      hands: el('p', { class: 'eyebrow' }),
      title: el('h1'),
      artist: el('p', { class: 'artist' }),
      done: el('i'),
      time: el('span'),
      left: el('span'),
      art: artwork(''),
      nextTitle: el('b'),
      nextArtist: el('span'),
      nextWhy: el('p', { class: 'why' }),
      midnight: el('p', { class: 'midnight' }),
      banner: el('p', { class: 'banner' }),
    };
    at.next = el('section', { class: 'card next' },
      el('p', { class: 'eyebrow' }, 'Up next'), at.nextTitle, at.nextArtist, at.nextWhy);
    at.vote = {};
    at.thumbs = n.you.role === 'admin' ? {
      up: el('button', { 'aria-label': 'Thumbs up: play it more', onclick: () => vote('up') }, '👍'),
      down: el('button', { 'aria-label': 'Thumbs down: never mix it again', onclick: () => vote('down') }, '👎'),
    } : {};
    at.controls = n.you.role === 'admin' ? controls.show() : null;
    root.append(...[
      el('div', { class: 'stage' }, at.rings, at.globe),
      el('section', { class: 'on-air' },
        at.hands,
        el('div', { class: 'song' }, at.art, el('div', {}, at.title, at.artist),
          el('div', { class: 'thumbs' }, ...Object.values(at.thumbs))),
        el('div', { class: 'progress' }, at.done),
        el('div', { class: 'times' }, at.time, at.left),
        listen.show()),
      at.controls,
      el('div', { class: 'pair' }, at.next,
        el('section', { class: 'card' }, el('p', { class: 'eyebrow' }, 'The night'), at.midnight, at.banner)),
    ].filter(Boolean));
  },

  hear(n) {
    const d = onAir(n);
    const who = HANDS[n.hands] || HANDS.human;
    text(at.hands, `${d ? who : 'Quiet for now'}${n.rehearsal ? ' · rehearsal' : ''}`);
    text(at.title, d ? d.title || 'A song of somebody’s own' : 'Nothing playing');
    text(at.artist, d ? d.artist : '');
    const art = safeArt(d && d.artwork);
    if (at.art.getAttribute('src') !== art) at.art.setAttribute('src', art);
    const song = d ? d.song : null;
    listen.hear(n, d);
    at.vote = { song, given: (n.votes || {})[song] || null };
    for (const [thumb, b] of Object.entries(at.thumbs)) {
      b.hidden = song === null;
      b.setAttribute('aria-pressed', String(at.vote.given === thumb));
    }
    const long = d && d.length_ms;
    at.done.style.width = long ? `${Math.min(100, (100 * d.position_ms) / long)}%` : '0';
    text(at.time, d ? clock(d.position_ms) : '');
    text(at.left, long ? `−${clock(long - d.position_ms)}` : '');
    at.next.hidden = !n.next;
    if (n.next) {
      text(at.nextTitle, n.next.title);
      text(at.nextArtist, n.next.artist);
      const asked = n.next.requested_by ? `Asked for by ${n.next.requested_by}. ` : '';
      text(at.nextWhy, asked + (n.next.why || ''));
    }
    if (at.controls) controls.hear(n);
    text(at.midnight, toMidnight(n.to_midnight_s));
    text(at.banner, n.banner || '');
  },

  // Rings leave the globe on each beat, the wide ones on the first of a bar.
  draw(b, beat) {
    const c = at.rings;
    fit(c);
    const g = c.getContext('2d');
    const { width: w, height: h } = c;
    const [x, y, r] = [w / 2, h / 2, Math.min(w, h) / 2];
    g.clearRect(0, 0, w, h);
    g.globalCompositeOperation = 'lighter';
    const hues = beat.hues();
    const turn = (b.beat * Math.PI) / 16;
    const spokes = 96;
    for (let i = 0; i < spokes; i++) {
      const band = [b.low, b.mid, b.high][i % 3];
      const long = r * (0.02 + 0.16 * band * (0.45 + 0.55 * Math.abs(Math.sin(i * 1.7 + b.beat * 0.8))) + 0.06 * b.pulse);
      const a = turn + (i / spokes) * Math.PI * 2;
      const from = r * 0.63;
      g.strokeStyle = `hsla(${hues[i % 3]}, 80%, 62%, ${0.3 + 0.5 * band})`;
      g.lineWidth = Math.max(1, r * 0.009);
      g.beginPath();
      g.moveTo(x + Math.cos(a) * from, y + Math.sin(a) * from);
      g.lineTo(x + Math.cos(a) * (from + long), y + Math.sin(a) * (from + long));
      g.stroke();
    }
    if (!b.playing) return;
    for (let i = 0; i < 4; i++) {
      const age = b.phase + i;
      const first = (Math.floor(b.beat) - i) % 4 === 0;
      const fade = Math.max(0, 1 - age / 4);
      g.strokeStyle = `hsla(${hues[first ? 1 : 0]}, 80%, 66%, ${fade * fade * (first ? 0.55 : 0.22) * (0.3 + b.low)})`;
      g.lineWidth = Math.max(1, r * (first ? 0.014 : 0.006));
      g.beginPath();
      g.arc(x, y, r * (0.6 + 0.1 * age), 0, Math.PI * 2);
      g.stroke();
    }
  },
};
