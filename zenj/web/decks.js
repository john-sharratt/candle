// The decks, simplified: each song's waveform running under its needle, the
// whole song below it, its EQ, and the mix between them.

import { ask, artwork, clock, el, fit, safeArt, text } from '/dj/files/dom.js';
import { mix } from '/dj/files/mix.js';

// Beats shown either side of the needle.
const SPAN = 16;
const KIND = {
  intro: 210, up: 45, down: 260, chorus: 18, verse: 175, bridge: 290, outro: 215,
};

let shown = [];

function deck(n) {
  const d = {
    n,
    song: undefined,
    wave: null,
    view: null,
    art: artwork(''),
    title: el('h2'),
    artist: el('p', { class: 'artist' }),
    state: el('span', { class: 'chip' }),
    near: el('canvas', { class: 'near', 'aria-hidden': 'true' }),
    whole: el('canvas', { class: 'whole', 'aria-hidden': 'true' }),
    bpm: el('b'),
    bars: el('b'),
    time: el('b'),
    eq: {},
  };
  const knob = (name, key) => {
    const turn = el('i');
    d.eq[key] = turn;
    return el('div', { class: 'knob' }, el('span', { class: 'dial' }, turn), name);
  };
  const figure = (name, b) => el('div', { class: 'figure' }, b, name);
  d.box = el('section', { class: 'card deck' },
    el('header', {}, d.art, el('div', {}, d.title, d.artist), d.state),
    d.near, d.whole,
    el('div', { class: 'figures' },
      figure('BPM', d.bpm), figure('bars left', d.bars), figure('to go', d.time),
      el('div', { class: 'knobs' }, knob('Hi', 'high'), knob('Mid', 'mid'), knob('Low', 'low'), knob('Filter', 'filter'))));
  return d;
}

async function read(d) {
  const song = d.song;
  const wave = await ask(`decks/${d.n}/wave`);
  if (d.song !== song) return;
  d.wave = wave && wave.song === song ? wave : null;
}

function near(d, b) {
  fit(d.near);
  const g = d.near.getContext('2d');
  const { width: w, height: h } = d.near;
  g.clearRect(0, 0, w, h);
  const v = d.view;
  const at = beatOf(d);
  if (d.wave && at !== null) {
    const wide = w / (SPAN * 2);
    for (let i = Math.floor(at - SPAN); i <= at + SPAN; i++) {
      const beat = d.wave.beats[i];
      if (!beat) continue;
      const x = w / 2 + (i - at) * wide;
      // A beat struck and dying away, each band over the last.
      const steps = 6;
      for (let s = 0; s < steps; s++) {
        const die = 1 - s / (steps * 1.35);
        const bar = (level, hue, light, tall) => {
          const y = level * die * tall * h * 0.5;
          g.fillStyle = `hsl(${hue}, 72%, ${light}%)`;
          g.fillRect(x + (s * wide) / steps, h / 2 - y, wide / steps - 1, y * 2);
        };
        bar(beat[0], 28, 48, 0.94);
        bar(beat[1], 200, 58, 0.62);
        bar(beat[2], 40, 92, 0.2);
      }
      if (i % 4 === 0) {
        g.fillStyle = 'rgba(255,255,255,.22)';
        g.fillRect(x, 0, 1, h);
      }
    }
  }
  g.fillStyle = `rgba(255, 176, 84, ${v && v.playing ? 0.75 + 0.25 * b.pulse : 0.4})`;
  g.fillRect(w / 2 - 1, 0, 2, h);
}

function whole(d) {
  fit(d.whole);
  const g = d.whole.getContext('2d');
  const { width: w, height: h } = d.whole;
  g.clearRect(0, 0, w, h);
  if (!d.wave) return;
  const beats = d.wave.beats;
  const long = beats.length || 1;
  for (const s of d.wave.sections) {
    g.fillStyle = `hsla(${KIND[s.kind] ?? 30}, 60%, 50%, .26)`;
    g.fillRect((s.start / long) * w, 0, ((s.end - s.start) / long) * w - 1, h);
  }
  g.fillStyle = 'rgba(237,233,229,.75)';
  for (let x = 0; x < w; x += 2) {
    const b = beats[Math.floor((x / w) * long)] || [0, 0, 0];
    const y = ((b[0] + b[1] + b[2]) / 3) * h * 0.85;
    g.fillRect(x, h - y, 1, y);
  }
  const v = d.view;
  if (v && v.beat !== null) {
    g.fillStyle = '#ffb054';
    g.fillRect((v.beat / long) * w - 1, 0, 3, h);
  }
}

// Where deck `d` is this instant, in beats of its song; none when not read.
function beatOf(d) {
  const v = d.view;
  if (!v || v.beat === null) return null;
  return v.beat + (v.playing ? (Math.min(performance.now() - d.at, 2000) / 60000) * v.bpm : 0);
}

// The bands deck `n` plays on this beat; none when they are not known.
function playing(n) {
  const d = shown[n - 1];
  const at = d && d.wave ? beatOf(d) : null;
  return at === null ? null : d.wave.beats[Math.floor(at)] || null;
}

export const decks = {
  show(root) {
    shown = [deck(1), deck(2)];
    root.append(
      el('div', { class: 'pair' }, shown.map((d) => d.box)),
      mix.parts(),
    );
  },

  hear(n) {
    mix.hear(n);
    for (const d of shown) {
      const v = n.decks.find((x) => x.number === d.n) || null;
      d.view = v;
      d.at = performance.now();
      const loaded = v && v.loaded;
      text(d.title, loaded ? v.title || 'A song of somebody’s own' : 'Empty');
      text(d.artist, loaded ? v.artist : '');
      const art = safeArt(v && v.artwork);
      if (d.art.getAttribute('src') !== art) d.art.setAttribute('src', art);
      text(d.state, !loaded ? 'empty' : v.on_air ? 'on air' : v.playing ? 'blending' : 'ready');
      d.box.classList.toggle('air', Boolean(v && v.on_air));
      d.box.classList.toggle('playing', Boolean(v && v.playing));
      text(d.bpm, loaded && v.bpm ? v.bpm.toFixed(1) : '–');
      text(d.bars, loaded && v.bars_left !== null ? String(Math.max(0, Math.round(v.bars_left))) : '–');
      text(d.time, loaded && v.length_ms ? clock(v.length_ms - v.position_ms) : '–');
      for (const [key, turn] of Object.entries(d.eq)) {
        turn.style.transform = `rotate(${((v ? v[key] : 0.5) - 0.5) * 270}deg)`;
      }
      const song = v ? v.song : null;
      if (song !== d.song) {
        d.song = song;
        d.wave = null;
        if (song !== null) read(d);
      }
    }
  },

  draw(b) {
    mix.draw(b, playing);
    for (const d of shown) {
      near(d, b);
      whole(d);
    }
  },
};
