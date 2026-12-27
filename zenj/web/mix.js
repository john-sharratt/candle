// The mix between the decks: who has the treble, the mids and the bass right
// now, each a tug of war between the two songs, their channel faders either
// side and the crossfader under them. Above it, the mix that is coming.

import { el, fit, text } from '/dj/files/dom.js';

const BANDS = ['Treble', 'Mids', 'Bass'];
// Each band's place in a beat of the waveform, and its knob.
const OF = [[2, 'high'], [1, 'mid'], [0, 'low']];
const HUE = [28, 200];

let canvas;
let line;
let done;
let at;

// A knob's gain: out at the left, as it is in the middle, a little over at
// the right.
const gain = (k) => (k <= 0.5 ? k * 2 : 1 + (k - 0.5) * 0.8);

// What the filter leaves of a band: turned left the bass alone is left, turned
// right the treble alone.
function filtered(f, i) {
  const [left, right] = [Math.max(0, 0.5 - f) * 2, Math.max(0, f - 0.5) * 2];
  return Math.max(0, 1 - left * [1.4, 1, 0.1][i] - right * [0.1, 1, 1.4][i]);
}

export const mix = {
  parts() {
    at = { fader: [0, 0], cross: 0.5, bands: [[0, 0], [0, 0], [0, 0]], night: null };
    canvas = el('canvas', { class: 'mixer', 'aria-hidden': 'true' });
    line = el('b');
    done = el('i');
    return el('section', { class: 'card mix' },
      el('div', { class: 'coming' }, line, el('div', { class: 'progress' }, done)), canvas);
  },

  hear(n) {
    at.night = n;
    const m = n.mix;
    const from = m && n.decks.find((d) => d.number === m.from);
    const beat = from ? from.beat : null;
    let said = n.live ? 'One song on its own' : 'Nothing is playing';
    let share = 0;
    if (m && beat !== null && beat !== undefined) {
      const bars = Math.ceil((m.start - beat) / 4);
      const name = m.style.charAt(0).toUpperCase() + m.style.slice(1);
      share = Math.max(0, Math.min(1, (beat - m.start) / Math.max(1, m.end - m.start)));
      if (bars > 0) said = `${name} into deck ${m.to} in ${bars} ${bars === 1 ? 'bar' : 'bars'}`;
      else said = `${name}: deck ${m.from} to deck ${m.to}`;
    }
    text(line, said);
    done.style.width = `${share * 100}%`;
  },

  // `heard(n)` is the bands deck `n` plays on this beat, `0..=1`.
  draw(b, heard) {
    if (!at.night) return;
    fit(canvas);
    const g = canvas.getContext('2d');
    const { width: w, height: h } = canvas;
    g.clearRect(0, 0, w, h);
    const ease = (was, to) => was + (to - was) * 0.14;
    const { decks, crossfader } = at.night;
    at.cross = ease(at.cross, crossfader);
    const pair = [1, 2].map((n) => decks.find((d) => d.number === n) || null);
    const side = [Math.min(1, 2 * (1 - at.cross)), Math.min(1, 2 * at.cross)];
    pair.forEach((d, i) => { at.fader[i] = ease(at.fader[i], d ? d.fader : 0); });

    const unit = Math.min(w / 640, h / 150);
    const rail = Math.max(10, 14 * unit);
    const gap = rail * 2.6;
    const floor = h - rail * 1.9;
    const row = floor / 3;
    g.font = `600 ${Math.max(10, Math.round(row * 0.3))}px system-ui, sans-serif`;
    g.textAlign = 'center';
    g.textBaseline = 'middle';

    BANDS.forEach((name, i) => {
      const [band, knob] = OF[i];
      const loud = pair.map((d, k) => {
        if (!d || !d.playing) return 0;
        const level = heard(d.number);
        return at.fader[k] * side[k] * gain(d[knob]) * filtered(d.filter, i) * (0.35 + 0.65 * (level ? level[band] : 0.6));
      });
      const [left, right] = at.bands[i].map((was, k) => ease(was, loud[k]));
      at.bands[i] = [left, right];
      const all = left + right;
      const [x, wide, y, tall] = [gap, w - gap * 2, i * row + row * 0.12, row * 0.76];
      g.fillStyle = 'rgba(255,255,255,.05)';
      g.fillRect(x, y, wide, tall);
      if (all > 0.01) {
        const meet = x + (wide * left) / all;
        const lit = (k, l) => `hsla(${HUE[k]}, 95%, ${46 + 14 * Math.min(1, l) + 12 * b.pulse}%, ${Math.min(1, 0.6 + l)})`;
        const paint = (from, to, k, l) => {
          const run = g.createLinearGradient(k ? to : from, 0, k ? from : to, 0);
          run.addColorStop(0, `hsla(${HUE[k]}, 90%, 40%, .55)`);
          run.addColorStop(1, lit(k, l));
          g.fillStyle = run;
          g.fillRect(from, y, to - from, tall);
          // The sound running in to where the two meet.
          g.fillStyle = `hsla(${HUE[k]}, 95%, 80%, ${0.1 + 0.3 * Math.min(1, l)})`;
          const step = wide / 16;
          const slide = (b.beat % 1) * step;
          for (let s = 0; s * step < to - from; s++) {
            const px = k ? to - s * step - slide : from + s * step + slide;
            if (px > from && px < to) g.fillRect(px, y, Math.max(1, 2 * unit), tall);
          }
        };
        if (left > 0.01) paint(x, meet, 0, left);
        if (right > 0.01) paint(meet, x + wide, 1, right);
        if (left > 0.01 && right > 0.01) {
          g.fillStyle = `rgba(255,255,255,${0.7 + 0.3 * b.pulse})`;
          g.shadowColor = '#fff';
          g.shadowBlur = 18 * unit * (0.4 + b.pulse);
          g.fillRect(meet - 1.5 * unit, y - 2 * unit, 3 * unit, tall + 4 * unit);
          g.shadowBlur = 0;
        }
      }
      g.lineWidth = Math.max(2, 3 * unit);
      g.strokeStyle = 'rgba(0,0,0,.6)';
      g.strokeText(name, w / 2, y + tall / 2);
      g.fillStyle = '#fff';
      g.fillText(name, w / 2, y + tall / 2);
    });

    // The channel faders, lit as high as their decks sound.
    pair.forEach((d, k) => {
      const x = k ? w - rail * 1.2 : rail * 1.2;
      const [top, long] = [row * 0.12, floor - row * 0.24];
      g.fillStyle = 'rgba(255,255,255,.12)';
      g.fillRect(x - rail * 0.2, top, rail * 0.4, long);
      const up = long * at.fader[k];
      const sounds = d && d.playing ? 0.55 + 0.45 * b.pulse : 0.15;
      g.fillStyle = `hsla(${HUE[k]}, 85%, 55%, ${sounds})`;
      g.fillRect(x - rail * 0.2, top + long - up, rail * 0.4, up);
      g.fillStyle = '#ede9e5';
      g.fillRect(x - rail * 0.8, Math.max(top, Math.min(top + long - rail * 0.5, top + long - up - rail * 0.25)), rail * 1.6, rail * 0.5);
    });

    // The crossfader, each side as bright as it lets its deck through.
    const y = h - rail * 0.8;
    const [x0, long] = [gap, w - gap * 2];
    const shine = g.createLinearGradient(x0, 0, x0 + long, 0);
    shine.addColorStop(0, `hsla(${HUE[0]}, 85%, 55%, ${0.15 + 0.75 * side[0]})`);
    shine.addColorStop(1, `hsla(${HUE[1]}, 85%, 60%, ${0.15 + 0.75 * side[1]})`);
    g.fillStyle = shine;
    g.fillRect(x0, y - rail * 0.15, long, rail * 0.3);
    g.fillStyle = '#ede9e5';
    g.fillRect(x0 + long * at.cross - rail * 0.45, y - rail * 0.7, rail * 0.9, rail * 1.4);
    g.fillStyle = 'rgba(237,233,229,.75)';
    g.fillText('1', rail * 1.2, y);
    g.fillText('2', w - rail * 1.2, y);
  },
};
