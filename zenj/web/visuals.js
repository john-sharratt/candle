// The visuals, drawn in this browser from what ZenJ says of the music. The
// pattern is chosen by the song and its section, so everyone looking sees the
// same one change on the same beat; anyone can pick their own.

import { el, text } from '/files/dom.js';
import { HARD } from '/files/clock.js';
import { onAir } from '/files/home.js';
import { HEAD, SCENES, VERTEX } from '/files/scenes.js';
import { tv } from '/files/tv.js';

const UNIFORMS = ['size', 'beat', 'pulse', 'low', 'mid', 'high', 'strength', 'into', 'seed', 'kick', 'build', 'burst', 'ca', 'cb', 'cc'];

// For whoever asks for less motion, the hits are a third as hard.
const HIT = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0.33 : 1;

let at = null;

function compile(gl, kind, source) {
  const s = gl.createShader(kind);
  gl.shaderSource(s, source);
  gl.compileShader(s);
  if (gl.getShaderParameter(s, gl.COMPILE_STATUS)) return s;
  console.error(gl.getShaderInfoLog(s));
  return null;
}

// A scene's program, made the first time it is shown.
function program(gl, i) {
  if (at.made[i] !== undefined) return at.made[i];
  const [v, f] = [compile(gl, gl.VERTEX_SHADER, VERTEX), compile(gl, gl.FRAGMENT_SHADER, HEAD + SCENES[i].code)];
  let made = null;
  if (v && f) {
    const p = gl.createProgram();
    gl.attachShader(p, v);
    gl.attachShader(p, f);
    gl.bindAttribLocation(p, 0, 'p');
    gl.linkProgram(p);
    if (gl.getProgramParameter(p, gl.LINK_STATUS)) {
      made = { p, at: Object.fromEntries(UNIFORMS.map((u) => [u, gl.getUniformLocation(p, u)])) };
    }
  }
  at.made[i] = made;
  return made;
}

function rgb(hue) {
  const f = (n) => {
    const k = (n + hue / 30) % 12;
    return 0.55 - 0.45 * Math.max(-1, Math.min(k - 3, 9 - k, 1));
  };
  return [f(0), f(8), f(4)];
}

function chosen(music) {
  if (at.pick >= 0) return at.pick;
  const calm = !music || music.strength < HARD;
  const fit = SCENES.map((s, i) => i).filter((i) => SCENES[i].calm === calm);
  return fit[(music ? music.seed : 0) % fit.length];
}

export const visuals = {
  show(root, night) {
    const canvas = el('canvas', { class: 'visual', 'aria-label': 'Visuals', role: 'img' });
    const gl = canvas.getContext('webgl', { antialias: false, powerPreference: 'high-performance' });
    at = { canvas, gl, made: [], pick: -1, scale: 1, slow: 0, song: el('b'), by: el('span'), scene: 0, was: 0 };
    // The pattern picked is in the address, so a screen can be left on one.
    at.pick = SCENES.findIndex((s) => s.name.toLowerCase() === location.hash.split('/')[1]);
    at.choose = el('select', {
      'aria-label': 'Pattern',
      onchange: () => {
        at.pick = Number(at.choose.value);
        const own = at.pick < 0 ? '' : `/${SCENES[at.pick].name.toLowerCase()}`;
        history.replaceState(null, '', `#visuals${own}`);
      },
    },
    el('option', { value: '-1' }, 'With the music'),
    SCENES.map((s, i) => el('option', { value: String(i) }, s.name)));
    at.choose.value = String(at.pick);
    const wide = el('button', {
      onclick: () => {
        const whole = document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen && root.requestFullscreen();
        if (whole) whole.catch(() => {});
      },
    }, 'Full screen');
    root.append(canvas, el('div', { class: 'over' },
      night.you.role === 'admin' ? tv.show() : null,
      el('div', { class: 'credit' }, at.song, at.by), at.choose, wide));
    if (!gl) {
      root.append(el('p', { class: 'empty' }, 'This browser cannot draw the visuals.'));
      return;
    }
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); at.made = SCENES.map(() => null); });
    canvas.addEventListener('webglcontextrestored', () => { at.made = []; corners(gl); });
    corners(gl);
  },

  hear(n) {
    tv.hear(n);
    const d = onAir(n);
    text(at.song, d ? d.title : '');
    text(at.by, d ? d.artist : '');
  },

  draw(b, beat) {
    const { gl, canvas } = at;
    if (!gl) return;
    // Drawn smaller on a slow phone, until it keeps up.
    const now = performance.now();
    const took = now - at.was;
    at.was = now;
    at.slow = took > 30 && took < 250 ? at.slow + 1 : Math.max(0, at.slow - 1);
    if (at.slow > 45 && at.scale > 0.35) {
      at.scale *= 0.75;
      at.slow = 0;
    }
    const sharp = Math.min(window.devicePixelRatio || 1, 1.5) * at.scale;
    const [w, h] = [Math.max(1, Math.round(canvas.clientWidth * sharp)), Math.max(1, Math.round(canvas.clientHeight * sharp))];
    if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
    const music = beat.music;
    const made = program(gl, chosen(music));
    if (!made) return;
    gl.viewport(0, 0, w, h);
    gl.useProgram(made.p);
    const u = made.at;
    gl.uniform2f(u.size, w, h);
    // Kept small, so a phone's floats still tell one beat from the next.
    gl.uniform1f(u.beat, b.beat % 768);
    gl.uniform1f(u.pulse, b.pulse);
    gl.uniform1f(u.low, b.low);
    gl.uniform1f(u.mid, b.mid);
    gl.uniform1f(u.high, b.high);
    gl.uniform1f(u.strength, b.strength);
    gl.uniform1f(u.into, b.into || 0);
    gl.uniform1f(u.kick, b.kick * HIT);
    gl.uniform1f(u.build, b.build * HIT);
    gl.uniform1f(u.burst, b.drop * HIT);
    gl.uniform1f(u.seed, music ? music.seed % 97 : 0);
    const [ca, cb, cc] = beat.hues().map(rgb);
    gl.uniform3fv(u.ca, ca);
    gl.uniform3fv(u.cb, cb);
    gl.uniform3fv(u.cc, cc);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  },

  hide() {
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    const lose = at && at.gl && at.gl.getExtension('WEBGL_lose_context');
    if (lose) lose.loseContext();
    at = null;
  },
};

// One triangle over the whole canvas.
function corners(gl) {
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
}
