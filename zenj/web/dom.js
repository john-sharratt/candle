// Small helpers every page uses. Text always goes in as text, never as HTML:
// titles and names come from outside.

export function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k in e && typeof v !== 'string') e[k] = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) e.append(c);
  return e;
}

// Set text only when it changed, so a selection or a screen reader is left be.
export function text(e, s) {
  if (e.textContent !== s) e.textContent = s;
}

export function clock(ms) {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

let hush;
export function say(message) {
  const note = document.getElementById('note');
  note.textContent = message;
  note.hidden = false;
  clearTimeout(hush);
  hush = setTimeout(() => { note.hidden = true; }, 4000);
}

// Ask the server for something. Refused, its reason is said and nothing
// comes back.
export async function ask(path, method = 'GET', body = undefined) {
  try {
    const res = await fetch(`/dj/api/${path}`, {
      method,
      headers: body === undefined ? {} : { 'content-type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const said = await res.json().catch(() => ({}));
    if (res.ok) return said;
    say(said.error || 'ZenJ did not answer.');
  } catch {
    say('ZenJ cannot be reached.');
  }
  return undefined;
}

// A canvas sized to its box at the screen's own sharpness.
export function fit(canvas, most = 2) {
  const r = Math.min(window.devicePixelRatio || 1, most);
  const w = Math.max(1, Math.round(canvas.clientWidth * r));
  const h = Math.max(1, Math.round(canvas.clientHeight * r));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return r;
}

export function artwork(url) {
  return el('img', { class: 'art', alt: '', src: safeArt(url), referrerpolicy: 'no-referrer' });
}

export function safeArt(url) {
  return url && url.startsWith('https://') ? url : '/dj/files/zen.png';
}
