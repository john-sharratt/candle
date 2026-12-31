// The mix heard live, by anyone who looks: one player for the whole page,
// which plays on whichever view is shown and with the phone locked.

import { el, say } from '/files/dom.js';

const player = new Audio();
player.preload = 'none';
let wanted = false;
let live = false;
let again;
let button = null;

function draw() {
  if (!button) return;
  button.hidden = !live && !wanted;
  button.textContent = wanted ? '◼ Stop listening' : '▶ Listen live';
  button.setAttribute('aria-pressed', String(wanted));
}

function stop() {
  wanted = false;
  clearTimeout(again);
  player.pause();
  player.removeAttribute('src');
  player.load();
  draw();
}

// Always from now: what a browser kept from before is not the live mix.
function play() {
  clearTimeout(again);
  player.src = `/api/listen?t=${Date.now()}`;
  player.play().catch((e) => {
    if (e.name !== 'NotAllowedError') return;
    stop();
    say('Your browser did not let the sound start. Press it once more.');
  });
}

function broke() {
  if (!wanted) return;
  if (!live) {
    stop();
    say('The mix is over.');
    return;
  }
  say('The live mix is not coming through. Trying again…');
  clearTimeout(again);
  again = setTimeout(play, 3000);
}
player.addEventListener('error', broke);
player.addEventListener('ended', broke);
// Paused from the lock screen or the headphones.
player.addEventListener('pause', () => {
  if (wanted && !player.ended && !player.error) stop();
});

export const listen = {
  // Nothing more of it, for somebody no longer let in.
  off() {
    live = false;
    stop();
  },
  show() {
    button = el('button', {
      class: 'listen',
      hidden: true,
      onclick: () => {
        if (wanted) {
          stop();
          return;
        }
        wanted = true;
        draw();
        play();
      },
    });
    draw();
    return button;
  },
  // The night `n`, with `song` on air: named on a phone's lock screen.
  hear(n, song) {
    live = n.listen;
    draw();
    if (!wanted || !('mediaSession' in navigator)) return;
    const title = (song && song.title) || 'The mix';
    const was = navigator.mediaSession.metadata;
    if (was && was.title === title) return;
    navigator.mediaSession.metadata = new MediaMetadata({
      title, artist: (song && song.artist) || '', album: 'ZenJ, live',
    });
  },
};
