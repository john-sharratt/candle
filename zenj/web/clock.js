// The beat between messages. The server says twice a second where the music
// is; this runs on from there, eased onto each new reading so nothing jumps.

const REST = { beat: 0, phase: 0, pulse: 0, low: 0, mid: 0, high: 0, strength: 0.15, playing: false };

export class Beat {
  constructor() {
    this.music = null;
    this.beat = 0;
    this.at = 0;
    this.read = 0;
  }

  hear(music) {
    const now = performance.now();
    if (music) {
      const off = music.beat - this.run(now);
      // A new song or a jump is taken at once, a drift a little at a time.
      const other = !this.music || this.music.seed !== music.seed || Math.abs(off) > 1;
      this.beat = other ? music.beat : this.run(now) + off * 0.25;
      this.at = now;
      this.read = Math.floor(music.beat);
    }
    this.music = music;
  }

  run(now) {
    if (!this.music) return this.beat;
    // Not run on past what a lost connection could still make true.
    const s = Math.min((now - this.at) / 1000, 4);
    return this.beat + (s * this.music.bpm) / 60;
  }

  // What the music does this instant: the beat, how hard it has just struck,
  // and each band, slid from one beat to the next.
  now() {
    if (!this.music) {
      const t = performance.now() / 1000;
      return { ...REST, beat: t * 0.5, pulse: 0.15 + 0.1 * Math.sin(t) };
    }
    const beat = this.run(performance.now());
    const phase = beat - Math.floor(beat);
    const bands = this.music.bands;
    const flat = [this.music.strength, this.music.strength, this.music.strength];
    const at = (i) => bands[Math.max(0, Math.min(bands.length - 1, i))] || flat;
    const i = Math.floor(beat) - this.read;
    const [a, b] = [at(i), at(i + 1)];
    const slide = phase * phase;
    const band = (n) => a[n] + (b[n] - a[n]) * slide;
    const low = band(0);
    return {
      beat,
      phase,
      pulse: Math.exp(-4.5 * phase) * (0.25 + 0.75 * low),
      low,
      mid: band(1),
      high: band(2),
      strength: this.music.strength,
      playing: true,
    };
  }

  // The key's colours, or Zen's own bronze and ice.
  hues() {
    return (this.music && this.music.hues) || [32, 200, 268];
  }
}
