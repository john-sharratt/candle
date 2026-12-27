// The patterns, each a fragment shader over the same few numbers: the beat,
// how hard it has just struck, the bands, the section's strength and how far
// into it the music is, and the key's three colours. `calm` ones are for the
// quiet parts and `hard` ones for the loud.

export const VERTEX = `attribute vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }`;

export const HEAD = `precision highp float;
uniform vec2 size;
uniform float beat, pulse, low, mid, high, strength, into, seed, kick, build, burst;
uniform vec3 ca, cb, cc;
#define TAU 6.2831853
float turn;
mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 5; i++) { v += a * noise(p); p = rot(0.6) * p * 2.03; a *= 0.5; }
  return v;
}
vec3 key(float t) {
  t = fract(t + turn) * 3.0;
  return t < 1.0 ? mix(ca, cb, t) : t < 2.0 ? mix(cb, cc, t - 1.0) : mix(cc, ca, t - 2.0);
}
vec3 scene(vec2 uv);
void main() {
  vec2 full = (gl_FragCoord.xy * 2.0 - size) / min(size.x, size.y), uv = full;
  float phase = fract(beat), r = length(uv);
  // The key's colours change places on every bar.
  turn = 0.13 * mod(floor(beat / 4.0) + smoothstep(0.0, 0.12, fract(beat / 4.0)), 100.0);
  // A shock runs out from the middle on every beat, bending what it crosses.
  float shock = exp(-pow((r - phase * 2.8) * 6.0, 2.0)) * (1.0 - phase) * (0.25 + 0.75 * low);
  uv -= uv / (r + 0.001) * shock * 0.2;
  // The beat throws the picture forward; a build draws it in and turns it.
  uv *= (1.0 - 0.2 * kick) * (1.0 + 0.45 * build * build) * (1.0 - 0.3 * burst);
  uv = rot(0.5 * build * build * sin(beat * TAU / 8.0)) * uv;
  vec3 c = scene(uv);
  c *= (0.62 + 1.25 * kick) * (1.0 + 0.4 * burst);
  c += key(0.5 + phase * 0.3) * shock * (0.3 + 0.5 * strength);
  // The hats: sparks on the half beats.
  float off = fract(beat * 2.0);
  vec2 cell = floor(full * 26.0);
  float spark = step(0.985, hash(cell + floor(beat * 2.0) * 0.71)) * smoothstep(0.5, 0.0, length(fract(full * 26.0) - 0.5));
  c += spark * high * high * exp(-5.0 * off) * 1.6;
  // A drop: rays thrown out from the middle.
  vec2 way = full / (r + 0.001);
  float ray = pow(noise(way * 7.0 + seed + floor(beat) * 0.3), 3.0);
  c += (key(0.2 + r * 0.3) + 0.35) * burst * (ray * 2.2 + 0.25) * exp(-r * (0.4 + 0.6 * phase));
  // A build loses its colour, for the drop to give it back.
  c = mix(c, vec3(dot(c, vec3(0.3, 0.59, 0.11))), 0.6 * build * build);
  uv = full;
  c *= 1.0 - 0.22 * dot(uv, uv) * 0.5;
  c = c / (1.0 + c * 0.55);
  c += (hash(gl_FragCoord.xy + beat) - 0.5) / 128.0;
  gl_FragColor = vec4(pow(max(c, 0.0), vec3(0.85)), 1.0);
}
`;

export const SCENES = [
  { name: 'Aurora', calm: true, code: `
vec3 scene(vec2 uv) {
  vec3 c = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    float f = float(i);
    float y = uv.y + 0.35 - f * 0.22 + 0.5 * (fbm(vec2(uv.x * 0.9 + f * 3.1 + seed, beat * 0.06 + f)) - 0.5) * (1.0 + mid);
    float band = exp(-abs(y) * (7.0 - 3.0 * low)) + 0.35 * exp(-max(y, 0.0) * 2.2) * step(0.0, y);
    float rays = 0.6 + 0.4 * noise(vec2(uv.x * 9.0 + f * 7.0, beat * 0.25));
    c += key(f * 0.27 + uv.x * 0.08) * band * rays * (0.35 + 0.5 * mid + 0.3 * pulse);
  }
  float star = step(0.9975, hash(floor(uv * 170.0)));
  return c + star * (0.3 + high);
}` },
  { name: 'Silk', calm: true, code: `
vec3 scene(vec2 uv) {
  vec2 p = uv * 1.1 + seed;
  float t = beat * 0.05;
  vec2 q = vec2(fbm(p + t), fbm(p + 4.7 - t));
  vec2 r = vec2(fbm(p + 3.0 * q + vec2(1.7, 9.2) + t), fbm(p + 3.0 * q + vec2(8.3, 2.8)));
  float f = fbm(p + 3.2 * r);
  float fold = pow(abs(sin(f * 11.0 + beat * 0.12)), 6.0);
  vec3 c = key(f * 1.3 + q.x * 0.4) * (0.15 + 0.95 * f * f * (0.7 + mid));
  return c + fold * key(f + 0.33) * (0.18 + 0.5 * high + 0.35 * pulse);
}` },
  { name: 'Tide', calm: true, code: `
vec3 scene(vec2 uv) {
  vec3 c = key(0.1) * 0.05;
  float sun = length(uv - vec2(0.0, 0.32));
  c += key(0.02) * (smoothstep(0.36 + 0.03 * pulse, 0.33, sun) * 0.9 + 0.09 / (0.12 + sun * sun));
  for (int i = 0; i < 9; i++) {
    float f = float(i) / 9.0;
    float y = 0.12 - f * 1.25;
    float wave = 0.07 * (0.4 + low + f) * sin(uv.x * (5.0 - 2.5 * f) + beat * 0.3 * (1.0 + f) + f * 9.0 + seed)
      + 0.05 * mid * sin(uv.x * 11.0 - beat * 0.45 + f * 5.0);
    float d = uv.y - y - wave;
    c = mix(c, key(0.3 + f * 0.5) * (0.05 + 0.16 * f), smoothstep(0.012, -0.012, d));
    c += key(0.25 + f * 0.6) * exp(-abs(d) * 65.0) * (0.35 + 0.7 * high + 0.45 * pulse);
  }
  return c;
}` },
  { name: 'Kaleidoscope', calm: false, code: `
vec3 scene(vec2 uv) {
  float n = 6.0 + 2.0 * floor(mod(seed, 3.0));
  float r = length(uv), a = atan(uv.y, uv.x) + beat * 0.04;
  a = abs(mod(a, TAU / n) - TAU / n * 0.5);
  vec2 p = vec2(cos(a), sin(a)) * r;
  vec3 c = vec3(0.0);
  for (int i = 0; i < 5; i++) {
    float f = float(i);
    p = abs(rot(0.55 + 0.03 * sin(beat * TAU / 32.0) + seed) * p) - vec2(0.34 - 0.05 * pulse, 0.16 + 0.05 * low);
    float d = min(abs(p.x), abs(length(p) - 0.3));
    c += key(f * 0.21 + r * 0.35 - beat * 0.03125) * 0.012 / (d + 0.012) * (0.35 + 0.5 * mid + 0.7 * pulse);
  }
  return c * smoothstep(2.4, 0.2, r);
}` },
  { name: 'Tunnel', calm: false, code: `
vec3 scene(vec2 uv) {
  uv += 0.16 * vec2(sin(beat * TAU / 32.0), cos(beat * TAU / 24.0));
  float r = length(uv) + 1e-3, a = atan(uv.y, uv.x);
  float z = 0.55 / r + beat * 0.5;
  float twist = a / TAU * 12.0 + sin(z * 0.4) * 1.5;
  float ring = pow(1.0 - abs(fract(z) - 0.5) * 2.0, 9.0);
  float rib = pow(1.0 - abs(fract(twist) - 0.5) * 2.0, 14.0);
  float tile = hash(vec2(floor(z), mod(floor(twist), 12.0)) + seed);
  float lit = smoothstep(0.86 - 0.5 * strength, 1.0, tile);
  vec3 c = key(z * 0.06) * (ring * (0.35 + 1.5 * pulse) + rib * (0.18 + 0.7 * mid));
  c += key(tile + 0.3) * lit * (0.18 + high + pulse) * 0.7;
  return c * smoothstep(0.0, 0.7, r) + key(0.1) * pulse * 0.13 / (r + 0.12);
}` },
  { name: 'Lasers', calm: false, code: `
vec3 scene(vec2 uv) {
  vec3 c = key(0.6) * 0.09 * fbm(uv * 2.0 + vec2(beat * 0.1, 0.0));
  float bar = floor(beat / 4.0);
  for (int i = 0; i < 10; i++) {
    float f = float(i);
    float side = mod(f, 2.0) * 2.0 - 1.0;
    vec2 from = vec2(side * (0.35 + 0.16 * f), -1.15);
    float sweep = sin(beat * TAU / 16.0 + f * 0.7 + bar * 1.3) * 0.75 * side;
    vec2 d = normalize(vec2(sweep, 1.0));
    vec2 q = uv - from;
    float along = dot(q, d), off = abs(q.x * d.y - q.y * d.x);
    float gate = 0.25 + 0.75 * step(0.45 - 0.35 * strength, hash(vec2(f, floor(beat * 2.0)) + seed));
    float smoke = 0.55 + 0.45 * noise(q * 5.0 - vec2(0.0, beat * 0.6));
    c += key(f * 0.13 + bar * 0.17) * step(0.0, along) * gate * smoke
      * (0.0045 / (off + 0.0045) + 0.12 * exp(-off * 14.0)) * (0.35 + 0.6 * high + 0.9 * pulse);
  }
  return c;
}` },
  { name: 'Globe', calm: false, code: `
vec3 scene(vec2 uv) {
  float size = 0.62 + 0.05 * pulse, r = length(uv) / size;
  vec3 c = key(0.1) * 0.05 / (abs(r - 1.0) + 0.05) * (0.4 + pulse);
  for (int i = 0; i < 3; i++) {
    float age = fract(beat * 0.25 + float(i) / 3.0);
    c += key(float(i) * 0.33) * (1.0 - age) * 0.013 / (abs(r - 1.0 - age * 2.2) + 0.013) * (0.2 + low);
  }
  if (r < 1.0) {
    vec3 n = vec3(uv / size, sqrt(1.0 - r * r));
    n.xz = rot(beat * TAU / 64.0) * n.xz;
    n.yz = rot(0.4 * sin(beat * TAU / 48.0)) * n.yz;
    vec2 g = vec2(atan(n.x, n.z) / TAU * 16.0, asin(clamp(n.y, -1.0, 1.0)) / TAU * 16.0);
    vec2 cell = floor(g), q = abs(fract(g) - 0.5);
    float seam = smoothstep(0.44, 0.49, max(q.x, q.y));
    float on = step(0.72 - 0.5 * strength, hash(cell + floor(beat) * 0.37 + seed));
    float eye = smoothstep(0.32, 0.05, length(fract(g) - 0.5)) * on;
    vec3 metal = vec3(0.16, 0.115, 0.08) * (0.35 + 0.9 * max(0.0, dot(vec3(uv / size, sqrt(1.0 - r * r)), normalize(vec3(-0.5, 0.7, 0.6)))));
    c = metal * (1.0 - 0.8 * seam) + key(hash(cell)) * eye * (0.35 + 1.6 * pulse + high)
      + key(0.5) * seam * (0.14 + 0.5 * mid);
  }
  return c;
}` },
  { name: 'Warp', calm: false, code: `
vec3 scene(vec2 uv) {
  vec3 c = key(0.7) * 0.06 / (length(uv) + 0.35);
  uv = rot(beat * 0.02) * uv;
  for (int i = 0; i < 7; i++) {
    float f = float(i);
    float z = fract(f / 7.0 + beat * (0.0625 + 0.0625 * floor(strength * 2.0)));
    vec2 p = uv * mix(9.0, 0.6, z) + f * 13.7 + seed;
    vec2 cell = floor(p), q = fract(p) - 0.5;
    float h = hash(cell);
    float inside = smoothstep(0.5, 0.25, max(abs(q.x), abs(q.y)));
    q += 0.4 * (vec2(h, hash(cell + 5.3)) - 0.5);
    vec2 dir = normalize(uv + 1e-3);
    float along = dot(q, dir), off = abs(q.x * dir.y - q.y * dir.x);
    float streak = 0.006 / (length(vec2(along * (0.25 - 0.15 * low), off)) + 0.006);
    c += key(h) * streak * inside * step(0.55, h) * z * (1.0 - z) * 3.6 * (0.45 + high + 0.9 * pulse);
  }
  return c;
}` },
];
