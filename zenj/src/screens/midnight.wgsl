// Midnight on the screens: the last minute's numerals engraved and lit inside
// a clock of turning rings, and the new year in gold under fireworks. Drawn
// over the scene, which shows through where this is clear.

struct Moment {
    // The picture's size in pixels.
    size: vec2f,
    // Seconds to midnight; after it, less than nothing.
    to: f32,
    // How wide the words' field is for its height.
    aspect: f32,
};

@group(0) @binding(0) var<uniform> m: Moment;
@group(0) @binding(1) var words: texture_2d<f32>;
@group(0) @binding(2) var smooth_: sampler;

const TAU: f32 = 6.2831853;

@vertex
fn corners(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

fn chance(x: f32) -> f32 {
    return fract(sin(x * 127.1 + 11.7) * 43758.547);
}

fn wheel(h: f32) -> vec3f {
    return 0.5 + 0.5 * cos(TAU * (h + vec3f(0.0, 0.67, 0.33)));
}

// How bright a line `wide` at distance `d` is, `px` a pixel.
fn line(d: f32, wide: f32, px: f32) -> f32 {
    return 1.0 - smoothstep(wide, wide + px * 1.5, abs(d));
}

// The words' field at `p`, the words `tall` high about the middle: 1 deep
// inside the letters, 0 on their edge, −1 far out.
fn letters(p: vec2f, tall: f32) -> f32 {
    let uv = vec2f(p.x / (tall * m.aspect), p.y / tall) + 0.5;
    let d = textureSampleLevel(words, smooth_, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).r;
    let off = max(abs(uv - 0.5) - 0.5, vec2f(0.0));
    return (d - 0.50196) * 2.0 - length(off) * 8.0;
}

// The letters at `p` engraved: guilloche lines following their shape, a lit
// rim with a glint running round it, and a glow outside. Its light, and how
// far it covers the scene.
fn engraved(p: vec2f, tall: f32, warm: vec3f, cool: vec3f, t: f32) -> vec4f {
    let d = letters(p, tall);
    let inside = smoothstep(0.0, 0.03, d);
    let a = atan2(p.y, p.x);
    let r = length(p);
    // Two sets of fine lines crossing, one along the edge, one a rosette.
    let inlay = 0.5 + 0.5 * cos(d * 75.0 - t * 3.0);
    let rose = 0.5 + 0.5 * cos(r * 150.0 + 7.0 * sin(a * 12.0 + t * 0.7) - t * 2.0);
    let cut = pow(inlay, 5.0) + 0.55 * pow(rose, 7.0);
    let up = clamp(0.5 - p.y / tall, 0.0, 1.0);
    let metal = mix(warm, cool, up);
    let sheen = pow(0.5 + 0.5 * cos((p.x + p.y * 0.6) * 5.0 - t * 2.5), 16.0);
    var c = inside * (metal * (0.10 + 0.75 * cut) + vec3f(0.85) * sheen * 0.7);
    let rim = 1.0 - smoothstep(0.0, 0.07, abs(d - 0.03));
    let glint = pow(0.5 + 0.5 * cos(a * 2.0 - t * 3.5), 6.0);
    c += rim * (metal * 1.1 + vec3f(1.0) * (0.35 + 1.2 * glint));
    let halo = (1.0 - inside) * exp(-max(-d, 0.0) * 4.5);
    c += halo * metal * 0.45;
    return vec4f(c, max(inside * 0.86, halo * 0.55));
}

// The clock the numerals stand in: the minute's sixty marks going out, the
// second swept by a comet, and rings of teeth and lace turning against each
// other.
fn clock(p: vec2f, t: f32, px: f32, warm: vec3f, cool: vec3f, last: f32) -> vec3f {
    let r = length(p);
    // From the top, clockwise, 0 to 1.
    let turn = fract(atan2(p.x, -p.y) / TAU + 1.0);
    let gone = fract(-m.to);
    var c = vec3f(0.0);

    let mark = turn * 60.0;
    let near = abs(fract(mark) - 0.5);
    let index = floor(mark);
    let left = ceil(m.to);
    let lit = select(0.10, 1.0, index < left);
    let fifth = select(0.0, 1.0, (index % 5.0) < 0.5);
    let bar = (1.0 - smoothstep(0.22, 0.30, near))
        * smoothstep(0.395 - 0.012 * fifth, 0.398 - 0.012 * fifth, r)
        * (1.0 - smoothstep(0.425 + 0.01 * fifth, 0.428 + 0.01 * fifth, r));
    let going = select(0.0, 1.0 - gone, abs(index - left) < 0.5);
    c += bar * (mix(cool, warm, index / 60.0) * lit + vec3f(1.6) * going);

    let tail = fract(gone - turn + 1.0);
    c += line(r - 0.372, 0.0022, px) * (cool * 0.35 + warm * 1.8 * exp(-tail * 7.0));
    let head = vec2f(sin(gone * TAU), -cos(gone * TAU)) * 0.372;
    c += vec3f(1.0, 0.95, 0.85) * 0.00016 / (dot(p - head, p - head) + 0.00006);

    for (var i = 0; i < 4; i++) {
        let k = f32(i);
        let way = select(-1.0, 1.0, i % 2 == 0);
        let a = turn * TAU + way * t * (0.10 + 0.05 * k);
        let teeth = 24.0 + 12.0 * k;
        let lace = 0.455 + 0.034 * k + 0.009 * sin(a * teeth) * cos(a * (teeth / 4.0));
        c += line(r - lace, 0.0010, px) * mix(cool, warm, k / 3.0) * 0.75;
        let woven = 0.455 + 0.034 * k - 0.009 * sin(a * teeth) * cos(a * (teeth / 4.0));
        c += line(r - woven, 0.0010, px) * mix(warm, cool, k / 3.0) * 0.5;
    }

    // Each of the last ten seconds strikes a ring outward.
    let wave = 0.30 + gone * 0.9;
    c += last * line(r - wave, 0.004 * (1.0 - gone), px * 2.0) * warm * 2.2 * (1.0 - gone);
    let rays = pow(0.5 + 0.5 * cos(turn * TAU * 30.0 + t), 20.0);
    c += last * rays * warm * 0.5 * exp(-gone * 3.0) * smoothstep(0.42, 0.6, r);
    return c;
}

// One shell: up on its tail, then open in three rings of sparks that slow,
// fall and go out.
fn shell(p: vec2f, k: f32, t: f32, wide: f32) -> vec3f {
    let every = 2.3 + 1.1 * chance(k + 3.1);
    let clock = t + every * chance(k * 1.7);
    let n = floor(clock / every);
    let seed = k * 13.0 + n * 7.31;
    let s = clock - n * every;
    // None from before midnight.
    if (t - s < -0.02) {
        return vec3f(0.0);
    }
    let rise = 0.55;
    let at = vec2f((chance(seed) - 0.5) * wide * 0.95, -0.12 - 0.30 * chance(seed + 1.0));
    let tint = wheel(chance(seed + 2.0));
    if (s < rise) {
        let u = s / rise;
        let y = mix(0.55, at.y, 1.0 - (1.0 - u) * (1.0 - u));
        let q = p - vec2f(at.x + 0.008 * sin(s * 40.0), y);
        let tail = select(0.0, exp(-q.y * 16.0), q.y > 0.0) * exp(-abs(q.x) * 420.0);
        return vec3f(1.0, 0.8, 0.5) * (tail * 0.9 + 0.00004 / (dot(q, q) + 0.00002));
    }
    let b = s - rise;
    let life = every - rise;
    let fade = pow(clamp(1.0 - b / life, 0.0, 1.0), 1.5);
    let q = p - at - vec2f(0.0, 0.10 * b * b);
    let r = length(q);
    let big = 0.17 + 0.17 * chance(seed + 4.0);
    var c = vec3f(1.0, 0.95, 0.85) * exp(-b * 14.0) * 0.012 / (r * r + 0.004);
    if (r > big * 1.25) {
        return c;
    }
    let a = atan2(q.y, q.x) / TAU + 0.5;
    for (var i = 0; i < 3; i++) {
        let ring = f32(i);
        let many = 46.0 - 13.0 * ring;
        let slot = a * many + chance(seed + ring);
        let id = floor(slot) + ring * 71.0;
        let reach = big * (1.0 - 0.30 * ring) * (0.82 + 0.3 * chance(id + seed));
        let out = reach * (1.0 - exp(-3.6 * b));
        let back = reach * (1.0 - exp(-3.6 * max(b - 0.16, 0.0)));
        // Across the spark's own ray, and along it from its head to its tail.
        let side = (fract(slot) - 0.5 - 0.5 * (chance(id * 3.3 + seed) - 0.5)) * TAU / many * r;
        let along = r - clamp(r, back, out);
        let near = side * side + along * along;
        let hot = smoothstep(back - 0.001, out + 0.001, r);
        let twinkle = 0.55 + 0.45 * sin(t * 45.0 + id * 9.0);
        let glow = 0.0000075 / (near + 0.0000045) * (0.15 + hot);
        let hue = mix(tint, wheel(chance(seed + 6.0)), ring * 0.5);
        c += mix(hue, vec3f(1.0, 0.95, 0.85), 0.35 * exp(-b * 3.0))
            * glow * fade * mix(1.0, twinkle, smoothstep(0.3, 0.9, b / life));
    }
    return c;
}

// The new year's gold falling through the whole picture.
fn confetti(p: vec2f, t: f32) -> vec3f {
    var c = vec3f(0.0);
    for (var i = 0; i < 3; i++) {
        let k = f32(i);
        let scale = 9.0 + 5.0 * k;
        let q = vec2f(p.x + 0.02 * sin(t + p.y * 7.0 + k), p.y - t * (0.10 + 0.04 * k)) * scale;
        let cell = floor(q);
        let id = cell.x * 17.3 + cell.y * 91.7 + k * 31.0;
        let o = fract(q) - 0.5 - 0.6 * (vec2f(chance(id), chance(id + 1.0)) - 0.5);
        let flip = abs(sin(t * (2.0 + 3.0 * chance(id + 2.0)) + id));
        let d = max(abs(o.x) / 0.045, abs(o.y) / (0.012 + 0.05 * flip));
        let on = select(0.0, 1.0, chance(id + 3.0) > 0.55);
        c += on * (1.0 - smoothstep(0.8, 1.1, d)) * (0.35 + 0.9 * flip)
            * mix(vec3f(1.0, 0.75, 0.3), wheel(chance(id + 4.0)), 0.45);
    }
    return c;
}

@fragment
fn paint(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let px = 1.0 / m.size.y;
    // One unit high, but no narrower than three quarters of that.
    let fit = max(1.0, 0.75 * m.size.y / m.size.x * 1.35);
    let p = (at.xy - 0.5 * m.size) * px * fit;
    let gold = vec3f(1.0, 0.66, 0.20);
    let t = 60.0 - m.to;
    if (m.to > 0.0) {
        let last = 1.0 - smoothstep(10.0, 10.05, m.to);
        let gone = fract(-m.to);
        let warm = mix(vec3f(1.0, 0.25, 0.65), gold, last);
        let cool = mix(vec3f(0.20, 0.80, 1.0), vec3f(1.0, 0.95, 0.75), last);
        // Struck large as it comes in, then drawn slowly closer.
        let strike = 1.0 + (0.16 + 0.22 * last) * exp(-gone * 9.0) - 0.05 * gone;
        let n = engraved(p, 0.53 * strike, warm, cool, t);
        let r = length(p);
        let dial = clock(p, t, px * fit, warm, cool, last) * (1.0 - n.a);
        let come = smoothstep(60.0, 59.0, m.to);
        let dark = 0.72 * (1.0 - smoothstep(0.44, 0.95, r)) + 0.25;
        let flash = last * exp(-gone * 12.0) * 0.25;
        let c = n.rgb + dial + warm * flash * exp(-r * 2.0);
        return vec4f(c * come, clamp(max(n.a, dark) * come, 0.0, 1.0));
    }
    let after = -m.to;
    let wide = m.size.x / m.size.y * fit;
    var sky = vec3f(0.0);
    for (var i = 0; i < 12; i++) {
        sky += shell(p, f32(i), after, wide);
    }
    sky += confetti(p, after) * smoothstep(0.0, 1.5, after);
    let strike = 1.0 + 0.6 * exp(-after * 5.0) + 0.012 * sin(after * 2.4);
    let tall = min(0.62, wide * 0.94 / m.aspect);
    let n = engraved(p, tall * strike, gold, vec3f(1.0, 0.96, 0.80), t);
    let flash = exp(-after * 3.0);
    let go = 1.0 - smoothstep(57.0, 60.0, after);
    let c = sky * (1.0 - n.a * 0.8) + n.rgb + vec3f(1.0, 0.95, 0.85) * flash;
    return vec4f(c * go, clamp(max(n.a, 0.62) + flash, 0.0, 1.0) * go);
}
