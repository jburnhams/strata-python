// What every look can use: how the model, the camera and the picture arrive, noise that is the same on every machine, and
// a few ways to read the picture. The model or scene stands round the origin and fits a ball of radius 1.

struct Frame { view: mat4x4f, lens: mat4x4f, low: vec4f, high: vec4f, size: vec2f, time: f32, ground: vec4f }
struct Part { colour: vec4f, glow: vec3f, metal: f32, rough: f32, transmission: f32, cutoff: f32 }
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var smooth_: sampler;
@group(2) @binding(0) var<uniform> part: Part;
@group(2) @binding(1) var skin: texture_2d<f32>;
@group(2) @binding(2) var skin_sampler: sampler;

struct Point {
  @location(0) at: vec3f, @location(1) faces: vec3f, @location(2) uv: vec2f, @location(3) rest: vec3f, @location(4) colour: vec3f,
}

// ---- noise: whole-number arithmetic, so every machine draws the same marks

fn mixed(a: vec3u) -> u32 {
  var v = a * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v.x ^ v.y;
}
fn any3(cell: vec3i, salt: u32) -> vec3f {
  let c = vec3u(cell + 32768);
  return vec3f(f32(mixed(c + salt)), f32(mixed(c + salt + 101u)), f32(mixed(c + salt + 211u))) / 4294967295.0;
}
fn grain(p: vec3f, salt: u32) -> f32 {
  let cell = vec3i(floor(p)); let f = fract(p); let s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var sum = 0.0;
  for (var i = 0; i < 8; i++) {
    let o = vec3i(i & 1, (i >> 1u) & 1, i >> 2u); let w = mix(1.0 - s, s, vec3f(o));
    sum += w.x * w.y * w.z * dot(any3(cell + o, salt) * 2.0 - 1.0, f - vec3f(o));
  }
  return sum * 1.3;
}
fn cloud(at: vec3f, octaves: u32, salt: u32) -> f32 {
  var p = at; var sum = 0.0; var size = 1.0; var whole = 0.0;
  for (var i = 0u; i < octaves; i++) { sum += grain(p, salt + i) * size; whole += size; size *= 0.5; p *= 2.0; }
  return 0.5 + 0.5 * sum / whole;
}
fn turned(at: vec3f, by: vec3f) -> vec3f { // about x, then y, then z
  let c = cos(by); let s = sin(by); var p = at;
  p = vec3f(p.x, c.x * p.y - s.x * p.z, s.x * p.y + c.x * p.z);
  p = vec3f(c.y * p.x + s.y * p.z, p.y, -s.y * p.x + c.y * p.z);
  return vec3f(c.z * p.x - s.z * p.y, s.z * p.x + c.z * p.y, p.z);
}
fn dither(at: vec2f) -> f32 { return fract(52.9829189 * fract(dot(at, vec2f(0.06711056, 0.00583715)))) * 6.2832; }

// ---- the picture: what earlier passes drew

@group(1) @binding(0) var one: texture_2d<f32>;
@group(1) @binding(1) var two: texture_2d<f32>;
@group(1) @binding(2) var three: texture_2d<f32>;
@group(1) @binding(3) var four: texture_2d<f32>;

@vertex fn picture_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
fn first(q: vec2i) -> vec4f { return textureLoad(one, clamp(q, vec2i(0), vec2i(frame.size) - 1), 0); }
fn second(q: vec2i) -> vec4f { return textureLoad(two, clamp(q, vec2i(0), vec2i(frame.size) - 1), 0); }
// The strokes were sized for a model filling 1,024 pixels, and shrink and grow with it.
fn stroke() -> f32 {
  let away = length((frame.view * vec4f(0.0, 0.0, 0.0, 1.0)).xyz);
  return clamp(1.08 * frame.size.y * frame.lens[1][1] / away / 1024.0, 0.2, 4.0);
}
fn place(on: vec2f, z: f32) -> vec3f {
  let q = on / frame.size * 2.0 - 1.0; return vec3f(q.x / frame.lens[0][0] * z, -q.y / frame.lens[1][1] * z, -z);
}

const GREY = vec3f(0.30, 0.59, 0.11);
/** The sheet a drawing on paper is on: `paper` under the thing, and round it the scene's ground when there is one. */
fn sheet_of(paper_: vec3f, cover: f32) -> vec3f { return mix(select(paper_, frame.ground.rgb, frame.ground.w > 0.0), paper_, cover); }
/** The finished colour with the scene's ground behind it, or cut out when there is none (`ground.w` is 0). */
fn laid(colour: vec3f, cover: f32) -> vec4f {
  if (frame.ground.w > 0.0) { return vec4f(mix(frame.ground.rgb, colour, cover), 1.0); }
  return vec4f(colour, cover);
}
