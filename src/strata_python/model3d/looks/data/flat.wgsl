// The paint as it is with no light on it, inside an ink line, seen with no perspective: a drawing of the thing.

struct Seen { @builtin(position) on: vec4f, @location(0) deep: f32, @location(1) faces: vec3f, @location(2) uv: vec2f, @location(3) colour: vec3f }
struct Paint { @location(0) colour: vec4f, @location(1) shape: vec4f } // shape: which way it faces (x, y), how deep, and 1

/** Rays side by side, that keep the size the middle of the thing had. */
@vertex fn flat_vs(v: Point) -> Seen {
  let at = (frame.view * vec4f(v.at, 1.0)).xyz; let away = -(frame.view * vec4f(0.0, 0.0, 0.0, 1.0)).z;
  let on = at.xy * vec2f(frame.lens[0][0], frame.lens[1][1]) / away;
  return Seen(vec4f(on, clamp(0.5 - (at.z + away) / 8.0, 0.0, 1.0), 1.0), -at.z, (frame.view * vec4f(v.faces, 0.0)).xyz, v.uv, v.colour);
}
@fragment fn flat_fs(v: Seen, @builtin(front_facing) front: bool) -> Paint {
  let own = textureSample(skin, skin_sampler, v.uv) * part.colour;
  if (own.a < part.cutoff || (part.cutoff < 0.0 && own.a < 0.004)) { discard; }
  var cover = 1.0;
  if (part.cutoff <= 0.0) { cover = select(1.0, own.a, part.cutoff < 0.0) * (1.0 - 0.8 * part.transmission); }
  let n = normalize(v.faces); let way = select(-n, n, front);
  return Paint(vec4f(min(own.rgb * v.colour + part.glow, vec3f(1.0)), cover), vec4f(way.xy, v.deep, 1.0));
}

/** Which way what is at a point faces, and how deep it is. A point on the edge is part empty, and what is empty is all 0. */
fn turned_to(shape: vec4f) -> vec4f { let s = shape.xyz / shape.a; return vec4f(s.xy, sqrt(max(1.0 - dot(s.xy, s.xy), 0.0)), s.z); }
/** 1 on the ink: just inside the outline, and where one part passes in front of another or the surface folds. */
fn inked(shapes: texture_2d<f32>, at: vec2i, width: f32) -> f32 {
  let last = vec2i(frame.size) - 1; let here = textureLoad(shapes, at, 0);
  if (here.a < 0.01) { return 0.0; }
  var near = width + 1.0;
  for (var i = 0; i < 16; i++) { let a = f32(i) * 0.3927; for (var r = 1.0; r <= ceil(width); r += 1.0) {
    let q = clamp(vec2i(floor(vec2f(at) + 0.5 + vec2f(cos(a), sin(a)) * r)), vec2i(0), last);
    if (textureLoad(shapes, q, 0).a < 0.5) { near = min(near, r); break; } } }
  var ink_ = clamp(1.0 - (near - 0.5) / width, 0.0, 1.0);
  let reach = max(1, i32(width * 0.5 + 0.5)); let mid = turned_to(here);
  for (var i = 0; i < 2; i++) {
    let o = select(vec2i(0, reach), vec2i(reach, 0), i == 0);
    let ahead = textureLoad(shapes, clamp(at + o, vec2i(0), last), 0); let back = textureLoad(shapes, clamp(at - o, vec2i(0), last), 0);
    if (min(ahead.a, back.a) < 0.99) { continue; }
    let a = turned_to(ahead); let b = turned_to(back);
    // A slope goes down evenly, so what counts is how far the middle is from half way.
    let jump = abs(a.w + b.w - 2.0 * mid.w); let fold = distance(a.xyz, b.xyz);
    ink_ = max(ink_, max(smoothstep(0.04, 0.08, jump), smoothstep(crease * 0.85, crease * 1.15, fold)));
  }
  return ink_;
}
fn screen(c: vec3f) -> vec3f { return select(1.055 * pow(max(c, vec3f(1e-5)), vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c < vec3f(0.0031308)); }

@fragment fn finish_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy); let c = first(at); let s = second(at); let width = max(line_width * stroke(), 1.0);
  var cover = s.a; var colour = mix(screen(c.rgb / max(c.a, 1e-6)), ink, inked(two, at, width));
  let shape = textureLoad(four, at, 0); let much = shape.a;
  if (much > 0.01) {
    let g = textureLoad(three, at, 0) / much;
    if (cover < 0.5 || shape.z / much < s.z / cover + 0.001) {
      let behind = select(empty_glass, colour, cover > 0.0);
      let glass = mix(mix(behind, screen(g.rgb), min(g.a, 1.0)), ink, inked(four, at, width));
      colour = select(mix(colour, glass, much), glass, cover <= 0.0); cover = max(cover, much);
    }
  }
  return laid(colour, cover);
}
