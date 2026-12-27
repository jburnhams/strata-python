// A photograph of the thing: what its file says it is made of, in a room with a window and a lamp, and its soft shadow
// on the ground. The lamp stays where it is in the room, so turning the thing turns its shadow with it.

fn coated(rest: vec3f, across: f32, own: vec3f) -> Coat { return Coat(own, 0.0); } // lit.wgsl asks every look for one

// ---- the lamp, which hangs in the room and not before the eye

fn in_room(way: vec3f) -> vec3f { return (vec4f(way, 0.0) * frame.view).xyz; } // the view only turns, so its other way round turns back
/** Where a point of the room is on the shadow map, and how far from the lamp, all from 0 to 1. */
fn room_lamp(p: vec3f) -> vec3f {
  let back = normalize(lamp_way); let aside = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(back.y) > 0.9999);
  let right = normalize(cross(aside, back)); let up = cross(back, right);
  return vec3f(dot(p, right), -dot(p, up), -dot(p, back)) / REACH * 0.5 + 0.5;
}
@vertex fn room_shadow_vs(v: Point) -> Shade {
  let at = room_lamp(v.at); return Shade(vec4f(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0, at.z, 1.0), v.uv);
}
/** How much of the lamp reaches a point: 0 in full shadow. The shadow is sharp where it touches and softer further off. */
fn open_to(map: texture_depth_2d, p: vec3f, lean: f32, turn: f32) -> f32 {
  let at = room_lamp(p); let texels = vec2f(textureDimensions(map)); var gap = 0.0; var found = 0.0;
  if (any(at.xy < vec2f(0.0)) || any(at.xy > vec2f(1.0))) { return 1.0; }
  for (var i = 0; i < 16; i++) {
    let r = sqrt((f32(i) + 0.5) / 16.0) * lamp_softness * 2.0; let a = f32(i) * 2.39996 + turn;
    let d = textureLoad(map, vec2i(clamp(at.xy + r * vec2f(cos(a), sin(a)), vec2f(0.0), vec2f(0.9999)) * texels), 0);
    if (d < min(at.z - lean, 1.0)) { // 1 is nothing at all, however far the ground is
      gap += at.z - d; found += 1.0; }
  }
  if (found == 0.0) { return 1.0; }
  let wide = clamp(gap / found * 0.35, 0.0025, lamp_softness * 2.0); var open = 0.0;
  for (var i = 0; i < 32; i++) {
    let r = sqrt((f32(i) + 0.5) / 32.0) * wide; let a = f32(i) * 2.39996 + turn;
    open += step(min(at.z - lean, 1.0), textureLoad(map, vec2i(clamp(at.xy + r * vec2f(cos(a), sin(a)), vec2f(0.0), vec2f(0.9999)) * texels), 0));
  }
  return open / 32.0;
}

// ---- the room

/** What is seen of the room that way: pale above, dimmer below, a window to one side and a lit panel overhead. */
fn room(way: vec3f, rough: f32) -> vec3f {
  let soft = 0.15 + rough; let tight = mix(60.0, 1.5, sqrt(rough));
  let sky = mix(vec3f(floor_shine), vec3f(1.0), smoothstep(-soft, soft, way.y));
  let window = moon_light * exp(tight * (dot(way, normalize(moon_way)) - 1.0)) * mix(3.0, 1.0, rough);
  return room_light * sky * (1.0 + 2.0 * exp(tight * (way.y - 1.0))) + window;
}
/** Keeps a bright colour's hue as it nears white (the Khronos neutral curve). */
fn developed(light: vec3f) -> vec3f {
  let x = min(light.r, min(light.g, light.b)); var c = light - select(0.04, x - 6.25 * x * x, x < 0.08);
  let peak = max(c.r, max(c.g, c.b)); let from_ = 0.76; if (peak < from_) { return c; }
  let d = 1.0 - from_; let top = 1.0 - d * d / (peak + d - from_); c *= top / peak;
  return mix(c, vec3f(top), 1.0 - 1.0 / (0.15 * (peak - top) + 1.0));
}

@fragment fn real_fs(v: Seen, @builtin(front_facing) front: bool) -> Lit {
  let own = textureSample(skin, skin_sampler, v.uv) * part.colour; let base = own.rgb * v.colour;
  if (own.a < part.cutoff || (part.cutoff < 0.0 && own.a < 0.004)) { discard; }
  var shape = normalize(v.faces); if (!front) { shape = -shape; }
  let n = in_room(shape); let eye = in_room(normalize(-v.at)); let lamp = normalize(lamp_way);
  let p = in_room(v.at - (frame.view * vec4f(0.0, 0.0, 0.0, 1.0)).xyz);
  let rough = max(part.rough, least_rough); let own_shine = mix(vec3f(0.04), base, part.metal); let dull = base * (1.0 - part.metal);
  let facing = max(dot(n, lamp), 0.0); let ne = max(dot(n, eye), 1e-3);

  // The lamp: matt colour, and a highlight the size of the roughness.
  let h = normalize(lamp + eye); let nh = max(dot(n, h), 0.0); let a = rough * rough; let q = nh * nh * (a * a - 1.0) + 1.0;
  let k = a * 0.5; let hidden = 0.25 / ((facing * (1.0 - k) + k) * (ne * (1.0 - k) + k));
  let glance = own_shine + (1.0 - own_shine) * pow(1.0 - max(dot(h, eye), 0.0), 5.0);
  let open = open_to(shadow, p, 0.004 + 0.012 * (1.0 - facing), dither(v.on.xy));
  var light = lamp_light * facing * open * (dull / 3.1416 + glance * min(a * a / (3.1416 * q * q) * hidden, 8.0));

  // The room: matt colour from the side it faces, and the room mirrored (Karis's fit for how much of it).
  let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
  let e = min(r.x * r.x, exp2(-9.28 * ne)) * r.x + r.y; let much = vec2f(-1.04, 1.04) * e + r.zw;
  light += dull * room(n, 1.0) + (own_shine * much.x + much.y) * room(reflect(-eye, n), rough) + part.glow;
  var cover = 1.0;
  if (part.cutoff <= 0.0) { cover = select(1.0, own.a, part.cutoff < 0.0) * (1.0 - 0.8 * part.transmission); }
  return Lit(vec4f(developed(light), cover), vec4f(shape, -v.at.z));
}

// ---- the thing, over its shadow on the ground it stands on

@group(1) @binding(2) var fallen: texture_depth_2d;

@fragment fn finish_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy); let here = second(at).r; var dark = 0.0;
  let from_ = in_room(-frame.view[3].xyz); let way = in_room(place(on.xy, 1.0)); let far = (frame.low.y - from_.y) / way.y;
  if (here < 1.0 && way.y < 0.0 && far > 0.0) { dark = ground_shadow * (1.0 - open_to(fallen, from_ + way * far, 0.003, dither(on.xy))); }
  let cover = here + dark * (1.0 - here);
  return laid(first(at).rgb * here / max(cover, 1e-6), cover);
}
