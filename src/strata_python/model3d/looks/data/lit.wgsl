// A model lit by a lamp and a second light (the moon), with soft shadows, dark corners, glass and the lines where parts
// cross, ready for a look to finish. The look gives the numbers, and `coated`: how its paint lies on the thing itself.

struct Coat { colour: vec3f, height: f32 }

// ---- the lamp's shadow. The lamp hangs in the same place for the eye, whichever way the model is turned.

const REACH = 1.6; // a limb leaves the ball a resting model fills

fn by_lamp(seen: vec3f) -> vec3f { // where a point is on the shadow map, and how far from the lamp, all from 0 to 1
  let back = normalize(lamp_way);
  let aside = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(back.y) > 0.9999); // a lamp straight overhead
  let right = normalize(cross(aside, back)); let up = cross(back, right);
  let p = seen - (frame.view * vec4f(0.0, 0.0, 0.0, 1.0)).xyz;
  return vec3f(dot(p, right), -dot(p, up), -dot(p, back)) / REACH * 0.5 + 0.5;
}
struct Shade { @builtin(position) on: vec4f, @location(0) uv: vec2f }
@vertex fn shadow_vs(v: Point) -> Shade {
  let at = by_lamp((frame.view * vec4f(v.at, 1.0)).xyz);
  return Shade(vec4f(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0, at.z, 1.0), v.uv);
}
@fragment fn shadow_fs(v: Shade) { // a leaf's shadow is a leaf, not the card it is painted on
  if (textureSample(skin, skin_sampler, v.uv).a * part.colour.a < part.cutoff) { discard; }
}

// ---- the model under the lamp and the moon

@group(1) @binding(0) var shadow: texture_depth_2d;

struct Seen {
  @builtin(position) on: vec4f, @location(0) at: vec3f, @location(1) faces: vec3f, @location(2) uv: vec2f,
  @location(3) rest: vec3f, @location(4) colour: vec3f,
}
struct Lit { @location(0) light: vec4f, @location(1) shape: vec4f }

@vertex fn lit_vs(v: Point) -> Seen {
  var out: Seen; let at = frame.view * vec4f(v.at, 1.0);
  out.at = at.xyz; out.on = frame.lens * at; out.faces = (frame.view * vec4f(v.faces, 0.0)).xyz; out.uv = v.uv;
  out.rest = vec3f(v.rest.x, -v.rest.z, v.rest.y); // Blender's axes, as the dabs were tuned in
  out.colour = v.colour;
  return out;
}

fn under(way: vec3f, light: vec3f, n: vec3f, eye: vec3f, base: vec3f, metal: f32, rough: f32) -> vec3f {
  let d = max(dot(n, way), 0.0); let h = normalize(way + eye); let nh = dot(n, h);
  let a = rough * rough; let q = nh * nh * (a * a - 1.0) + 1.0;
  let shine = a * a / (12.566 * q * q) / max(0.35, dot(h, eye));
  return light * d * (base * (1.0 - metal) / 3.1416 + mix(vec3f(0.04), base, metal) * shine);
}

@fragment fn lit_fs(v: Seen, @builtin(front_facing) front: bool) -> Lit {
  let own = textureSample(skin, skin_sampler, v.uv) * part.colour;
  let across = fwidth(v.rest); let dx = dpdx(v.at); let dy = dpdy(v.at);
  let coat = coated(v.rest, length(across), own.rgb * v.colour);
  let near = coat.height;
  let nx = dpdx(near); let ny = dpdy(near);
  // `cutoff` is above 0 for a skin with holes, 0 for one with no clear parts whatever its alpha says, and -1 for one that
  // is as clear as its alpha says.
  if (own.a < part.cutoff || (part.cutoff < 0.0 && own.a < 0.004)) { discard; }
  let base = coat.colour;

  var n = normalize(v.faces); if (!front) { n = -n; }
  let shape = n;
  // The edge of a dab stands up a little.
  let rx = cross(dy, n); let ry = cross(n, dx); let det = dot(dx, rx);
  n = normalize(abs(det) * n - sign(det) * (nx * rx + ny * ry) * ridge);

  let lamp = normalize(lamp_way); let eye = normalize(-v.at); let at = by_lamp(v.at); let turn = dither(v.on.xy);
  let lean = 0.004 + 0.012 * (1.0 - max(dot(shape, lamp), 0.0)); let texels = vec2f(textureDimensions(shadow)); var open = 0.0;
  for (var i = 0; i < 12; i++) {
    let r = sqrt((f32(i) + 0.5) / 12.0) * lamp_softness; let a = f32(i) * 2.39996 + turn;
    let q = clamp(at.xy + r * vec2f(cos(a), sin(a)), vec2f(0.0), vec2f(0.9999));
    open += step(at.z - lean, textureLoad(shadow, vec2i(q * texels), 0));
  }
  let metal = select(part.metal, 0.0, part.metal < 0.5); // some packs give everything a little: skin is not metal
  let rough = max(part.rough, least_rough); // paint has no mirrors in it
  var light = under(lamp, lamp_light, n, eye, base, metal, rough) * open / 12.0;
  light += under(normalize(moon_way), moon_light, n, eye, base, metal, rough) + base * room_light + part.glow;
  var cover = 1.0;
  if (part.cutoff <= 0.0) { cover = select(1.0, own.a, part.cutoff < 0.0) * (1.0 - 0.8 * part.transmission); }
  return Lit(vec4f(light, cover), vec4f(shape, -v.at.z));
}

// How curved the glass at a point is, from 0 (flat) to 1: how far the way it faces turns across the pixels beside it,
// for each unit of the model. `pixel` is how wide one is there. A ball as big as the whole model still counts as 1.
fn curve(here: vec2i, n: vec3f, pixel: f32) -> f32 {
  let reach = max(2, i32(floor(3.0 * stroke() + 0.5))); var turns = 0.0;
  for (var i = 0; i < 2; i++) {
    let o = select(vec2i(0, reach), vec2i(reach, 0), i == 0);
    var a = n; var b = n; var steps = 0.0;
    let one_side = textureLoad(four, here + o, 0); let other = textureLoad(four, here - o, 0);
    if (length(one_side.xyz) > 0.99) { a = normalize(one_side.xyz); steps += 1.0; }
    if (length(other.xyz) > 0.99) { b = normalize(other.xyz); steps += 1.0; }
    turns = max(turns, distance(a, b) / (max(steps, 1.0) * f32(reach) * pixel));
  }
  return clamp(turns, 0.0, 1.0);
}

struct Shaded { @location(0) colour: vec4f, @location(1) cover: vec4f }

@fragment fn shade_fs(@builtin(position) on: vec4f) -> Shaded {
  let here = vec2i(on.xy); let c = first(here); var s = second(here); var colour = c.rgb / max(c.a, 1e-6); var solid = c.a;
  let lens = vec2f(frame.lens[0][0], -frame.lens[1][1]) * frame.size * 0.5; // from the eye's units to pixels
  if (solid > 0.0) {
    s /= solid; // the edge of the thing is part empty ground
    let n = normalize(s.xyz); let p = place(on.xy, s.w); var dark = 0.0; let turn = dither(on.xy);
    for (var i = 0; i < 20; i++) {
      let r = (f32(i) + 0.5) / 20.0 * corner_reach; let a = f32(i) * 2.39996 + turn;
      let q = vec2i(floor(on.xy + r * vec2f(cos(a), sin(a)) * lens / s.w));
      if (first(q).a < 0.99) { continue; }
      let v = place(vec2f(q) + 0.5, second(q).w) - p; let far = length(v);
      dark += max(dot(n, v) / max(far, 1e-4) - 0.08, 0.0) * (1.0 - smoothstep(corner_reach * 0.286, corner_reach, far));
    }
    let corner = clamp(1.0 - dark / 20.0 * 2.6, 0.0, 1.0);
    colour *= mix(darkest_corner, 1.0, clamp((corner - 0.35) / 0.65, 0.0, 1.0)) * mix(0.75, 1.0, corner);
  }
  // At the edge of glass a point is part empty, and what is empty is all 0. How long the way it faces has come out says
  // how much is not, whatever the glass lets through.
  var gs = textureLoad(four, here, 0); let much = min(length(gs.xyz), 1.0);
  if (much > 0.01) {
    let g = textureLoad(three, here, 0) / much; gs /= much;
    if (solid < 0.5 || gs.w < s.w + 0.001) {
      // Curved glass bends what is behind it inwards, so a full bottle is full to its sides; a flat pane leaves it
      // where it is, at whatever angle it is seen. With nothing there it is filled with the room's dark, and gets an
      // outline like anything else.
      let bent = on.xy - normalize(gs.xyz).xy * glass_bend * curve(here, normalize(gs.xyz), gs.w / lens.x) * lens / gs.w;
      let behind = textureSampleLevel(one, smooth_, bent / frame.size, 0.0);
      var through = colour;
      if (behind.a > 0.5) { through = behind.rgb / behind.a; } else if (solid <= 0.0) { through = empty_glass; }
      through = mix(through, g.rgb, min(g.a, 1.0));
      colour = select(mix(colour, through, much), through, solid <= 0.0);
      solid = max(solid, much);
    }
  }
  // Where one part passes in front of another, and, fainter, where the surface folds.
  var jump = 0.0; var fold = 0.0; let reach = max(1, i32(floor(1.5 * stroke() + 0.5)));
  if (solid > 0.5) {
    for (var i = 0; i < 2; i++) {
      let o = select(vec2i(0, reach), vec2i(reach, 0), i == 0);
      if (first(here + o).a < 0.99 || first(here - o).a < 0.99) { continue; }
      let a = second(here + o); let b = second(here - o);
      jump = max(jump, abs(a.w - b.w) * 0.5); fold = max(fold, distance(a.xyz, b.xyz) * 0.5);
    }
  }
  let inner = max(clamp((jump - 0.05) / 0.05, 0.0, 1.0), 0.55 * clamp((fold - 0.75) / 0.5, 0.0, 1.0));
  colour = clamp(colour, vec3f(0.0), vec3f(1.0));
  colour = select(1.055 * pow(max(colour, vec3f(1e-5)), vec3f(1.0 / 2.4)) - 0.055, colour * 12.92, colour < vec3f(0.0031308));
  return Shaded(vec4f(colour, inner), vec4f(solid));
}

