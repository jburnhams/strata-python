// Carved stone. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its Stone, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it: multiplied by its
 *  cover, so that empty ground moves with the thing and darkens nothing. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let seen = textureSampleLevel(t, s, uv, 0.0); let c = seen.rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)) * seen.a, seen.a);
}

fn reliefPos(uv: vec2f, aspect: f32, scale: f32, seed: f32) -> vec2f {
  let aspectUV = vec2f((uv.x * aspect), uv.y);
  let freq = (scale * 4f);
  return ((aspectUV * freq) + seed);
}

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn floatBitsToUint2(v: vec2f) -> vec2u { return bitcast<vec2u>(v); }

fn hash22(p: vec2f) -> vec2f {
  let u = floatBitsToUint2((p * vec2f(141421360, 2718281728)));
  let h = (u.x ^ u.y);
  let prod = (vec2u(h, h) * vec2u(3141592653, 1618033988));
  return (vec2f(f32(prod.x), f32(prod.y)) / 4294967296f);
}

fn perlin12d(p: vec2f) -> vec3f {
  let i = floor(p);
  let f = fract(p);
  let u = (((f * f) * f) * ((f * ((f * 6f) - 15f)) + 10f));
  let du = (((f * f) * ((f * (f - 2f)) + 1f)) * 30f);
  let ga = ((hash22((i + vec2f())) * 2f) - 1f);
  let gb = ((hash22((i + vec2f(1, 0))) * 2f) - 1f);
  let gc = ((hash22((i + vec2f(0, 1))) * 2f) - 1f);
  let gd = ((hash22((i + vec2f(1))) * 2f) - 1f);
  let va = dot(ga, (f - vec2f()));
  let vb = dot(gb, (f - vec2f(1, 0)));
  let vc = dot(gc, (f - vec2f(0, 1)));
  let vd = dot(gd, (f - vec2f(1)));
  let k = (((va - vb) - vc) + vd);
  let value = (((va + (u.x * (vb - va))) + (u.y * (vc - va))) + ((u.x * u.y) * k));
  let deriv = ((((ga + ((gb - ga) * u.x)) + ((gc - ga) * u.y)) + ((((ga - gb) - gc) + gd) * (u.x * u.y))) + (du * (((vec2f(u.y, u.x) * k) + vec2f(vb, vc)) - va)));
  return vec3f(value, deriv.x, deriv.y);
}

fn reliefDisplacedUV(uv: vec2f, pos: vec2f, distortion: f32) -> vec2f {
  let grad = perlin12d(pos);
  let disp = ((vec2f(grad.y, grad.z) * distortion) * 0.012f);
  return (uv + disp);
}

fn reliefBrightness(h: f32, contrast: f32, intensity: f32) -> f32 {
  let hAdj = (((h - 0.5f) * (contrast + 1f)) + 0.5f);
  return clamp((1f + ((hAdj - 0.5f) * (intensity * 1.1f))), 0f, 1.6f);
}

fn fbmStone(p: vec2f) -> vec3f {
  var s = vec3f();
  var a = 1f;
  var pp = vec2f(p.x, p.y);
  for (var i = 0; (i < 6i); i++) {
    s = (s + (perlin12d(pp) * a));
    a = (a * 0.5f);
    pp = (pp * 2f);
  }
  return s;
}

fn perlinGrad2(i: vec2f, f: vec2f, ox: f32, oy: f32) -> f32 {
  let o = vec2f(ox, oy);
  return dot(normalize((hash22((i + o)) - 0.5f)), (f - o));
}

fn perlin12(p: vec2f) -> f32 {
  let i = floor(p);
  let f = (p - i);
  let u = (((f * f) * f) * ((f * ((f * 6f) - 15f)) + 10f));
  let a = perlinGrad2(i, f, 0f, 0f);
  let b = perlinGrad2(i, f, 1f, 0f);
  let c = perlinGrad2(i, f, 0f, 1f);
  let dd = perlinGrad2(i, f, 1f, 1f);
  return ((mix(mix(a, b, u.x), mix(c, dd, u.x), u.y) * 0.7f) + 0.5f);
}

fn fbmPerlin(p: vec2f, octaves: i32) -> f32 {
  var s = 0f;
  var m = 0f;
  var a = 1f;
  var pp = vec2f(p.x, p.y);
  for (var i = 0; (i < octaves); i++) {
    s = (s + (a * perlin12(pp)));
    m = (m + a);
    a = (a * 0.5f);
    pp = (pp * 2f);
  }
  return (s / m);
}

fn stone12(p: vec2f) -> f32 {
  let fs = fbmStone(p);
  return fbmPerlin((p + (vec2f(fs.y, fs.z) * 0.4f)), 6i);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let reliefPos_s0 = reliefPos(uv, (frame.size.x / frame.size.y), scale_, seed_);
  let unpremultiplyAlpha_s1 = unpremultiplyAlpha(light_at(one, smooth_, reliefDisplacedUV(uv, reliefPos_s0, distortion_)));
  var composed_0 = vec4f((unpremultiplyAlpha_s1.rgb * reliefBrightness(stone12(reliefPos_s0), contrast_, intensity_)), unpremultiplyAlpha_s1.a);
  // Where it leaves a hole, the ground shows.
  return laid(clamp(linearToSrgb(composed_0.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_0.a, 0.0, 1.0));
}
