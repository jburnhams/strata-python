// Rough paper. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its Paper, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it: multiplied by its
 *  cover, so that empty ground moves with the thing and darkens nothing. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let seen = textureSampleLevel(t, s, uv, 0.0); let c = seen.rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)) * seen.a, seen.a);
}

fn floatBitsToUint2(v: vec2f) -> vec2u { return bitcast<vec2u>(v); }

fn hash22(p: vec2f) -> vec2f {
  let u = floatBitsToUint2((p * vec2f(141421360, 2718281728)));
  let h = (u.x ^ u.y);
  let prod = (vec2u(h, h) * vec2u(3141592653, 1618033988));
  return (vec2f(f32(prod.x), f32(prod.y)) / 4294967296f);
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

fn curl22(p: vec2f) -> vec2f {
  let a = vec2f(perlin12((p + vec2f(0.1, 0))), perlin12((p + vec2f(0, 0.1))));
  let b = vec2f(perlin12((p - vec2f(0.1, 0))), perlin12((p - vec2f(0, 0.1))));
  return (((a - b) / 0.1f) * 0.5f);
}

fn fbmPaper(p: vec2f, octaves: i32) -> vec2f {
  var s = vec2f();
  var m = 0f;
  var a = 1f;
  var pp = vec2f(p.x, p.y);
  for (var i = 0; (i < octaves); i++) {
    s = (s + (clamp(((curl22(pp) * 0.5f) + 0.5f), vec2f(), vec2f(1)) * a));
    m = (m + a);
    a = (a * 0.8f);
    pp = (pp * 2f);
  }
  return (s / m);
}

fn paper12(p: vec2f, octaves: i32) -> f32 {
  return (((length(fbmPaper(p, octaves)) / 1.414f) * 0.6f) + 0.4f);
}

fn paperSurface(uv: vec2f, aspect: f32, grainScale: f32, seed: f32, displacement: f32, roughness: f32) -> vec3f {
  let aspectUV = vec2f((uv.x * aspect), uv.y);
  let grainFreq = (grainScale * 6f);
  let grainUV = ((aspectUV * grainFreq) + seed);
  let disp = ((curl22(grainUV) * displacement) * 0.0025f);
  let displacedUV = (uv + disp);
  let grain = paper12(grainUV, 6i);
  let brightness = clamp((1f + ((grain - 0.7f) * (roughness * 1.2f))), 0f, 1.5f);
  return vec3f(displacedUV.x, displacedUV.y, brightness);
}

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let paperSurface_s0 = paperSurface(uv, (frame.size.x / frame.size.y), grain_scale_, seed_, displacement_, roughness_);
  let unpremultiplyAlpha_s1 = unpremultiplyAlpha(light_at(one, smooth_, paperSurface_s0.xy));
  var composed_0 = vec4f((unpremultiplyAlpha_s1.rgb * paperSurface_s0.z), unpremultiplyAlpha_s1.a);
  // Where it leaves a hole, the ground shows.
  return laid(clamp(linearToSrgb(composed_0.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_0.a, 0.0, 1.0));
}
