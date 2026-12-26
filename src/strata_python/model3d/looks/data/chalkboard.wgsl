// Chalkboard. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its Chalkboard, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let c = textureSampleLevel(t, s, uv, 0.0).rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)), 1.0);
}
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn chalkHatchLine(P: vec2f, hatchScale: f32, shade: f32, sa: f32, ca: f32, thr: f32) -> f32 {
  let ry = ((P.x * sa) + (P.y * ca));
  let hl = (abs((fract((ry / hatchScale)) - 0.5f)) * 2f);
  let line = (1f - smoothstep(0f, 0.35f, hl));
  return (line * step(thr, shade));
}

fn floatBitsToUint2(v: vec2f) -> vec2u { return bitcast<vec2u>(v); }

fn noise_hash12(p: vec2f) -> f32 {
  let u = floatBitsToUint2((p * vec2f(141421360, 2718281728)));
  return (f32(((u.x ^ u.y) * 3141592653u)) / 4294967296f);
}

fn chalkHash21(p: vec2f) -> f32 {
  return noise_hash12(p);
}

fn chalkVnoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = ((f * f) * ((f * -2f) + 3f));
  let a = chalkHash21(i);
  let b = chalkHash21(vec2f((i.x + 1f), i.y));
  let c = chalkHash21(vec2f(i.x, (i.y + 1f)));
  let dd = chalkHash21(vec2f((i.x + 1f), (i.y + 1f)));
  return mix(mix(a, b, u.x), mix(c, dd, u.x), u.y);
}

fn chalkboardCompose(sobelA: vec4f, sobelB: vec4f, uv: vec2f, viewport: vec2f, misc: vec4f, params: vec4f, boardColor: vec4f, chalkColor: vec4f) -> vec4f {
  let tl = sobelA.x;
  let t = sobelA.y;
  let tr = sobelA.z;
  let l = sobelA.w;
  let r = sobelB.x;
  let bl = sobelB.y;
  let bo = sobelB.z;
  let br = sobelB.w;
  let centerLum = misc.x;
  let centerAlpha = misc.y;
  let edgeSensitivity = params.x;
  let hatchScale = params.y;
  let shading = params.z;
  let grain = params.w;
  let gx = (((((-(tl) - (l * 2f)) - bl) + tr) + (r * 2f)) + br);
  let gy = (((((-(tl) - (t * 2f)) - tr) + bl) + (bo * 2f)) + br);
  let edgeMag = sqrt(((gx * gx) + (gy * gy)));
  let edgeHigh = mix(1f, 0.08f, edgeSensitivity);
  let edge = smoothstep((edgeHigh * 0.4f), edgeHigh, edgeMag);
  let shade = (1f - centerLum);
  let P = (uv * viewport);
  let hatch = (max(max(chalkHatchLine(P, hatchScale, shade, 0.706825f, 0.707388f, 0.22f), chalkHatchLine(P, hatchScale, shade, -0.706825f, 0.707388f, 0.5f)), chalkHatchLine(P, hatchScale, shade, 0f, 1f, 0.78f)) * shading);
  let dust = mix((1f - grain), 1f, chalkVnoise((P * 0.5f)));
  let chalkMask = clamp((max(edge, hatch) * dust), 0f, 1f);
  let boardGrain = ((chalkVnoise((P * 0.9f)) - 0.5f) * 0.04f);
  let boardRGB = (boardColor.xyz + boardGrain);
  let col = mix(boardRGB, chalkColor.xyz, vec3f(chalkMask));
  return vec4f(col, centerAlpha);
}

fn chalkLuma(color: vec4f) -> f32 {
  return dot(vec3f(color.x, color.y, color.z), vec3f(0.299, 0.587, 0.114));
}

fn chalkOffsetUV(uv: vec2f, viewport: vec2f, edgeThickness: f32, ox: f32, oy: f32) -> vec2f {
  let texelX = (1f / viewport.x);
  let texelY = (1f / viewport.y);
  return vec2f((uv.x + ((texelX * edgeThickness) * ox)), (uv.y + ((texelY * edgeThickness) * oy)));
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let unpremultiplyAlpha_s0 = unpremultiplyAlpha(light_at(one, smooth_, uv));
  var composed_0 = chalkboardCompose(vec4f(chalkLuma(unpremultiplyAlpha(light_at(one, smooth_, chalkOffsetUV(uv, points(), edge_thickness_, -1.0, -1.0)))), chalkLuma(unpremultiplyAlpha(light_at(one, smooth_, chalkOffsetUV(uv, points(), edge_thickness_, 0.0, -1.0)))), chalkLuma(unpremultiplyAlpha(light_at(one, smooth_, chalkOffsetUV(uv, points(), edge_thickness_, 1.0, -1.0)))), chalkLuma(unpremultiplyAlpha(light_at(one, smooth_, chalkOffsetUV(uv, points(), edge_thickness_, -1.0, 0.0))))), vec4f(chalkLuma(unpremultiplyAlpha(light_at(one, smooth_, chalkOffsetUV(uv, points(), edge_thickness_, 1.0, 0.0)))), chalkLuma(unpremultiplyAlpha(light_at(one, smooth_, chalkOffsetUV(uv, points(), edge_thickness_, -1.0, 1.0)))), chalkLuma(unpremultiplyAlpha(light_at(one, smooth_, chalkOffsetUV(uv, points(), edge_thickness_, 0.0, 1.0)))), chalkLuma(unpremultiplyAlpha(light_at(one, smooth_, chalkOffsetUV(uv, points(), edge_thickness_, 1.0, 1.0))))), uv, points(), vec4f(chalkLuma(unpremultiplyAlpha_s0), unpremultiplyAlpha_s0.a, 0.0, 0.0), vec4f(edge_sensitivity_, hatch_scale_, shading_, grain_), board_color_, chalk_color_);
  // Where it leaves a hole, the ground shows.
  let mine = laid(clamp(linearToSrgb(composed_0.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_0.a, 0.0, 1.0));
  return vec4f(mine.rgb, mine.a * textureLoad(three, vec2i(on.xy), 0).a);
}
