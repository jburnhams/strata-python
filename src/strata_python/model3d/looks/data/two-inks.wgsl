// Two inks. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its Dither, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let c = textureSampleLevel(t, s, uv, 0.0).rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)), 1.0);
}
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }

fn ditherCoord(uv: vec2f, gridRes: vec2f, pixelSize: f32) -> vec2f {
  return floor(vec2f(((uv.x * gridRes.x) / pixelSize), ((uv.y * gridRes.y) / pixelSize)));
}

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn ditherPixUV(coord: vec2f, pixelSize: f32, gridRes: vec2f) -> vec2f {
  return vec2f((((coord.x + 0.5f) * pixelSize) / gridRes.x), (((coord.y + 0.5f) * pixelSize) / gridRes.y));
}

fn ditherComposeCustom(colorA: vec4f, colorB: vec4f, ditherResult: f32) -> vec4f {
  let rgb = mix(vec3f(colorA.x, colorA.y, colorA.z), vec3f(colorB.x, colorB.y, colorB.z), vec3f(ditherResult));
  let a = mix(colorA.w, colorB.w, ditherResult);
  return vec4f(rgb.x, rgb.y, rgb.z, a);
}

fn ditherOrderedResult(ditherValue: f32, luminance: f32, threshold: f32, spread: f32) -> f32 {
  let adjustedDither = (0.5f + ((ditherValue - 0.5f) * spread));
  return step(adjustedDither, (luminance + (threshold - 0.5f)));
}

fn ditherBayerQuad(a: f32, b: f32) -> f32 {
  return (((b * 3f) + (a * 2f)) - ((a * b) * 4f));
}

fn ditherPeriodic(coord: vec2f) -> vec4f {
  let tx = (coord.x - (8f * floor((coord.x / 8f))));
  let ty = (coord.y - (8f * floor((coord.y / 8f))));
  let x2 = (tx - (2f * floor((tx / 2f))));
  let y2 = (ty - (2f * floor((ty / 2f))));
  let x4 = (tx - (4f * floor((tx / 4f))));
  let y4 = (ty - (4f * floor((ty / 4f))));
  let x4h = floor((x4 / 2f));
  let y4h = floor((y4 / 2f));
  let x8h = floor((tx / 4f));
  let y8h = floor((ty / 4f));
  let b00 = ditherBayerQuad(x2, y2);
  let b11 = ditherBayerQuad(x4h, y4h);
  let b22 = ditherBayerQuad(x8h, y8h);
  let bayer2 = (b00 / 4f);
  let bayer4 = (((b00 * 4f) + b11) / 16f);
  let bayer8 = ((((b00 * 16f) + (b11 * 4f)) + b22) / 64f);
  let idx = ((i32(y4) * 4i) + i32(x4));
  var cd = 0.75;
  cd = select(cd, 0.3125f, (idx == 1i));
  cd = select(cd, 0.375f, (idx == 2i));
  cd = select(cd, 0.8125f, (idx == 3i));
  cd = select(cd, 0.25f, (idx == 4i));
  cd = select(cd, 0f, (idx == 5i));
  cd = select(cd, 0.0625f, (idx == 6i));
  cd = select(cd, 0.4375f, (idx == 7i));
  cd = select(cd, 0.6875f, (idx == 8i));
  cd = select(cd, 0.1875f, (idx == 9i));
  cd = select(cd, 0.125f, (idx == 10i));
  cd = select(cd, 0.5f, (idx == 11i));
  cd = select(cd, 0.9375f, (idx == 12i));
  cd = select(cd, 0.625f, (idx == 13i));
  cd = select(cd, 0.5625f, (idx == 14i));
  cd = select(cd, 0.875f, (idx == 15i));
  return vec4f(bayer2, bayer4, bayer8, cd);
}

fn ditherLuma(c: vec4f) -> f32 {
  return (dot(vec3f(c.x, c.y, c.z), vec3f(0.299, 0.587, 0.114)) * c.w);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let ditherCoord_0 = ditherCoord(uv, points(), pixel_size_);
  let ditherSource_1 = unpremultiplyAlpha(light_at(one, smooth_, ditherPixUV(ditherCoord_0, pixel_size_, points())));
  var composed_2 = ditherComposeCustom(color_a_, color_b_, ditherOrderedResult((ditherPeriodic(ditherCoord_0)).z, ditherLuma(ditherSource_1), threshold_, spread_));
  // Where it leaves a hole, the ground shows.
  let mine = laid(clamp(linearToSrgb(composed_2.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_2.a, 0.0, 1.0));
  return vec4f(mine.rgb, mine.a * textureLoad(three, vec2i(on.xy), 0).a);
}
