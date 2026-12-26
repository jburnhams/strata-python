// Vivid. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
struct vibranceUniforms {
  amount: f32,
};

var<private> vibrance: vibranceUniforms;

fn vibrance_filterColor(color: vec4f) -> vec4f {
  let average = (color.r + color.g + color.b) / 3.0;
  let mx = max(color.r, max(color.g, color.b));
  let amt = (mx - average) * (-vibrance.amount * 3.0);
  let resultRgb = mix(color.rgb, vec3f(mx), amt);
  return vec4f(resultRgb, color.a);
}

fn vibrance_filterColor_ext(color: vec4f, texSize: vec2f, texCoord: vec2f) -> vec4f {
  return vibrance_filterColor(color);
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; vibrance = vibranceUniforms(amount_);
  let c = vibrance_filterColor_ext(textureLoad(one, vec2i(on.xy), 0), points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
