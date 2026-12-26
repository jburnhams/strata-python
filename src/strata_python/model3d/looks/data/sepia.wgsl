// Sepia. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
struct sepiaUniforms {
  amount: f32,
};

var<private> sepia: sepiaUniforms;

fn sepia_filterColor(color: vec4f) -> vec4f {
  let r = color.r;
  let g = color.g;
  let b = color.b;

  var result = color;
  result.r =
    min(1.0, (r * (1.0 - (0.607 * sepia.amount))) + (g * (0.769 * sepia.amount)) + (b * (0.189 * sepia.amount)));
  result.g = min(1.0, (r * 0.349 * sepia.amount) + (g * (1.0 - (0.314 * sepia.amount))) + (b * 0.168 * sepia.amount));
  result.b = min(1.0, (r * 0.272 * sepia.amount) + (g * 0.534 * sepia.amount) + (b * (1.0 - (0.869 * sepia.amount))));

  return result;
}

fn sepia_filterColor_ext(color: vec4f, texSize: vec2f, texCoord: vec2f) -> vec4f {
  return sepia_filterColor(color);
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; sepia = sepiaUniforms(amount_);
  let c = sepia_filterColor_ext(textureLoad(one, vec2i(on.xy), 0), points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
