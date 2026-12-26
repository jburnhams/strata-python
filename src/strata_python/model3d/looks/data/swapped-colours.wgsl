// Swapped colours. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
struct hueSaturationUniforms {
  hue: f32,
  saturation: f32,
};

var<private> hueSaturation: hueSaturationUniforms;

fn hueSaturation_filterColor(color: vec4f) -> vec4f {
  let angle = hueSaturation.hue * 3.14159265;
  let s = sin(angle);
  let c = cos(angle);
  let weights = (vec3f(2.0 * c, -sqrt(3.0) * s - c, sqrt(3.0) * s - c) + vec3f(1.0)) / 3.0;

  var resultRgb = vec3f(
    dot(color.rgb, weights.xyz),
    dot(color.rgb, weights.zxy),
    dot(color.rgb, weights.yzx)
  );

  let average = (resultRgb.r + resultRgb.g + resultRgb.b) / 3.0;
  if (hueSaturation.saturation > 0.0) {
    resultRgb += (vec3f(average) - resultRgb) * (1.0 - 1.0 / (1.001 - hueSaturation.saturation));
  } else {
    resultRgb += (vec3f(average) - resultRgb) * (-hueSaturation.saturation);
  }

  return vec4f(resultRgb, color.a);
}

fn hueSaturation_filterColor_ext(color: vec4f, texSize: vec2f, texCoord: vec2f) -> vec4f {
  return hueSaturation_filterColor(color);
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; hueSaturation = hueSaturationUniforms(hue_, saturation_);
  let c = hueSaturation_filterColor_ext(textureLoad(one, vec2i(on.xy), 0), points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
