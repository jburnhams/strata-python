// Zoom. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }

struct zoomBlurUniforms {
  center: vec2f,
  strength: f32,
};

var<private> zoomBlur: zoomBlurUniforms;


fn zoomBlur_sampleColor(
  sourceTexture: texture_2d<f32>,
  sourceTextureSampler: sampler,
  texSize: vec2f,
  texCoord: vec2f
) -> vec4f {
  var color = vec4f(0.0);
  var total = 0.0;
  let toCenter = zoomBlur.center * texSize - texCoord * texSize;

  /* randomize the lookup values to hide the fixed number of samples */
  let offset = random(vec3f(12.9898, 78.233, 151.7182), 0.0);

  for (var t = 0.0; t <= 40.0; t += 1.0) {
    let percent = (t + offset) / 40.0;
    let weight = 4.0 * (percent - percent * percent);
    let offsetColor = seen_at(
      sourceTexture,
      sourceTextureSampler,
      texCoord + toCenter * percent * zoomBlur.strength / texSize
    );
    color += vec4f(offsetColor.rgb * offsetColor.a, offsetColor.a) * weight; // by its cover, or empty ground darkens the edge
    total += weight;
  }

  color /= total;
  return vec4f(color.rgb / max(color.a, 0.00001), color.a);
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; zoomBlur = zoomBlurUniforms(center_, strength_);
  let c = zoomBlur_sampleColor(one, smooth_, points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), c.a);
}
