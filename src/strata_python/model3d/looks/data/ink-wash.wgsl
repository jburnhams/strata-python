// Ink wash. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
struct inkUniforms {
  strength: f32,
};

var<private> ink: inkUniforms;

fn ink_sampleColor(
  sourceTexture: texture_2d<f32>,
  sourceTextureSampler: sampler,
  texSize: vec2f,
  texCoord: vec2f
) -> vec4f {
  let dx = vec2f(1.0 / texSize.x, 0.0);
  let dy = vec2f(0.0, 1.0 / texSize.y);
  let color = seen_at(sourceTexture, sourceTextureSampler, texCoord);
  var bigTotal = 0.0;
  var smallTotal = 0.0;
  var bigAverage = vec3f(0.0);
  var smallAverage = vec3f(0.0);
  for (var x = -2.0; x <= 2.0; x += 1.0) {
    for (var y = -2.0; y <= 2.0; y += 1.0) {
      let offsetColor = seen_at(
        sourceTexture,
        sourceTextureSampler,
        texCoord + dx * x + dy * y
      ).rgb;
      bigAverage += offsetColor;
      bigTotal += 1.0;
      if (abs(x) + abs(y) < 2.0) {
        smallAverage += offsetColor;
        smallTotal += 1.0;
      }
    }
  }
  let edge = max(vec3f(0.0), bigAverage / bigTotal - smallAverage / smallTotal);
  let power = ink.strength * ink.strength * ink.strength * ink.strength * ink.strength;
  return vec4f(color.rgb - vec3f(dot(edge, edge) * power * 100000.0), color.a);
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; ink = inkUniforms(strength_);
  let c = ink_sampleColor(one, smooth_, points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
