// Edge work. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
struct edgeWorkUniforms {
  radius: f32,
  mode: u32,
};

var<private> edgeWork: edgeWorkUniforms;

fn edgeWork_sampleColorRGB(
  sourceTexture: texture_2d<f32>,
  sourceTextureSampler: sampler,
  texSize: vec2f,
  texCoord: vec2f,
  delta: vec2f
) -> vec4f {
  let relativeDelta = edgeWork.radius * delta / texSize;

  var color = vec2f(0.0);
  var total = vec2f(0.0);

  /* randomize the lookup values to hide the fixed number of samples */
  let offset = random(vec3f(12.9898, 78.233, 151.7182), 0.0);

  for (var t = -30.0; t <= 30.0; t += 1.0) {
    let percent = (t + offset - 0.5) / 30.0;
    var weight = 1.0 - abs(percent);
    let sampleColor = seen_at(
      sourceTexture,
      sourceTextureSampler,
      texCoord + relativeDelta * percent
    ).rgb;
    let average = (sampleColor.r + sampleColor.g + sampleColor.b) / 3.0;
    color.x += average * weight;
    total.x += weight;
    if (abs(t) < 15.0) {
      weight = weight * 2.0 - 1.0;
      color.y += average * weight;
      total.y += weight;
    }
  }
  return vec4f(color / total, 0.0, 1.0);
}

fn edgeWork_sampleColorXY(
  sourceTexture: texture_2d<f32>,
  sourceTextureSampler: sampler,
  texSize: vec2f,
  texCoord: vec2f,
  delta: vec2f
) -> vec4f {
  let relativeDelta = edgeWork.radius * delta / texSize;

  var color = vec2f(0.0);
  var total = vec2f(0.0);

  /* randomize the lookup values to hide the fixed number of samples */
  let offset = random(vec3f(12.9898, 78.233, 151.7182), 0.0);

  for (var t = -30.0; t <= 30.0; t += 1.0) {
    let percent = (t + offset - 0.5) / 30.0;
    var weight = 1.0 - abs(percent);
    let sampleColor = seen_at(
      sourceTexture,
      sourceTextureSampler,
      texCoord + relativeDelta * percent
    ).xy;
    color.x += sampleColor.x * weight;
    total.x += weight;
    if (abs(t) < 15.0) {
      weight = weight * 2.0 - 1.0;
      color.y += sampleColor.y * weight;
      total.y += weight;
    }
  }

  let c = clamp(10000.0 * (color.y / total.y - color.x / total.x) + 0.5, 0.0, 1.0);
  return vec4f(c, c, c, 1.0);
}

fn edgeWork_sampleColor(
  sourceTexture: texture_2d<f32>,
  sourceTextureSampler: sampler,
  texSize: vec2f,
  texCoord: vec2f
) -> vec4f {
  if (edgeWork.mode == 0u) {
    return edgeWork_sampleColorRGB(
      sourceTexture,
      sourceTextureSampler,
      texSize,
      texCoord,
      vec2f(1.0, 0.0)
    );
  }

  return edgeWork_sampleColorXY(
    sourceTexture,
    sourceTextureSampler,
    texSize,
    texCoord,
    vec2f(0.0, 1.0)
  );
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; edgeWork = edgeWorkUniforms(radius_, 0);
  let c = edgeWork_sampleColor(one, smooth_, points(), uv);
  return c;
}
@fragment fn step1_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; edgeWork = edgeWorkUniforms(radius_, 1);
  let c = edgeWork_sampleColor(one, smooth_, points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
