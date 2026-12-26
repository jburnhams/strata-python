// Out of focus. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
struct triangleBlurUniforms {
  radius: f32,
  delta: vec2f,
};

var<private> triangleBlur: triangleBlurUniforms;

fn triangleBlur_sampleColor(
  sourceTexture: texture_2d<f32>,
  sourceTextureSampler: sampler,
  texSize: vec2f,
  texCoord: vec2f
) -> vec4f {
  let adjustedDelta = triangleBlur.delta * triangleBlur.radius / texSize;

  var color = vec4f(0.0);
  var total = 0.0;

  /* randomize the lookup values to hide the fixed number of samples */
  let offset = random(vec3f(12.9898, 78.233, 151.7182), 0.0);

  for (var t = -30.0; t <= 30.0; t += 1.0) {
    let percent = (t + offset - 0.5) / 30.0;
    let weight = 1.0 - abs(percent);
    let offsetColor = seen_at(
      sourceTexture,
      sourceTextureSampler,
      texCoord + adjustedDelta * percent
    );

    /* switch to pre-multiplied alpha to correctly blur transparent images */
    let premultipliedOffsetColor = vec4f(offsetColor.rgb * vec3f(offsetColor.a), offsetColor.a);

    color += premultipliedOffsetColor * weight;
    total += weight;
  }

  color /= total;

  /* switch back from pre-multiplied alpha */
  let unpremultipliedRgb = color.rgb / vec3f(color.a + 0.00001);

  return vec4f(unpremultipliedRgb, color.a);
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; triangleBlur = triangleBlurUniforms(radius_, vec2f(1.0000,0.0000));
  let c = triangleBlur_sampleColor(one, smooth_, points(), uv);
  return c;
}
@fragment fn step1_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; triangleBlur = triangleBlurUniforms(radius_, vec2f(0.0000,1.0000));
  let c = triangleBlur_sampleColor(one, smooth_, points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
