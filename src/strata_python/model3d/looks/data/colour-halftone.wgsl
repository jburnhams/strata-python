// Colour halftone. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
struct colorHalftoneUniforms {
  center: vec2f,
  angle: f32,
  size: f32,
};

var<private> colorHalftone: colorHalftoneUniforms;

fn pattern(angle: f32, scale: f32, texSize: vec2f, texCoord: vec2f) -> f32 {
  let s = sin(angle);
  let c = cos(angle);
  let tex = texCoord * texSize - colorHalftone.center * texSize;
  let point = vec2f(
    c * tex.x - s * tex.y,
    s * tex.x + c * tex.y
  ) * scale;
  return (sin(point.x) * sin(point.y)) * 4.0;
}

fn colorHalftone_filterColor_ext(color: vec4f, texSize: vec2f, texCoord: vec2f) -> vec4f {
  let scale = 3.1514 / colorHalftone.size;
  var cmy = vec3f(1.0) - color.rgb;
  var k = min(cmy.x, min(cmy.y, cmy.z));
  let safeDenominator = max(1.0 - k, 0.00001);

  cmy = (cmy - vec3f(k)) / safeDenominator;
  cmy = clamp(
    cmy * 10.0 - vec3f(3.0) + vec3f(
      pattern(colorHalftone.angle + 0.26179, scale, texSize, texCoord),
      pattern(colorHalftone.angle + 1.30899, scale, texSize, texCoord),
      pattern(colorHalftone.angle, scale, texSize, texCoord)
    ),
    vec3f(0.0),
    vec3f(1.0)
  );
  k = clamp(k * 10.0 - 5.0 + pattern(colorHalftone.angle + 0.78539, scale, texSize, texCoord), 0.0, 1.0);
  return vec4f(vec3f(1.0) - cmy - vec3f(k), color.a);
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; colorHalftone = colorHalftoneUniforms(center_, angle_, size_);
  let c = colorHalftone_filterColor_ext(textureLoad(one, vec2i(on.xy), 0), points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
