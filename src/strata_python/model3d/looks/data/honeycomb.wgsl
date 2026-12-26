// Honeycomb. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
struct hexagonalPixelateUniforms {
  center: vec2f,
  scale: f32,
};

var<private> hexagonalPixelate: hexagonalPixelateUniforms;

fn hexagonalPixelate_sampleColor(
  sourceTexture: texture_2d<f32>,
  sourceTextureSampler: sampler,
  texSize: vec2f,
  texCoord: vec2f
) -> vec4f {
  var tex = (texCoord * texSize - hexagonalPixelate.center * texSize) / hexagonalPixelate.scale;
  tex.y /= 0.866025404;
  tex.x -= tex.y * 0.5;

  var a = vec2f(0.0);
  if (tex.x + tex.y - floor(tex.x) - floor(tex.y) < 1.0) {
    a = vec2f(floor(tex.x), floor(tex.y));
  } else {
    a = vec2f(ceil(tex.x), ceil(tex.y));
  }
  let b = vec2f(ceil(tex.x), floor(tex.y));
  let c = vec2f(floor(tex.x), ceil(tex.y));

  let texBarycentric = vec3f(tex.x, tex.y, 1.0 - tex.x - tex.y);
  let aBarycentric = vec3f(a.x, a.y, 1.0 - a.x - a.y);
  let bBarycentric = vec3f(b.x, b.y, 1.0 - b.x - b.y);
  let cBarycentric = vec3f(c.x, c.y, 1.0 - c.x - c.y);

  let aLength = length(texBarycentric - aBarycentric);
  let bLength = length(texBarycentric - bBarycentric);
  let cLength = length(texBarycentric - cBarycentric);

  var choice = vec2f(0.0);
  if (aLength < bLength) {
    if (aLength < cLength) {
      choice = a;
    } else {
      choice = c;
    }
  } else {
    if (bLength < cLength) {
      choice = b;
    } else {
      choice = c;
    }
  }

  choice.x += choice.y * 0.5;
  choice.y *= 0.866025404;
  choice *= hexagonalPixelate.scale / texSize;

  return seen_at(sourceTexture, sourceTextureSampler, choice + hexagonalPixelate.center);
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; hexagonalPixelate = hexagonalPixelateUniforms(center_, scale_);
  let c = hexagonalPixelate_sampleColor(one, smooth_, points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
