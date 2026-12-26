// Swirl. vis.gl contributors, after Evan Wallace's glfx.js, MIT, from @luma.gl/effects 9.4.2. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
fn warp_sampleColor(t: texture_2d<f32>, s: sampler, size: vec2f, coord: vec2f) -> vec4f { return seen_at(t, s, clamp(coord / size, vec2f(0.0), vec2f(1.0))); }
struct swirlUniforms {
  center: vec2f,
  radius: f32,
  angle: f32,
};

var<private> swirl: swirlUniforms;

fn swirl_warp(coordIn: vec2f, texCenter: vec2f) -> vec2f {
  var coord = coordIn - texCenter;
  let distance = length(coord);
  if (distance < swirl.radius) {
    let percent = (swirl.radius - distance) / swirl.radius;
    let theta = percent * percent * swirl.angle;
    let s = sin(theta);
    let c = cos(theta);
    coord = vec2f(
      coord.x * c - coord.y * s,
      coord.x * s + coord.y * c
    );
  }
  coord += texCenter;
  return coord;
}

fn swirl_sampleColor(
  sourceTexture: texture_2d<f32>,
  sourceTextureSampler: sampler,
  texSize: vec2f,
  texCoord: vec2f
) -> vec4f {
  var coord = texCoord * texSize;
  coord = swirl_warp(coord, swirl.center * texSize);
  return warp_sampleColor(sourceTexture, sourceTextureSampler, texSize, coord);
}

fn random(scale: vec3f, seed: f32) -> f32 { return fract(sin(dot(vec3f(at_now, 0.0) + seed, scale)) * 43758.5453 + seed); }
var<private> at_now: vec2f;
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  at_now = on.xy; swirl = swirlUniforms(center_, radius_, angle_);
  let c = swirl_sampleColor(one, smooth_, points(), uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
