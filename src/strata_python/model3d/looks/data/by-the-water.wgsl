// By the water. PixiJS contributors, MIT, from pixi-filters 6.1.5. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
var<private> gfu: GlobalFilterUniforms;
var<private> reflectionUniforms: ReflectionUniforms;
struct ReflectionUniforms {
  uMirror: f32,
  uBoundary: f32,
  uAmplitude: vec2<f32>,
  uWavelength: vec2<f32>,
  uAlpha: vec2<f32>,
  uTime: f32,
  uDimensions: vec2<f32>,
};

struct GlobalFilterUniforms {
  uInputSize:vec4<f32>,
  uInputPixel:vec4<f32>,
  uInputClamp:vec4<f32>,
  uOutputFrame:vec4<f32>,
  uGlobalFrame:vec4<f32>,
  uOutputTexture:vec4<f32>,
};



 



fn mainFragment(
  position: vec4<f32>,
  uv : vec2<f32>
) -> vec4<f32> {
  let uDimensions: vec2<f32> = reflectionUniforms.uDimensions;
  let uBoundary: f32 = reflectionUniforms.uBoundary;
  let uMirror: bool = reflectionUniforms.uMirror > 0.5;
  let uAmplitude: vec2<f32> = reflectionUniforms.uAmplitude;
  let uWavelength: vec2<f32> = reflectionUniforms.uWavelength;
  let uAlpha: vec2<f32> = reflectionUniforms.uAlpha;
  let uTime: f32 = reflectionUniforms.uTime;

  let pixelCoord: vec2<f32> = uv * gfu.uInputSize.xy;
  let coord: vec2<f32> = pixelCoord /uDimensions;
  var returnColorOnly: bool = false;

  if (coord.y < uBoundary) {
    returnColorOnly = true;
  }

  let k: f32 = (coord.y - uBoundary) / (1. - uBoundary + 0.0001);
  let areaY: f32 = uBoundary * uDimensions.y / gfu.uInputSize.y;
  let v: f32 = areaY + areaY - uv.y;
  let y: f32 = select(uv.y, v, uMirror);

  let amplitude: f32 = ((uAmplitude.y - uAmplitude.x) * k + uAmplitude.x ) / gfu.uInputSize.x;
  let waveLength: f32 = ((uWavelength.y - uWavelength.x) * k + uWavelength.x) / gfu.uInputSize.y;
  let alpha: f32 = select((uAlpha.y - uAlpha.x) * k + uAlpha.x, 1., returnColorOnly);

  var x: f32 = uv.x + cos(v * 6.28 / waveLength - uTime) * amplitude;
  x = clamp(x, gfu.uInputClamp.x, gfu.uInputClamp.z);
  
  let seen = seen_at(one, smooth_, select(vec2<f32>(x, y), uv, returnColorOnly));
  return vec4<f32>(seen.rgb * alpha, seen.a); // darker under the water, not clearer
}

fn rand(co: vec2<f32>) -> f32 
{
  return fract(sin(dot(co.xy, vec2(12.9898, 78.233))) * 43758.5453);
}
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let s = points(); let there = vec4f(floor(on.xy * s / frame.size) + 0.5, on.zw); let all = vec4f(0.0, 0.0, s);
  gfu = GlobalFilterUniforms(vec4f(s, 1.0 / s), vec4f(s, 1.0 / s), vec4f(0.0, 0.0, 1.0, 1.0), all, all, vec4f(s, 1.0, 1.0));
  reflectionUniforms = ReflectionUniforms(1.0, boundary, vec2f(0.0, 14.0), vec2f(24.0, 80.0), vec2f(1.0, 0.75), frame.time * 1.5, points());
  let c = mainFragment(there, uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), c.a);
}
