// Faded. PixiJS contributors, MIT, from pixi-filters 6.1.5. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
var<private> gfu: GlobalFilterUniforms;
struct GlobalFilterUniforms { uInputSize: vec4f, uInputPixel: vec4f, uInputClamp: vec4f, uOutputFrame: vec4f, uGlobalFrame: vec4f, uOutputTexture: vec4f }
var<private> adjustmentUniforms: AdjustmentUniforms;
struct AdjustmentUniforms {
  uGamma: f32,
  uContrast: f32,
  uSaturation: f32,
  uBrightness: f32,
  uColor: vec4<f32>,
};

 



fn mainFragment(
  uv: vec2<f32>,
  position: vec4<f32>
) -> vec4<f32> {
  var sample_ = seen_at(one, smooth_, uv);
  let color = adjustmentUniforms.uColor;

  if (sample_.a > 0.0) 
  {
    sample_ = vec4<f32>(sample_.rgb / sample_.a, sample_.a);
    var rgb: vec3<f32> = pow(sample_.rgb, vec3<f32>(1. / adjustmentUniforms.uGamma));
    rgb = mix(vec3<f32>(.5), mix(vec3<f32>(dot(vec3<f32>(.2125, .7154, .0721), rgb)), rgb, adjustmentUniforms.uSaturation), adjustmentUniforms.uContrast);
    rgb.r *= color.r;
    rgb.g *= color.g;
    rgb.b *= color.b;
    sample_ = vec4<f32>(rgb.rgb * adjustmentUniforms.uBrightness, sample_.a);
    sample_ = vec4<f32>(sample_.rgb * sample_.a, sample_.a);
  }

  return sample_ * color.a;
}
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let s = points(); let there = vec4f(floor(on.xy * s / frame.size) + 0.5, on.zw); let all = vec4f(0.0, 0.0, s);
  gfu = GlobalFilterUniforms(vec4f(s, 1.0 / s), vec4f(s, 1.0 / s), vec4f(0.0, 0.0, 1.0, 1.0), all, all, vec4f(s, 1.0, 1.0));
  adjustmentUniforms = AdjustmentUniforms(gamma, contrast_, saturation, 1.0, vec4f(tint, 1.0));
  let c = mainFragment(uv, there);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
