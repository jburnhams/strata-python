// Crosshatch. PixiJS contributors, MIT, from pixi-filters 6.1.5. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
var<private> gfu: GlobalFilterUniforms;
struct GlobalFilterUniforms { uInputSize: vec4f, uInputPixel: vec4f, uInputClamp: vec4f, uOutputFrame: vec4f, uGlobalFrame: vec4f, uOutputTexture: vec4f }
 


fn mainFragment(
    uv: vec2<f32>,
    position: vec4<f32>
) -> vec4<f32> {
    let lum: f32 = length(seen_at(one, smooth_, uv).rgb);
    let wide = 900.0 / frame.size.y;
    var clear = 1.0;

    if (lum < 1.00) { clear *= 1.0 - line(position.x + position.y, wide); }
    if (lum < 0.75) { clear *= 1.0 - line(position.x - position.y, wide); }
    if (lum < 0.50) { clear *= 1.0 - line(position.x + position.y - 5.0, wide); }
    if (lum < 0.3) { clear *= 1.0 - line(position.x - position.y - 5.0, wide); }

    return vec4<f32>(vec3<f32>(clear), 1.0);
}

/** How much of a point `wide` across is under the lines, which are 1 wide and 10 apart. The filter asked only whether its
 *  middle was on one, which in a small picture misses them all or finds nothing else. */
fn line(at: f32, wide: f32) -> f32 { return (inked(at + 0.5 + wide * 0.5) - inked(at + 0.5 - wide * 0.5)) / wide; }
fn inked(to: f32) -> f32 { return floor(to / 10.0) + min(to - 10.0 * floor(to / 10.0), 1.0); }
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let s = points(); let there = vec4f(on.xy * s / frame.size, on.zw); let all = vec4f(0.0, 0.0, s);
  gfu = GlobalFilterUniforms(vec4f(s, 1.0 / s), vec4f(s, 1.0 / s), vec4f(0.0, 0.0, 1.0, 1.0), all, all, vec4f(s, 1.0, 1.0));
  let c = mainFragment(uv, there);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
