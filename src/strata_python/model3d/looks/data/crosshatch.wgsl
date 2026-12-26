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

    if (lum < 1.00)
    {
        if (modulo(position.x + position.y, 10.0) == 0.0)
        {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
    }

    if (lum < 0.75)
    {
        if (modulo(position.x - position.y, 10.0) == 0.0)
        {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
    }

    if (lum < 0.50)
    {
        if (modulo(position.x + position.y - 5.0, 10.0) == 0.0)
        {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
    }

    if (lum < 0.3)
    {
        if (modulo(position.x - position.y - 5.0, 10.0) == 0.0)
        {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
    }

    return vec4<f32>(1.0);
}

fn modulo(x: f32, y: f32) -> f32
{
  return x - y * floor(x/y);
}
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let s = points(); let there = vec4f(floor(on.xy * s / frame.size) + 0.5, on.zw); let all = vec4f(0.0, 0.0, s);
  gfu = GlobalFilterUniforms(vec4f(s, 1.0 / s), vec4f(s, 1.0 / s), vec4f(0.0, 0.0, 1.0, 1.0), all, all, vec4f(s, 1.0, 1.0));
  let c = mainFragment(uv, there);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
