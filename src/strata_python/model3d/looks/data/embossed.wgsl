// Embossed. PixiJS contributors, MIT, from pixi-filters 6.1.5. Brought in by a script: its numbers became
// constants, and it reads the picture through seen_at.

fn seen_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return textureSampleLevel(t, s, uv, 0.0); }
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }
var<private> gfu: GlobalFilterUniforms;
var<private> embossUniforms: EmbossUniforms;
struct EmbossUniforms {
  uStrength:f32,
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
  let onePixel: vec2<f32> = vec2<f32>(1.0 / gfu.uInputSize.xy);
	var color: vec3<f32> = vec3<f32>(0.5);

	color -= (seen_at(one, smooth_, uv - onePixel) * embossUniforms.uStrength).rgb;
	color += (seen_at(one, smooth_, uv + onePixel) * embossUniforms.uStrength).rgb;

	color = vec3<f32>((color.r + color.g + color.b) / 3.0);

	let blendColor: vec4<f32> = seen_at(one, smooth_, uv);

	return vec4<f32>(color.rgb * blendColor.a, blendColor.a);
}
@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let s = points(); let there = vec4f(floor(on.xy * s / frame.size) + 0.5, on.zw); let all = vec4f(0.0, 0.0, s);
  gfu = GlobalFilterUniforms(vec4f(s, 1.0 / s), vec4f(s, 1.0 / s), vec4f(0.0, 0.0, 1.0, 1.0), all, all, vec4f(s, 1.0, 1.0));
  embossUniforms = EmbossUniforms(strength);
  let c = mainFragment(there, uv);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), textureLoad(three, vec2i(on.xy), 0).a);
}
