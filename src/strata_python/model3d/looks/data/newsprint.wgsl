// Newsprint. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its Halftone, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let c = textureSampleLevel(t, s, uv, 0.0).rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)), 1.0);
}

fn halftoneTransmission(inkColor: vec4f, inkMask: f32) -> vec3f {
  return mix(vec3f(1), vec3f(inkColor.x, inkColor.y, inkColor.z), vec3f((inkMask * inkColor.w)));
}

fn halftonePlateGrid(uv: vec2f, aspect: f32, angleDeg: f32, intensity: f32, frequency: f32) -> f32 {
  let aspectUV = vec2f((uv.x * aspect), uv.y);
  let angleRad = (angleDeg * 0.017453f);
  let c = cos(angleRad);
  let s = sin(angleRad);
  let rotatedUV = vec2f(dot(aspectUV, vec2f(c, (s * -1f))), dot(aspectUV, vec2f(s, c)));
  let grid = (fract((rotatedUV * frequency)) - vec2f(0.5));
  let dist = length(grid);
  let size = ((intensity * 0.75f) - 0.1f);
  return (1f - smoothstep((size - 0.1f), (size + 0.1f), dist));
}

fn halftoneChannelK(s: vec4f) -> f32 {
  return (1f - max(max(s.x, s.y), s.z));
}

fn halftoneChannelC(s: vec4f) -> f32 {
  let k = halftoneChannelK(s);
  let invK = max((1f - k), 1e-4f);
  return (((1f - s.x) - k) / invK);
}

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn halftonePlateUV(uv: vec2f, misprintAngleDeg: f32, plateIndexDeg: f32, misprint: f32, aspect: f32) -> vec2f {
  let angleRad = ((misprintAngleDeg + plateIndexDeg) * 0.017453f);
  return vec2f((uv.x + (cos(angleRad) * misprint)), (uv.y + ((sin(angleRad) * misprint) / aspect)));
}

fn halftoneChannelM(s: vec4f) -> f32 {
  let k = halftoneChannelK(s);
  let invK = max((1f - k), 1e-4f);
  return (((1f - s.y) - k) / invK);
}

fn halftoneChannelY(s: vec4f) -> f32 {
  let k = halftoneChannelK(s);
  let invK = max((1f - k), 1e-4f);
  return (((1f - s.z) - k) / invK);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  var composed_0 = vec4f(((((paper_color_.rgb * halftoneTransmission(cyan_color_, halftonePlateGrid(uv, (frame.size.x / frame.size.y), cyan_angle_, halftoneChannelC(unpremultiplyAlpha(light_at(one, smooth_, halftonePlateUV(uv, misprint_angle_, 0.0, misprint_, (frame.size.x / frame.size.y))))), frequency_))) * halftoneTransmission(magenta_color_, halftonePlateGrid(uv, (frame.size.x / frame.size.y), magenta_angle_, halftoneChannelM(unpremultiplyAlpha(light_at(one, smooth_, halftonePlateUV(uv, misprint_angle_, 90.0, misprint_, (frame.size.x / frame.size.y))))), frequency_))) * halftoneTransmission(yellow_color_, halftonePlateGrid(uv, (frame.size.x / frame.size.y), yellow_angle_, halftoneChannelY(unpremultiplyAlpha(light_at(one, smooth_, halftonePlateUV(uv, misprint_angle_, 180.0, misprint_, (frame.size.x / frame.size.y))))), frequency_))) * halftoneTransmission(black_color_, halftonePlateGrid(uv, (frame.size.x / frame.size.y), black_angle_, halftoneChannelK(unpremultiplyAlpha(light_at(one, smooth_, halftonePlateUV(uv, misprint_angle_, 270.0, misprint_, (frame.size.x / frame.size.y))))), frequency_))), (unpremultiplyAlpha(light_at(one, smooth_, uv))).a);
  // Where it leaves a hole, the ground shows.
  let mine = laid(clamp(linearToSrgb(composed_0.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_0.a, 0.0, 1.0));
  return vec4f(mine.rgb, mine.a * textureLoad(three, vec2i(on.xy), 0).a);
}
