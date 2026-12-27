// Colour fringes. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its ChromaticAberration, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it: multiplied by its
 *  cover, so that empty ground moves with the thing and darkens nothing. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let seen = textureSampleLevel(t, s, uv, 0.0); let c = seen.rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)) * seen.a, seen.a);
}

fn chromaticOffsetUV(uv: vec2f, angle: f32, strength: f32, aspect: f32, channelOffset: f32) -> vec2f {
  let angleRad = radians(angle);
  let direction = vec2f((cos(angleRad) / aspect), sin(angleRad));
  let scaledStrength = (strength * 0.1f);
  let offsetBase = (direction * scaledStrength);
  return (uv + (offsetBase * channelOffset));
}

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let tap_s0 = light_at(one, smooth_, chromaticOffsetUV(uv, angle_, strength_, (frame.size.x / frame.size.y), green_offset_));
  let tap_red = light_at(one, smooth_, chromaticOffsetUV(uv, angle_, strength_, (frame.size.x / frame.size.y), red_offset_));
  let tap_blue = light_at(one, smooth_, chromaticOffsetUV(uv, angle_, strength_, (frame.size.x / frame.size.y), blue_offset_));
  // Red and blue are seen a little to either side, so the outline is as wide as the three together.
  var composed_0 = unpremultiplyAlpha(vec4f(tap_red.r, tap_s0.g, tap_blue.b, max(tap_s0.a, max(tap_red.a, tap_blue.a))));
  // Where it leaves a hole, the ground shows.
  return laid(clamp(linearToSrgb(composed_0.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_0.a, 0.0, 1.0));
}
