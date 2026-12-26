// Solarised. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its Solarize, with its numbers made constants and its reads of the picture passed through raw_at.

fn raw_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return vec4f(textureSampleLevel(t, s, uv, 0.0).rgb, 1.0); }

fn mediaSampleUV(uv: vec2f, uvScale: vec2f) -> vec2f {
  let centeredUV = (uv - vec2f(0.5));
  let scaledUV = vec2f((centeredUV.x / uvScale.x), (centeredUV.y / uvScale.y));
  return (scaledUV + vec2f(0.5));
}

fn scaleFill() -> vec2f {
  return vec2f(1);
}

fn solarize(color: vec4f, threshold: f32, strength: f32) -> vec4f {
  let rgb = vec3f(color.x, color.y, color.z);
  let luminance = dot(rgb, vec3f(0.299, 0.587, 0.114));
  let inverted = vec3f((1f - color.x), (1f - color.y), (1f - color.z));
  let solarized = select(rgb, inverted, (luminance > threshold));
  let result = mix(rgb, solarized, vec3f(strength));
  return vec4f(result.x, result.y, result.z, color.w);
}

fn srgbToLinear(color: vec3f) -> vec3f {
  let hi = pow(((color + vec3f(0.055)) / vec3f(1.055)), vec3f(2.4));
  let lo = (color / vec3f(12.92));
  let isLow = (color <= vec3f(0.04045));
  return select(hi, lo, isLow);
}

fn mediaAlphaCut(color: vec4f, uv: vec2f) -> vec4f {
  let linear = srgbToLinear(vec3f(color.x, color.y, color.z));
  let outOfBounds = ((((uv.x < 0f) || (uv.x > 1f)) || (uv.y < 0f)) || (uv.y > 1f));
  let alpha = select(color.w, 0f, outOfBounds);
  return vec4f(linear.x, linear.y, linear.z, alpha);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let mediaSampleUV_s0 = mediaSampleUV(uv, scaleFill());
  var composed_0 = solarize(mediaAlphaCut(raw_at(one, smooth_, mediaSampleUV_s0), mediaSampleUV_s0), threshold_, strength_);
  // Where it leaves a hole, the ground shows.
  let mine = laid(clamp(linearToSrgb(composed_0.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_0.a, 0.0, 1.0));
  return vec4f(mine.rgb, mine.a * textureLoad(three, vec2i(on.xy), 0).a);
}
