// Contour lines. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its ContourLines, with its numbers made constants and its reads of the picture passed through raw_at.

fn raw_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return vec4f(textureSampleLevel(t, s, uv, 0.0).rgb, 1.0); }

fn mediaSampleUV(uv: vec2f, uvScale: vec2f) -> vec2f {
  let centeredUV = (uv - vec2f(0.5));
  let scaledUV = vec2f((centeredUV.x / uvScale.x), (centeredUV.y / uvScale.y));
  return (scaledUV + vec2f(0.5));
}

fn scaleFill() -> vec2f {
  return vec2f(1);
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

fn luma709Dot(rgb: vec3f) -> f32 {
  return dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
}

fn contourLineMask(sourceValue: f32, levels: f32, lineWidth: f32, softness: f32, gamma: f32, invert: f32) -> f32 {
  let invertedValue = select(sourceValue, (1f - sourceValue), (invert > 0.5f));
  let sv = pow(invertedValue, gamma);
  let scaledValue = ((sv * levels) + 0.5f);
  let fw = max(fwidth(scaledValue), 1e-4f);
  let distFromBoundary = abs((fract((scaledValue + 0.5f)) - 0.5f));
  let normalizedDist = (distFromBoundary / fw);
  let transitionFactor = ((softness * 0.99f) + 0.01f);
  let innerEdge = (lineWidth * (1f - transitionFactor));
  return (1f - smoothstep(innerEdge, lineWidth, normalizedDist));
}

fn isolinesFromLuma(color: vec4f, levels: f32, lineWidth: f32, softness: f32, gamma: f32, invert: f32) -> f32 {
  return contourLineMask(luma709Dot(color.xyz), levels, lineWidth, softness, gamma, invert);
}

fn contourCompose(bg: vec4f, line: vec4f, mask: f32) -> vec4f {
  let rgb = mix(vec3f(bg.x, bg.y, bg.z), vec3f(line.x, line.y, line.z), vec3f(mask));
  let alpha = mix(bg.w, line.w, mask);
  return vec4f(rgb.x, rgb.y, rgb.z, alpha);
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
  let child_0 = mediaAlphaCut(raw_at(one, smooth_, mediaSampleUV_s0), mediaSampleUV_s0);
  let filtered_1 = isolinesFromLuma(child_0, levels_, line_width_, softness_, gamma_, invert_);
  var composed_2 = contourCompose(vec4f(0.0, 0.0, 0.0, 0.0), vec4f(child_0.rgb, 1.0), filtered_1);
  // Where it leaves a hole, the ground shows.
  let mine = laid(clamp(linearToSrgb(composed_2.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_2.a, 0.0, 1.0));
  return vec4f(mine.rgb, mine.a * textureLoad(three, vec2i(on.xy), 0).a);
}
