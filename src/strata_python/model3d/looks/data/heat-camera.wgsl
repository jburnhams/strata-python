// Heat camera. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its GradientMap, with its numbers made constants and its reads of the picture passed through raw_at.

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

fn gradientMapT(color: vec4f, black: f32, white: f32, contrast: f32) -> f32 {
  let luma = dot(color.xyz, vec3f(0.2126, 0.7152, 0.0722));
  let range = max((white - black), 1e-4f);
  var t = clamp(((luma - black) / range), 0f, 1f);
  t = clamp((((t - 0.5f) * contrast) + 0.5f), 0f, 1f);
  return t;
}

fn gradientMapCustomPhase(t: f32, phase: f32) -> vec2f {
  let t01 = fract(((t * 0.666667f) + phase));
  let t3 = (t01 * 3f);
  return vec2f(fract(t3), floor(t3));
}

fn gradientMapCompose(color: vec4f, mapped: vec3f, strength: f32) -> vec4f {
  let outRgb = mix(color.xyz, mapped, vec3f(strength, strength, strength));
  return vec4f(outRgb, color.w);
}

fn gradientMapSelect(seg0: vec4f, seg1: vec4f, seg2: vec4f, i: f32) -> vec4f {
  let upper = select(seg2, seg1, (i < 2f));
  return select(upper, seg0, (i < 1f));
}

fn p3ToSRGB(p3: vec3f) -> vec3f {
  let r = (((p3.x * 1.22494f) - (p3.y * 0.22494f)) - (p3.z * 0f));
  let g = (((p3.x * -0.042057f) + (p3.y * 1.042057f)) + (p3.z * 0f));
  let b = (((p3.x * -0.019638f) - (p3.y * 0.078636f)) + (p3.z * 1.098273f));
  return vec3f(r, g, b);
}

fn rgbToOklab(rgb: vec3f) -> vec3f {
  let r = rgb.x;
  let g = rgb.y;
  let b = rgb.z;
  let l = (((r * 0.412221f) + (g * 0.536333f)) + (b * 0.051446f));
  let m = ((r * 0.211903f) + ((g * 0.6807f) + (b * 0.107397f)));
  let s = (((r * 0.088302f) + (g * 0.281719f)) + (b * 0.629979f));
  let l_ = (sign(l) * pow(abs(l), 0.333333f));
  let m_ = (sign(m) * pow(abs(m), 0.333333f));
  let s_ = (sign(s) * pow(abs(s), 0.333333f));
  return vec3f((((l_ * 0.210454f) + (m_ * 0.793618f)) - (s_ * 0.0040720468f)), (((l_ * 1.977998f) - (m_ * 2.428592f)) + (s_ * 0.450594f)), (((l_ * 0.025904f) + (m_ * 0.782772f)) - (s_ * 0.808676f)));
}

fn oklabToOklch(lab: vec3f) -> vec3f {
  let L = lab.x;
  let a = lab.y;
  let b = lab.z;
  let C = sqrt(((a * a) + (b * b)));
  let h = atan2(b, a);
  return vec3f(L, C, h);
}

fn awMix(a: vec3f, b: vec3f, wA: f32, wB: f32, sw: f32) -> vec3f {
  return (((a * wA) + (b * wB)) / sw);
}

fn mixHueShortest(hA: f32, cA: f32, hB: f32, cB: f32, wA: f32, wB: f32, achromatic: f32) -> f32 {
  let hueA = select(hA, hB, ((cA < achromatic) && (wB > 0f)));
  let hueB = select(hB, hueA, ((cB < achromatic) && (wA > 0f)));
  let diff = (hueB - hueA);
  let wrapped = (diff - (floor(((diff + 3.141593f) * 0.159155f)) * 6.283185f));
  let sum = (wA + wB);
  return (hueA + (wrapped * (wB / select(1f, sum, (sum > 0f)))));
}

fn awMixOklch(a: vec3f, b: vec3f, wA: f32, wB: f32, sw: f32) -> vec3f {
  let m = awMix(a, b, wA, wB, sw);
  return vec3f(m.x, m.y, mixHueShortest(a.z, a.y, b.z, b.y, wA, wB, 1e-3f));
}

fn oklchToOklab(lch: vec3f) -> vec3f {
  let L = lch.x;
  let C = lch.y;
  let h = lch.z;
  return vec3f(L, (C * cos(h)), (C * sin(h)));
}

fn oklabToRgb(lab: vec3f) -> vec3f {
  let L = lab.x;
  let a = lab.y;
  let b = lab.z;
  let l_ = ((L + (a * 0.396338f)) + (b * 0.215804f));
  let m_ = ((L - (a * 0.105561f)) - (b * 0.063854f));
  let s_ = ((L - (a * 0.089484f)) - (b * 1.291486f));
  let l = pow(l_, 3f);
  let m = pow(m_, 3f);
  let s = pow(s_, 3f);
  return vec3f((((l * 4.076742f) - (m * 3.307712f)) + (s * 0.23097f)), (((l * -1.268438f) + (m * 2.609757f)) - (s * 0.341319f)), (((l * -0.0041960863f) - (m * 0.703419f)) + (s * 1.707615f)));
}

fn sRGBToP3(srgb: vec3f) -> vec3f {
  let r = (((srgb.x * 0.822462f) + (srgb.y * 0.177538f)) + (srgb.z * 0f));
  let g = (((srgb.x * 0.033194f) + (srgb.y * 0.966806f)) + (srgb.z * 0f));
  let b = (((srgb.x * 0.017083f) + (srgb.y * 0.072397f)) + (srgb.z * 0.91052f));
  return vec3f(r, g, b);
}

fn mixColors(colorA: vec4f, colorB: vec4f, t: f32) -> vec4f {
  let weightA = (colorA.w * (1f - t));
  let weightB = (colorB.w * t);
  let totalWeight = (weightA + weightB);
  let safeWeight = max(totalWeight, 1e-3f);
  let oklchA = oklabToOklch(rgbToOklab(p3ToSRGB(colorA.xyz)));
  let oklchB = oklabToOklch(rgbToOklab(p3ToSRGB(colorB.xyz)));
  let mixed = awMixOklch(oklchA, oklchB, weightA, weightB, safeWeight);
  let rgb = sRGBToP3(oklabToRgb(oklchToOklab(mixed)));
  return vec4f(rgb, totalWeight);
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
  let filtered_1 = gradientMapT(child_0, black_point_, white_point_, contrast_);
  let gradientMapCustomPhase_s1 = gradientMapCustomPhase(filtered_1, (speed_ * 0.0));
  var composed_2 = gradientMapCompose(child_0, (gradientMapSelect(mixColors(color_low_, color_mid_, gradientMapCustomPhase_s1.x), mixColors(color_mid_, color_high_, gradientMapCustomPhase_s1.x), mixColors(color_high_, color_low_, gradientMapCustomPhase_s1.x), gradientMapCustomPhase_s1.y)).rgb, strength_);
  // Where it leaves a hole, the ground shows.
  let mine = laid(clamp(linearToSrgb(composed_2.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_2.a, 0.0, 1.0));
  return vec4f(mine.rgb, mine.a * textureLoad(three, vec2i(on.xy), 0).a);
}
