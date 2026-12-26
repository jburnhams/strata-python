// Light leak. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its LightLeak, with its numbers made constants and its reads of the picture passed through raw_at.

fn raw_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return vec4f(textureSampleLevel(t, s, uv, 0.0).rgb, 1.0); }

fn mediaSampleUV(uv: vec2f, uvScale: vec2f) -> vec2f {
  let centeredUV = (uv - vec2f(0.5));
  let scaledUV = vec2f((centeredUV.x / uvScale.x), (centeredUV.y / uvScale.y));
  return (scaledUV + vec2f(0.5));
}

fn scaleFill() -> vec2f {
  return vec2f(1);
}

fn beamFrame(uv: vec2f, aspect: f32, anchorRaw: vec2f) -> vec2f {
  let pA = vec2f((uv.x * aspect), uv.y);
  let anchor = vec2f((anchorRaw.x * aspect), (1f - anchorRaw.y));
  let toCenter = (vec2f((aspect * 0.5f), 0.5f) - anchor);
  let cLen = length(toCenter);
  let dirX = select((toCenter.x / max(cLen, 1e-3f)), 1f, (cLen < 0.02f));
  let dirY = select((toCenter.y / max(cLen, 1e-3f)), 0f, (cLen < 0.02f));
  let relX = (pA.x - anchor.x);
  let relY = (pA.y - anchor.y);
  return vec2f(((relX * dirX) + (relY * dirY)), ((relY * dirX) - (relX * dirY)));
}

fn floatBitsToUint2(v: vec2f) -> vec2u { return bitcast<vec2u>(v); }

fn hash12(p: vec2f) -> f32 {
  let u = floatBitsToUint2((p * vec2f(141421360, 2718281728)));
  return (f32(((u.x ^ u.y) * 3141592653u)) / 4294967296f);
}

fn noise_value12(p: vec2f) -> f32 {
  let i = floor(p);
  let f0 = (p - i);
  let f = ((f0 * f0) * (3f - (f0 * 2f)));
  return mix(mix(hash12(i), hash12((i + vec2f(1, 0))), f.x), mix(hash12((i + vec2f(0, 1))), hash12((i + vec2f(1))), f.x), f.y);
}

fn leakDrift(t: f32, seed: f32, flicker: f32) -> vec4f {
  let nA = noise_value12(vec2f((t * 0.9f), ((seed * 0.53f) + 11.7f)));
  let nB = noise_value12(vec2f(((t * 2.7f) + 41.3f), ((seed * 0.29f) + 5.1f)));
  let breathe = ((nA * 0.65f) + (nB * 0.35f));
  let flickerMod = mix(1f, (0.25f + (1.5f * breathe)), flicker);
  let evo1 = noise_value12(vec2f(((t * 0.13f) + 3.1f), ((seed * 0.41f) + 27f)));
  let evo2 = noise_value12(vec2f(((t * 0.09f) + 17.7f), ((seed * 0.61f) + 8.4f)));
  let evo3 = noise_value12(vec2f(((t * 0.17f) + 51.2f), ((seed * 0.23f) + 2.9f)));
  return vec4f(flickerMod, evo1, evo2, evo3);
}

fn lightfields_anisotropicGaussianSpot(du: f32, dv: f32, sharpness: f32) -> f32 {
  return exp((((du * du) + (dv * dv)) * -(sharpness)));
}

fn leakBloom(u: f32, v: f32, spread: f32, drift: vec4f) -> vec2f {
  let evo2 = drift.z;
  let sp = max(spread, 0.05f);
  let elong = (sp * (1.5f + (0.7f * evo2)));
  let du = (u / sp);
  let dv = (v / elong);
  let main = lightfields_anisotropicGaussianSpot(du, dv, 1.9f);
  let shoulder = (lightfields_anisotropicGaussianSpot(du, dv, 0.45f) * 0.22f);
  return vec2f(main, shoulder);
}

fn tone_luma601Dot(rgb: vec3f) -> f32 {
  return dot(rgb, vec3f(0.299, 0.587, 0.114));
}

fn screenGlowComposite(color: vec4f, leakRgb: vec3f) -> vec4f {
  let base = color.xyz;
  let screened = (vec3f(1) - ((vec3f(1) - clamp(base, vec3f(), vec3f(1))) * (vec3f(1) - clamp(leakRgb, vec3f(), vec3f(1)))));
  let lifted = (screened + (leakRgb * 0.16f));
  let outRgb = clamp(lifted, vec3f(), vec3f(1));
  let leakLuma = clamp(tone_luma601Dot(leakRgb), 0f, 1f);
  let outA = clamp((color.w + (leakLuma * 0.85f)), 0f, 1f);
  return vec4f(outRgb, outA);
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

fn heatRamp3(heat: f32, hot: vec3f, mid: vec3f, fringe: vec3f) -> vec3f {
  let toMid = smoothstep(0f, 0.5f, heat);
  let toHot = smoothstep(0.55f, 1.15f, heat);
  let rgb = mix(mix(fringe, mid, vec3f(toMid)), hot, vec3f(toHot));
  return (rgb * clamp(heat, 0f, 1.6f));
}

fn chromaticHeatTaps(heat: f32, hot: vec3f, mid: vec3f, fringe: vec3f) -> vec3f {
  let rampR = heatRamp3((heat * 1.08f), hot, mid, fringe);
  let rampG = heatRamp3(heat, hot, mid, fringe);
  let rampB = heatRamp3((heat * 0.88f), hot, mid, fringe);
  return vec3f(rampR.x, rampG.y, rampB.z);
}

fn heatDither(heat: f32, uv: vec2f, t: f32) -> f32 {
  let dithered = (heat + ((hash12(((uv * 1024f) + vec2f(t, (t * 1.7f)))) - 0.5f) * 0.012f));
  return max(dithered, 0f);
}

fn lightfields_streakBand(u: f32, center: f32, width: f32) -> f32 {
  return exp(((((u - center) * (u - center)) * -1f) / (width * width)));
}

fn leakStreaks(u: f32, v: f32, spread: f32, streaks: f32, drift: vec4f) -> f32 {
  let evo1 = drift.y;
  let evo2 = drift.z;
  let evo3 = drift.w;
  let sp = max(spread, 0.05f);
  let elong = (sp * (1.5f + (0.7f * evo2)));
  let dv = (v / elong);
  let alongFade = exp(((dv * dv) * -0.55f));
  let s1c = (sp * (0.42f + (0.22f * evo1)));
  let s1w = max((sp * (0.07f + (0.07f * evo3))), 8e-3f);
  let streak1 = (lightfields_streakBand(u, s1c, s1w) * alongFade);
  let s2c = (sp * (0.8f + (0.3f * evo1)));
  let s2w = max((sp * (0.16f + (0.12f * evo3))), 0.015f);
  let streak2 = ((lightfields_streakBand(u, s2c, s2w) * alongFade) * 0.45f);
  return ((streak1 + streak2) * streaks);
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
  let leakFrame_1 = beamFrame(uv, (frame.size.x / frame.size.y), position_);
  let leakClock_3 = (((frame.time + begin_) * 0.6) + (seed_ * 7.9));
  let leakDrift_2 = leakDrift(leakClock_3, seed_, flicker_);
  let leakBloom_0 = leakBloom(leakFrame_1.x, leakFrame_1.y, spread_, leakDrift_2);
  var composed_4 = screenGlowComposite(mediaAlphaCut(raw_at(one, smooth_, mediaSampleUV_s0), mediaSampleUV_s0), chromaticHeatTaps(heatDither(((((((leakBloom_0.x * 1.25) + leakBloom_0.y) + (leakStreaks(leakFrame_1.x, leakFrame_1.y, spread_, streaks_, leakDrift_2) * 0.85)) * intensity_) * 2.2) * leakDrift_2.x), uv, leakClock_3), color_hot_.rgb, color_mid_.rgb, color_fringe_.rgb));
  // Where it leaves a hole, the ground shows.
  let mine = laid(clamp(linearToSrgb(composed_4.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_4.a, 0.0, 1.0));
  return vec4f(mine.rgb, mine.a * textureLoad(three, vec2i(on.xy), 0).a);
}
