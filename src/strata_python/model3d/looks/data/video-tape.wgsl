// Video tape. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its VHS, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it: multiplied by its
 *  cover, so that empty ground moves with the thing and darkens nothing. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let seen = textureSampleLevel(t, s, uv, 0.0); let c = seen.rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)) * seen.a, seen.a);
}

fn floatBitsToUint2(v: vec2f) -> vec2u { return bitcast<vec2u>(v); }

fn noise_hash12(p: vec2f) -> f32 {
  let u = floatBitsToUint2((p * vec2f(141421360, 2718281728)));
  return (f32(((u.x ^ u.y) * 3141592653u)) / 4294967296f);
}

fn hash2D(p: vec2f) -> f32 {
  return noise_hash12(p);
}

fn smoothNoise2D(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = ((f * f) * (vec2f(3) - (f * 2f)));
  let a = hash2D(i);
  let b = hash2D((i + vec2f(1, 0)));
  let c = hash2D((i + vec2f(0, 1)));
  let dd = hash2D((i + vec2f(1)));
  return mix(mix(a, b, u.x), mix(c, dd, u.x), u.y);
}

fn burstGate(t: f32) -> f32 {
  return smoothstep(0.45f, 0.8f, smoothNoise2D(vec2f((t * 0.4f), 0f)));
}

fn rowJitter(uvY: f32, t: f32, scanlineNoise: f32, burst: f32) -> vec2f {
  let rowInt = floor((uvY * 487f));
  let h0 = ((noise_hash12(vec2f(rowInt, t)) - 0.5f) * 2f);
  let h1 = ((noise_hash12(vec2f(rowInt, (t + 69.42f))) - 0.5f) * 2f);
  let fineGate = (0.25f + (burst * 0.75f));
  let chromaRowOffset = (((h0 * scanlineNoise) * 8e-3f) * fineGate);
  let lumaRowOffset = (((h1 * scanlineNoise) * 4e-3f) * fineGate);
  return vec2f(lumaRowOffset, chromaRowOffset);
}

fn headSwitch(uvY: f32, t: f32, wobble: f32, burst: f32) -> vec2f {
  let switchPhase = (1f - smoothstep(0f, 0.06f, uvY));
  let switchNoise = (smoothNoise2D(vec2f((uvY * 60f), (t * 14f))) - 0.5f);
  let switchX = (((switchPhase * switchNoise) * wobble) * 0.09f);
  let switchY = (((switchPhase * wobble) * burst) * 0.02f);
  return vec2f(switchX, switchY);
}

fn tapeWave(uvY: f32, t: f32, wobble: f32) -> f32 {
  let wave1 = (smoothNoise2D(vec2f((uvY * 3f), (t * 0.8f))) - 0.5f);
  let wave2 = (smoothNoise2D(vec2f((uvY * 30f), (t * 6f))) - 0.5f);
  return (((wave1 * 8e-3f) + (wave2 * 2e-3f)) * wobble);
}

fn creaseShift(uvY: f32, t: f32, wobble: f32) -> f32 {
  let creasePhase = smoothstep(0.92f, 0.99f, sin(((uvY * 8f) - (t * 3.77f))));
  let creaseNoise = smoothstep(0.3f, 1f, smoothNoise2D(vec2f((uvY * 4.77f), t)));
  return (((creasePhase * creaseNoise) * wobble) * -0.018f);
}

fn vhsSampleUVs(uv: vec2f, time: f32, speed: f32, wobble: f32, scanlineNoise: f32) -> vec4f {
  let t = (time * speed);
  let burst = burstGate(t);
  let jitter = rowJitter(uv.y, t, scanlineNoise, burst);
  let sw = headSwitch(uv.y, t, wobble, burst);
  let globalX = ((tapeWave(uv.y, t, wobble) + creaseShift(uv.y, t, wobble)) + sw.x);
  let sy = (uv.y + sw.y);
  return vec4f(((uv.x + globalX) + jitter.x), sy, ((uv.x + globalX) + jitter.y), sy);
}

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn beatShade(color: vec4f, acBeat: f32) -> vec4f {
  let clamped = clamp((color.xyz * acBeat), vec3f(), vec3f(1));
  return vec4f(clamped.x, clamped.y, clamped.z, color.w);
}

fn yiqRecombine(luma: vec4f, c1: vec4f, c2: vec4f, c3: vec4f, c4: vec4f, c5: vec4f) -> vec3f {
  let sharpY = dot(luma.xyz, vec3f(0.299, 0.587, 0.114));
  let iAxis = vec3f(0.596, -0.274, -0.322);
  let qAxis = vec3f(0.211, -0.523, 0.312);
  let accI = (((((dot(c1.xyz, iAxis) * 0.066667f) + (dot(c2.xyz, iAxis) * 0.133333f)) + (dot(c3.xyz, iAxis) * 0.2f)) + (dot(c4.xyz, iAxis) * 0.266667f)) + (dot(c5.xyz, iAxis) * 0.333333f));
  let accQ = (((((dot(c1.xyz, qAxis) * 0.066667f) + (dot(c2.xyz, qAxis) * 0.133333f)) + (dot(c3.xyz, qAxis) * 0.2f)) + (dot(c4.xyz, qAxis) * 0.266667f)) + (dot(c5.xyz, qAxis) * 0.333333f));
  return vec3f(((sharpY + (accI * 0.956f)) + (accQ * 0.621f)), ((sharpY - (accI * 0.272f)) - (accQ * 0.647f)), ((sharpY - (accI * 1.106f)) + (accQ * 1.703f)));
}

fn vhsChromaTapUV(chromaUV: vec2f, smearScale: f32, i: f32) -> vec2f {
  return vec2f((chromaUV.x + ((i * -1f) * smearScale)), chromaUV.y);
}

fn vhsAcBeat(uv: vec2f, time: f32, speed: f32, wobble: f32) -> f32 {
  let t = (time * speed);
  return (1f + ((cos((((t % 6.283185f) * 2f) + (uv.y * 0.5f))) * 0.015f) * wobble));
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let tapeUVs_0 = vhsSampleUVs(uv, (frame.time + begin_), speed_, wobble_, scanline_noise_);
  let tap_s0 = light_at(one, smooth_, tapeUVs_0.xy);
  var composed_1 = unpremultiplyAlpha(beatShade(vec4f(yiqRecombine(tap_s0, light_at(one, smooth_, vhsChromaTapUV(tapeUVs_0.zw, (smear_ * 0.0075), 1.0)), light_at(one, smooth_, vhsChromaTapUV(tapeUVs_0.zw, (smear_ * 0.0075), 2.0)), light_at(one, smooth_, vhsChromaTapUV(tapeUVs_0.zw, (smear_ * 0.0075), 3.0)), light_at(one, smooth_, vhsChromaTapUV(tapeUVs_0.zw, (smear_ * 0.0075), 4.0)), light_at(one, smooth_, vhsChromaTapUV(tapeUVs_0.zw, (smear_ * 0.0075), 5.0))), tap_s0.a), vhsAcBeat(uv, (frame.time + begin_), speed_, wobble_)));
  // Where it leaves a hole, the ground shows.
  return laid(clamp(linearToSrgb(composed_1.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_1.a, 0.0, 1.0));
}
