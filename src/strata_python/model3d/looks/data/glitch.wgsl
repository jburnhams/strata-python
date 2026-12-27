// Glitch. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its Glitch, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it: multiplied by its
 *  cover, so that empty ground moves with the thing and darkens nothing. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let seen = textureSampleLevel(t, s, uv, 0.0); let c = seen.rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)) * seen.a, seen.a);
}
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }

fn floatBitsToUint1(x: f32) -> u32 { return bitcast<u32>(x); }

fn noise_hash11(p: f32) -> f32 {
  let u = floatBitsToUint1((p * 3141592653f));
  return (f32(((u * u) * 3141592653u)) / 4294967296f);
}

fn hash11(p: f32) -> f32 {
  return noise_hash11(p);
}

fn burstPulse(slowFrame: f32, fastFrame: f32, intensity: f32) -> f32 {
  let slowHash = hash11(slowFrame);
  let slowPulse = ((slowHash * slowHash) * slowHash);
  let fastHash = hash11((fastFrame + 73f));
  let fastPulse = (fastHash * fastHash);
  let threshold = (1f - intensity);
  let majorBurst = step(threshold, slowPulse);
  let minorFlicker = step((threshold + 0.15f), fastPulse);
  return (clamp(((majorBurst * 0.8f) + (minorFlicker * 0.4f)), 0f, 1f) * intensity);
}

fn bandJitter(bandY: f32, frame: f32, seedScale: f32, frameScale: f32, gateFactor: f32, hashOffset: f32, amplitude: f32, glitchStrength: f32) -> vec3f {
  let seed = ((bandY * seedScale) + (frame * frameScale));
  let bandHash = hash11(seed);
  let active_1 = step((1f - (glitchStrength * gateFactor)), bandHash);
  let displace = (((hash11((seed + hashOffset)) - 0.5f) * amplitude) * active_1);
  return vec3f(displace, active_1, seed);
}

fn blockShift(colX: f32, bandY1: f32, slowFrame: f32, glitchStrength: f32) -> vec2f {
  let blockSeed = (((colX * 0.41f) + (bandY1 * 0.67f)) + (slowFrame * 2.31f));
  let blockHash = hash11(blockSeed);
  let blockActive = step((1f - (glitchStrength * 0.35f)), blockHash);
  let displace = (((hash11((blockSeed + 77f)) - 0.5f) * 0.18f) * blockActive);
  return vec2f(displace, blockActive);
}

fn mirrorFlips(displacedUV: vec2f, colX: f32, bandY1: f32, slowFrame: f32, bandActive1: f32, mirrorChance: f32, glitchStrength: f32) -> vec2f {
  let mirrorSeed = (((colX * 0.83f) + (bandY1 * 1.17f)) + (slowFrame * 4.57f));
  let hMirrorHash = hash11(mirrorSeed);
  let vMirrorHash = hash11((mirrorSeed + 500f));
  let hMirrorActive = (step((1f - (mirrorChance * glitchStrength)), hMirrorHash) * bandActive1);
  let vMirrorActive = (step((1f - ((mirrorChance * glitchStrength) * 0.4f)), vMirrorHash) * bandActive1);
  return vec2f(mix(displacedUV.x, (1f - displacedUV.x), hMirrorActive), mix(displacedUV.y, (1f - displacedUV.y), vMirrorActive));
}

struct GlitchGeom {
  mirroredUV: vec2f,
  spread: f32,
  strength: f32,
  bandY1: f32,
  slowFrame: f32,
  bandGate: f32,
  blockGate: f32,
  distortion: f32,
}

fn glitchGeom(uv: vec2f, time: f32, intensity: f32, speed: f32, blockDensity: f32, mirrorChance: f32) -> GlitchGeom {
  let t = (time * speed);
  let slowFrame = floor((t * 2.5f));
  let fastFrame = floor((t * 10f));
  let glitchStrength = burstPulse(slowFrame, fastFrame, intensity);
  let bandY1 = floor((uv.y * blockDensity));
  let band1 = bandJitter(bandY1, slowFrame, 0.37f, 7.13f, 0.5f, 42f, 0.25f, glitchStrength);
  let bandY2 = floor((uv.y * (blockDensity * 2f)));
  let band2 = bandJitter(bandY2, fastFrame, 0.53f, 3.37f, 0.7f, 99f, 0.12f, glitchStrength);
  let bandY3 = floor((uv.y * (blockDensity * 4f)));
  let band3 = bandJitter(bandY3, fastFrame, 0.71f, 11.71f, 0.9f, 173f, 0.05f, glitchStrength);
  let colX = floor((uv.x * 4f));
  let block = blockShift(colX, bandY1, slowFrame, glitchStrength);
  let totalDisplaceX = (((band1.x + band2.x) + band3.x) + block.x);
  let vertJitter = ((band1.y * (hash11((band1.z + 200f)) - 0.5f)) * 0.012f);
  let displacedUV = vec2f(clamp((uv.x + (totalDisplaceX * glitchStrength)), 0f, 1f), clamp((uv.y + (vertJitter * glitchStrength)), 0f, 1f));
  let mirroredUV = mirrorFlips(displacedUV, colX, bandY1, slowFrame, band1.y, mirrorChance, glitchStrength);
  let spread = (glitchStrength + (abs(totalDisplaceX) * 2f));
  let anyDistortion = clamp(((band1.y + band2.y) + band3.y), 0f, 1f);
  return GlitchGeom(mirroredUV, spread, glitchStrength, bandY1, slowFrame, band1.y, block.y, anyDistortion);
}

fn glitchSplitUVs(mirroredUV: vec2f, rgbShift: f32, spread: f32) -> vec4f {
  let rgbOffset = ((rgbShift * 3e-3f) * spread);
  let redX = clamp((mirroredUV.x + rgbOffset), 0f, 1f);
  let blueX = clamp((mirroredUV.x - rgbOffset), 0f, 1f);
  return vec4f(redX, mirroredUV.y, blueX, mirroredUV.y);
}

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn distortScanShade(color: vec4f, uvY: f32, viewportY: f32, scanlines: f32, distortion: f32) -> vec4f {
  let pixelY = (uvY * viewportY);
  let scanlineWave = ((sin((pixelY * 3.141593f)) * 0.5f) + 0.5f);
  let scanlineEffect = (1f - (((scanlines * scanlineWave) * 0.3f) * distortion));
  let shaded = (color.xyz * scanlineEffect);
  return vec4f(shaded.x, shaded.y, shaded.z, color.w);
}

fn fillBarsShade(color: vec4f, uv: vec2f, bandY1: f32, slowFrame: f32, colorBarMix: f32, strength: f32, bandGate: f32, blockGate: f32) -> vec4f {
  let colX = floor((uv.x * 4f));
  let blockSeed = (((colX * 0.41f) + (bandY1 * 0.67f)) + (slowFrame * 2.31f));
  let fillStyleHash = hash11((blockSeed + 555f));
  let barOffset = hash11(((bandY1 + (slowFrame * 3.33f)) + 333f));
  let barX = fract(((uv.x * 3f) + (barOffset * 7f)));
  let barIndex = floor((barX * 7f));
  let barR = ((1f - step(2f, barIndex)) + (step(4f, barIndex) * (1f - step(6f, barIndex))));
  let barG = (1f - step(4f, barIndex));
  let barB = (1f - step(0.5f, fract((barIndex * 0.5f))));
  let smpteColor = vec3f(barR, barG, barB);
  let solidHue = fract(((hash11((bandY1 + 13f)) * 0.8f) + (slowFrame * 0.07f)));
  let sh6 = (solidHue * 6f);
  let solidColor = (vec3f(clamp((abs((sh6 - 3f)) - 1f), 0f, 1f), clamp((2f - abs((sh6 - 2f))), 0f, 1f), clamp((2f - abs((sh6 - 4f))), 0f, 1f)) * 1.3f);
  let fillColor = mix(solidColor, smpteColor, vec3f(step(0.5f, fillStyleHash)));
  let colorBarStrength = (((bandGate * blockGate) * colorBarMix) * strength);
  let withBars = mix(color.xyz, (fillColor * color.w), vec3f(colorBarStrength));
  return vec4f(withBars.x, withBars.y, withBars.z, color.w);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let glitch_1 = glitchGeom(uv, (frame.time + begin_), intensity_, speed_, block_density_, mirror_amount_);
  let splitUVs_0 = glitchSplitUVs(glitch_1.mirroredUV, rgb_shift_, glitch_1.spread);
  let tap_s0 = light_at(one, smooth_, glitch_1.mirroredUV);
  let tap_red = light_at(one, smooth_, splitUVs_0.xy);
  let tap_blue = light_at(one, smooth_, splitUVs_0.zw);
  // Red and blue are seen a little to either side, so the outline is as wide as the three together.
  var composed_2 = unpremultiplyAlpha(distortScanShade(fillBarsShade(vec4f(tap_red.r, tap_s0.g, tap_blue.b, max(tap_s0.a, max(tap_red.a, tap_blue.a))), uv, glitch_1.bandY1, glitch_1.slowFrame, color_bar_intensity_, glitch_1.strength, glitch_1.bandGate, glitch_1.blockGate), uv.y, points().y, scanline_intensity_, glitch_1.distortion));
  // Where it leaves a hole, the ground shows.
  return laid(clamp(linearToSrgb(composed_2.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_2.a, 0.0, 1.0));
}
