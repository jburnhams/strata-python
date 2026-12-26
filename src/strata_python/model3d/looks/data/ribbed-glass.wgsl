// Ribbed glass. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its FlutedGlass, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it: multiplied by its
 *  cover, so that empty ground moves with the thing and darkens nothing. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let seen = textureSampleLevel(t, s, uv, 0.0); let c = seen.rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)) * seen.a, seen.a);
}

struct FlutedGeom {
  refractedUV: vec2f,
  chrOff: vec2f,
  slope: f32,
}

fn flutedGlassGeom(uv: vec2f, aspect: f32, t: f32, angleDeg: f32, frequency: f32, softness: f32, waveAmp: f32, waveFreq: f32, refraction: f32, aberration: f32, shapeParams: vec3f) -> FlutedGeom {
  let expHi = shapeParams.x;
  let expLo = shapeParams.y;
  let wavesFlag = shapeParams.z;
  let r = ((angleDeg * 3.141593f) / 180f);
  let cosA = cos(r);
  let sinA = sin(r);
  let aspCorr = vec2f(((uv.x - 0.5f) * aspect), (uv.y - 0.5f));
  let u = ((aspCorr.x * cosA) + (aspCorr.y * sinA));
  let v = ((-(aspCorr.x) * sinA) + (aspCorr.y * cosA));
  let waveTerm = (sin((((v * waveFreq) * 6.283185f) + (t * 2f))) * waveAmp);
  let fluteU = (u + (wavesFlag * waveTerm));
  let flutePos = ((fluteU * frequency) + t);
  let cellPos = ((fract(flutePos) - 0.5f) * 2f);
  let absCell = max(abs(cellPos), 1e-4f);
  let exponent = mix(expHi, expLo, softness);
  let slope = (sign(cellPos) * pow(absCell, exponent));
  let halfCell = (0.5f / max(frequency, 1e-3f));
  let refrU = -(((slope * refraction) * halfCell));
  let refractedUV = vec2f((uv.x + ((refrU * cosA) / aspect)), (uv.y + (refrU * sinA)));
  let chrU = ((refrU * aberration) * 0.5f);
  let chrOff = vec2f(((chrU * cosA) / aspect), (chrU * sinA));
  return FlutedGeom(refractedUV, chrOff, slope);
}

fn edgeMirrorUV(uv: vec2f) -> vec2f {
  let mirrorX = (abs(uv.x) % 2f);
  let mirrorY = (abs(uv.y) % 2f);
  return vec2f(select(mirrorX, (2f - mirrorX), (mirrorX >= 1f)), select(mirrorY, (2f - mirrorY), (mirrorY >= 1f)));
}

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn blinnHighlight(slope: f32, lightAngleDeg: f32, intensity: f32, softness: f32) -> f32 {
  let slopeSq = min((slope * slope), 1f);
  let nz = sqrt((1f - slopeSq));
  let half = ((lightAngleDeg * 3.141593f) / 360f);
  let hx = sin(half);
  let hy = cos(half);
  let nDotH = max(((slope * hx) + (nz * hy)), 0f);
  let shininess = exp2((8f - (softness * 7f)));
  let fresnel = pow((1f - nz), 5f);
  let fresnelMix = (0.04f + (0.96f * fresnel));
  return ((pow(nDotH, shininess) * fresnelMix) * intensity);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let flute_0 = flutedGlassGeom(uv, (frame.size.x / frame.size.y), ((frame.time + begin_) * -1.0), angle_, frequency_, softness_, wave_amplitude_, wave_frequency_, refraction_, aberration_, vec3f(16.0, 4.0, 0.0));
  let tap_s0 = light_at(one, smooth_, edgeMirrorUV(flute_0.refractedUV));
  let unpremultiplyAlpha_s1 = unpremultiplyAlpha(vec4f((light_at(one, smooth_, edgeMirrorUV((flute_0.refractedUV + flute_0.chrOff)))).r, tap_s0.g, (light_at(one, smooth_, edgeMirrorUV((flute_0.refractedUV + (flute_0.chrOff * -1.0))))).b, tap_s0.a));
  var composed_1 = vec4f((unpremultiplyAlpha_s1.rgb + (highlight_color_.rgb * (blinnHighlight(flute_0.slope, light_angle_, highlight_, highlight_softness_) * unpremultiplyAlpha_s1.a))), unpremultiplyAlpha_s1.a);
  // Where it leaves a hole, the ground shows.
  return laid(clamp(linearToSrgb(composed_1.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_1.a, 0.0, 1.0));
}
