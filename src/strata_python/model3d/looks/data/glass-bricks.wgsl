// Glass bricks. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its GlassTiles, with its numbers made constants and its reads of the picture passed through raw_at.

fn raw_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f { return vec4f(textureSampleLevel(t, s, uv, 0.0).rgb, 1.0); }

fn edgeClampUV(uv: vec2f) -> vec2f {
  return clamp(uv, vec2f(), vec2f(1));
}

fn glassTilesUV(uv: vec2f, aspect: f32, intensity: f32, baseTileCount: f32, rotationDegrees: f32, roundnessAmount: f32) -> vec2f {
  let isWide = (aspect > 1f);
  let tileCount = vec2f(select((baseTileCount * aspect), baseTileCount, isWide), select(baseTileCount, (baseTileCount / aspect), isWide));
  let aspectCorrectedUV = vec2f((uv.x * aspect), uv.y);
  let rotationRadians = (rotationDegrees * 0.017453f);
  let cosA = cos(rotationRadians);
  let sinA = sin(rotationRadians);
  let centered = (aspectCorrectedUV - vec2f((0.5f * aspect), 0.5f));
  let rotatedX = ((centered.x * cosA) - (centered.y * sinA));
  let rotatedY = ((centered.x * sinA) + (centered.y * cosA));
  let rotatedUV = (vec2f(rotatedX, rotatedY) + vec2f((0.5f * aspect), 0.5f));
  let gridUV = vec2f((rotatedUV.x / aspect), rotatedUV.y);
  let cellCoord = (floor((gridUV * tileCount)) / tileCount);
  let localUV = (gridUV - cellCoord);
  let oneOverTile = (vec2f(1) / tileCount);
  let normalizedLocalUV = (localUV / oneOverTile);
  let fromCenter = (normalizedLocalUV - vec2f(0.5));
  let distFromCenter = ((fromCenter.x * fromCenter.x) + (fromCenter.y * fromCenter.y));
  let roundnessFactor = (1f - (distFromCenter * (roundnessAmount * 4f)));
  let clampedRoundness = max(roundnessFactor, 0f);
  let distortionFactor = (intensity * 0.025f);
  let scaleFactor = (distortionFactor * clampedRoundness);
  let distortion = vec2f(((fromCenter.x * scaleFactor) / aspect), (fromCenter.y * scaleFactor));
  return (uv + distortion);
}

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

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let foldUV_0 = edgeClampUV(glassTilesUV(uv, (frame.size.x / frame.size.y), intensity_, tile_count_, rotation_, roundness_));
  let mediaSampleUV_s0 = mediaSampleUV(foldUV_0, scaleFill());
  var composed_1 = mediaAlphaCut(raw_at(one, smooth_, mediaSampleUV_s0), mediaSampleUV_s0);
  // Where it leaves a hole, the ground shows.
  let mine = laid(clamp(linearToSrgb(composed_1.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_1.a, 0.0, 1.0));
  return vec4f(mine.rgb, mine.a * textureLoad(three, vec2i(on.xy), 0).a);
}
