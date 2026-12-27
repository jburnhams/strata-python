// Speeding past. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its LinearBlur, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it: multiplied by its
 *  cover, so that empty ground moves with the thing and darkens nothing. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let seen = textureSampleLevel(t, s, uv, 0.0); let c = seen.rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)) * seen.a, seen.a);
}
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn motionBlurDetailField(uv: vec2f, center: vec2f, aspect: f32, dispersion: f32, falloff: f32, focus: f32, jitter: f32, viewport: vec2f) -> vec4f {
  let centerPos = vec2f(center.x, (1f - center.y));
  let dx = ((uv.x - centerPos.x) * aspect);
  let dy = (uv.y - centerPos.y);
  let dist = sqrt(((dx * dx) + (dy * dy)));
  let farX = (max(centerPos.x, (1f - centerPos.x)) * aspect);
  let farY = max(centerPos.y, (1f - centerPos.y));
  let dMax = max(sqrt(((farX * farX) + (farY * farY))), 1e-4f);
  let dNorm = clamp((dist / dMax), 0f, 1f);
  let ramp = mix(1f, (dNorm * dNorm), falloff);
  let strength = (dispersion * ramp);
  let dPos = max(strength, 0f);
  let dNeg = max((strength * -1f), 0f);
  let focusEdge = smoothstep((focus * 0.7f), ((focus * 1.3f) + 1e-4f), dNorm);
  let focusMask = mix(1f, focusEdge, step(1e-4f, focus));
  let px = vec2f((uv.x * viewport.x), (uv.y * viewport.y));
  let ign = fract((52.982919f * fract(((px.x * 0.067111f) + (px.y * 0.00583715f)))));
  let jitterPhase = ((ign - 0.5f) * jitter);
  return vec4f(dPos, dNeg, focusMask, jitterPhase);
}

fn linearBlurTapCoord(uv: vec2f, angleDeg: f32, intensity: f32, viewport: vec2f, tapT: f32) -> vec2f {
  let angleRad = (angleDeg * 0.017453f);
  let aspect = (viewport.x / viewport.y);
  let dirX = (cos(angleRad) / aspect);
  let dirY = sin(angleRad);
  let bvX = (((dirX * intensity) / viewport.x) * 2f);
  let bvY = (((dirY * intensity) / viewport.y) * 2f);
  return vec2f((uv.x + (bvX * tapT)), (uv.y + (bvY * tapT)));
}

fn linearStreakTap(uv: vec2f, anchor: vec2f, amount: f32, _aspect: f32, viewport: vec2f, along: f32, bias: f32, jitter: f32, _spiral: f32) -> vec2f {
  let c = ((along / 31f) - 0.5f);
  let tapT = ((c + (bias * abs(c))) + (jitter / 31f));
  return linearBlurTapCoord(uv, anchor.x, amount, viewport, tapT);
}

fn motionBlurDetailTapWeight(sample: vec4f, weight: f32, tintForward: vec3f, tintReversed: vec3f, field: vec4f, highlightGain: f32) -> vec4f {
  let lum = dot(sample.xyz, vec3f(0.2126, 0.7152, 0.0722));
  let boost = (weight * (1f + ((highlightGain * lum) * lum)));
  let tint = ((vec3f(1) + (tintForward * field.x)) + (tintReversed * field.y));
  return vec4f((tint.x * boost), (tint.y * boost), (tint.z * boost), boost);
}

fn motionBlurSpectrumChannel(raw: f32) -> f32 {
  let wrapped = (raw - (6f * floor((raw / 6f))));
  let c = clamp((abs((wrapped - 3f)) - 1f), 0f, 1f);
  return ((c * c) * (3f - (2f * c)));
}

fn motionBlurSpectrumTint(hue: f32) -> vec3f {
  let h6 = (hue * 6f);
  return vec3f((motionBlurSpectrumChannel(h6) - 1f), (motionBlurSpectrumChannel((h6 + 4f)) - 1f), (motionBlurSpectrumChannel((h6 + 2f)) - 1f));
}

fn motionBlurDetailResolve(colorSum: vec4f, weightSum: vec4f) -> vec4f {
  return (colorSum / max(weightSum, vec4f(9.999999747378752e-5)));
}

fn linearMotionBlurAdaptive(tex: texture_2d<f32>, samp: sampler, uv: vec2f, anchor: vec2f, center: vec2f, aspect: f32, viewport: vec2f, lens: vec4f, streak: vec4f) -> vec4f {
  // lens = (dispersion, falloff, focus, bias); streak = (highlights, jitter, spiral, amount)
  let field = motionBlurDetailField(uv, center, aspect, lens.x, lens.y, lens.z, streak.y, viewport);
  let amount = streak.w * field.z;
  let first = linearStreakTap(uv, anchor, amount, aspect, viewport, 0.0, lens.w, 0.0, streak.z);
  let last = linearStreakTap(uv, anchor, amount, aspect, viewport, 31.0, lens.w, 0.0, streak.z);
  let lengthPx = length((last - first) * viewport);
  if (lengthPx < 0.5) {
    return light_at(tex, samp, uv);
  }
  let count = i32(clamp(ceil(lengthPx) + 1.0, 4.0, 32.0));
  let stride = 31.0 / f32(count - 1);
  // The detail field's jitter is in tap units of the 32-tap comb: rescale it to this comb.
  let jitter = field.w * stride;
  let reach = linearBlurTapCoord(vec2f(0.0), anchor.x, amount, viewport, 1.0);
  var colorSum = vec4f(0.0);
  var weightSum = vec4f(0.0);
  if (lens.x == 0.0 && streak.x == 0.0) {
    // No spectral tint and no highlight boost (the defaults): one scalar weight per tap.
    let gaussStep = 2.0 / f32(count - 1);
    var gauss = 0.457833;
    var gaussRatio = exp((2.0 * gaussStep - gaussStep * gaussStep) * 0.78125);
    let gaussRatioStep = exp(gaussStep * gaussStep * -1.5625);
    for (var i = 0; i < count; i++) {
      let along = f32(i) * stride;
      let c = along / 31.0 - 0.5;
      let coord = uv + reach * (c + lens.w * abs(c) + jitter / 31.0);
      colorSum += light_at(tex, samp, coord) * gauss;
      weightSum += vec4f(gauss);
      gauss *= gaussRatio;
      gaussRatio *= gaussRatioStep;
    }
  } else {
    let gain = streak.x * 12.0;
    let gaussStep = 2.0 / f32(count - 1);
    var gauss = 0.457833;
    var gaussRatio = exp((2.0 * gaussStep - gaussStep * gaussStep) * 0.78125);
    let gaussRatioStep = exp(gaussStep * gaussStep * -1.5625);
    for (var i = 0; i < count; i++) {
      let along = f32(i) * stride;
      let c = along / 31.0 - 0.5;
      let coord = uv + reach * (c + lens.w * abs(c) + jitter / 31.0);
      let tap = light_at(tex, samp, coord);
      let f = along / 31.0;
      let weight = motionBlurDetailTapWeight(tap, gauss, motionBlurSpectrumTint(f * 0.75), motionBlurSpectrumTint((1.0 - f) * 0.75), field, gain);
      colorSum += tap * weight;
      weightSum += weight;
      gauss *= gaussRatio;
      gaussRatio *= gaussRatioStep;
    }
  }
  return motionBlurDetailResolve(colorSum, weightSum);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  var composed_0 = unpremultiplyAlpha(linearMotionBlurAdaptive(one, smooth_, uv, vec2f(angle_, 0.0), vec2f(0.5, 0.5), (frame.size.x / frame.size.y), points(), vec4f(dispersion_, falloff_, focus_, bias_), vec4f(highlights_, jitter_, 0.0, intensity_)));
  // Where it leaves a hole, the ground shows.
  return laid(clamp(linearToSrgb(composed_0.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_0.a, 0.0, 1.0));
}
