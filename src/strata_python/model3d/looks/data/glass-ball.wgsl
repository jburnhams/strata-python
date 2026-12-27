// Glass ball. Shader Effects Inc., MIT, from shaders 5.2.1. Brought in by a script: this is the WGSL the package builds
// for its Spherize, with its numbers made constants and its reads of the picture passed through light_at.

/** The picture under this look, in linear light, as the package reads it: multiplied by its
 *  cover, so that empty ground moves with the thing and darkens nothing. */
fn light_at(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
  let seen = textureSampleLevel(t, s, uv, 0.0); let c = seen.rgb;
  return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)) * seen.a, seen.a);
}
/** Its sizes are in points of a picture 900 high, so a large render is the same picture, only finer. */
fn points() -> vec2f { return frame.size * 900.0 / frame.size.y; }

struct SphereBulge {
  uv: vec2f,
  coverage: f32,
  normal: vec3f,
}

fn sphereBulge(uv: vec2f, viewport: vec2f, center: vec2f, radius: f32, depth: f32) -> SphereBulge {
  let aspect = (viewport.x / viewport.y);
  let centerX = center.x;
  let centerY = (1f - center.y);
  let cuX = ((uv.x - centerX) * aspect);
  let cuY = (uv.y - centerY);
  let sphereX = ((cuX * 2f) / radius);
  let sphereY = ((cuY * 2f) / radius);
  let radiusSq = ((sphereX * sphereX) + (sphereY * sphereY));
  let sphereAlpha = (1f - smoothstep(0.98f, 1f, radiusSq));
  let z = sqrt(max(0f, (1f - radiusSq)));
  let depthFactor = (1f + (z * depth));
  let finalX = (((sphereX / depthFactor) * radius) / 2f);
  let finalY = (((sphereY / depthFactor) * radius) / 2f);
  let transformedX = ((finalX / aspect) + centerX);
  let transformedY = (finalY + centerY);
  let normal = normalize(vec3f(sphereX, sphereY, z));
  return SphereBulge(vec2f(transformedX, transformedY), sphereAlpha, normal);
}

fn catmullRomAxisPositions(uv: f32, texSize: f32) -> vec3f {
  let samplePos = (uv * texSize);
  let texPos1 = (floor((samplePos - 0.5f)) + 0.5f);
  let f = (samplePos - texPos1);
  let w1 = (1f + ((f * f) * (-2.5f + (1.5f * f))));
  let w2 = (f * (0.5f + (f * (2f - (1.5f * f)))));
  let w12 = max((w1 + w2), 1e-6f);
  let offset12 = (w2 / w12);
  return vec3f(((texPos1 - 1f) / texSize), ((texPos1 + offset12) / texSize), ((texPos1 + 2f) / texSize));
}

fn catmullRomAxisWeights(uv: f32, texSize: f32) -> vec3f {
  let samplePos = (uv * texSize);
  let texPos1 = (floor((samplePos - 0.5f)) + 0.5f);
  let f = (samplePos - texPos1);
  let w0 = (f * (-0.5f + (f * (1f - (0.5f * f)))));
  let w1 = (1f + ((f * f) * (-2.5f + (1.5f * f))));
  let w2 = (f * (0.5f + (f * (2f - (1.5f * f)))));
  let w3 = ((f * f) * (-0.5f + (0.5f * f)));
  return vec3f(w0, (w1 + w2), w3);
}

fn rimComposite(straight: vec4f, lightColor: vec3f, rim: f32, coverage: f32) -> vec4f {
  let r = (straight.x + (lightColor.x * rim));
  let g = (straight.y + (lightColor.y * rim));
  let b = (straight.z + (lightColor.z * rim));
  let a = (straight.w * coverage);
  return vec4f(r, g, b, a);
}

fn unpremultiplyAlpha(color: vec4f) -> vec4f {
  let alpha = color.w;
  let straightRGB = select(vec3f(), (color.xyz / alpha), (alpha > 1e-3f));
  return vec4f(straightRGB, alpha);
}

fn rimLight(normal: vec3f, lightPos: vec2f, intensity: f32, softness: f32) -> f32 {
  let viewDir = vec3f(0, 0, 1);
  let fresnelPower = (1f + (4f * (1f - softness)));
  let fresnel = pow((1f - max(dot(normal, viewDir), 0f)), fresnelPower);
  let lightDir2Dx = ((lightPos.x - 0.5f) * 2f);
  let lightDir2Dy = (((1f - lightPos.y) - 0.5f) * 2f);
  let normalDir = normalize(vec2f((normal.x + 1e-4f), (normal.y + 1e-4f)));
  let lightDirNorm = normalize(vec2f((lightDir2Dx + 1e-4f), (lightDir2Dy + 1e-4f)));
  let directionality = max(0f, dot(normalDir, lightDirNorm));
  let directionalBias = pow(directionality, 2f);
  return (((fresnel * directionalBias) * intensity) * 2f);
}

fn linearToSrgb(color: vec3f) -> vec3f {
  let a = ((pow(color, vec3f(0.41666)) * 1.055f) - 0.055f);
  let b = (color * 12.92f);
  let factor = (color <= vec3f(0.0031308000907301903));
  return select(a, b, factor);
}

@fragment fn step0_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let uv = on.xy / frame.size;
  let sphere_7 = sphereBulge(uv, points(), center_, radius_, depth_);
  let crUV_0 = sphere_7.uv;
  let crSize_1 = vec2f(textureDimensions(one));
  let crPosX_2 = catmullRomAxisPositions(crUV_0.x, crSize_1.x);
  let crPosY_3 = catmullRomAxisPositions(crUV_0.y, crSize_1.y);
  let crWx_4 = catmullRomAxisWeights(crUV_0.x, crSize_1.x);
  let crWy_5 = catmullRomAxisWeights(crUV_0.y, crSize_1.y);
  var crOut_6 = vec4f(0.0, 0.0, 0.0, 0.0);
  crOut_6 += light_at(one, smooth_, vec2f(crPosX_2.x, crPosY_3.x)) * (crWx_4.x * crWy_5.x);
  crOut_6 += light_at(one, smooth_, vec2f(crPosX_2.y, crPosY_3.x)) * (crWx_4.y * crWy_5.x);
  crOut_6 += light_at(one, smooth_, vec2f(crPosX_2.z, crPosY_3.x)) * (crWx_4.z * crWy_5.x);
  crOut_6 += light_at(one, smooth_, vec2f(crPosX_2.x, crPosY_3.y)) * (crWx_4.x * crWy_5.y);
  crOut_6 += light_at(one, smooth_, vec2f(crPosX_2.y, crPosY_3.y)) * (crWx_4.y * crWy_5.y);
  crOut_6 += light_at(one, smooth_, vec2f(crPosX_2.z, crPosY_3.y)) * (crWx_4.z * crWy_5.y);
  crOut_6 += light_at(one, smooth_, vec2f(crPosX_2.x, crPosY_3.z)) * (crWx_4.x * crWy_5.z);
  crOut_6 += light_at(one, smooth_, vec2f(crPosX_2.y, crPosY_3.z)) * (crWx_4.y * crWy_5.z);
  crOut_6 += light_at(one, smooth_, vec2f(crPosX_2.z, crPosY_3.z)) * (crWx_4.z * crWy_5.z);
  crOut_6 = max(crOut_6, vec4f(0.0, 0.0, 0.0, 0.0));
  var composed_8 = rimComposite(unpremultiplyAlpha(crOut_6), light_color_.rgb, rimLight(sphere_7.normal, light_position_, light_intensity_, light_softness_), sphere_7.coverage);
  // Where it leaves a hole, the ground shows.
  return laid(clamp(linearToSrgb(composed_8.rgb), vec3f(0.0), vec3f(1.0)), clamp(composed_8.a, 0.0, 1.0));
}
