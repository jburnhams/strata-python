// Luminous: low golden sunlight, cool twilight bounce, soft highlight spill, indigo shadows, and a faint canvas weave.
fn coated(rest: vec3f, across: f32, own: vec3f) -> Coat {
  let g = dot(own, GREY);
  let tooth = cloud(rest * 14.0, 2u, 5u) * (1.0 - smoothstep(0.004, 0.02, across));
  let rich = clamp(mix(vec3f(g), own, 1.08), vec3f(0.0), vec3f(1.0));
  return Coat(rich * (0.98 + 0.04 * tooth), tooth * 0.25);
}

@fragment fn finish_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy);
  let centre = first(at).rgb;
  let here = second(at).r;
  let scale = stroke();

  // Edge-aware 8-tap smoothing over covered pixels so gradients stay velvety while silhouettes stay crisp.
  var ring = vec3f(0.0);
  var wsum = 0.0;
  for (var i = 0; i < 8; i++) {
    let a = f32(i) * 0.785398 + 0.39;
    let o = at + vec2i(vec2f(cos(a), sin(a)) * 1.8 * scale);
    let w = second(o).r;
    ring += first(o).rgb * w;
    wsum += w;
  }
  let calm = select(centre, ring / wsum, wsum > 1e-4);
  let edge = abs(dot(calm - centre, GREY));
  var col = mix(centre, calm, 0.55 * (1.0 - smoothstep(0.02, 0.09, edge)));

  // Soft golden halo spilling from bright sunlit surfaces.
  var halo = vec3f(0.0);
  for (var i = 0; i < 24; i++) {
    let r = sqrt((f32(i) + 0.5) / 24.0) * bloom_reach * scale;
    let a = f32(i) * 2.39996;
    let o = at + vec2i(vec2f(cos(a), sin(a)) * r);
    let s = first(o).rgb;
    let bright = max(dot(s, GREY) - 0.58, 0.0);
    halo += s * bright * second(o).r;
  }
  halo = halo / 24.0 * bloom_strength;
  let sun_tint = mix(vec3f(1.0, 0.95, 0.86), vec3f(1.0, 0.74, 0.44), warmth);
  col += halo * sun_tint;

  // Filmic highlight rolloff, cool indigo shadows, golden sunlit lights.
  col = col / (1.0 + col * 0.22) * 1.16;
  let g = dot(col, GREY);
  let shade = vec3f(0.28, 0.34, 0.56);
  let lit = mix(vec3f(1.0, 0.99, 0.97), vec3f(1.0, 0.80, 0.56), warmth);
  col = mix(col, col * mix(shade * 1.55, lit, smoothstep(0.05, 0.72, g)), 0.36 + warmth * 0.14);
  col = max(col, vec3f(0.032, 0.036, 0.085));
  let g2 = dot(col, GREY);
  col = g2 + (col - g2) * (1.08 + warmth * 0.14);

  // Faint canvas weave.
  let p = on.xy / max(scale, 0.2);
  let canvas_weave = (sin(p.x * 1.9) * sin(p.y * 1.9)) * 0.5 + 0.5;
  let grain_ = cloud(vec3f(p * 0.35, 1.0), 2u, 11u);
  col *= (1.0 - weave) + weave * canvas_weave + 0.025 * (grain_ - 0.5);
  col = clamp(col, vec3f(0.0), vec3f(1.0));

  if (frame.ground.w <= 0.0) { return vec4f(col, here); }
  // When on a ground, bathe the backdrop softly with low-sun warmth and the model's highlight spill.
  let uv = on.xy / frame.size;
  let sun_dist = length(uv - vec2f(0.16, 0.20));
  let sky_glow = exp(-sun_dist * 2.2) * 0.35 * warmth;
  var bg = frame.ground.rgb + sun_tint * (sky_glow + halo * 0.9);
  bg *= (1.0 - weave * 0.8) + weave * 0.8 * canvas_weave;
  let off = (uv - 0.5) * vec2f(1.0, 1.12);
  let corner = smoothstep(0.42, 0.95, length(off));
  var out = mix(bg, col, here);
  out = mix(out, out * vec3f(0.82, 0.76, 0.78), corner * 0.42);
  return vec4f(clamp(out, vec3f(0.0), vec3f(1.0)), 1.0);
}
