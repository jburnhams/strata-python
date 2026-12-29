// Impressionist: en plein air diagonal brushwork, broken-colour temperature shimmer, and violet-cerulean vs peach-gold harmony.
fn coated(rest: vec3f, across: f32, own: vec3f) -> Coat {
  let dab = cloud(turned(rest * 7.0, vec3f(0.4, 0.5, 0.2)), 2u, 13u) - 0.5;
  let fine = 1.0 - smoothstep(0.01, 0.06, across);
  let shifted = clamp(own + vec3f(0.04, 0.01, -0.04) * dab * fine, vec3f(0.0), vec3f(1.0));
  return Coat(shifted * (0.97 + 0.06 * (dab + 0.5)), dab * 0.65);
}

@fragment fn finish_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy);
  let centre = first(at).rgb;
  let here = second(at).r;
  let scale = stroke();

  // Soft diagonal edge-preserving brushwork across covered pixels using colour distance so equal-luminance hue seams stay crisp.
  let dir = vec2f(0.88, 0.47);
  let perp = vec2f(-0.47, 0.88);
  var sum = centre * 1.4;
  var wsum = 1.4;
  var contrast = 0.0;
  for (var i = 0; i < 12; i++) {
    let a = f32(i) * 0.5235988 + 0.21;
    let ring = select(brush_reach * 0.55, brush_reach, (i & 1) == 1);
    let o = at + vec2i((dir * (cos(a) * ring * 1.35) + perp * (sin(a) * ring * 0.72)) * scale);
    let cov = second(o).r;
    if (cov < 0.05) { continue; }
    let s = first(o).rgb;
    let dl = length(s - centre);
    contrast += dl;
    let w = cov * exp(-dl * dl * 80.0);
    sum += s * w;
    wsum += w;
  }
  var col = sum / wsum;
  let calm = 1.0 - smoothstep(0.06, 0.28, contrast / 12.0);

  // Subtle broken-colour warm/cool shimmer on calm broad planes.
  let p = on.xy / max(scale, 0.2);
  let touch = cloud(vec3f(p.x * 0.08 + p.y * 0.04, p.y * 0.14 - p.x * 0.04, 1.0), 2u, 23u) - 0.5;
  col += vec3f(1.0, 0.22, -0.95) * touch * shimmer * calm;

  // Gouache highlight shoulder and en plein air split-tone harmony.
  col = col / (1.0 + col * 0.20) * 1.14;
  let g = dot(col, GREY);
  let shadow_tint = vec3f(0.34, 0.33, 0.62);
  let light_tint = vec3f(1.03, 0.88, 0.68);
  col = mix(col, col * mix(shadow_tint * 1.55, light_tint, smoothstep(0.08, 0.72, g)), 0.42);
  col = max(col, vec3f(0.055, 0.050, 0.105));
  let g2 = dot(col, GREY);
  col = g2 + (col - g2) * richness;

  // Fine matte linen-board tooth.
  let tooth = cloud(vec3f(p * 0.55, 2.0), 2u, 31u);
  col *= 0.965 + 0.07 * tooth;
  col = clamp(col, vec3f(0.0), vec3f(1.0));

  if (frame.ground.w <= 0.0) { return vec4f(col, here); }
  let bg = frame.ground.rgb * (0.965 + 0.07 * tooth);
  let uv = on.xy / frame.size;
  let off = (uv - 0.5) * vec2f(1.0, 1.12);
  let corner = smoothstep(0.46, 0.96, length(off));
  var out = mix(bg, col, here);
  out = mix(out, out * vec3f(0.88, 0.83, 0.85), corner * 0.32);
  return vec4f(clamp(out, vec3f(0.0), vec3f(1.0)), 1.0);
}
