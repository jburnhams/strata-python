// Watercolour wash: soft wandering pigment washes on cold-press paper, subtle pooling rims, and wet-indigo shadows.
fn coated(rest: vec3f, across: f32, own: vec3f) -> Coat {
  let mottle = cloud(rest * 4.5, 2u, 19u);
  let fine = 1.0 - smoothstep(0.01, 0.06, across);
  return Coat(own * (0.94 + 0.12 * mottle * fine), mottle * 0.2);
}

@fragment fn finish_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy);
  let here = second(at).r;
  let scale = stroke();
  let p = on.xy / max(scale, 0.2);

  // Subtle organic wash drift inside the silhouette while keeping cutouts clean.
  let drift = (vec2f(cloud(vec3f(p * 0.045, 1.0), 2u, 7u), cloud(vec3f(p * 0.045, 5.0), 2u, 13u)) - 0.5) * wander * scale;
  let drifted = vec2i(on.xy + drift);
  let base = select(at, drifted, second(drifted).r > 0.25);

  // Two-ring coverage-weighted wash so shapes survive without harsh edges.
  let centre = first(base).rgb;
  var near = vec3f(0.0);
  var near_w = 0.0;
  var wide = vec3f(0.0);
  var wide_w = 0.0;
  for (var i = 0; i < 8; i++) {
    let a = f32(i) * 0.785398 + 0.2;
    let way = vec2f(cos(a), sin(a));
    let nq = base + vec2i(way * 1.5 * scale);
    let wq = base + vec2i(way * 3.6 * scale);
    let nw = second(nq).r;
    let ww = second(wq).r;
    near += first(nq).rgb * nw;
    near_w += nw;
    wide += first(wq).rgb * ww;
    wide_w += ww;
  }
  near = select(centre, near / near_w, near_w > 1e-4);
  wide = select(centre, wide / wide_w, wide_w > 1e-4);
  let edge = abs(dot(near - centre, GREY)) + abs(dot(wide - centre, GREY)) * 0.5 + first(base).a * 0.14;
  var col = mix(mix(centre, near, 0.65), wide, 0.32 * (1.0 - smoothstep(0.015, 0.07, edge)));

  // Soft pigment pooling rim where washes meet.
  let edge_rim = smoothstep(0.03, 0.18, edge);
  col *= 1.0 - edge_rim * rim_strength;

  // Lift highlights toward cold-press paper, keep darks wet-indigo.
  var g = dot(col, GREY);
  col = g + (col - g) * 0.98;
  col = mix(col, paper, smoothstep(0.78, 1.0, g) * 0.45);
  col = mix(ink, paper, clamp(col, vec3f(0.0), vec3f(1.0)));

  // Cold-press paper fibre and pigment granulation settling into darker washes.
  g = dot(col, GREY);
  let fibre = cloud(vec3f(p * 0.85, 2.0), 2u, 29u) * 0.55 + cloud(vec3f(p.x * 3.2, p.y * 1.4, 3.0), 2u, 37u) * 0.45;
  let granules = cloud(vec3f(p * 0.22, 4.0), 2u, 43u);
  col *= 1.0 - (fibre - 0.5) * 0.09 - (granules - 0.5) * 0.17 * (1.0 - g);
  col = clamp(col, vec3f(0.0), vec3f(1.0));

  if (frame.ground.w <= 0.0) { return vec4f(col, here); }
  let bg = frame.ground.rgb * (1.0 - (fibre - 0.5) * 0.07);
  return vec4f(clamp(mix(bg, col, here), vec3f(0.0), vec3f(1.0)), 1.0);
}
