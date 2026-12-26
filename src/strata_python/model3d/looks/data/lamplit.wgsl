// The lamplit look: any model as a hand-painted thing in a dark wooden room.

/** Broad dabs with ragged edges, and dry streaks across them. */
fn coated(rest: vec3f, across: f32, own: vec3f) -> Coat {
  let broad = turned(rest * dab_size, dab_turn); let b = broad * 1.2;
  let p = (vec3f(cloud(b, 2u, 1u), cloud(b + 17.0, 2u, 11u), cloud(b + 31.0, 2u, 23u)) * 1.2 + broad) * 2.2;
  let cell = vec3i(floor(p)); let f = fract(p); var near = 9.0; var tone = 0.5;
  for (var i = 0; i < 27; i++) {
    let o = vec3i(i % 3, (i / 3) % 3, i / 9) - 1; let d = distance(vec3f(o) + any3(cell + o, 5u), f);
    if (d < near) { near = d; tone = dot(any3(cell + o, 7u), vec3f(0.2126, 0.7152, 0.0722)); }
  }
  let dry = clamp((cloud(turned(rest * streak_size, streak_turn), 3u, 41u) - 0.33) / 0.34, 0.0, 1.0);
  // Streaks finer than a pixel are left out, or they would crawl as the model turns.
  let fine = 1.0 - smoothstep(0.4, 1.2, across * streak_size.x);
  let marks = mix(dab_tones.x, dab_tones.y, tone) * mix(0.99, mix(streak_tones.x, streak_tones.y, dry), fine);
  return Coat(own * marks, near);
}

@fragment fn paint_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy); let here = second(at).r; let scale = stroke();
  if (here <= 0.0) { return laid(vec3f(0.0), 0.0); }
  // Each point takes the average of the calmest of eight slices round it (Kuwahara's filter): flat dabs, crisp edges.
  let reach = clamp(i32(brush * scale + 0.5), 2, 16); var sums: array<vec4f, 8>; var greys: array<vec2f, 8>; var lines = 0.0;
  for (var y = -reach; y <= reach; y++) { for (var x = -reach; x <= reach; x++) {
    let far = length(vec2f(f32(x), f32(y))); if (far > f32(reach)) { continue; }
    let q = at + vec2i(x, y); let c = first(q); let w = second(q).r * exp(-far * far / f32(reach * reach)); let g = dot(c.rgb, GREY);
    if (far < 1.5) { lines += c.a * select(select(0.06, 0.115, far < 1.2), 0.3, far < 0.5); }
    var slice = 0.0; if (far > 0.0) { slice = atan2(f32(y), f32(x)) / 0.785398; }
    for (var k = 0; k < 8; k++) {
      var off = abs(slice - f32(k)); off = min(off, abs(off - 8.0));
      if (off * 0.785398 < 0.4488 || far < 1.0) { sums[k] += vec4f(c.rgb, 1.0) * w; greys[k] += vec2f(g, g * g) * w; }
    }
  } }
  var colour = first(at).rgb; var calmest = 1e9;
  for (var k = 0; k < 8; k++) {
    let w = max(sums[k].a, 1e-4); let m = greys[k].x / w; let spread = greys[k].y / w - m * m;
    if (spread < calmest) { calmest = spread; colour = sums[k].rgb / w; }
  }
  // Where the model at rest is on the picture. The lamp's light falls off from its top left to its bottom right.
  var low = vec2f(1e9); var high = vec2f(-1e9);
  for (var i = 0u; i < 8u; i++) {
    let corner = select(frame.low.xyz, frame.high.xyz, ((vec3u(i) >> vec3u(0u, 1u, 2u)) & vec3u(1u)) == vec3u(1u));
    let p = frame.lens * frame.view * vec4f(corner, 1.0); let q = (vec2f(p.x, -p.y) / p.w * 0.5 + 0.5) * frame.size;
    low = min(low, q); high = max(high, q);
  }
  let across = clamp((on.xy - low) / (high - low), vec2f(0.0), vec2f(1.0));
  colour = clamp(colour * (lamp_fall.x - lamp_fall.y * 0.5 * (across.x + across.y)), vec3f(0.0), vec3f(1.0));
  colour += (colour * colour * (3.0 - 2.0 * colour) - colour) * contrast;
  // Towards the room's own paints: greys to umber, whites to cream. Blues are left, for the moon.
  let g = dot(colour, GREY);
  let room = select(mix(ochre, cream, clamp((g - 0.45) / 0.5, 0.0, 1.0)), mix(umber, ochre, g / 0.45), g < 0.45);
  let share = toning * (1.0 - clamp((colour.b - colour.r) * 3.0, 0.0, 1.0));
  colour = clamp(mix(g + (colour - g) * richness, room, share), vec3f(0.0), vec3f(1.0));
  // How far in from the outline this is, and which way the outline faces there.
  let line = max(1.2, line_width * scale); let most = ceil(line + 8.0 * scale + 1.0); var inside = most; var out = vec2f(0.0);
  for (var i = 0; i < 24; i++) {
    let a = f32(i) * 0.261799; let way = vec2f(cos(a), sin(a));
    for (var r = 1.0; r <= most; r += 1.0) {
      if (second(vec2i(floor(on.xy + way * r))).r < 0.5) {
        inside = min(inside, r - 0.5); out += way * (most + 1.0 - r) * (most + 1.0 - r); break;
      }
    }
  }
  var edge = 0.0; if (inside < most) { edge = clamp(1.0 - (inside - 0.5) / line, 0.0, 1.0); }
  if (inside > line) { edge = max(edge, clamp(lines * 1.3, 0.0, 1.0)); }
  let cold = clamp((colour.b - colour.r) * 3.0, 0.0, 1.0); // a line over moonlight stays light
  colour = mix(colour, ink, edge * ink_strength * (1.0 - 0.55 * cold));
  // A brushed line of moonlight just inside the outline, wherever it faces right.
  if (inside < most) {
    let way = normalize(out + vec2f(1e-5, 0.0)); let right = clamp((0.95 * way.x + 0.25 * way.y - 0.35) / 0.4, 0.0, 1.0);
    let q = (on.xy - low) / scale; let mark = grain(vec3f(q.x / 9.0, q.y / 21.0, 0.5), 3u) * 2.6;
    let width = rim_width * scale * max(1.0 + 0.35 * mark, 0.4);
    let lit = rim_strength * right * clamp(1.0 - abs(inside - (line + rim_width * scale)) / width, 0.0, 1.0);
    colour = mix(colour, colour * 0.35 + rim * 0.72, lit);
  }
  return laid(colour, here);
}
