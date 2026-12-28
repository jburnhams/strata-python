// Everything modelled in sugar paste: smooth, pale and a little soft, with light getting into it.
fn coated(rest: vec3f, across: f32, own: vec3f) -> Coat {
  let roll = cloud(rest * 3.0, 2u, 3u); let g = dot(own, vec3f(0.2126, 0.7152, 0.0722));
  let grain = cloud(rest * 60.0, 2u, 7u) * (1.0 - smoothstep(0.004, 0.02, across));
  let bright = mix(vec3f(g), own, 1.3);
  return Coat(mix(bright, vec3f(0.95, 0.86, 0.78), 0.12) * (0.96 + 0.08 * roll), roll * 2.0 + grain * 0.05);
}
// How far off what is seen at a point is, or 0 where nothing is: the glass where it is in front, or else what is solid
// behind it. Both are kept as the way it faces and how far, each times how much of the point it fills.
fn how_far(at: vec2i) -> f32 {
  let s = textureLoad(three, at, 0); let g = textureLoad(four, at, 0);
  let solid = select(0.0, s.w / length(s.xyz), length(s.xyz) > 0.01);
  if (length(g.xyz) <= 0.01) { return solid; }
  let glass = g.w / length(g.xyz);
  return select(solid, glass, length(s.xyz) < 0.5 || glass < solid + 0.001); // the choice shade_fs makes
}
@fragment fn finish_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy); let c = first(at); let here = second(at).r; let far = how_far(at);
  let last = vec2i(textureDimensions(three)) - 1;
  // Light that has gone in and come out again: a wide soft blur, warm, stronger in the shade. Only what is covered and
  // about as far off as this point lends it any. (The colour's alpha says how creased, not how covered.)
  var soft = vec3f(0.0); var n = 0.0;
  for (var i = 0; far > 0.0 && i < 48; i++) {
    let r = sqrt((f32(i) + 0.5) / 48.0) * 16.0 * stroke(); let a = f32(i) * 2.39996;
    let o = clamp(at + vec2i(vec2f(cos(a), sin(a)) * r), vec2i(0), last);
    let q = how_far(o);
    if (second(o).r < 0.5 || q <= 0.0 || abs(q - far) > 0.05) { continue; }
    soft += first(o).rgb; n += 1.0;
  }
  soft /= max(n, 1.0);
  var col = mix(c.rgb, max(c.rgb, soft), 0.4);
  let l = dot(col, vec3f(0.3, 0.59, 0.11));
  col += (1.0 - smoothstep(0.0, 0.55, l)) * vec3f(0.09, 0.015, 0.05);      // no black: the dark is plum jam
  col = mix(col, vec3f(1.0, 0.965, 0.9), 0.22 * smoothstep(0.72, 1.0, l));  // and the light is cream
  return laid(col, here);
}
