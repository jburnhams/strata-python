// Thin washes on rough paper, darker where they dried at the edges.

fn coated(rest: vec3f, across: f32, own: vec3f) -> Coat { return Coat(own, 0.0); }
/** 1 on the outline, fading over `width` points inside it. */
fn outline(on: vec2f, width: f32) -> f32 {
  var near = width + 1.0;
  for (var i = 0; i < 16; i++) { let a = f32(i) * 0.3927; for (var r = 1.0; r <= ceil(width); r += 1.0) {
    if (second(vec2i(floor(on + vec2f(cos(a), sin(a)) * r))).r < 0.5) { near = min(near, r); break; } } }
  return clamp(1.0 - (near - 0.5) / width, 0.0, 1.0);
}
/** The lines where parts cross, spread to `width` points. */
fn crossing(at: vec2i, width: i32) -> f32 {
  var most = 0.0;
  for (var y = -width; y <= width; y++) { for (var x = -width; x <= width; x++) { if (x * x + y * y <= width * width) { most = max(most, first(at + vec2i(x, y)).a); } } }
  return most;
}
/** Where one colour meets another on the thing itself: an eye, a button, a stripe. */
fn seam(at: vec2i, r: i32) -> f32 {
  let x = distance(first(at + vec2i(r, 0)).rgb, first(at - vec2i(r, 0)).rgb); let y = distance(first(at + vec2i(0, r)).rgb, first(at - vec2i(0, r)).rgb);
  return smoothstep(0.22, 0.5, max(x, y));
}
fn lines(on: vec2f, width: f32) -> f32 { return max(outline(on, width), smoothstep(0.15, 0.6, crossing(vec2i(on), i32(width * 0.4)))) ; }
@fragment fn finish_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy); let c = first(at); let here = second(at).r; let scale = stroke();
  let p = on.xy / scale; let shake = (vec2f(cloud(vec3f(p / 38.0, 1.0), 3u, 5u), cloud(vec3f(p / 38.0, 7.0), 3u, 9u)) - 0.5) * 22.0 * scale;
  let q = vec2i(on.xy + shake); let wet = second(q).r; var sum = vec4f(0.0); let r = max(1, i32(3.0 * scale));
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) { let o = q + vec2i(x, y) * r; sum += vec4f(first(o).rgb, 1.0) * second(o).r; } }
  let grain_ = cloud(vec3f(p / 3.2, 2.0), 3u, 21u); let sheet = sheet_of(paper, step(0.5, wet)) * (0.965 + 0.07 * grain_);
  if (wet < 0.5) { return laid(sheet, frame.ground.w); }
  var wash = sum.rgb / max(sum.a, 1e-4); let g = dot(wash, GREY); wash = clamp(g + (wash - g) * 1.35, vec3f(0.0), vec3f(1.0));
  let levels = floor(g * 4.0 + cloud(vec3f(p / 60.0, 4.0), 3u, 33u)) / 4.0; wash = mix(wash, wash * (0.72 + 0.5 * levels), 0.7);
  let pools = cloud(vec3f(p / 90.0, 3.0), 3u, 41u); let thick = 0.62 + 0.5 * pools + (0.5 - grain_) * 0.7;
  let edge = outline(on.xy + shake, 4.5 * scale); let dark = max(edge * 0.75, crossing(q, 1) * 0.6);
  let ink = pow(max(wash, vec3f(0.03)), vec3f(thick * (0.8 + dark * 1.6))); // pigment takes light out of the paper
  return laid(sheet * ink, 1.0);
}
