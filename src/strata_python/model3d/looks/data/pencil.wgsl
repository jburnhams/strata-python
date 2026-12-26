// Soft pencil on cartridge paper, hatched along the form.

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
  let p = on.xy / scale; let tooth = cloud(vec3f(p / 1.8, 2.0), 2u, 21u); let sheet = sheet_of(paper, here) * (0.97 + 0.06 * tooth);
  let shake = (cloud(vec3f(p / 26.0, 1.0), 2u, 5u) - 0.5) * 7.0; var lead = 0.0;
  if (here > 0.0) {
    let s = textureLoad(three, at, 0) / max(textureLoad(three, at, 0).w, 1e-6); let g = dot(c.rgb, GREY);
    let bend = shake + s.x * 6.0;
    for (var i = 0; i < 3; i++) {
      let a = array<f32, 3>(0.75, 0.35, 2.2)[i]; let need = array<f32, 3>(0.78, 0.5, 0.3)[i];
      let row = dot(p, vec2f(cos(a), sin(a))) + bend; let stroke_ = abs(fract(row / hatch) - 0.5) * 2.0;
      let press = clamp((need - g) * 2.6, 0.0, 1.0) * (0.7 + 0.6 * cloud(vec3f(floor(row / hatch), dot(p, vec2f(-sin(a), cos(a))) / 50.0, f32(i)), 2u, 60u));
      lead = max(lead, smoothstep(1.0 - press, 1.25 - press * 0.7, stroke_) * press);
    }
    lead = max(lead, max(seam(at, max(1, i32(scale))) * 0.8, lines(on.xy + vec2f(shake, -shake) * 0.25 * scale, 3.0 * scale)));
  }
  lead *= smoothstep(0.2, 0.62, tooth + lead * 0.35);
  let tint = mix(vec3f(dot(c.rgb, GREY)), c.rgb, 1.2);
  return laid(mix(sheet * mix(vec3f(1.0), mix(vec3f(1.0), tint, 0.45), here), graphite, lead * 0.85), max(here, frame.ground.w));
}
