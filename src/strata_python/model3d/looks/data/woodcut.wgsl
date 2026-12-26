// One block cut by hand and printed in black: lines that follow the form and thicken into shadow.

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
  let p = on.xy / scale; let sheet = sheet_of(paper, here) * (0.96 + 0.08 * cloud(vec3f(p.x / 3.0, p.y / 40.0, 2.0), 3u, 21u)); var black = 0.0;
  if (here > 0.0) {
    let raw = textureLoad(three, at, 0); let n = normalize(raw.xyz + vec3f(0.0, 0.0, 1e-5)); let g = pow(dot(c.rgb, GREY), 0.85);
    let row = p.y + n.y * 26.0 + n.x * 9.0 + (cloud(vec3f(p / 34.0, 1.0), 2u, 5u) - 0.5) * 8.0;
    let wedge = abs(fract(row / gouge) - 0.5) * 2.0; let cut = clamp(g * 1.35 - 0.08, 0.0, 1.0);
    black = smoothstep(cut - 0.09 / scale, cut + 0.09 / scale, wedge); black = max(black, lines(on.xy, 4.0 * scale));
  }
  black *= smoothstep(0.12, 0.3, cloud(vec3f(p / 4.0, 6.0), 3u, 71u)); // where the ink missed the paper
  let tint = mix(vec3f(1.0), clamp(c.rgb * 1.25 + 0.12, vec3f(0.0), vec3f(1.0)), here * colouring);
  return laid(mix(sheet * tint, press_ink, black), max(here, frame.ground.w));
}
