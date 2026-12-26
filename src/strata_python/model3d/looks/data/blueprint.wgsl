// A drawing-office print: white lines on blue, with a grid.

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
  let p = on.xy / scale; let fine = step(fract(p / 16.0), vec2f(1.2 / 16.0)); let wide = step(fract(p / 80.0), vec2f(1.6 / 80.0));
  var chalk = max(max(fine.x, fine.y) * 0.10, max(wide.x, wide.y) * 0.22); var cover = frame.ground.w;
  if (here > 0.0) {
    let g = dot(c.rgb, GREY); let row = fract((p.x + p.y) / 7.0); chalk = max(chalk * 0.3, 0.45 * step(row, clamp(0.42 - g, 0.0, 0.4)));
    chalk = max(chalk, max(seam(at, max(1, i32(scale))) * 0.7, lines(on.xy, 3.4 * scale))); cover = max(cover, here);
  }
  chalk *= 0.82 + 0.3 * cloud(vec3f(p / 2.5, 1.0), 2u, 5u);
  return laid(mix(sheet_of(sheet, here) * (0.94 + 0.12 * cloud(vec3f(p / 120.0, 2.0), 3u, 9u)), vec3f(0.93, 0.97, 1.0), clamp(chalk, 0.0, 1.0)), cover);
}
