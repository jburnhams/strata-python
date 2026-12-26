// The thing as it is, in soft daylight. Looks that change a finished picture start from this one.

fn coated(rest: vec3f, across: f32, own: vec3f) -> Coat { return Coat(own, 0.0); }
@fragment fn finish_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy); let c = first(at); let here = second(at).r; let scale = stroke();
  return laid(c.rgb, here);
}
