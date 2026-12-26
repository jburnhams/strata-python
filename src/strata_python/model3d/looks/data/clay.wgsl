// Everything modelled in plasticine: matt, thumbed and a little uneven.

fn coated(rest: vec3f, across: f32, own: vec3f) -> Coat {
  let thumbs = cloud(rest * 5.0, 2u, 3u); let bend = vec3f(thumbs, cloud(rest * 4.0 + 9.0, 2u, 13u), 0.0) * 2.0;
  let whorl = sin(length(fract(rest * 2.2 + bend) - 0.5) * 95.0) * smoothstep(0.52, 0.62, cloud(rest * 3.0, 2u, 29u));
  let g = dot(own, vec3f(0.2126, 0.7152, 0.0722));
  return Coat(mix(vec3f(g), own, 0.9) * (0.92 + 0.16 * thumbs) + 0.012, thumbs * 5.0 + whorl * 0.09 * (1.0 - smoothstep(0.004, 0.012, across)));
}
@fragment fn finish_fs(@builtin(position) on: vec4f) -> @location(0) vec4f {
  let at = vec2i(on.xy); let c = first(at); let here = second(at).r; let scale = stroke();
  return laid(c.rgb, here);
}
