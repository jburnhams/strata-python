// Puts a scene's points where its bones have them, before any look draws: so every look can draw a thing that moves, and
// none of them knows it does. Both programs run this one file. The numbers are strata-python's `looks.scene` STRIDE and HELD.

const STRIDE = 14u; // floats a point that is drawn: where, facing, then what a move does not change
const HELD = 12u; // words a point: where it is held, facing, its four bones in two, how hard each pulls
@group(0) @binding(0) var<storage, read> held: array<u32>;
@group(0) @binding(1) var<storage, read> bones: array<vec4f>; // three rows a bone
@group(0) @binding(2) var<storage, read_write> points: array<f32>;

fn word(at: u32) -> f32 { return bitcast<f32>(held[at]); }

@compute @workgroup_size(64) fn move_points(@builtin(global_invocation_id) id: vec3u) {
  let from_ = id.x * HELD; let to = id.x * STRIDE;
  if (from_ >= arrayLength(&held)) { return; }
  var rows = array<vec4f, 3>();
  for (var i = 0u; i < 4u; i++) {
    let bone = ((held[from_ + 6u + i / 2u] >> (16u * (i % 2u))) & 0xffffu) * 3u; let pull = word(from_ + 8u + i);
    for (var r = 0u; r < 3u; r++) { rows[r] += bones[bone + r] * pull; }
  }
  let at = vec4f(word(from_), word(from_ + 1u), word(from_ + 2u), 1.0);
  let faces = vec3f(word(from_ + 3u), word(from_ + 4u), word(from_ + 5u));
  // A direction square to a surface stays so under these rows, however the bone stretches or mirrors it.
  let x = rows[0].xyz; let y = rows[1].xyz; let z = rows[2].xyz;
  let way = vec3f(dot(cross(y, z), faces), dot(cross(z, x), faces), dot(cross(x, y), faces));
  let long = length(way);
  for (var r = 0u; r < 3u; r++) {
    points[to + r] = dot(rows[r], at);
    points[to + 3u + r] = select(faces[r], way[r] / long, long > 0.0);
  }
}
