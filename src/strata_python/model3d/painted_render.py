# pyright: basic, reportMissingImports=false, reportAttributeAccessIssue=false
"""What `painted` paints from: a model under a warm lamp and a cold moon, its colours laid on in dabs, with a picture of
which way each surface faces and one of how far off it is. Run by a Python that has `bpy`, never imported by the app:

    python painted_render.py JOB.json

The job names the model, a copy of it without its moves if it has any ("rest"), the folder to write to, the picture's
size, the view (as `realistic`'s) and the shots: a list of {"action": name or null, "at": seconds}. All shots share one camera, which takes in those and the shots in "fit" too.
With "bones" it also draws which bone each point follows, as a number out of 255, and lists the bones in bones.json."""

import json
import math
import sys

# bpy brings the other two, so it goes first.
# isort: off
import bpy  # ty: ignore[import-not-found]
import bmesh  # ty: ignore[import-not-found]
from mathutils import Vector  # ty: ignore[import-not-found]
# isort: on

with open(sys.argv[1], encoding="utf-8") as f:
    job = json.load(f)
fx, fy, fz = job["forward"]
fov = math.radians(job["fov"])


def read(model):
    """Reads the model into an empty scene, and says how each thing and each bone in it stands."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=model, disable_bone_shape=True)  # else a rig comes with a ball to draw
    stands = {o.name: o.matrix_basis.copy() for o in bpy.context.scene.objects}
    rigs = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    return stands, {o.name: [b.matrix_basis.copy() for b in o.pose.bones] for o in rigs}


# The importer leaves a model with moves in the first of them, so how it stands at rest is read from a copy without any.
resting_copy = read(job["rest"]) if job["rest"] else None
as_read = read(job["model"])
standing, bent = resting_copy or as_read
scene = bpy.context.scene
meshes = [o for o in scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("the model has nothing to draw")
moves = {}  # the importer leaves each action on a muted track of the object it moves, under the action's own name
for o in scene.objects:
    if o.animation_data:
        for track in o.animation_data.nla_tracks:
            for strip in track.strips:
                moves.setdefault(track.name, []).append((o, strip.action, getattr(strip, "action_slot", None)))
at_rest = {o: standing.get(o.name, o.matrix_basis).copy() for o in scene.objects}
bones = {o: bent.get(o.name, as_read[1][o.name]) for o in scene.objects if o.type == "ARMATURE"}


def show(shot):
    """Puts the model in one shot's pose, from rest: an action says nothing about the parts it does not move."""
    if shot["action"] is not None and shot["action"] not in moves:
        raise SystemExit(f"the model has no move called {shot['action']!r}; it has {sorted(moves)}")
    for o in at_rest:
        if o.animation_data:
            o.animation_data.action = None
            for track in o.animation_data.nla_tracks:
                track.mute = True
        o.matrix_basis = at_rest[o]
        for bone, rest in zip(o.pose.bones if o in bones else [], bones.get(o, []), strict=True):
            bone.matrix_basis = rest
    for o, action, slot in moves.get(shot["action"], []):
        o.animation_data.action = action
        if slot is not None:
            o.animation_data.action_slot = slot
    frame = shot["at"] * scene.render.fps / scene.render.fps_base
    scene.frame_set(math.floor(frame), subframe=frame % 1)
    bpy.context.view_layer.update()


def points():
    """Where the parts are drawn, so a rigged model is measured in the pose its joints give it."""
    posed = bpy.context.evaluated_depsgraph_get()
    return [o.matrix_world @ v.co for o in (m.evaluated_get(posed) for m in meshes) for v in o.data.vertices]


show({"action": None, "at": 0})
resting = points()
low, high = (Vector(tuple(pick(p[i] for p in resting) for i in range(3))) for pick in (min, max))
size = max((p - (low + high) / 2).length for p in resting) or 1.0  # how big the thing is, for brushes and bevels
for shot in [*job["shots"], *job["fit"]]:
    if shot["action"] is not None:
        show(shot)
        moved = points()
        low = Vector(tuple(min(low[i], *(p[i] for p in moved)) for i in range(3)))
        high = Vector(tuple(max(high[i], *(p[i] for p in moved)) for i in range(3)))
        resting += moved
middle = (low + high) / 2
radius = max((p - middle).length for p in resting) or 1.0
show({"action": None, "at": 0})

for o in meshes:
    if o.data.users > 1:  # two things made of one mesh: each needs brush marks of its own
        o.data = o.data.copy()
    mesh = o.data
    # glTF gives each facet corners of its own: join them, or there is nothing to smooth across.
    whole = bmesh.new()
    whole.from_mesh(mesh)
    reach = max((abs(c) for v in mesh.vertices for c in v.co), default=0)
    bmesh.ops.remove_doubles(whole, verts=whole.verts, dist=reach * 1e-5)
    whole.to_mesh(mesh)
    whole.free()
    # Brushwork is looked up by where the paint is on the thing at rest, so it moves with a limb and does not swim.
    paint = o.data.attributes.new("rest", "FLOAT_VECTOR", "POINT")
    paint.data.foreach_set("vector", [c / size for v in o.data.vertices for c in o.matrix_world @ v.co])
    # A game model's facets are its budget, not its shape: smooth all but the real corners.
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(50))
    o.select_set(False)

if job["bones"]:
    names = [b.name for o in bones for b in o.pose.bones]
    if len(names) > 255:
        raise SystemExit(f"the model has {len(names)} bones, and a picture of them has room for 255")
    with open(f"{job['folder']}/bones.json", "w", encoding="utf-8") as f:
        json.dump(names, f)
    number = {name: n + 1 for n, name in enumerate(names)}
    for o in meshes:
        groups = {g.index: number[g.name] for g in o.vertex_groups if g.name in number}
        follows = []
        for v in o.data.vertices:
            pull = max(((g.weight, groups[g.group]) for g in v.groups if g.group in groups), default=(0, 0))
            follows.append(pull[1])
        # A number for each face: one shaded across a face would pass through other bones' numbers on the way.
        each = [sorted(follows[i] for i in face.vertices)[len(face.vertices) // 2] / 255 for face in o.data.polygons]
        o.data.attributes.new("bone", "FLOAT", "FACE").data.foreach_set("value", each)


def node(tree, kind, inputs, **settings):
    """A node with its inputs set: from a socket, or to a value."""
    n = tree.nodes.new(kind)
    for name, value in settings.items():
        setattr(n, name, value)
    for name, value in inputs.items():
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, n.inputs[name])
        else:
            n.inputs[name].default_value = value
    return n


def dabs(tree, at):
    """How much lighter or darker each brush mark is: broad dabs with ragged edges, and dry streaks across them."""
    broad = node(tree, "ShaderNodeMapping", {"Vector": at, "Rotation": (0.5, 0.7, 0.4), "Scale": (9, 9, 3)})
    ragged = node(tree, "ShaderNodeTexNoise", {"Vector": broad.outputs[0], "Scale": 1.2, "Detail": 2})
    pushed = node(
        tree,
        "ShaderNodeVectorMath",
        {0: ragged.outputs["Color"], 1: (1.2, 1.2, 1.2), 2: broad.outputs[0]},
        operation="MULTIPLY_ADD",
    )
    dab = node(tree, "ShaderNodeTexVoronoi", {"Vector": pushed.outputs[0], "Scale": 2.2})
    tone = node(tree, "ShaderNodeMapRange", {"Value": dab.outputs["Color"], "To Min": 0.62, "To Max": 1.28})
    fine = node(tree, "ShaderNodeMapping", {"Vector": at, "Rotation": (0.3, 0.2, 0.1), "Scale": (55, 55, 7)})
    streak = node(tree, "ShaderNodeTexNoise", {"Vector": fine.outputs[0], "Scale": 1, "Detail": 3})
    limits = {"From Min": 0.33, "From Max": 0.67, "To Min": 0.68, "To Max": 1.3}
    dry = node(tree, "ShaderNodeMapRange", {"Value": streak.outputs[0], **limits})
    both = node(tree, "ShaderNodeMath", {0: tone.outputs[0], 1: dry.outputs[0]}, operation="MULTIPLY")
    return dab, both


for material in bpy.data.materials:
    tree = material.node_tree
    if tree is None:
        continue
    for shader in [n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"]:
        rest = node(tree, "ShaderNodeAttribute", {}, attribute_name="rest")
        dab, marks = dabs(tree, rest.outputs["Vector"])
        # Painters darken the corners by hand, well past what the light does.
        corners = node(tree, "ShaderNodeAmbientOcclusion", {"Distance": size * 0.35}, samples=4)
        dark = node(tree, "ShaderNodeMapRange", {"Value": corners.outputs["AO"], "From Min": 0.35, "To Min": 0.38})
        value = node(tree, "ShaderNodeMath", {0: marks.outputs[0], 1: dark.outputs[0]}, operation="MULTIPLY")
        base = shader.inputs["Base Color"]
        colour = base.links[0].from_socket if base.is_linked else tuple(base.default_value)
        painted = node(tree, "ShaderNodeHueSaturation", {"Color": colour, "Value": value.outputs[0]})
        tree.links.new(painted.outputs[0], base)
        if not shader.inputs["Normal"].is_linked:
            edge = node(tree, "ShaderNodeBevel", {"Radius": size * 0.02})
            ridges = {"Strength": 0.35, "Distance": size * 0.012, "Height": dab.outputs["Distance"]}
            bump = node(tree, "ShaderNodeBump", {**ridges, "Normal": edge.outputs[0]})
            tree.links.new(bump.outputs[0], shader.inputs["Normal"])
        metal = shader.inputs["Metallic"]
        if not metal.is_linked and metal.default_value < 0.5:  # some packs give everything a little: skin is not metal
            metal.default_value = 0
        rough = shader.inputs["Roughness"]
        if rough.is_linked or rough.default_value < 0.45:  # paint has no mirrors in it
            for link in list(rough.links):
                tree.links.remove(link)
            rough.default_value = 0.45

# The importer turns Y up into Z up.
forward = Vector((fx, -fz, fy)).normalized()
right = forward.cross(Vector((0, 0, 1))).normalized()
above = right.cross(forward)
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.data.angle = fov
away = job["margin"] * radius / math.sin(fov / 2)
camera.location = middle - forward * away
camera.rotation_euler = forward.to_track_quat("-Z", "Y").to_euler()
camera.data.clip_start = radius / 100
camera.data.clip_end = radius * 100
scene.collection.objects.link(camera)
scene.camera = camera


def sun(where, energy, colour, soft):
    """A light from `where`: right, up and towards the viewer, so the lamp hangs in the same place in every view."""
    light = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    light.data.energy, light.data.color, light.data.angle = energy, colour, math.radians(soft)
    toward = right * where[0] + above * where[1] - forward * where[2]
    light.rotation_euler = (-toward).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(light)


sun((-0.8, 0.8, 0.55), 4.3, (1.0, 0.72, 0.42), 18)  # the lamp
sun((0.95, 0.25, -0.75), 3.0, (0.30, 0.55, 1.0), 12)  # the moon, from behind
world = bpy.data.worlds.new("world")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.40, 0.33, 0.36, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.24


def plain(name, build):
    """A material that shows one number for each point, unlit."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    glow = node(tree, "ShaderNodeEmission", {"Color": build(tree)})
    node(tree, "ShaderNodeOutputMaterial", {"Surface": glow.outputs[0]})
    return material


def facing(tree):
    normal = node(tree, "ShaderNodeNewGeometry", {}).outputs["Normal"]
    turned = node(
        tree, "ShaderNodeVectorTransform", {0: normal}, vector_type="NORMAL", convert_from="WORLD", convert_to="CAMERA"
    )
    half = (0.5, 0.5, 0.5)
    return node(
        tree, "ShaderNodeVectorMath", {0: turned.outputs[0], 1: half, 2: half}, operation="MULTIPLY_ADD"
    ).outputs[0]


def distance(tree):
    z = node(tree, "ShaderNodeCameraData", {}).outputs["View Z Depth"]
    return node(tree, "ShaderNodeMapRange", {"Value": z, "From Min": away - radius, "From Max": away + radius}).outputs[
        0
    ]


def bone(tree):
    return node(tree, "ShaderNodeAttribute", {}, attribute_name="bone").outputs["Fac"]


passes = {"light": None, "facing": plain("facing", facing), "distance": plain("distance", distance)}
if job["bones"]:
    passes["bone"] = plain("bone", bone)
render = scene.render
render.engine = "CYCLES"
scene.cycles.device = "CPU"  # as in blender_render.py
scene.cycles.max_bounces = 4
render.film_transparent = True
render.resolution_x = render.resolution_y = job["size"]
render.image_settings.file_format = "PNG"
render.image_settings.color_mode = "RGBA"
render.use_persistent_data = True
for number, shot in enumerate(job["shots"]):
    show(shot)
    for name, override in passes.items():
        lit = override is None
        bpy.context.view_layer.material_override = override
        scene.world = world if lit else None
        scene.cycles.samples = 32 if lit else 1 if name == "bone" else 4
        scene.cycles.filter_width = 0.01 if name == "bone" else 1.5  # two numbers must not be averaged at an edge
        scene.cycles.use_denoising = lit
        scene.view_settings.view_transform = "Standard" if lit else "Raw"
        render.image_settings.color_depth = "8" if lit else "16"
        render.filepath = f"{job['folder']}/{number}-{name}.png"
        bpy.ops.render.render(write_still=True)
