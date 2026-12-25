# pyright: basic, reportMissingImports=false, reportAttributeAccessIssue=false
"""The realistic picture of a model, path traced by Blender's Cycles. Run by a Python that has `bpy`,
never imported by the app:  python blender_render.py MODEL.glb OUT.png SIZE FX FY FZ MARGIN FOV

FX FY FZ is the direction the camera looks, in the file's own axes (glTF: Y up), so the view is `still`'s view."""

import math
import sys

import bpy  # ty: ignore[import-not-found]
from mathutils import Vector  # ty: ignore[import-not-found]

source, out = sys.argv[1], sys.argv[2]
size = int(sys.argv[3])
fx, fy, fz, margin, fov = (float(a) for a in sys.argv[4:9])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=source, disable_bone_shape=True)  # else a rig comes with a ball to draw
scene = bpy.context.scene
bpy.context.view_layer.update()
# Where the parts are drawn, so a rigged model is measured in the pose its joints give it.
posed = bpy.context.evaluated_depsgraph_get()
points = [
    o.matrix_world @ v.co
    for o in (x.evaluated_get(posed) for x in scene.objects if x.type == "MESH")
    for v in o.data.vertices
]
low = Vector(tuple(min(p[i] for p in points) for i in range(3)))
high = Vector(tuple(max(p[i] for p in points) for i in range(3)))
middle = (low + high) / 2
radius = max((p - middle).length for p in points) or 1.0

# A file's edges are perfectly sharp, which nothing real is: round them a little as the light sees them.
for material in bpy.data.materials:
    if not material.use_nodes:
        continue
    for node in list(material.node_tree.nodes):
        if node.type == "BSDF_PRINCIPLED" and not node.inputs["Normal"].is_linked:
            bevel = material.node_tree.nodes.new("ShaderNodeBevel")
            bevel.inputs["Radius"].default_value = radius * 0.012
            material.node_tree.links.new(bevel.outputs["Normal"], node.inputs["Normal"])

# The importer turns Y up into Z up.
forward = Vector((fx, -fz, fy))
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.data.angle = math.radians(fov)
camera.location = middle - forward * (margin * radius / math.sin(math.radians(fov) / 2))
camera.rotation_euler = forward.to_track_quat("-Z", "Y").to_euler()
camera.data.clip_start = radius / 100
camera.data.clip_end = radius * 100
scene.collection.objects.link(camera)
scene.camera = camera

world = bpy.data.worlds.new("world")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.8, 0.85, 0.9, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.55
scene.world = world
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 2.6
sun.data.color = (1.0, 0.95, 0.88)
sun.data.angle = math.radians(20)  # a wide sun: a soft-edged shadow
sun.rotation_euler = Vector((-0.35, 0.5, -0.8)).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(sun)

# A floor that shows only the shadow, so the picture still has a transparent ground.
bpy.ops.mesh.primitive_plane_add(size=radius * 20, location=(middle.x, middle.y, low.z - radius * 0.001))
bpy.context.object.is_shadow_catcher = True

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"  # the GPU is shared by every app's models; a picture this small does not need it
scene.cycles.samples = 96
scene.cycles.use_denoising = True
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = size
scene.view_settings.view_transform = "Khronos PBR Neutral"  # keeps the paint the colour it is
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
