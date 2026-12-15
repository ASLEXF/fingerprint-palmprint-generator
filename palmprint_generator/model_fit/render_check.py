"""Background Blender render of a palm with the UDIM height tiles as bump (Cycles).
    blender -b --factory-startup --python render_check.py -- <tiles_dir> <out_prefix> [right|left]
tiles_dir holds palm_height.<UDIM>.png for every tile of the body (flat 32768 where unused).
Bump distance 0.0002 m: the 0..1 grey range is -0.1..+0.1 mm (-relief 0.1)."""
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FBX, OBJECT  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
tiles, out = argv[0], argv[1]
hand = argv[2] if len(argv) > 2 else "right"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=FBX)
ob = bpy.data.objects[OBJECT]
bpy.ops.object.select_all(action="DESELECT"); ob.select_set(True); bpy.context.view_layer.objects.active = ob
bpy.ops.object.shade_smooth()

prefix = os.environ.get("TILE_PREFIX", "palm_height")
debug = prefix != "palm_height"   # a colour map instead of the height (coverage checks)
first = sorted(f for f in os.listdir(tiles) if f.startswith(prefix + ".") and f.endswith(".png"))[0]
img = bpy.data.images.load(os.path.join(tiles, first))
img.source = "TILED"
img.filepath = os.path.join(tiles, prefix + ".<UDIM>.png")
img.reload()
img.colorspace_settings.name = "sRGB" if debug else "Non-Color"
print("UDIM tiles:", sorted(t.number for t in img.tiles))

mat = bpy.data.materials.new("skin"); mat.use_nodes = True
nt = mat.node_tree; bsdf = nt.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.80, 0.62, 0.52, 1)
bsdf.inputs["Roughness"].default_value = 0.45
tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img; tex.interpolation = "Cubic"
bump = nt.nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 1.0
bump.inputs["Distance"].default_value = 0.0002
if debug:
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
else:
    nt.links.new(tex.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
ob.data.materials.clear(); ob.data.materials.append(mat)

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 48
scene.cycles.use_denoising = True
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"; prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = "GPU"
except Exception as e:  # no OptiX: render on the CPU
    print("GPU setup failed, CPU:", e); scene.cycles.device = "CPU"
scene.render.resolution_x = scene.render.resolution_y = 1400
world = bpy.data.worlds.new("w"); scene.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.25

# mesh-local palm centre and mean palm normal (right hand; the left mirrors x), to world space
sx = 1 if hand == "right" else -1
mw = ob.matrix_world
palm_c = mw @ Vector((-0.399 * sx, -0.107, 0.788))
palm_n = (mw.to_3x3() @ Vector((0.54 * sx, 0.04, -0.39))).normalized()
up = (mw.to_3x3() @ Vector((0, 0, -1))).normalized()


def shoot(name, target, dist, light_dir):
    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name)); cam.data.lens = 50; cam.data.clip_start = 0.005
    scene.collection.objects.link(cam)
    cam.location = target + palm_n * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    ld = bpy.data.lights.new(name + "_l", "AREA"); ld.energy = 1.2 * (dist / 0.3) ** 2; ld.size = 0.02 * dist / 0.3
    lo = bpy.data.objects.new(name + "_l", ld); scene.collection.objects.link(lo)
    lo.location = target + (palm_n * 0.45 + light_dir.normalized()).normalized() * dist
    lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = f"{out}_{hand}_{name}.png"
    bpy.ops.render.render(write_still=True)
    lo.hide_render = True


# grazing light from the fingertip side shows the relief best
shoot("palm", palm_c, 0.30, up * 0.9 + Vector((0, -0.4, 0)))
shoot("palm_close", palm_c + up * 0.015, 0.10, up * 1.2)
shoot("finger_close", palm_c + up * 0.085 + (mw.to_3x3() @ Vector((0, -0.012, 0))), 0.07, up)
