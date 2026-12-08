"""Runs inside Blender (see tests/test_blender_addon.py):
blender -b --factory-startup --python-exit-code 1 --python camera3d_check.py -- ADDON_PARENT WORKDIR
3D camera moves: checks the camera intrinsics against Blender's own projection, renders the stills of a dolly
shot and a camera-animation shot, writes the timeline, and renders the true frames gcframer must reproduce
(truth_<shot>.png at each shot's last frame)."""
import json
import math
import os
import random
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

parent, work = sys.argv[sys.argv.index("--") + 1:][:2]
sys.path.insert(0, parent)
import gcframer_addon  # noqa: E402

bpy.ops.wm.read_factory_settings(use_empty=True)
gcframer_addon.register()
sc = bpy.context.scene

# --------------------------------------------------------------------- intrinsics vs Blender's projection
cd = bpy.data.cameras.new("probe")
probe = bpy.data.objects.new("probe", cd)
sc.collection.objects.link(probe)
probe.location, probe.rotation_euler = (0.3, -4, 1.2), (math.radians(80), 0.1, 0.2)
rnd = random.Random(2)
pts = [Vector((rnd.uniform(-2, 2), rnd.uniform(0, 6), rnd.uniform(-1, 3))) for _ in range(40)]
for w, h, fit, sx, sy, lens in ((320, 180, "AUTO", 0, 0, 35), (180, 320, "AUTO", 0.1, -0.05, 50),
                                (320, 180, "VERTICAL", -0.08, 0.12, 24), (200, 300, "HORIZONTAL", 0.05, 0.2, 40)):
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    cd.sensor_fit, cd.shift_x, cd.shift_y, cd.lens = fit, sx, sy, lens
    cd.sensor_height = 20.0
    bpy.context.view_layer.update()
    f, c = gcframer_addon.intrinsics(sc, probe, w, h)
    R, t = probe.matrix_world.to_3x3(), probe.matrix_world.translation
    for p in pts:
        q = R.transposed() @ (p - t)
        if q.z > -0.1:
            continue
        u, v = c[0] + f[0] * q.x / -q.z, c[1] - f[1] * q.y / -q.z
        b = world_to_camera_view(sc, probe, p)
        assert abs(u - b.x * w) < 1e-3 and abs(v - (1 - b.y) * h) < 1e-3, (w, h, fit, u, v, b.x * w, (1 - b.y) * h)
bpy.data.objects.remove(probe)
print("intrinsics match world_to_camera_view")


# --------------------------------------------------------------------- the scene
def coll(name):
    c = bpy.data.collections.new(name)
    sc.collection.children.link(c)
    return c


def tex(name, kind, c1, c2, scale):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 1.0
    t = nt.nodes.new("ShaderNodeTexChecker" if kind == "checker" else "ShaderNodeTexBrick")
    t.inputs["Color1"].default_value, t.inputs["Color2"].default_value = (*c1, 1), (*c2, 1)
    t.inputs["Scale"].default_value = scale
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Object"], t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    return m


def add(op, c, m, **kw):
    op(**kw)
    o = bpy.context.active_object
    for u in o.users_collection:
        u.objects.unlink(o)
    c.objects.link(o)
    o.data.materials.append(m)
    return o


set_c, fore_c = coll("Set"), coll("Fore")
add(bpy.ops.mesh.primitive_plane_add, set_c, tex("ground", "checker", (0.5, 0.45, 0.35), (0.15, 0.2, 0.12), 0.6), size=40)
wall = add(bpy.ops.mesh.primitive_cube_add, set_c, tex("wall", "brick", (0.55, 0.2, 0.12), (0.35, 0.12, 0.08), 0.6),
           size=1, location=(0, 9, 2.5))
wall.scale = (16, 0.5, 5)
add(bpy.ops.mesh.primitive_cube_add, set_c, tex("far", "checker", (0.1, 0.3, 0.6), (0.8, 0.85, 0.9), 2),
    size=1.4, location=(-2.2, 6, 0.7), rotation=(0, 0, 0.5))
near = add(bpy.ops.mesh.primitive_cube_add, fore_c, tex("near", "checker", (0.9, 0.8, 0.1), (0.2, 0.1, 0.4), 3),
           size=0.7, location=(0.4, 2.2, 0.35), rotation=(0, 0, 0.7))
bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), math.radians(10), math.radians(-35)))
sun = bpy.context.active_object
sun.data.energy = 3.0
sc.world = bpy.data.worlds.new("sky")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.4, 0.5, 0.7, 1)
bpy.ops.object.empty_add(location=(-0.6, 3.0, 0.0))                     # a fire: exported as a 3D point
fire = bpy.context.active_object
fire.empty_display_size = 0.5
fire.gcframer.embers = True

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
cam.data.lens = 30
cam.location = (0.2, -2.5, 1.4)
cam.rotation_euler = (Vector((0.1, 5, 0.8)) - cam.location).to_track_quat("-Z", "Y").to_euler()
cam2 = bpy.data.objects.new("cam2", bpy.data.cameras.new("cam2"))         # animated: truck right with a slight turn
sc.collection.objects.link(cam2)
cam2.data.lens = 30
cam2.location = (-0.3, -2.5, 1.3)
cam2.rotation_euler = (Vector((0.0, 5, 0.8)) - cam2.location).to_track_quat("-Z", "Y").to_euler()
cam2.keyframe_insert("location", frame=13)
cam2.keyframe_insert("rotation_euler", frame=13)
cam2.location.x += 0.35
cam2.rotation_euler.z -= math.radians(2)
cam2.keyframe_insert("location", frame=24)
cam2.keyframe_insert("rotation_euler", frame=24)
sc.camera = cam

sc.render.engine = "CYCLES"
sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.seed = "CPU", 24, True, 1
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 320, 180, 100
sc.render.dither_intensity = 0.0
sc.view_settings.view_transform = "Standard"
sc.render.fps, sc.frame_start, sc.frame_end = 24, 1, 24
plate = sc.view_layers[0]
plate.name = "Plate"
fg = sc.view_layers.new("Foreground")
fg.layer_collection.children["Set"].holdout = True

m1 = sc.timeline_markers.new("dolly", frame=1)
m1.camera = cam
m1.gcframer.move3d, m1.gcframer.distance, m1.gcframer.ease = "DOLLY_IN", 14.0, 0.0
m2 = sc.timeline_markers.new("anim", frame=13)
m2.camera = cam2
m2.gcframer.move3d = "ANIMATION"
g = sc.gcframer
g.width, g.height, g.backend, g.grain, g.fade_in, g.fade_out = 320, 180, "CPU", 0.0, 0.0, 0.0
g.output_dir = os.path.join(work, "out")

assert bpy.ops.gcframer.render_stills() == {"FINISHED"}
assert bpy.ops.gcframer.write_timeline() == {"FINISHED"}
stills = sorted(os.listdir(os.path.join(work, "out", "stills")))
assert stills == ["anim__Foreground.exr", "anim__Plate.exr", "dolly__Foreground.exr", "dolly__Plate.exr"], stills
assert near.visible_camera and sc.render.resolution_x == 320 and cam.data.lens == 30            # all restored
with open(os.path.join(work, "out", "timeline.json")) as f:
    tl = json.load(f)
for s in tl["shots"]:
    assert "camera" in s and "move" not in s
    assert s["layers"][0]["depth"] is True and s["layers"][-1]["depth"] is True
    ref = s["camera"]["reference"]
    assert ref["size"][0] > 320 and ref["size"][0] % 2 == 0, ref["size"]                          # overscan
    em = [L for L in s["layers"] if L["type"] == "particles"]
    assert em and em[0]["point"] == list(fire.matrix_world.translation) and "anchor" not in em[0]
print("overscan:", [s["camera"]["reference"]["size"] for s in tl["shots"]])

# The true frames at each shot's last frame (the camera of its last frame but one path key).
truth = bpy.data.objects.new("truth", bpy.data.cameras.new("truth"))
sc.collection.objects.link(truth)
truth.data.lens = 30
for v in sc.view_layers:
    v.use = v.name == "Plate"
im = sc.render.image_settings
if hasattr(im, "media_type"):
    im.media_type = "IMAGE"
im.file_format, im.color_mode, im.color_depth = "PNG", "RGB", "8"
sc.render.film_transparent = False
for m in sc.timeline_markers:          # markers with cameras would switch the render camera back
    m.camera = None
for s in tl["shots"]:
    n = round(s["duration"] * 24)
    key = s["camera"]["path"][n - 1]
    truth.matrix_world = Matrix([key["matrix"][i * 4:i * 4 + 4] for i in range(4)])
    sc.camera = truth
    sc.frame_set(13 + n - 1 if s["id"] == "anim" else n)
    sc.render.filepath = os.path.join(work, f"truth_{s['id']}.png")
    bpy.ops.render.render(write_still=True)
gcframer_addon.unregister()
print("CAMERA3D CHECK OK")
