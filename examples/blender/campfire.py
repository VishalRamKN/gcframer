"""Builds an example scene for the gcframer Blender add-on: a campfire at night with two seated figures, three
shots (timeline markers with bound cameras) and two view layers (the plate, and the figures alone with the rest
held out, so they go over the composited fire).

    python examples/make_demo_assets.py                      # the flame frames the fire uses
    blender -b --python examples/blender/campfire.py -- campfire.blend

Open campfire.blend, then in Properties > Output > gcframer: Render Stills, Contact Sheet, Render Video.
Headless, with the add-on installed:
    blender -b campfire.blend --python-expr "import bpy; bpy.ops.gcframer.render_stills(); bpy.ops.gcframer.render_video()"
"""
import importlib.util
import math
import os
import random
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FLAME = os.path.join(ROOT, "examples", "demo", "assets", "flame")
out = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else os.path.join(os.getcwd(), "campfire.blend")

if not hasattr(bpy.types.Scene, "gcframer"):                 # add-on not installed: load it from this repository
    spec = importlib.util.spec_from_file_location("gcframer_addon", os.path.join(ROOT, "blender", "__init__.py"),
                                                  submodule_search_locations=[os.path.join(ROOT, "blender")])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gcframer_addon"] = mod
    spec.loader.exec_module(mod)
    mod.register()

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
rnd = random.Random(7)


def mat(name, color, rough=0.8, emit=None, strength=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = strength
    return m


def coll(name):
    c = bpy.data.collections.new(name)
    sc.collection.children.link(c)
    return c


def put(obj, c, material=None):
    for u in obj.users_collection:
        u.objects.unlink(obj)
    c.objects.link(obj)
    if material:
        obj.data.materials.append(material)
    return obj


def look(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


set_c, people_c = coll("Set"), coll("People")
earth, stone = mat("earth", (0.05, 0.035, 0.025)), mat("stone", (0.12, 0.11, 0.1), 0.6)
wood, bark = mat("wood", (0.06, 0.03, 0.015)), mat("bark", (0.02, 0.018, 0.015))
leaf = mat("leaf", (0.01, 0.025, 0.012))
ember = mat("embers", (0.02, 0.01, 0.0), 0.9, emit=(1.0, 0.25, 0.04), strength=6.0)
cloth = [mat("cloth1", (0.25, 0.08, 0.04)), mat("cloth2", (0.08, 0.1, 0.16))]
skin = mat("skin", (0.32, 0.18, 0.11), 0.5)

bpy.ops.mesh.primitive_plane_add(size=80)
put(bpy.context.active_object, set_c, earth)
for k in range(9):                                            # stone ring
    a = k / 9 * math.tau
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.16, location=(0.62 * math.cos(a), 0.62 * math.sin(a), 0.06))
    o = put(bpy.context.active_object, set_c, stone)
    o.scale = (1.2, 1.0, 0.7)
for k in range(3):                                            # logs
    bpy.ops.mesh.primitive_cylinder_add(radius=0.06, depth=0.9, location=(0, 0, 0.1),
                                        rotation=(math.radians(70), 0, k * math.tau / 3))
    put(bpy.context.active_object, set_c, wood)
bpy.ops.mesh.primitive_circle_add(radius=0.35, fill_type="NGON", location=(0, 0, 0.02))
put(bpy.context.active_object, set_c, ember)
for k in range(28):                                           # trees around the clearing
    a, r = rnd.uniform(0, math.tau), rnd.uniform(9, 20)
    x, y, h = r * math.cos(a), r * math.sin(a), rnd.uniform(5, 9)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.18, depth=h * 0.4, location=(x, y, h * 0.2))
    put(bpy.context.active_object, set_c, bark)
    bpy.ops.mesh.primitive_cone_add(radius1=rnd.uniform(1.4, 2.2), depth=h * 0.8, location=(x, y, h * 0.6))
    put(bpy.context.active_object, set_c, leaf)
for i, (x, y, face) in enumerate([(1.7, 0.6, 200), (-1.4, 1.3, -40)]):      # two seated figures
    bpy.ops.mesh.primitive_cylinder_add(radius=0.28, depth=0.75, location=(x, y, 0.38))
    body = put(bpy.context.active_object, people_c, cloth[i])
    body.rotation_euler = (math.radians(8), 0, math.radians(face))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, location=(x, y, 0.92))
    put(bpy.context.active_object, people_c, skin)
    bpy.ops.object.shade_smooth()

bpy.ops.object.light_add(type="POINT", location=(0, 0, 0.45))
fire_light = put(bpy.context.active_object, set_c)
fire_light.data.energy, fire_light.data.color, fire_light.data.shadow_soft_size = 900, (1.0, 0.55, 0.22), 0.25
bpy.ops.object.light_add(type="SUN", rotation=(math.radians(55), 0, math.radians(-30)))
moon = put(bpy.context.active_object, set_c)
moon.data.energy, moon.data.color = 0.08, (0.55, 0.65, 1.0)
sc.world = bpy.data.worlds.new("night")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.006, 0.014, 1)

bpy.ops.object.empty_add(type="SINGLE_ARROW", location=(0, 0, 0.05))   # the fire, for gcframer
fire = put(bpy.context.active_object, set_c)
fire.name, fire.empty_display_size = "Fire", 1.15
e = fire.gcframer
e.fire = e.embers = True
e.frames, e.loop_start, e.loop_blend = FLAME, 24, 24
e.color, e.glow, e.flicker = (1.95, 1.5, 1.2), 0.38, 0.18

shots = [("wide", (0, -9.5, 2.0), (0, 0, 0.7), 28, "DOLLY_IN", 0.0, "gcframer for Blender"),     # a 3D move
         ("close", (2.6, -2.4, 1.05), (0.1, 0.4, 0.6), 40, "PAN_RIGHT", 1.0, ""),                # 2D moves
         ("across", (-3.4, 4.2, 1.2), (0.3, -0.4, 0.55), 35, "PULL_OUT", 1.0, "")]
for k, (name, loc, target, lens, move, tr, caption) in enumerate(shots):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cam = bpy.data.objects.new(name, cd)
    sc.collection.objects.link(cam)
    cam.location = loc
    look(cam, target)
    m = sc.timeline_markers.new(name, frame=1 + 120 * k)
    m.camera = cam
    if move in ("PUSH_IN", "PULL_OUT", "PAN_RIGHT", "PAN_LEFT", "RISE", "SINK", "STATIC"):
        m.gcframer.move = move
    else:
        m.gcframer.move3d, m.gcframer.distance = move, 12.0      # rendered as EXR with depth, reprojected
    m.gcframer.transition, m.gcframer.caption = tr, caption
sc.camera = bpy.data.objects["wide"]
sc.frame_start, sc.frame_end = 1, 360
sc.render.fps = 24

engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
sc.eevee.taa_render_samples = 32
sc.render.resolution_x, sc.render.resolution_y = 2560, 1440   # room for the zoom
sc.view_settings.view_transform = "AgX"

plate = sc.view_layers[0]
plate.name = "Plate"
fg = sc.view_layers.new("Foreground")
fg.layer_collection.children["Set"].holdout = True             # the figures alone; the rest cuts them out

g = sc.gcframer
g.output_dir, g.saturation, g.grain = "//gcframer/", 1.05, 0.012
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out))
print("wrote", os.path.abspath(out))
