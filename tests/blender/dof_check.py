"""Called by test_blender_3d_still_depth_of_field inside Blender."""
import os
import sys
from types import SimpleNamespace

import bpy

parent, work = sys.argv[sys.argv.index("--") + 1:][:2]
sys.path.insert(0, parent)
import gcframer_addon as addon  # noqa: E402

addon.register()
scene = bpy.context.scene
camera = scene.camera
camera.data.dof.use_dof = True
camera.data.dof.focus_distance = 6.0
scene.render.engine = "CYCLES"
scene.cycles.device, scene.cycles.samples = "CPU", 1
scene.render.resolution_x, scene.render.resolution_y = 64, 48
scene.render.resolution_percentage = 100
scene.frame_start, scene.frame_end = 1, 9
scene.frame_set(5)
g = scene.gcframer
g.width, g.height, g.output_dir = 64, 48, os.path.join(work, "out")

for name, frame, move in (("flat", 1, "OFF"), ("sharp", 4, "DOLLY_IN"), ("keep", 7, "DOLLY_IN")):
    marker = scene.timeline_markers.new(name, frame=frame)
    marker.camera = camera
    marker.gcframer.move3d = move

states = []


def record(sc):
    states.append((sc.frame_current, sc.camera.data.dof.use_dof))


bpy.app.handlers.render_pre.append(record)
try:
    assert bpy.ops.gcframer.render_stills() == {"FINISHED"}
    assert states == [(1, True), (4, False), (7, False)], states
    assert camera.data.dof.use_dof and camera.data.dof.focus_distance == 6.0
    scene.timeline_markers["keep"].gcframer.keep_dof = True
    states.clear()
    warnings = []
    assert addon.render_stills(bpy.context, report=warnings.append) == 3
    assert states == [(1, True), (4, False), (7, True)], states
    assert [w for w in warnings if "depth of field" in w] == [
        "gcframer: shot keep: depth of field is on; it is baked into the still and will not move with the camera"
    ]
    assert scene.frame_current == 5 and scene.camera == camera and camera.data.dof.use_dof
    assert sorted(os.listdir(os.path.join(g.output_dir, "stills"))) == [
        "flat__ViewLayer.png", "keep__ViewLayer.exr", "sharp__ViewLayer.exr"
    ]
finally:
    bpy.app.handlers.render_pre.remove(record)


# Read the selected marker's panel controls without requiring a display server.
for i, (show_checkbox, show_warning) in enumerate(((False, False), (True, False), (True, True))):
    props, labels = [], []
    layout = SimpleNamespace(prop=lambda _, name: props.append(name),
                             template_list=lambda *_args, **_kwargs: None,
                             label=lambda **kw: labels.append(kw["text"]))
    g.shot_index = i
    addon.GCF_PT_shots.draw(SimpleNamespace(layout=layout), bpy.context)
    assert ("keep_dof" in props) == show_checkbox, props
    assert ("Depth of field will be baked in" in labels) == show_warning, labels


# Force the render call to fail after the temporary camera change, using the
# real scene and camera but no broken output or driver dependencies.
class RenderFailed(Exception):
    pass


def fail_render(**_kwargs):
    if scene.frame_current == 4:
        assert not camera.data.dof.use_dof
        raise RenderFailed


class FailAtRender:
    ops = SimpleNamespace(render=SimpleNamespace(render=fail_render))

    def __getattr__(self, name):
        return getattr(bpy, name)


addon.bpy = FailAtRender()
try:
    try:
        addon.render_stills(bpy.context, report=lambda _: None)
    except RenderFailed:
        pass
    else:
        raise AssertionError("expected the simulated render failure")
    assert scene.frame_current == 5 and scene.camera == camera and camera.data.dof.use_dof
finally:
    addon.bpy = bpy

print("DOF CHECK OK")
