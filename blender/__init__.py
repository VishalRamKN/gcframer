# SPDX-License-Identifier: GPL-3.0-or-later
"""gcframer for Blender: render one still per shot, then finish the stills into video with gcframer.

Shots are timeline markers: a shot runs from its marker to the next one (the last to the scene's end frame) and is
seen through the camera bound to its marker (Ctrl+B in the timeline), or the scene camera. Each enabled view
layer is rendered as its own still: the plate (opaque) and overlays (transparent, e.g. a foreground with the rest
held out). Empties marked as fire or embers are projected into each shot's still, so gcframer can put animated
fire and rising embers exactly there. Camera moves, fire, embers, light flicker, captions, crossfades, grading
and encoding are then done by gcframer, which runs as a separate program (pip install gcframer).

With Source set to Sequencer, the Video Sequence Editor's edit becomes the timeline instead (see vse.py).
"""
import glob
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading

import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty,
                       StringProperty)
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

from . import vse

# camera move presets: zoom (start, end), pan start (x, y), pan end (x, y); pan is -1..1 of the room the zoom
# leaves (x: -1 shows the left edge, y: -1 the top)
MOVES = {
    "PUSH_IN": ((1.0, 1.12), (0.0, 0.0), (0.0, 0.0)),
    "PULL_OUT": ((1.12, 1.0), (0.0, 0.0), (0.0, 0.0)),
    "PAN_RIGHT": ((1.1, 1.1), (-0.7, 0.0), (0.7, 0.0)),
    "PAN_LEFT": ((1.1, 1.1), (0.7, 0.0), (-0.7, 0.0)),
    "RISE": ((1.1, 1.1), (0.0, 0.7), (0.0, -0.7)),
    "SINK": ((1.1, 1.1), (0.0, -0.7), (0.0, 0.7)),
    "STATIC": ((1.0, 1.0), (0.0, 0.0), (0.0, 0.0)),
}


# "//" paths are fine; newer Blender versions show them in red unless the property says so
REL = ({"PATH_SUPPORTS_BLEND_RELATIVE"} if "is_path_supports_blend_relative" in bpy.types.Property.bl_rna.properties
       else set())
FLICKER_WAVES = [[0.07, 11.0, 0.0], [0.05, 17.3, 1.0], [0.04, 6.1, 0.0]]


# ------------------------------------------------------------------------------------------------ properties

class GCF_ShotSettings(bpy.types.PropertyGroup):
    """Stored on each timeline marker."""
    include: BoolProperty(name="Include", default=True, description="Put this shot in the video")
    still_offset: IntProperty(name="Still Frame Offset", default=0, min=0,
                              description="Frames after the marker at which the shot's still is rendered")
    move: EnumProperty(name="Camera Move", default="PUSH_IN", items=[
        ("PUSH_IN", "Push In", "Slow zoom in"), ("PULL_OUT", "Pull Out", "Slow zoom out"),
        ("PAN_RIGHT", "Pan Right", ""), ("PAN_LEFT", "Pan Left", ""), ("RISE", "Rise", "Tilt up"),
        ("SINK", "Sink", "Tilt down"), ("STATIC", "Static", "No move"), ("CUSTOM", "Custom", "Set zoom and pan")])
    zoom_start: FloatProperty(name="Zoom Start", default=1.0, min=1.0, soft_max=2.0)
    zoom_end: FloatProperty(name="Zoom End", default=1.12, min=1.0, soft_max=2.0)
    pan_start: FloatVectorProperty(name="Pan Start", size=2, default=(0.0, 0.0), min=-1.0, max=1.0,
                                   description="-1..1 of the room the zoom leaves (x: -1 = left edge, y: -1 = top)")
    pan_end: FloatVectorProperty(name="Pan End", size=2, default=(0.0, 0.0), min=-1.0, max=1.0)
    ease: FloatProperty(name="Ease", default=0.85, min=0.0, max=1.0, description="0 = constant speed, 1 = smooth start and stop")
    move3d: EnumProperty(name="3D Move", default="OFF", items=[
        ("OFF", "Off", "A 2D move of the still (zoom and pan)"),
        ("ANIMATION", "Camera Animation", "The camera's own animation during the shot, with true parallax"),
        ("DOLLY_IN", "Dolly In", "Move towards the subject"), ("DOLLY_OUT", "Dolly Out", "Move away from the subject"),
        ("TRUCK_LEFT", "Truck Left", "Move sideways"), ("TRUCK_RIGHT", "Truck Right", "Move sideways"),
        ("CRANE_UP", "Crane Up", "Move up"), ("CRANE_DOWN", "Crane Down", "Move down"),
        ("ORBIT_LEFT", "Orbit Left", "Circle the subject"), ("ORBIT_RIGHT", "Orbit Right", "Circle the subject")],
        description="Move the camera in 3D: the still is rendered with depth (EXR) and reprojected every frame, so "
                    "near things move against far ones. Small moves only: what the still never saw can't appear")
    keep_dof: BoolProperty(name="Keep Depth of Field", default=False,
                           description="Keep the camera's depth of field for this 3D still. Its blur is baked "
                                       "into the image and won't follow the camera move")
    distance: FloatProperty(name="Distance", default=8.0, min=0.0, soft_max=30.0, subtype="PERCENTAGE",
                            description="How far the camera moves, as a share of the distance to the subject (the "
                                        "surface at the centre of the picture)")
    angle: FloatProperty(name="Angle", default=0.0698132, min=0.0, soft_max=0.35, subtype="ANGLE",
                         description="How far the camera circles the subject")
    transition: FloatProperty(name="Crossfade", default=0.0, min=0.0, soft_max=3.0, unit="TIME_ABSOLUTE",
                              description="Crossfade from the previous shot, in seconds, centred on the cut")
    caption: StringProperty(name="Caption", default="", description="Text shown over the shot (\\n for a new line)")


class GCF_LayerSettings(bpy.types.PropertyGroup):
    """Stored on each view layer."""
    role: EnumProperty(name="gcframer Role", default="AUTO", items=[
        ("AUTO", "Auto", "The first enabled view layer is the plate, the others are overlays"),
        ("PLATE", "Plate", "Opaque background still; fire and embers go on it"),
        ("OVERLAY", "Overlay", "Transparent still composited over the fire and embers (hold out what is behind)"),
        ("SKIP", "Skip", "Not rendered for gcframer")])


class GCF_EffectSettings(bpy.types.PropertyGroup):
    """Stored on each object; used on empties. The empty marks the base of the effect, its size the height."""
    fire: BoolProperty(name="Fire", default=False, description="Animated fire sprite at this empty")
    frames: StringProperty(name="Frames", subtype="FILE_PATH", options=REL, default="",
                           description="Folder of PNG frames, or a glob such as //fire/*.png (screen-blended)")
    mask: StringProperty(name="Mask", subtype="FILE_PATH", options=REL, default="", description="Optional ground mask image")
    pivot: FloatVectorProperty(name="Pivot", size=2, default=(0.5, 0.96), min=0.0, max=1.0,
                               description="Point of the sprite placed on the empty (0.5, 1 = bottom centre)")
    loop_start: IntProperty(name="Loop Start", default=0, min=0, description="Frame the sprite loops back to")
    loop_blend: IntProperty(name="Loop Blend", default=0, min=0, description="Frames blended across the loop")
    color: FloatVectorProperty(name="Colour", subtype="COLOR", size=3, default=(1.6, 1.3, 1.1), min=0.0, soft_max=3.0)
    glow: FloatProperty(name="Glow", default=0.35, min=0.0, soft_max=1.5)
    flicker: FloatProperty(name="Light Flicker", default=0.15, min=0.0, max=1.0,
                           description="How much the plate's light flickers with the fire")
    embers: BoolProperty(name="Embers", default=False, description="Rising embers from this empty")
    ember_count: IntProperty(name="Count", default=150, min=1, soft_max=1000)
    ember_density: FloatProperty(name="Density", default=0.7, min=0.0, max=1.0)
    ember_size: FloatProperty(name="Emitter Size", default=0.8, min=0.01, soft_max=3.0,
                              description="Emitter size relative to the empty's size")
    ember_color: FloatVectorProperty(name="Ember Colour", subtype="COLOR", size=3, default=(1.3, 0.5, 0.12), min=0.0,
                                     soft_max=3.0)


class GCF_StripSettings(bpy.types.PropertyGroup):
    """Stored on each sequencer strip; used on sound strips."""
    role: EnumProperty(name="Audio Role", default="NONE", items=[
        ("NONE", "Normal", "Mixed as it is"), ("VOICE", "Voice", "Narration or dialogue: ducked tracks dip under it"),
        ("DUCK", "Duck", "Music or ambience: dips while a voice track sounds")])


class GCF_SceneSettings(bpy.types.PropertyGroup):
    source: EnumProperty(name="Source", default="MARKERS", items=[
        ("MARKERS", "Markers", "Shots from timeline markers and their cameras; one still per shot"),
        ("SEQUENCER", "Sequencer", "The Video Sequence Editor's edit: strips, transforms, crossfades, text, sound")])
    output_dir: StringProperty(name="Output Folder", subtype="DIR_PATH", options=REL, default="//gcframer/")
    video_name: StringProperty(name="Video File", default="video.mp4")
    width: IntProperty(name="Width", default=1920, min=16, step=2)
    height: IntProperty(name="Height", default=1080, min=16, step=2)
    audio: StringProperty(name="Audio", subtype="FILE_PATH", options=REL, default="", description="Optional soundtrack")
    fade_in: FloatProperty(name="Fade In", default=0.5, min=0.0, unit="TIME_ABSOLUTE")
    fade_out: FloatProperty(name="Fade Out", default=0.5, min=0.0, unit="TIME_ABSOLUTE")
    saturation: FloatProperty(name="Saturation", default=1.0, min=0.0, soft_max=2.0)
    grain: FloatProperty(name="Grain", default=0.01, min=0.0, soft_max=0.05, precision=3)
    grain_scale: IntProperty(name="Grain Size", default=2, min=1, max=8)
    backend: EnumProperty(name="Backend", default="AUTO", items=[
        ("AUTO", "Auto", "GPU when available"), ("GPU", "GPU", "CUDA"), ("CPU", "CPU", "")])
    still_format: EnumProperty(name="Still Format", default="PNG", items=[
        ("PNG", "PNG", "16-bit PNG with the scene's view transform baked in"),
        ("EXR", "EXR", "Linear multilayer EXR with the depth pass; gcframer applies the scene's view transform "
                       "(baked into a view LUT when the timeline is written), so the view, look and exposure can "
                       "change without rendering the stills again. Needs gcframer[exr]")])
    hide_overlays_in_plate: BoolProperty(
        name="Real Background Behind Overlays", default=True,
        description="3D shots: render the plate with the overlay layers' objects hidden from the camera (they still "
                    "cast shadows and light), so the background behind them is real when they move against it")
    max_overscan: FloatProperty(name="Max Overscan", default=1.6, min=1.0, soft_max=2.0,
                                description="3D shots: largest still size (relative to the frame) a move may need")
    skip_existing: BoolProperty(name="Keep Existing Stills", default=False,
                                description="Don't re-render stills that already exist (resume an interrupted run)")
    shot_index: IntProperty(default=0)


class GCF_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    executable: StringProperty(
        name="gcframer", subtype="FILE_PATH", options=REL, default="",
        description="The gcframer program, or a Python interpreter that has gcframer installed. "
                    "Empty: find gcframer on the PATH")

    def draw(self, context):
        self.layout.prop(self, "executable")
        self.layout.operator("gcframer.check_install")


# ------------------------------------------------------------------------------------------------ helpers

def gcframer_command(context):
    exe = ""
    addon = context.preferences.addons.get(__package__)
    if addon and addon.preferences:
        exe = addon.preferences.executable.strip()
    if exe:
        exe = bpy.path.abspath(exe)
        if os.path.basename(exe).lower().startswith("python"):
            return [exe, "-m", "gcframer"]
        return [exe]
    found = shutil.which("gcframer")
    if found:
        return [found]
    raise RuntimeError("gcframer not found: install it (pip install \"gcframer[gpu]\") and set its path "
                       "in the add-on's preferences")


def output_dir(scene):
    d = scene.gcframer.output_dir
    if d.startswith("//") and not bpy.data.filepath:
        raise RuntimeError("Save the .blend file first, or set an absolute output folder")
    return os.path.abspath(bpy.path.abspath(d))


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "shot"


class Shot:
    def __init__(self, marker, start, end, camera, sid):
        self.marker, self.start, self.end, self.camera, self.id = marker, start, end, camera, sid
        s = marker.gcframer
        self.settings = s
        self.still_frame = min(start + s.still_offset, end - 1)
        self.is3d = s.move3d != "OFF"
        self.rig = None                 # 3D: computed by camera_rig()

    def still_format(self, scene):
        return "EXR" if self.is3d else scene.gcframer.still_format


def collect_shots(scene):
    """Shots from the timeline markers, in time order (excluded ones dropped)."""
    ms = sorted(scene.timeline_markers, key=lambda m: m.frame)
    if not ms:
        raise RuntimeError("Add a timeline marker at the start of each shot (M in the timeline) and bind a camera "
                           "to it (Ctrl+B)")
    shots, used = [], set()
    for i, m in enumerate(ms):
        end = ms[i + 1].frame if i + 1 < len(ms) else scene.frame_end + 1
        if end <= m.frame or not m.gcframer.include:
            continue
        cam = m.camera or scene.camera
        if cam is None:
            raise RuntimeError(f"Shot {m.name!r} has no camera: bind one to its marker (Ctrl+B) or set a scene camera")
        sid, k = _safe(m.name), 2
        while sid in used:
            sid, k = f"{_safe(m.name)}_{k}", k + 1
        used.add(sid)
        shots.append(Shot(m, m.frame, end, cam, sid))
    if not shots:
        raise RuntimeError("No shots: every marker is excluded or ends at the next one")
    return shots


def layer_roles(scene):
    """[(view_layer, 'PLATE' | 'OVERLAY')] in render order: one plate first, then the overlays."""
    used = [vl for vl in scene.view_layers if vl.use and vl.gcframer.role != "SKIP"]
    plate = next((vl for vl in used if vl.gcframer.role == "PLATE"), None)
    if plate is None:
        plate = next((vl for vl in used if vl.gcframer.role == "AUTO"), None)
    if plate is None:
        raise RuntimeError("No view layer to use as the plate: enable one and set its gcframer role to Plate or Auto")
    return [(plate, "PLATE")] + [(vl, "OVERLAY") for vl in used if vl is not plate]


def still_path(out, shot, view_layer, fmt="PNG"):
    return os.path.join(out, "stills", f"{shot.id}__{_safe(view_layer.name)}.{fmt.lower()}")


def ocio_config():
    """Blender's OpenColorIO config (or $OCIO, which Blender uses instead when it is set)."""
    if os.environ.get("OCIO"):
        return os.environ["OCIO"]
    path = os.path.join(bpy.utils.system_resource("DATAFILES"), "colormanagement", "config.ocio")
    if not os.path.exists(path):
        raise RuntimeError(f"Blender's colour configuration was not found ({path})")
    return path


VIEW_LO, VIEW_HI, VIEW_N = -14.0, 8.4, 65         # gcframer's view LUT grid (one entry on exactly 1.0)


def bake_view_lut(scene, path, report=print):
    """The scene's colour management (view transform, look, exposure, gamma, display) as a gcframer view LUT."""
    import numpy as np
    import PyOpenColorIO as OCIO
    vs, ds = scene.view_settings, scene.display_settings
    if vs.use_curve_mapping:
        report("gcframer: the view's curve mapping is left out of the view LUT")
    cfg = OCIO.Config.CreateFromFile(ocio_config())
    pipe = OCIO.LegacyViewingPipeline()
    pipe.setDisplayViewTransform(OCIO.DisplayViewTransform(
        src=cfg.getColorSpace(OCIO.ROLE_SCENE_LINEAR).getName(), display=ds.display_device, view=vs.view_transform))
    if vs.look not in ("None", ""):
        pipe.setLooksOverrideEnabled(True)
        pipe.setLooksOverride(vs.look)
    if vs.exposure:
        m = 2.0 ** vs.exposure
        pipe.setLinearCC(OCIO.MatrixTransform([m, 0, 0, 0, 0, m, 0, 0, 0, 0, m, 0, 0, 0, 0, 1]))
    if vs.gamma != 1.0:
        gm = 1.0 / vs.gamma
        pipe.setDisplayCC(OCIO.ExponentTransform([gm, gm, gm, 1.0]))
    proc = pipe.getProcessor(cfg).getDefaultCPUProcessor()
    x = (2.0 ** np.linspace(VIEW_LO, VIEW_HI, VIEW_N) - 2.0 ** VIEW_LO).astype(np.float32)
    r, g, b = np.meshgrid(x, x, x, indexing="ij")
    grid = np.ascontiguousarray(np.stack([r, g, b], -1).reshape(-1, 3), np.float32)
    proc.applyRGB(grid)
    np.savez_compressed(path, lut=grid.reshape(VIEW_N, VIEW_N, VIEW_N, 3), shaper=np.array([VIEW_LO, VIEW_HI]))
    return path


def project(scene, cam, obj):
    """Anchor (fractions of the picture, y down) and height (fraction of the picture height) of an empty in the
    current frame, or None when it is behind the camera or far outside the picture."""
    base = obj.matrix_world.translation
    size = obj.empty_display_size * obj.matrix_world.to_scale().z
    p = world_to_camera_view(scene, cam, base)
    top = world_to_camera_view(scene, cam, base + Vector((0.0, 0.0, size)))
    near = cam.data.clip_start
    if p.z <= near or top.z <= near:
        return None
    r = scene.render
    aspect = (r.resolution_x * r.pixel_aspect_x) / (r.resolution_y * r.pixel_aspect_y)
    h = ((top.x - p.x) ** 2 * aspect ** 2 + (top.y - p.y) ** 2) ** 0.5
    x, y = p.x, 1.0 - p.y
    if not (-0.5 <= x <= 1.5 and -0.5 <= y <= 1.5 + h):
        return None
    return (x, y), h


def effect_objects(scene):
    return [o for o in scene.objects if o.type == "EMPTY" and not o.hide_render
            and (o.gcframer.fire or o.gcframer.embers)]


def _frames_glob(path):
    p = bpy.path.abspath(path)
    if os.path.isdir(p):
        p = os.path.join(glob.escape(p), "*.png")
    return os.path.abspath(p)


def _fps(scene):
    fps = scene.render.fps / scene.render.fps_base
    return round(fps), abs(fps - round(fps)) > 1e-3


def _grade(g):
    return {"saturation": g.saturation, "grain": g.grain, "grain_scale": g.grain_scale}


# ------------------------------------------------------------------------------------------------ 3D moves

def intrinsics(scene, cam, w, h):
    """Focal lengths and principal point in pixels of cam's picture at w x h (y down, pixel centres at +0.5), by
    Blender's viewplane rule: the sensor (and shift) spans the fit dimension, width unless the fit is vertical."""
    c, r = cam.data, scene.render
    if c.type != "PERSP":
        raise RuntimeError(f"3D moves need a perspective camera ({cam.name} is {c.type.lower()})")
    ycor = r.pixel_aspect_y / r.pixel_aspect_x
    fit = c.sensor_fit
    if fit == "AUTO":
        fit = "HORIZONTAL" if r.pixel_aspect_x * w >= r.pixel_aspect_y * h else "VERTICAL"
    sensor = c.sensor_height if c.sensor_fit == "VERTICAL" else c.sensor_width
    viewfac = w if fit == "HORIZONTAL" else ycor * h                 # in x pixels
    fx = c.lens / sensor * viewfac
    return [fx, fx / ycor], [w / 2 - c.shift_x * viewfac, h / 2 + c.shift_y * viewfac / ycor]


def _cam_entry(matrix, f, c, size=None):
    d = {"matrix": [v for row in matrix for v in row], "focal": list(f), "center": list(c)}
    if size is not None:
        d["size"] = list(size)
    return d


def still_size(scene):
    r = scene.render
    return (r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100)


def _subject(scene, cam):
    """The point at the centre of the picture (a ray cast), or the camera's focus distance ahead."""
    dg = bpy.context.evaluated_depsgraph_get()
    M = cam.matrix_world
    o, d = M.translation, (M.to_3x3() @ Vector((0, 0, -1))).normalized()
    hit, loc, *_ = scene.ray_cast(dg, o, d)
    if hit:
        return loc, (loc - o).length
    dist = cam.data.dof.focus_distance if cam.data.dof.focus_distance > 0 else 10.0
    return o + d * dist, dist


def _preset_matrix(s, M0, pivot, dist, u):
    """The camera of a preset move at u in -0.5..0.5 (the still is the middle of the move)."""
    R = M0.to_3x3()
    fwd, right = (R @ Vector((0, 0, -1))).normalized(), (R @ Vector((1, 0, 0))).normalized()
    k = s.move3d
    if k.startswith("ORBIT"):
        a = s.angle * u * (1 if k == "ORBIT_LEFT" else -1)
        return Matrix.Translation(pivot) @ Matrix.Rotation(a, 4, "Z") @ Matrix.Translation(-pivot) @ M0
    step = {"DOLLY_IN": fwd, "DOLLY_OUT": -fwd, "TRUCK_LEFT": -right, "TRUCK_RIGHT": right,
            "CRANE_UP": Vector((0, 0, 1)), "CRANE_DOWN": Vector((0, 0, -1))}[k] * (dist * s.distance / 100 * u)
    M = M0.copy()
    M.translation = M0.translation + step
    return M


def camera_rig(scene, sh, fps, report=print):
    """A 3D shot's camera block: the reference camera (the still's, with overscan) and the camera at every frame.
    Sets sh.rig = (overscan, lens, shift) for rendering the still. The scene must be at the shot's still frame."""
    g, s, cam = scene.gcframer, sh.settings, sh.camera
    W, H = g.width - g.width % 2, g.height - g.height % 2
    sw, shh = still_size(scene)
    if s.keep_dof and cam.data.dof.use_dof:
        report(f"gcframer: shot {sh.id}: depth of field is on; it is baked into the still and will not move with "
               "the camera")
    if scene.render.use_motion_blur:
        report(f"gcframer: shot {sh.id}: motion blur is on; turn it off for 3D stills")
    M0 = cam.matrix_world.copy()
    lens0 = cam.data.lens
    n = sh.end - sh.start
    frames = []
    if s.move3d == "ANIMATION":
        for k in range(n + 1):
            scene.frame_set(min(sh.start + k, sh.end))
            f, c = intrinsics(scene, cam, W, H)
            frames.append((cam.matrix_world.copy(), f, c))
        scene.frame_set(sh.still_frame)
    else:
        pivot, dist = _subject(scene, cam)
        f, c = intrinsics(scene, cam, W, H)
        for k in range(n + 1):
            u = k / n
            u = (1 - s.ease) * u + s.ease * u * u * (3 - 2 * u)
            frames.append((_preset_matrix(s, M0, pivot, dist, u - 0.5), f, c))
    # overscan: rays through the moving camera's frame border, hitting the scene, must land inside the still
    dg = bpy.context.evaluated_depsgraph_get()
    f0, c0 = intrinsics(scene, cam, sw, shh)
    R0, t0 = M0.to_3x3(), M0.translation
    need = 1.0
    samples = frames[::max(1, len(frames) // 24)] + [frames[-1]]
    border = [(x, y) for i in range(9) for (x, y) in ((i / 8 * W, 0), (i / 8 * W, H), (0, i / 8 * H), (W, i / 8 * H))]
    for M, f, c in samples:
        R, o = M.to_3x3(), M.translation
        for x, y in border:
            d = (R @ Vector(((x - c[0]) / f[0], -(y - c[1]) / f[1], -1.0))).normalized()
            hit, loc, *_ = scene.ray_cast(dg, o, d)
            p = R0.transposed() @ ((loc - t0) if hit else d)
            if p.z >= -1e-6:
                continue
            u, v = c0[0] + f0[0] * p.x / -p.z, c0[1] - f0[1] * p.y / -p.z
            need = max(need, abs(u - c0[0]) / (sw / 2 - 4), abs(v - c0[1]) / (shh / 2 - 4))
    over = min(need * 1.03, g.max_overscan) if need > 1.0 else 1.0
    if need * 1.03 > g.max_overscan:
        report(f"gcframer: shot {sh.id}: the move needs a still {need:.2f}x the frame; capped at "
               f"{g.max_overscan:.2f} (edges may show): make the move smaller or raise Max Overscan")
    ow, oh = 2 * round(sw * over / 2), 2 * round(shh * over / 2)
    k = ow / sw
    sh.rig = (ow, oh, lens0 / k, cam.data.shift_x / k, cam.data.shift_y / k)
    keep = cam.data.lens, cam.data.shift_x, cam.data.shift_y
    try:
        cam.data.lens, cam.data.shift_x, cam.data.shift_y = sh.rig[2:]
        rf, rc = intrinsics(scene, cam, ow, oh)
    finally:
        cam.data.lens, cam.data.shift_x, cam.data.shift_y = keep
    path = [[round(i / fps, 6), [v for row in M for v in row], list(f), list(c)] for i, (M, f, c) in enumerate(frames)]
    return {"reference": _cam_entry(M0, rf, rc, (ow, oh)),
            "path": [{"t": t, "matrix": m, "focal": f, "center": c} for t, m, f, c in path]}


def overlay_objects(scene, roles):
    """Objects that show (not held out) in any overlay view layer."""
    out = set()

    def walk(lc, vl, holdout):
        if lc.exclude:
            return
        h = holdout or lc.holdout or lc.indirect_only
        if not h:
            for o in lc.collection.objects:
                if o.visible_get(view_layer=vl) and not getattr(o, "is_holdout", False):
                    out.add(o)
        for ch in lc.children:
            walk(ch, vl, h)
    for vl, role in roles:
        if role == "OVERLAY":
            walk(vl.layer_collection, vl, False)
    return out


def build_timeline(scene, shots=None, report=print):
    """The gcframer timeline (a dict) for the scene, from its markers or its sequencer."""
    g = scene.gcframer
    if g.source == "SEQUENCER":
        conv = vse.Converter(scene, output_dir(scene), report)
        tl = conv.build(g.width - g.width % 2, g.height - g.height % 2, _grade(g))
        if g.audio:
            tl["audio"] = tl.get("audio", []) + [{"src": os.path.abspath(bpy.path.abspath(g.audio))}]
        for w in conv.warnings:
            report(f"gcframer: {w}")
        build_timeline.warnings = conv.warnings
        return tl
    build_timeline.warnings = []
    out = output_dir(scene)
    shots = shots or collect_shots(scene)
    roles = layer_roles(scene)
    fps, inexact = _fps(scene)
    if inexact:
        print(f"gcframer: the scene's frame rate is rounded to {fps} fps")
    effects = effect_objects(scene)
    keep = scene.camera, scene.frame_current
    tl_shots = []
    try:
        for i, sh in enumerate(shots):
            s = sh.settings
            scene.camera = sh.camera
            scene.frame_set(sh.still_frame)
            fmt = sh.still_format(scene)
            plate = {"type": "image", "name": "plate", "src": still_path(out, sh, roles[0][0], fmt)}
            rig = camera_rig(scene, sh, fps, report) if sh.is3d else None
            if rig:
                plate["depth"] = True
            layers, flicker = [plate], 0.0
            for o in effects:
                pr = project(scene, sh.camera, o)
                if pr is None:
                    continue
                (ax, ay), h = pr
                e = o.gcframer
                size = o.empty_display_size * o.matrix_world.to_scale().z
                place = ({"point": list(o.matrix_world.translation), "height": size} if rig else
                         {"anchor": [ax, ay], "height": h})
                if e.fire and e.frames:
                    sp = {"type": "sprite", "name": o.name, "frames": _frames_glob(e.frames), **place,
                          "pivot": list(e.pivot), "color": list(e.color)}
                    if e.mask:
                        sp["mask"] = os.path.abspath(bpy.path.abspath(e.mask))
                    if e.loop_start:
                        sp["loop_start"], sp["loop_blend"] = e.loop_start, min(e.loop_blend, e.loop_start)
                    if e.glow > 0:
                        sp["glow"] = {"downscale": 8, "sigma": 9, "strength": e.glow, "clip": 0.6}
                    layers.append(sp)
                    flicker = max(flicker, e.flicker)
                if e.embers:
                    pp = {k: v for k, v in place.items() if k != "height"}
                    layers.append({"type": "particles", "name": o.name + " embers", **pp,
                                   "scale": place["height"] * e.ember_size, "count": e.ember_count,
                                   "density": e.ember_density, "color": list(e.ember_color), "seed": 5 + i})
            if flicker > 0:
                plate["flicker"] = {"depth": flicker, "waves": FLICKER_WAVES}
            layers += [{"type": "image", "name": vl.name, "src": still_path(out, sh, vl, fmt), **({"depth": True} if rig else {})}
                       for vl, _ in roles[1:]]
            if s.caption.strip():
                layers.append({"type": "text", "text": s.caption.replace("\\n", "\n"), "size": 0.045,
                               "position": [0.5, 0.92], "anchor": [0.5, 1.0], "fade": 0.5,
                               "shadow": {"offset": [0, 0.003], "blur": 0.01, "opacity": 0.6},
                               "backing": {"opacity": 0.35, "padding": [0.03, 0.015], "softness": 0.02}})
            if s.move == "CUSTOM":
                zoom, p0, p1 = (s.zoom_start, s.zoom_end), tuple(s.pan_start), tuple(s.pan_end)
            else:
                zoom, p0, p1 = MOVES[s.move]
            d = {"id": sh.id, "duration": (sh.end - sh.start) / fps, "layers": layers}
            if rig:
                d["camera"] = rig
            else:
                d["move"] = {"zoom": list(zoom), "pan": [list(p0), list(p1)], "ease": s.ease}
            if i > 0 and s.transition > 0:
                d["transition"] = s.transition
            tl_shots.append(d)
    finally:
        scene.camera = keep[0]
        scene.frame_set(keep[1])
    if g.fade_in > 0:
        tl_shots[0]["fade_in"] = g.fade_in
    if g.fade_out > 0:
        tl_shots[-1]["fade_out"] = g.fade_out
    tl = {"width": g.width - g.width % 2, "height": g.height - g.height % 2, "fps": fps,
          "grade": _grade(g), "shots": tl_shots}
    if g.audio:
        tl["audio"] = os.path.abspath(bpy.path.abspath(g.audio))
    if g.still_format == "EXR" or any(sh.is3d for sh in shots):
        os.makedirs(out, exist_ok=True)
        tl["view_lut"] = bake_view_lut(scene, os.path.join(out, "view_lut.npz"), report)
    return tl


def write_timeline(scene, report=print):
    out = output_dir(scene)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "timeline.json")
    with open(path, "w") as f:
        json.dump(build_timeline(scene, report=report), f, indent=1)
    return path


def _warn_summary(op):
    w = getattr(build_timeline, "warnings", [])
    if w:
        op.report({"WARNING"}, f"gcframer: {w[0]}" + (f" (+{len(w) - 1} more in the console)" if len(w) > 1 else ""))


def render_scene_strips(context, report=print):
    """Sequencer source: a still of each scene strip's scene, at the strip's first frame. Returns the number."""
    scene = context.scene
    g = scene.gcframer
    out = output_dir(scene)
    os.makedirs(os.path.join(out, "stills"), exist_ok=True)
    jobs = [s for s in vse.scene_strips(scene)
            if not (g.skip_existing and os.path.exists(vse.scene_still_path(out, s)))]
    wm = context.window_manager
    wm.progress_begin(0, max(len(jobs), 1))
    try:
        for k, s in enumerate(jobs):
            sc = s.scene
            r, im = sc.render, sc.render.image_settings
            keep = sc.camera, sc.frame_current, r.filepath, im.file_format, im.color_mode, im.color_depth
            try:
                if getattr(s, "scene_camera", None) is not None:
                    sc.camera = s.scene_camera
                start = max(s.frame_final_start, scene.frame_start)
                sc.frame_set(int(sc.frame_start + start - s.frame_start))
                im.file_format, im.color_mode, im.color_depth = "PNG", "RGBA", "16"
                r.filepath = vse.scene_still_path(out, s)
                report(f"gcframer: scene strip {k + 1}/{len(jobs)}: {s.name} ({sc.name}, frame {sc.frame_current})")
                bpy.ops.render.render(write_still=True, scene=sc.name)
            finally:
                sc.camera = keep[0]
                sc.frame_set(keep[1])
                r.filepath, im.file_format, im.color_mode, im.color_depth = keep[2:]
            wm.progress_update(k + 1)
    finally:
        wm.progress_end()
    return len(jobs)


def _check_still_inputs(scene):
    """Report file problems together, before rendering any generated timeline inputs."""
    g = scene.gcframer
    problems = []
    inputs = []
    if g.audio:
        inputs.append(("Soundtrack", bpy.path.abspath(g.audio)))
    if g.source == "SEQUENCER":
        inputs.extend(vse.external_inputs(scene))
    else:
        for obj in effect_objects(scene):
            settings = obj.gcframer
            if not settings.fire:
                continue
            if not settings.frames or not any(
                    os.path.isfile(p) for p in glob.iglob(_frames_glob(settings.frames))):
                problems.append(f"{obj.name}: Frames matches no files ({settings.frames or 'not set'})")
            if settings.mask:
                inputs.append((f"{obj.name} mask", bpy.path.abspath(settings.mask)))
    for name, path in inputs:
        if not os.path.isfile(path):
            problems.append(f"{name}: file not found ({path})")
    try:
        out = output_dir(scene)
        for folder in (out, os.path.join(out, "stills")):
            os.makedirs(folder, exist_ok=True)
            # Check actual create permission, including mounts where mode flags are misleading.
            with tempfile.TemporaryFile(dir=folder):
                pass
    except (OSError, RuntimeError) as exc:
        problems.append(f"Output folder: {exc}")
    if problems:
        raise RuntimeError("Check these inputs before rendering stills:\n- " + "\n- ".join(problems))


def render_stills(context, report=print):
    """Render every shot's still, one PNG per view layer (Sequencer source: the scene strips). Returns the number."""
    scene = context.scene
    g = scene.gcframer
    _check_still_inputs(scene)
    if g.source == "SEQUENCER":
        return render_scene_strips(context, report)
    out = output_dir(scene)
    shots, roles = collect_shots(scene), layer_roles(scene)
    os.makedirs(os.path.join(out, "stills"), exist_ok=True)
    r, im = scene.render, scene.render.image_settings
    keep = dict(camera=scene.camera, frame=scene.frame_current, film=r.film_transparent, path=r.filepath,
                media=getattr(im, "media_type", None), fmt=im.file_format, mode=im.color_mode,
                depth=im.color_depth, codec=im.exr_codec, use={vl.name: vl.use for vl in scene.view_layers},
                z={vl.name: vl.use_pass_z for vl in scene.view_layers})
    jobs = [(sh, vl, role) for sh in shots for vl, role in roles
            if not (g.skip_existing and os.path.exists(still_path(out, sh, vl, sh.still_format(scene))))]
    hide = overlay_objects(scene, roles) if g.hide_overlays_in_plate else set()
    fps = _fps(scene)[0]
    keep.update(res=(r.resolution_x, r.resolution_y, r.resolution_percentage))
    wm = context.window_manager
    wm.progress_begin(0, max(len(jobs), 1))
    try:
        for k, (sh, vl, role) in enumerate(jobs):
            fmt = sh.still_format(scene)
            if fmt == "EXR":          # linear, full float, lossless; Blender 5 picks multilayer by media type
                if hasattr(im, "media_type"):
                    im.media_type = "MULTI_LAYER_IMAGE"
                im.file_format, im.color_mode, im.color_depth, im.exr_codec = "OPEN_EXR_MULTILAYER", "RGBA", "32", "ZIP"
            else:
                if hasattr(im, "media_type"):
                    im.media_type = "IMAGE"
                im.file_format, im.color_mode, im.color_depth = "PNG", "RGBA", "16"
            scene.camera = sh.camera
            scene.frame_set(sh.still_frame)
            for v in scene.view_layers:
                v.use = v == vl
            if fmt == "EXR":
                vl.use_pass_z = True                          # depth, for 3D camera moves
            r.film_transparent = role == "OVERLAY"
            r.filepath = still_path(out, sh, vl, fmt)
            cd, hidden = sh.camera.data, []
            lens = (cd.lens, cd.shift_x, cd.shift_y)
            if sh.is3d:
                if sh.rig is None:
                    camera_rig(scene, sh, fps, report)
                r.resolution_x, r.resolution_y, r.resolution_percentage = sh.rig[0], sh.rig[1], 100
                cd.lens, cd.shift_x, cd.shift_y = sh.rig[2:]
                if role == "PLATE":
                    hidden = [o for o in hide if o.visible_camera]
            report(f"gcframer: still {k + 1}/{len(jobs)}: shot {sh.id}, layer {vl.name}, frame {sh.still_frame}"
                   + (f", 3D {sh.rig[0]}x{sh.rig[1]}" if sh.is3d else ""))
            disable_dof = sh.is3d and not sh.settings.keep_dof and cd.dof.use_dof
            try:
                if disable_dof:
                    cd.dof.use_dof = False
                for o in hidden:
                    o.visible_camera = False
                bpy.ops.render.render(write_still=True)
            finally:
                if disable_dof:
                    cd.dof.use_dof = True
                for o in hidden:
                    o.visible_camera = True
                cd.lens, cd.shift_x, cd.shift_y = lens
                r.resolution_x, r.resolution_y, r.resolution_percentage = keep["res"]
            wm.progress_update(k + 1)
    finally:
        wm.progress_end()
        for v in scene.view_layers:
            v.use = keep["use"].get(v.name, v.use)
            v.use_pass_z = keep["z"].get(v.name, v.use_pass_z)
        r.film_transparent, r.filepath = keep["film"], keep["path"]
        if keep["media"] is not None:
            im.media_type = keep["media"]
        im.file_format, im.color_mode, im.color_depth = keep["fmt"], keep["mode"], keep["depth"]
        im.exr_codec = keep["codec"]
        scene.camera = keep["camera"]
        scene.frame_set(keep["frame"])
    return len(jobs)


# ------------------------------------------------------------------------------------------------ operators

class GCF_OT_render_stills(bpy.types.Operator):
    """Render one still per shot and view layer into the output folder"""
    bl_idname = "gcframer.render_stills"
    bl_label = "Render Stills"

    def execute(self, context):
        try:
            n = render_stills(context)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"gcframer: rendered {n} stills")
        return {"FINISHED"}


class GCF_OT_write_timeline(bpy.types.Operator):
    """Write the gcframer timeline (timeline.json) to the output folder, to edit or render it by hand"""
    bl_idname = "gcframer.write_timeline"
    bl_label = "Write Timeline"

    def execute(self, context):
        try:
            path = write_timeline(context.scene)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"gcframer: wrote {path}")
        _warn_summary(self)
        return {"FINISHED"}


def _failure(output, code=1):
    if "unrecognized arguments" in output:
        return "This add-on needs gcframer 0.3.0 or newer: pip install -U \"gcframer[gpu]\""
    last = next((x for x in reversed(output.strip().splitlines()) if x.strip()), "")
    return f"gcframer stopped ({code}): {last}"


JOB = {"proc": None, "label": "", "done": 0, "total": 0, "fps": 0.0, "lines": []}


class _RunGcframer:
    """Runs gcframer in the background; blocks in background mode (blender -b) or with blocking=True."""
    blocking: BoolProperty(default=False, options={"SKIP_SAVE"})

    def command(self, context, tl, out):
        raise NotImplementedError

    def finished(self, context, out):
        pass

    def failed(self):
        pass

    def execute(self, context):
        if JOB["proc"] is not None:
            self.report({"ERROR"}, "gcframer is already running")
            return {"CANCELLED"}
        try:
            tl = write_timeline(context.scene)
            _warn_summary(self)
            cmd, self.out = self.command(context, tl, output_dir(context.scene))
            cmd = gcframer_command(context) + cmd
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        print("gcframer:", " ".join(cmd))
        if self.blocking or bpy.app.background:
            p = subprocess.run(cmd, capture_output=True, text=True)
            print(p.stdout[-4000:] + p.stderr[-4000:])
            if p.returncode:
                self.failed()
                self.report({"ERROR"}, _failure(p.stderr or p.stdout))
                return {"CANCELLED"}
            self.finished(context, self.out)
            return {"FINISHED"}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=lambda: [self.q.put(line) for line in proc.stdout], daemon=True).start()
        JOB.update(proc=proc, label=self.bl_label, done=0, total=0, fps=0.0, lines=[])
        self.timer = context.window_manager.event_timer_add(0.25, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        proc = JOB["proc"]
        if (event.type == "ESC" or JOB.get("cancel")) and proc.poll() is None:
            proc.terminate()
            self.cancelled = True
        if event.type != "TIMER" and event.type != "ESC":
            return {"PASS_THROUGH"}
        while not self.q.empty():
            line = self.q.get().rstrip()
            try:
                d = json.loads(line)
                JOB.update(done=d["done"], total=d["total"], fps=d["fps"])
            except (ValueError, KeyError, TypeError):
                JOB["lines"] = (JOB["lines"] + [line])[-30:]
                print("gcframer:", line)
        for area in context.screen.areas:
            area.tag_redraw()
        if proc.poll() is None:
            return {"PASS_THROUGH"}
        context.window_manager.event_timer_remove(self.timer)
        JOB.update(proc=None, cancel=False)
        if getattr(self, "cancelled", False) or proc.returncode:
            self.failed()
        if getattr(self, "cancelled", False):
            self.report({"WARNING"}, f"gcframer: {self.bl_label} cancelled")
            return {"CANCELLED"}
        if proc.returncode:
            self.report({"ERROR"}, _failure("\n".join(JOB["lines"]), proc.returncode))
            return {"CANCELLED"}
        self.finished(context, self.out)
        return {"FINISHED"}


class GCF_OT_render_video(_RunGcframer, bpy.types.Operator):
    """Write the timeline and render the video with gcframer (Esc cancels)"""
    bl_idname = "gcframer.render_video"
    bl_label = "Render Video"

    def command(self, context, tl, out):
        g = context.scene.gcframer
        video = os.path.join(out, g.video_name or "video.mp4")
        root, ext = os.path.splitext(video)
        self.partial = f"{root}.partial{ext or '.mp4'}"     # replaces the video only when the render succeeds
        return ["render", tl, "-o", self.partial, "--backend", g.backend.lower(), "--progress-json"], video

    def finished(self, context, out):
        os.replace(self.partial, out)
        self.report({"INFO"}, f"gcframer: wrote {out}")

    def failed(self):
        if os.path.exists(self.partial):
            os.remove(self.partial)


class GCF_OT_preview_sheet(_RunGcframer, bpy.types.Operator):
    """Render a contact sheet (start, middle and end of every shot) and show it in an Image Editor"""
    bl_idname = "gcframer.preview_sheet"
    bl_label = "Contact Sheet"

    def command(self, context, tl, out):
        sheet = os.path.join(out, "sheet.png")
        return ["sheet", tl, "-o", sheet, "--backend", context.scene.gcframer.backend.lower()], sheet

    def finished(self, context, out):
        img = bpy.data.images.get("gcframer sheet")
        if img is None:
            img = bpy.data.images.load(out)
            img.name = "gcframer sheet"
        else:
            img.filepath = out
            img.reload()
        if not _show_image(context, img):
            self.report({"INFO"}, "gcframer: contact sheet loaded as image 'gcframer sheet' (open an Image Editor)")


def _show_image(context, img):
    """Show img in an Image Editor of the current screen, or else in the render window."""
    def find():
        for win in context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "IMAGE_EDITOR":
                    return area
    area = next((a for a in (context.screen.areas if context.screen else []) if a.type == "IMAGE_EDITOR"), None)
    if area is None and context.window is not None:
        with context.temp_override(window=context.window):
            bpy.ops.render.view_show("INVOKE_DEFAULT")       # the render window: a single Image Editor
        area = find()
    if area is None:
        return False
    area.spaces.active.image = img
    area.tag_redraw()
    return True


class GCF_OT_cancel(bpy.types.Operator):
    """Stop the running gcframer job"""
    bl_idname = "gcframer.cancel"
    bl_label = "Cancel"

    def execute(self, context):
        JOB["cancel"] = True
        return {"FINISHED"}


class GCF_OT_check_install(bpy.types.Operator):
    """Run gcframer --version"""
    bl_idname = "gcframer.check_install"
    bl_label = "Check gcframer"

    def execute(self, context):
        try:
            cmd = gcframer_command(context)
            p = subprocess.run(cmd + ["--version"], capture_output=True, text=True, timeout=60)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if p.returncode:
            self.report({"ERROR"}, (p.stderr or p.stdout).strip()[-300:])
            return {"CANCELLED"}
        self.report({"INFO"}, f"gcframer {p.stdout.strip()} ({' '.join(cmd)})")
        return {"FINISHED"}


class GCF_OT_add_effect(bpy.types.Operator):
    """Add an empty marking a fire (and its embers) for gcframer at the 3D cursor"""
    bl_idname = "gcframer.add_effect"
    bl_label = "gcframer Fire"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        bpy.ops.object.empty_add(type="SINGLE_ARROW", location=context.scene.cursor.location)
        o = context.active_object
        o.name = "Fire"
        o.gcframer.fire = o.gcframer.embers = True
        return {"FINISHED"}


# ------------------------------------------------------------------------------------------------ UI

class GCF_UL_shots(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index=0):
        row = layout.row(align=True)
        row.prop(item.gcframer, "include", text="")
        row.label(text=item.name, icon="MARKER_HLT" if item.select else "MARKER")
        row.label(text=f"{item.frame}")
        row.label(text=item.camera.name if item.camera else "(scene camera)", icon="CAMERA_DATA")


class GCF_PT_main(bpy.types.Panel):
    bl_label = "gcframer"
    bl_space_type, bl_region_type, bl_context = "PROPERTIES", "WINDOW", "output"

    def draw(self, context):
        g = context.scene.gcframer
        lay = self.layout
        lay.use_property_split = True
        lay.prop(g, "source")
        lay.prop(g, "output_dir")
        col = lay.column(align=True)
        col.prop(g, "width")
        col.prop(g, "height")
        lay.prop(g, "video_name")
        lay.prop(g, "audio")
        lay.prop(g, "backend")
        row = lay.row()
        row.active = g.source == "MARKERS"
        row.prop(g, "still_format")
        lay.use_property_split = False
        if JOB["proc"] is not None:
            f = JOB["done"] / JOB["total"] if JOB["total"] else 0.0
            row = lay.row()
            row.progress(factor=f, text=f"{JOB['label']}: {JOB['done']}/{JOB['total']}  {JOB['fps']:.0f} fps")
            row.operator("gcframer.cancel", text="", icon="X")
        row = lay.row(align=True)
        row.operator("gcframer.render_stills", icon="RENDER_STILL",
                     text="Render Scene Strips" if g.source == "SEQUENCER" else "Render Stills")
        row.prop(g, "skip_existing", text="Keep Existing")
        row = lay.row(align=True)
        row.operator("gcframer.preview_sheet", icon="IMAGE_DATA")
        row.operator("gcframer.render_video", icon="RENDER_ANIMATION")
        lay.operator("gcframer.write_timeline", icon="FILE_TEXT")


class GCF_PT_shots(bpy.types.Panel):
    bl_label = "Shots"
    bl_parent_id = "GCF_PT_main"
    bl_space_type, bl_region_type, bl_context = "PROPERTIES", "WINDOW", "output"

    @classmethod
    def poll(cls, context):
        return context.scene.gcframer.source == "MARKERS"

    def draw(self, context):
        scene, g = context.scene, context.scene.gcframer
        lay = self.layout
        if not scene.timeline_markers:
            lay.label(text="Add a marker at each shot's start (M), bind a camera (Ctrl+B)", icon="INFO")
            return
        lay.template_list("GCF_UL_shots", "", scene, "timeline_markers", g, "shot_index", rows=4)
        if not 0 <= g.shot_index < len(scene.timeline_markers):
            return
        marker = scene.timeline_markers[g.shot_index]
        s = marker.gcframer
        lay.use_property_split = True
        lay.prop(s, "still_offset")
        lay.prop(s, "move3d")
        if s.move3d != "OFF":
            lay.prop(s, "keep_dof")
            camera = marker.camera or scene.camera
            if s.keep_dof and camera is not None and camera.data.dof.use_dof:
                lay.label(text="Depth of field will be baked in", icon="ERROR")
        if s.move3d in ("DOLLY_IN", "DOLLY_OUT", "TRUCK_LEFT", "TRUCK_RIGHT", "CRANE_UP", "CRANE_DOWN"):
            lay.prop(s, "distance")
        elif s.move3d.startswith("ORBIT"):
            lay.prop(s, "angle")
        if s.move3d == "OFF":
            lay.prop(s, "move")
        if s.move3d == "OFF" and s.move == "CUSTOM":
            col = lay.column(align=True)
            col.prop(s, "zoom_start")
            col.prop(s, "zoom_end")
            lay.prop(s, "pan_start")
            lay.prop(s, "pan_end")
        lay.prop(s, "ease")
        lay.prop(s, "transition")
        lay.prop(s, "caption")


class GCF_PT_layers(bpy.types.Panel):
    bl_label = "Layers and Grade"
    bl_parent_id = "GCF_PT_main"
    bl_space_type, bl_region_type, bl_context = "PROPERTIES", "WINDOW", "output"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        scene, g = context.scene, context.scene.gcframer
        lay = self.layout
        for vl in scene.view_layers:
            row = lay.row()
            row.active = vl.use
            row.label(text=vl.name, icon="RENDERLAYERS")
            row.prop(vl.gcframer, "role", text="")
        lay.use_property_split = True
        lay.separator()
        lay.prop(g, "hide_overlays_in_plate")
        lay.prop(g, "max_overscan")
        lay.prop(g, "saturation")
        lay.prop(g, "grain")
        lay.prop(g, "grain_scale")
        col = lay.column(align=True)
        col.prop(g, "fade_in")
        col.prop(g, "fade_out")


class GCF_PT_effect(bpy.types.Panel):
    bl_label = "gcframer Effect"
    bl_space_type, bl_region_type, bl_context = "PROPERTIES", "WINDOW", "object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "EMPTY"

    def draw(self, context):
        e = context.object.gcframer
        lay = self.layout
        lay.label(text="The empty marks the base; its size sets the height", icon="INFO")
        lay.prop(e, "fire")
        lay.use_property_split = True
        col = lay.column()
        col.active = e.fire
        col.prop(e, "frames")
        col.prop(e, "mask")
        col.prop(e, "pivot")
        r = col.column(align=True)
        r.prop(e, "loop_start")
        r.prop(e, "loop_blend")
        col.prop(e, "color")
        col.prop(e, "glow")
        col.prop(e, "flicker")
        lay.use_property_split = False
        lay.prop(e, "embers")
        lay.use_property_split = True
        col = lay.column()
        col.active = e.embers
        col.prop(e, "ember_count")
        col.prop(e, "ember_density")
        col.prop(e, "ember_size")
        col.prop(e, "ember_color")


class GCF_PT_strip(bpy.types.Panel):
    bl_label = "gcframer"
    bl_space_type, bl_region_type, bl_category = "SEQUENCE_EDITOR", "UI", "Strip"

    @staticmethod
    def _strip(context):
        s = getattr(context, "active_strip", None) or getattr(context, "active_sequence_strip", None)
        if s is None:          # Blender 5: the sequencer shows the workspace's sequencer scene
            sc = getattr(context.workspace, "sequencer_scene", None) or context.scene
            ed = sc.sequence_editor if sc else None
            s = ed.active_strip if ed else None
        return s

    @classmethod
    def poll(cls, context):
        s = cls._strip(context)
        return s is not None and s.type == "SOUND"

    def draw(self, context):
        self.layout.use_property_split = True
        self.layout.prop(self._strip(context).gcframer, "role")


def _menu_add(self, context):
    self.layout.operator("gcframer.add_effect", icon="LIGHT_POINT")


CLASSES = (GCF_ShotSettings, GCF_LayerSettings, GCF_EffectSettings, GCF_StripSettings, GCF_SceneSettings,
           GCF_Preferences,
           GCF_OT_render_stills, GCF_OT_write_timeline, GCF_OT_render_video, GCF_OT_preview_sheet, GCF_OT_cancel,
           GCF_OT_check_install, GCF_OT_add_effect, GCF_UL_shots, GCF_PT_main, GCF_PT_shots, GCF_PT_layers,
           GCF_PT_effect, GCF_PT_strip)
STRIP = getattr(bpy.types, "Strip", None) or bpy.types.Sequence        # renamed in Blender 4.4


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.TimelineMarker.gcframer = PointerProperty(type=GCF_ShotSettings)
    bpy.types.ViewLayer.gcframer = PointerProperty(type=GCF_LayerSettings)
    bpy.types.Object.gcframer = PointerProperty(type=GCF_EffectSettings)
    bpy.types.Scene.gcframer = PointerProperty(type=GCF_SceneSettings)
    STRIP.gcframer = PointerProperty(type=GCF_StripSettings)
    bpy.types.VIEW3D_MT_add.append(_menu_add)


def unregister():
    if JOB["proc"] is not None:
        JOB["proc"].terminate()
        JOB["proc"] = None
    bpy.types.VIEW3D_MT_add.remove(_menu_add)
    for t in (bpy.types.TimelineMarker, bpy.types.ViewLayer, bpy.types.Object, bpy.types.Scene, STRIP):
        del t.gcframer
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
