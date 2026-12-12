"""Run Render Stills in Blender with broken and then fixed source inputs."""
import shutil
import sys
import wave
from pathlib import Path

import bpy

parent, work = sys.argv[sys.argv.index("--") + 1:][:2]
sys.path.insert(0, parent)
import gcframer_addon  # noqa: E402

gcframer_addon.register()
work = Path(work)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples, scene.cycles.use_denoising = 1, False
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 64, 64, 100
scene.frame_start, scene.frame_end = 1, 24
scene.timeline_markers.new("A", frame=1).camera = scene.camera
g = scene.gcframer


def blocked(*problems, ignored=()):
    reports = []
    try:
        gcframer_addon.render_stills(bpy.context, reports.append)
    except RuntimeError as exc:
        message = str(exc)
        assert all(problem in message for problem in problems), message
        assert not any(problem in message for problem in ignored), message
    else:
        raise AssertionError("Render Stills didn't report missing inputs")
    assert not reports, reports


bpy.ops.object.empty_add()
fire = bpy.context.object
fire.name = "Campfire"
fire.gcframer.fire = True
frames = work / "fire [test]"
frames.mkdir()
(frames / "directory.png").mkdir()  # A directory isn't a frame.
fire.gcframer.frames = str(frames)
fire.gcframer.mask = str(work / "missing-mask.png")
g.audio = str(work / "soundtrack.wav")
g.output_dir = str(work / "output")
blocked("Campfire: Frames matches no files", "Campfire mask", "Soundtrack", "soundtrack.wav")
assert not list((work / "output" / "stills").glob("*"))

# An unset Frames field on an enabled fire object intentionally stops rendering.
fire.gcframer.frames = ""
blocked("Campfire: Frames matches no files (not set)")
fire.gcframer.frames = str(frames)

# A real filename and a writable output allow rendering, including literal brackets in the frame directory.
shutil.copyfile(work / "sample.png", frames / "001.png")
fire.gcframer.mask, g.audio = "", ""
assert gcframer_addon.render_stills(bpy.context) == 1
assert len(list((work / "output" / "stills").glob("*.png"))) == 1

# An explicit glob accepts any matching file format supported by the CLI.
fire.gcframer.frames = str(work / "flame_*.jpg")
g.output_dir = str(work / "jpeg-glob")
assert gcframer_addon.render_stills(bpy.context) == 1
assert len(list((work / "jpeg-glob" / "stills").glob("*.png"))) == 1

# Sequencer: missing active media is caught; muted media and off-range strips aren't consumed.
g.source, g.output_dir = "SEQUENCER", str(work / "sequence")
ed = scene.sequence_editor_create()
strips = ed.strips if hasattr(ed, "strips") else ed.sequences
strips.new_image("Picture", str(work / "missing-picture.png"), channel=1, frame_start=1)
muted = strips.new_image("Muted", str(work / "ignored.png"), channel=2, frame_start=1)
muted.mute = True
strips.new_image("Outside range", str(work / "outside.png"), channel=4, frame_start=40)
sound_path = work / "deleted.wav"
with wave.open(str(sound_path), "wb") as sound:
    sound.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    sound.writeframes(b"\x00" * 16000)
strips.new_sound("Narration", str(sound_path), channel=3, frame_start=1)
sound_path.unlink()
Path(g.output_dir).touch()  # A file where a directory must be is portable across privileged test users.
blocked("Picture", "missing-picture.png", "Narration", "deleted.wav", "Output folder",
        ignored=("ignored.png", "outside.png", "Campfire"))
print("PREFLIGHT CHECK OK")
