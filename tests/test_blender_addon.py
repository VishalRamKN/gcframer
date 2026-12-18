"""The Blender add-on, run inside Blender. Set GCFRAMER_BLENDER to the blender executable (or put blender on the
PATH); skipped otherwise."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER = os.environ.get("GCFRAMER_BLENDER") or shutil.which("blender")


@pytest.mark.skipif(not BLENDER, reason="Blender not found (set GCFRAMER_BLENDER)")
def test_blender_addon(tmp_path):
    import cv2
    os.makedirs(tmp_path / "fire")
    for i in range(4):
        cv2.imwrite(str(tmp_path / "fire" / f"{i:04d}.png"), np.full((32, 16, 3), 60 * i, np.uint8))
    parent = tmp_path / "addon"
    parent.mkdir()
    os.symlink(os.path.join(ROOT, "blender"), parent / "gcframer_addon")
    env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    p = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                        os.path.join(ROOT, "tests", "blender", "addon_check.py"), "--", str(parent), str(tmp_path)],
                       capture_output=True, text=True, env=env, timeout=600)
    assert p.returncode == 0 and "ADDON CHECK OK" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]


@pytest.mark.skipif(not BLENDER, reason="Blender not found (set GCFRAMER_BLENDER)")
def test_blender_stills_preflight(tmp_path):
    """Missing inputs stop stills in both modes; valid marker inputs still render."""
    import cv2
    cv2.imwrite(str(tmp_path / "sample.png"), np.zeros((16, 16, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "flame_001.jpg"), np.zeros((16, 16, 3), np.uint8))
    parent = tmp_path / "addon"
    parent.mkdir()
    os.symlink(os.path.join(ROOT, "blender"), parent / "gcframer_addon")
    p = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                        os.path.join(ROOT, "tests", "blender", "preflight_check.py"), "--", str(parent), str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and "PREFLIGHT CHECK OK" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]


def _psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


@pytest.mark.skipif(not BLENDER, reason="Blender not found (set GCFRAMER_BLENDER)")
def test_blender_sequencer(tmp_path):
    """A sequencer edit converted to a timeline: gcframer's frames must match Blender's own render of the edit."""
    import cv2
    from gcframer import Renderer, Timeline, get_backend
    from gcframer.audio import prepare
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(0, 255, (180, 320, 3), dtype=np.uint8), (0, 0), 3)
    cv2.imwrite(str(tmp_path / "a.png"), cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=24:duration=3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "1", "-crf", "12", str(tmp_path / "clip.mp4")], check=True)
    for name, freq, sec in (("music", 300, 5), ("voice", 1000, 1)):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={sec}",
                        str(tmp_path / f"{name}.wav")], check=True)
    parent = tmp_path / "addon"
    parent.mkdir()
    os.symlink(os.path.join(ROOT, "blender"), parent / "gcframer_addon")
    p = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                        os.path.join(ROOT, "tests", "blender", "vse_check.py"), "--", str(parent), str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and "VSE CHECK OK" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]
    tl = Timeline.load(str(tmp_path / "out" / "timeline.json"))
    r = Renderer(tl, get_backend("cpu"))
    for f, min_db in ((5, 45), (30, 28), (70, 36), (104, 44), (115, 48)):   # 30: text, fonts rasterised differently
        ours = r.frame(f - 1)                                           # timeline frame 0 = scene frame 1
        theirs = cv2.imread(str(tmp_path / f"bl_{f:04d}.png"))[..., ::-1]
        db = _psnr(ours[2:-2, 2:-2], theirs[2:-2, 2:-2])     # Blender leaves a half-empty pixel row/column at edges
        print(f"frame {f}: {db:.1f} dB")
        cv2.imwrite(str(tmp_path / f"gc_{f:04d}.png"), ours[..., ::-1])
        assert db >= min_db, f"frame {f}: {db:.1f} dB (see {tmp_path})"
    mix, _ = prepare(tl, [(0, tl.frame_count)], str(tmp_path))
    assert os.path.getsize(mix) > 1000


@pytest.mark.skipif(not BLENDER, reason="Blender not found (set GCFRAMER_BLENDER)")
def test_blender_exr_stills_match_png(tmp_path):
    """EXR stills through the view LUT baked from the scene must give the frames PNG stills give."""
    pytest.importorskip("OpenEXR")
    from gcframer import Renderer, Timeline, get_backend
    from gcframer import exr
    parent = tmp_path / "addon"
    parent.mkdir()
    os.symlink(os.path.join(ROOT, "blender"), parent / "gcframer_addon")
    p = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                        os.path.join(ROOT, "tests", "blender", "exr_check.py"), "--", str(parent), str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and "EXR CHECK OK" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]
    ch = exr.read(str(tmp_path / "exr" / "stills" / "A__ViewLayer.exr"))
    z = exr.depth(ch)
    assert z is not None and z.shape == (180, 320) and 1 < float(z.min()) < 100          # the depth pass is there
    assert float(exr.color(ch)[..., :3].max()) > 1.0                                    # and highlights above 1
    frames = [Renderer(Timeline.load(str(tmp_path / f / "timeline.json")), get_backend("cpu")).frame(0)
              for f in ("png", "exr")]
    db = _psnr(frames[0], frames[1])
    print(f"EXR vs PNG stills: {db:.1f} dB")
    assert db > 50, f"EXR vs PNG stills: {db:.1f} dB"


@pytest.mark.skipif(not BLENDER, reason="Blender not found (set GCFRAMER_BLENDER)")
def test_blender_3d_moves_match_true_renders(tmp_path):
    """3D shots (a dolly preset and the camera's own animation): gcframer's last frame of each shot, reprojected
    from the stills, must match Blender's true render from that camera."""
    pytest.importorskip("OpenEXR")
    import cv2
    from gcframer import Renderer, Timeline, get_backend
    parent = tmp_path / "addon"
    parent.mkdir()
    os.symlink(os.path.join(ROOT, "blender"), parent / "gcframer_addon")
    p = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                        os.path.join(ROOT, "tests", "blender", "camera3d_check.py"), "--", str(parent), str(tmp_path)],
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0 and "CAMERA3D CHECK OK" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]
    tl = Timeline.load(str(tmp_path / "out" / "timeline.json"))
    r = Renderer(tl, get_backend("cpu"))
    for i, s in enumerate(tl.shots):
        f0, f1 = tl.frames_of(i)
        truth = cv2.imread(str(tmp_path / f"truth_{s.id}.png"))[..., ::-1]
        moved, still = _psnr(r.frame(f1 - 1), truth), _psnr(r.frame(f0), truth)
        print(f"{s.id}: {moved:.1f} dB (first frame {still:.1f} dB)")
        assert moved > 30 and moved > still + 10, f"{s.id}: {moved:.1f} dB, first frame {still:.1f} dB"


@pytest.mark.skipif(not BLENDER, reason="Blender not found (set GCFRAMER_BLENDER)")
def test_blender_3d_still_depth_of_field(tmp_path):
    parent = tmp_path / "addon"
    parent.mkdir()
    os.symlink(os.path.join(ROOT, "blender"), parent / "gcframer_addon")
    p = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                        os.path.join(ROOT, "tests", "blender", "dof_check.py"), "--", str(parent), str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and "DOF CHECK OK" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]


def test_addon_version_matches_package():
    tomllib = pytest.importorskip("tomllib")          # Python 3.11+
    import gcframer
    with open(os.path.join(ROOT, "blender", "blender_manifest.toml"), "rb") as f:
        assert tomllib.load(f)["version"] == gcframer.__version__
