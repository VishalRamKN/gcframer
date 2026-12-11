"""Tests. CPU tests run everywhere; GPU parity tests run when CuPy and an NVIDIA GPU are present."""
import os
import subprocess
import sys

import numpy as np
import pytest

from gcframer import Anim, Renderer, Timeline
from gcframer.backends import CPUBackend, get_backend
from gcframer.render import hash_noise, plate_transform

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(HERE, "..", "examples", "demo")


def _gpu():
    try:
        be = get_backend("gpu")
        return be
    except Exception:
        return None


GPU = _gpu()
needs_gpu = pytest.mark.skipif(GPU is None, reason="no CUDA GPU / CuPy")


@pytest.fixture(scope="session")
def demo_timeline():
    if not os.path.exists(os.path.join(DEMO, "assets", "dusk.png")):
        subprocess.check_call([sys.executable, os.path.join(HERE, "..", "examples", "make_demo_assets.py")])
    return Timeline.load(os.path.join(DEMO, "timeline.yaml"))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


# ---------------------------------------------------------------- timeline
def test_anim_constant_and_keys():
    assert Anim(2.5)(10) == 2.5
    a = Anim({"keys": [[0, 0], [2, 1]], "ease": "linear"})
    assert a(-1) == 0 and a(1) == pytest.approx(.5) and a(5) == 1
    s = Anim({"keys": [[0, 0], [2, 1]]})
    assert s(.5) < .25                       # smoothstep starts slow
    v = Anim({"keys": [[0, [0, 0]], [1, [2, 4]]], "ease": "linear"})
    assert np.allclose(v(.5), [1, 2])


def test_paintings_example_parses(demo_timeline):
    tl = Timeline.load(os.path.join(HERE, "..", "examples", "paintings", "timeline.yaml"))   # images not needed to parse
    assert [s.id for s in tl.shots] == ["sunset", "farrier", "dawn"] and tl.frame_count == 384


def test_timeline_sequencing(tmp_path):
    tl = Timeline({"fps": 10, "shots": [{"id": "a", "duration": 1.5}, {"id": "b", "duration": 2}]}, str(tmp_path))
    assert tl.frame_count == 35
    assert tl.shots[1].start == 1.5 and tl.frames_of(1) == (15, 35)
    assert tl.shot_at(1.49) == 0 and tl.shot_at(1.5) == 1


def test_timeline_errors(tmp_path):
    with pytest.raises(ValueError):
        Timeline({"shots": [{"id": "a"}]}, str(tmp_path))
    with pytest.raises(ValueError):
        Timeline({"shots": [{"id": "a", "duration": 1, "layers": [{"type": "particles"}]}]}, str(tmp_path))
    with pytest.raises(ValueError):
        Timeline({"shots": [{"id": "a", "duration": 1, "layers": [{"type": "nope"}]}]}, str(tmp_path))


def test_plate_transform_cover_fit():
    M = plate_transform(2560, 1440, 1920, 1080, 1.0, 0, 0)
    assert M[0, 0] == pytest.approx(.75) and M[0, 2] == pytest.approx(0)
    M = plate_transform(2000, 2000, 1920, 1080, 1.0, 0, 0)       # square plate: fits width, centred
    assert M[0, 0] == pytest.approx(.96) and M[1, 2] == pytest.approx(-420)
    M = plate_transform(2000, 2000, 1920, 1080, 1.0, 0, -1)      # pan to the top edge
    assert M[1, 2] == pytest.approx(0)
    M = plate_transform(2000, 2000, 1920, 1080, 1.0, 0, 1)       # pan to the bottom edge
    assert M[1, 2] == pytest.approx(-840)


# ---------------------------------------------------------------- rendering (CPU)
def test_cpu_render_demo(demo_timeline):
    r = Renderer(demo_timeline, CPUBackend())
    f = r.frame(0)
    assert f.shape == (1080, 1920, 3) and f.dtype == np.uint8
    assert f.mean() < 20                              # fading in from black
    mid = r.frame(demo_timeline.frames_of(1)[0] + 60)
    assert 10 < mid.mean() < 200
    fire = (mid[..., 0] > 200) & (mid[..., 2] < 170)  # bright orange flame pixels
    assert fire.sum() > 500


def test_hash_noise_is_standard_normal():
    n = hash_noise(np, 256, 256, 0, 7)
    assert abs(float(n.mean())) < .02 and abs(float(n.std()) - 1) < .02
    assert not np.array_equal(n, hash_noise(np, 256, 256, 0, 8))
    assert np.array_equal(n, hash_noise(np, 256, 256, 0, 7))


# ---------------------------------------------------------------- GPU parity
@needs_gpu
def test_gpu_noise_matches_cpu():
    a = hash_noise(np, 64, 96, 3, 11)
    b = GPU.to_host(hash_noise(GPU.xp, 64, 96, 3, 11))
    assert np.abs(a - b).max() < 1e-4


@needs_gpu
@pytest.mark.parametrize("interp", ["linear", "cubic", "lanczos"])
@pytest.mark.parametrize("border", ["constant", "replicate", "reflect"])
def test_gpu_warp_matches_opencv(interp, border):
    rng = np.random.default_rng(0)
    src = (rng.random((90, 120, 3)) * 255).astype(np.uint8)
    inv = np.array([[0.73, 0.0, -9.3], [0.0, 0.73, -4.1]])
    cpu = CPUBackend()
    a = cpu.warp(cpu.image(src, False), inv, (200, 150), interp, border)
    b = GPU.to_host(GPU.warp(GPU.image(src, False), inv, (200, 150), interp, border))
    # OpenCV snaps the sub-pixel position to 1/32 (worst on noise, ~0.003 mean for Lanczos); the kernel does not.
    # Exactness is checked against a float64 reference in test_gpu_lanczos_exact.
    assert np.abs(a - b).max() < 0.04 and np.abs(a - b).mean() < 0.006


def _lanczos_ref(src, inv, W, H):
    sh, sw, C = src.shape
    out = np.zeros((H, W, C))
    for y in range(H):
        for x in range(W):
            sx, sy = inv[0, 0] * x + inv[0, 2], inv[1, 1] * y + inv[1, 2]
            x0, y0 = int(np.floor(sx)), int(np.floor(sy))
            ws = []
            for f in (sx - x0, sy - y0):
                d = (f + 3 - np.arange(8)) * np.pi
                with np.errstate(invalid="ignore", divide="ignore"):
                    w = np.where(np.abs(d) < 1e-9, 1.0, np.sin(d / 4) * np.sin(d) / (d * d / 4))
                ws.append(w / w.sum())
            for j in range(8):
                for i in range(8):
                    yy, xx = y0 - 3 + j, x0 - 3 + i
                    if 0 <= yy < sh and 0 <= xx < sw:
                        out[y, x] += ws[0][i] * ws[1][j] * src[yy, xx]
    return out


@needs_gpu
def test_gpu_lanczos_exact():
    rng = np.random.default_rng(0)
    src = (rng.random((40, 50, 3)) * 255).astype(np.uint8)
    inv = np.array([[0.73, 0.0, -3.3], [0.0, 0.73, -2.1]])
    b = GPU.to_host(GPU.warp(GPU.image(src, False), inv, (30, 25), "lanczos", "constant"))
    assert np.abs(b - _lanczos_ref(src.astype(np.float64) / 255, inv, 30, 25)).max() < 1e-5


@needs_gpu
def test_gpu_premultiplied_warp():
    rng = np.random.default_rng(1)
    src = (rng.random((50, 60, 4)) * 255).astype(np.uint8)
    inv = np.array([[0.5, 0.0, 3.0], [0.0, 0.5, 2.0]])
    cpu = CPUBackend()
    a = cpu.warp(cpu.image(src, True), inv, (80, 70), "lanczos", "constant")
    b = GPU.to_host(GPU.warp(GPU.image(src, True), inv, (80, 70), "lanczos", "constant"))
    assert np.abs(a - b).max() < 0.03


@needs_gpu
def test_gpu_splat_and_blur_match_cpu():
    cpu = CPUBackend()
    px, py, pr = np.array([10.3, 50.0, 79.5]), np.array([12.0, 30.7, 59.0]), np.array([1.0, 3.4, 2.0])
    pc = np.array([[1, .5, .1], [.2, .3, 1], [1, 1, 1]])
    a = cpu.splat(60, 80, px, py, pr, pc)
    b = GPU.to_host(GPU.splat(60, 80, px, py, pr, pc))
    assert np.abs(a - b).max() < 1e-5
    a2 = cpu.blur(a, 3.0)
    b2 = GPU.to_host(GPU.blur(GPU.asarray(a), 3.0))
    assert np.abs(a2 - b2).max() < 1e-4


@needs_gpu
def test_gpu_frames_match_cpu(demo_timeline):
    rc, rg = Renderer(demo_timeline, CPUBackend()), Renderer(demo_timeline, GPU)
    for i in range(len(demo_timeline.shots)):
        f0, f1 = demo_timeline.frames_of(i)
        for g in (f0 + 2, (f0 + f1) // 2, f1 - 2):
            p = psnr(rc.frame(g), rg.frame(g))
            assert p > 45, f"shot {i} frame {g}: PSNR {p:.1f} dB"


# ---------------------------------------------------------------- groups, wipes, sequences, fit
def _solid(path, rgb, size=(64, 36)):
    import cv2
    cv2.imwrite(str(path), np.full((size[1], size[0], 3), rgb[::-1], np.uint8))


def test_group_crossfade_and_wipe(tmp_path):
    _solid(tmp_path / "red.png", (255, 0, 0))
    _solid(tmp_path / "blue.png", (0, 0, 255))
    d = {"width": 64, "height": 36, "fps": 10, "shots": [{"id": "a", "duration": 2, "layers": [
        {"type": "image", "src": "red.png"},
        {"type": "group", "opacity": {"keys": [[0, 0], [1, 1]], "ease": "linear"}, "layers": [{"type": "image", "src": "blue.png"}]}]}]}
    r = Renderer(Timeline(d, str(tmp_path)), CPUBackend())
    assert r.frame(0)[..., 0].mean() > 250 and r.frame(15)[..., 2].mean() > 250
    mid = r.frame(5)
    assert 110 < mid[..., 0].mean() < 145 and 110 < mid[..., 2].mean() < 145
    d["shots"][0]["layers"][1] = {"type": "group", "wipe": {"position": 0.5, "softness": 0.1},
                                  "layers": [{"type": "image", "src": "blue.png"}]}
    f = Renderer(Timeline(d, str(tmp_path)), CPUBackend()).frame(0)
    assert f[:, :20, 0].mean() > 250 and f[:, -20:, 2].mean() > 250     # red left, blue right


def test_image_sequence_and_contain(tmp_path):
    (tmp_path / "seq").mkdir()
    for i, c in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
        _solid(tmp_path / "seq" / f"{i:04d}.png", c, size=(64, 18))       # 32:9 frames
    d = {"width": 64, "height": 36, "fps": 10, "shots": [{"id": "a", "duration": 1, "layers": [
        {"type": "image", "src": "seq/*.png", "fit": "contain", "border": "constant"}]}]}
    r = Renderer(Timeline(d, str(tmp_path)), CPUBackend())
    f0, f1, f9 = r.frame(0), r.frame(1), r.frame(9)
    assert f0[18, 32, 0] > 250 and f1[18, 32, 1] > 250 and f9[18, 32, 2] > 250   # one file per frame, held at the end
    assert f0[:5].max() < 5 and f0[-5:].max() < 5                                    # letterbox bars


def test_frame_exact_shot_ownership(tmp_path):
    tl = Timeline({"fps": 24, "shots": [{"id": "a", "duration": 4.179}, {"id": "b", "duration": 1}]}, str(tmp_path))
    end_a = tl.frames_of(0)[1]                    # round(100.3) = 100
    assert tl.shot_at_frame(end_a - 1) == 0 and tl.shot_at_frame(end_a) == 1


# ---------------------------------------------------------------- text
def _text_tl(tmp_path, text_layer, grain=0.0, size=(320, 180)):
    _solid(tmp_path / "grey.png", (100, 100, 100))
    d = {"width": size[0], "height": size[1], "fps": 10, "grade": {"grain": grain},
         "shots": [{"id": "a", "duration": 2, "layers": [{"type": "image", "src": "grey.png"}, dict(type="text", **text_layer)]}]}
    return Timeline(d, str(tmp_path))


def test_text_timing_and_fade(tmp_path):
    from gcframer.render import text_alpha
    L = _text_tl(tmp_path, {"text": "Hi", "start": 0.5, "end": 1.5, "fade": 0.2}).shots[0].layers[1]
    assert text_alpha(L, 0.4, 2) == 0 and text_alpha(L, 1.5, 2) == 0
    assert text_alpha(L, 1.0, 2) == 1 and 0 < text_alpha(L, 0.55, 2) < 0.5
    r = Renderer(_text_tl(tmp_path, {"text": "Hi", "start": 0.5, "size": 0.3}), CPUBackend())
    assert r.frame(0).max() <= 101 and r.frame(10).max() == 255     # hidden before start, white text after


def test_text_after_grade_is_clean(tmp_path):
    """Top-level text goes on after the grain, so fully covered text pixels are exactly the text colour."""
    tl = _text_tl(tmp_path, {"text": "IIII", "size": 0.5, "color": [1, 0, 0]}, grain=0.05)
    f = Renderer(tl, CPUBackend()).frame(5)
    red = (f[..., 0] == 255) & (f[..., 1] == 0) & (f[..., 2] == 0)
    assert red.sum() > 500
    tl.shots[0].layers[1].graded = True                               # under the grade: grain on the letters too
    f2 = Renderer(tl, CPUBackend()).frame(5)
    assert ((f2[..., 0] == 255) & (f2[..., 1] == 0) & (f2[..., 2] == 0)).sum() < red.sum() // 2


def test_text_layers_stroke_shadow_backing(tmp_path):
    from gcframer.render import rasterize_text
    tl = _text_tl(tmp_path, {"text": "Ab\nCd", "size": 0.2, "position": [0.5, 0.5], "anchor": [0.5, 0.5],
                             "stroke": {"width": 0.02}, "shadow": {"offset": [0.02, 0.02], "blur": 0.01},
                             "backing": {"opacity": 0.5, "padding": [0.05, 0.05], "softness": 0.0}})
    L = tl.shots[0].layers[1]
    M, ox, oy = rasterize_text(L, 320, 180)
    assert all(M[..., k].max() > 0.9 for k in (0, 2, 3)) and M[..., 1].max() > 0.3
    assert M[..., 2].sum() > M[..., 3].sum() * 1.3                    # the outline is wider than the fill
    f = Renderer(tl, CPUBackend()).frame(5)
    assert f[90, 160].max() != 100 and abs(int(f[5, 5, 0]) - 100) <= 1   # drawn in the middle, nothing in the corner
    cx, cy = 160 + ox + M.shape[1] / 2, 90 + oy + M.shape[0] / 2
    assert abs(cx - 160) < 25 and abs(cy - 90) < 25                    # centred on its anchor


def test_text_errors_and_check(tmp_path, capsys):
    from gcframer.cli import main
    with pytest.raises(ValueError):
        _text_tl(tmp_path, {"size": 0.1})
    with pytest.raises(ValueError):
        _text_tl(tmp_path, {"text": "x", "align": "middle"})
    import yaml
    _solid(tmp_path / "grey.png", (100, 100, 100))
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump({"shots": [{"id": "a", "duration": 1, "layers": [
        {"type": "image", "src": "grey.png"}, {"type": "text", "text": "x", "font": "no_such_font.ttf"}]}]}))
    with pytest.raises(SystemExit):
        main(["check", str(p)])
    assert "no_such_font.ttf" in capsys.readouterr().out


def test_linear_and_float_images_rejected(tmp_path, capsys):
    import cv2
    import yaml
    from gcframer.render import read_image
    (tmp_path / "plate.hdr").write_bytes(b"not really an hdr")
    with pytest.raises(ValueError, match="other than OpenEXR"):
        read_image(str(tmp_path / "plate.hdr"))
    cv2.imwrite(str(tmp_path / "float.tiff"), np.full((8, 8, 3), 0.5, np.float32))
    with pytest.raises(ValueError, match="float32"):
        read_image(str(tmp_path / "float.tiff"))
    (tmp_path / "broken.png").write_bytes(b"not a png")
    with pytest.raises(ValueError, match="could not decode"):
        read_image(str(tmp_path / "broken.png"))
    with pytest.raises(ValueError, match="view LUT|OpenEXR"):          # an EXR without a view LUT
        Timeline({"shots": [{"id": "a", "duration": 1, "layers": [{"type": "image", "src": "plate.exr"}]}]},
                 str(tmp_path))
    with pytest.raises(ValueError, match="exposure and layer are for EXR"):
        _solid(tmp_path / "grey.png", (100, 100, 100))
        Timeline({"shots": [{"id": "a", "duration": 1, "layers": [{"type": "image", "src": "grey.png",
                                                                    "exposure": 1}]}]}, str(tmp_path))


# ------------------------------------------------------------------------------------------------ EXR and LUTs

def _write_exr(path, channels: dict):
    OpenEXR = pytest.importorskip("OpenEXR")
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {k: np.ascontiguousarray(v, np.float32) for k, v in channels.items()}) as f:
        f.write(str(path))


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _srgb_view_lut(path):
    from gcframer.lut import HI, LO, save_view_lut, shaper_grid
    lo, hi = LO, HI
    x = shaper_grid()
    r, g, b = np.meshgrid(x, x, x, indexing="ij")
    save_view_lut(str(path), _srgb(np.stack([r, g, b], -1)), lo, hi)


def test_exr_read_layers_and_depth(tmp_path):
    from gcframer import exr
    pytest.importorskip("OpenEXR")
    rgba = np.random.default_rng(0).uniform(0, 2, (6, 8, 4)).astype(np.float32)
    z = np.linspace(1, 9, 48, dtype=np.float32).reshape(6, 8)
    _write_exr(tmp_path / "plain.exr", {"RGBA": rgba})
    _write_exr(tmp_path / "multi.exr", {"ViewLayer.Combined": rgba, "ViewLayer.Depth.Z": z,     # Blender 4.x layout
                                        "Foreground.Combined": rgba * 0.5})
    ch = exr.read(str(tmp_path / "plain.exr"))
    assert np.allclose(exr.color(ch), rgba) and exr.depth(ch) is None
    ch = exr.read(str(tmp_path / "multi.exr"))
    with pytest.raises(ValueError, match="several render layers .Foreground, ViewLayer.: set `layer`"):
        exr.color(ch)
    assert np.allclose(exr.color(ch, "ViewLayer"), rgba)
    assert np.allclose(exr.color(ch, "Foreground"), rgba * 0.5)
    _write_exr(tmp_path / "one.exr", {"ViewLayer.Combined": rgba, "ViewLayer.Depth.Z": z})
    assert np.allclose(exr.color(exr.read(str(tmp_path / "one.exr"))), rgba)   # a single render layer: no need
    assert np.allclose(exr.depth(ch, "ViewLayer"), z)
    with pytest.raises(ValueError, match="no colour for layer 'Nope'"):
        exr.color(ch, "Nope")


def test_view_lut_matches_the_transform(tmp_path):
    from gcframer.lut import load
    _srgb_view_lut(tmp_path / "srgb.npz")
    lut = load(str(tmp_path / "srgb.npz"))
    x = np.random.default_rng(1).uniform(0, 1, (64, 64, 3)).astype(np.float32) ** 3      # mostly darks, like light
    err = np.abs(lut.apply(x) - _srgb(x)).max()
    assert err < 1.5 / 255, err                                                # well under one 8-bit level
    assert np.allclose(lut.apply(np.zeros((1, 1, 3), np.float32)), 0, atol=1e-6)
    assert np.allclose(lut.apply(np.full((1, 1, 3), 50.0, np.float32)), 1.0, atol=1e-6)     # highlights clip


def test_cube_lut(tmp_path):
    from gcframer.lut import load
    n = 5
    lines = ["TITLE \"swap red and blue, darken\"", f"LUT_3D_SIZE {n}"]
    for b in range(n):                    # red changes fastest
        for g in range(n):
            for r in range(n):
                lines.append(f"{b / (n - 1) * 0.5} {g / (n - 1) * 0.5} {r / (n - 1) * 0.5}")
    (tmp_path / "swap.cube").write_text("\n".join(lines))
    x = np.random.default_rng(2).uniform(0, 1, (8, 8, 3)).astype(np.float32)
    assert np.allclose(load(str(tmp_path / "swap.cube")).apply(x), x[..., ::-1] * 0.5, atol=1e-5)
    (tmp_path / "bad.cube").write_text("LUT_3D_SIZE 3\n0 0 0\n")
    with pytest.raises(ValueError, match="expected 27 entries"):
        load(str(tmp_path / "bad.cube"))


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_exr_layer_renders_through_view_lut(tmp_path, backend):
    if backend == "gpu" and GPU is None:
        pytest.skip("no GPU")
    pytest.importorskip("OpenEXR")
    lin = np.zeros((36, 64, 4), np.float32)
    lin[:, :32, :3], lin[:, 32:, :3] = 0.2, 4.0                  # a mid grey and a highlight above 1
    lin[..., 3] = 1.0
    lin[:18, :, :3] *= 0.5                                       # premultiplied: half-transparent top
    lin[:18, :, 3] = 0.5
    _write_exr(tmp_path / "plate.exr", {"RGBA": lin})
    _srgb_view_lut(tmp_path / "view.npz")
    _solid(tmp_path / "blue.png", (0, 0, 255))
    tl = Timeline({"fps": 24, "width": 64, "height": 36, "view_lut": "view.npz", "shots": [
        {"id": "a", "duration": 1, "layers": [{"type": "image", "src": "blue.png"},
                                              {"type": "image", "src": "plate.exr", "interp": "linear"}]},
        {"id": "b", "duration": 1, "layers": [{"type": "image", "src": "plate.exr", "exposure": -1,
                                               "interp": "linear"}]}]}, str(tmp_path))
    r = Renderer(tl, get_backend(backend))
    f = r.frame(0).astype(float)
    grey = _srgb(0.2) * 255
    assert abs(f[30, 10, 0] - grey) < 1.5 and abs(f[30, 50, 0] - 255) < 1      # opaque bottom: grey, clipped white
    expect = 0.5 * grey                                         # half-transparent over blue (straight alpha)
    assert abs(f[5, 10, 0] - expect) < 2 and abs(f[5, 10, 2] - (0.5 * grey + 0.5 * 255)) < 2, f[5, 10]
    g = r.frame(30).astype(float)                                # exposure -1: half the light
    assert abs(g[30, 10, 0] - _srgb(0.1) * 255) < 1.5, g[30, 10]
@needs_gpu
def test_gpu_text_matches_cpu(tmp_path):
    for pos in ([0.5, 0.5], {"keys": [[0, [0.3, 0.4]], [2, [0.7, 0.6]]], "ease": "linear"}):   # still, then moving (sub-pixel)
        tl = _text_tl(tmp_path, {"text": "Text\nlayer", "size": 0.12, "position": pos, "stroke": {"width": 0.004},
                                 "shadow": {"blur": 0.01}, "backing": {"opacity": 0.4}, "fade": 0.3}, grain=0.02, size=(640, 360))
        rc, rg = Renderer(tl, CPUBackend()), Renderer(tl, GPU)
        for g in (2, 7, 13):
            p = psnr(rc.frame(g), rg.frame(g))
            assert p > 45, f"frame {g}: PSNR {p:.1f} dB"


# ---------------------------------------------------------------- video
import shutil

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")


def _col(i):
    return ((i * 37) % 256, (i * 91 + 40) % 256, (i * 13 + 200) % 256)


def _clip(path, n=60, fps=30, size=(64, 36), alpha=False):
    """A lossless clip whose frame i is the solid colour _col(i) (with alpha 128 if asked)."""
    w, h = size
    c = 4 if alpha else 3
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba" if alpha else "rgb24",
                          "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgra" if alpha else "bgr0",
                          str(path)], stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(np.full((h, w, c), _col(i) + ((128,) if alpha else ()), np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0


@needs_ffmpeg
def test_video_reader_frame_exact(tmp_path):
    from gcframer.video import VideoReader
    _clip(tmp_path / "c.mkv")
    r = VideoReader(str(tmp_path / "c.mkv"))
    assert (r.fps, r.count, r.shape) == (30.0, 60, (36, 64, 3))
    for i in list(range(0, 60, 7)) + [5, 4, 59, 80, 0, 33]:          # forward, backwards, past the end
        assert tuple(r.frame(i)[0, 0]) == _col(min(i, 59)), i
    r.close()


def _video_tl(tmp_path, layer, fps=15, duration=3, bg=None):
    layers = ([{"type": "image", "src": "bg.png"}] if bg else []) + [dict(type="image", src="c.mkv", interp="linear", **layer)]
    return Timeline({"width": 64, "height": 36, "fps": fps, "grade": {"grain": 0},
                     "shots": [{"id": "a", "duration": duration, "layers": layers}]}, str(tmp_path))


@needs_ffmpeg
def test_video_layer_timing(tmp_path):
    _clip(tmp_path / "c.mkv")
    cases = [({}, lambda g: min(2 * g, 59)),                                  # 30 fps clip on a 15 fps timeline, held
             ({"video_start": 1.0}, lambda g: min(30 + 2 * g, 59)),
             ({"speed": 0.5}, lambda g: min(g, 59)),
             ({"loop": True}, lambda g: (2 * g) % 60)]
    for opts, want in cases:
        r = Renderer(_video_tl(tmp_path, opts), CPUBackend())
        for g in (0, 7, 29, 31, 44):
            assert tuple(r.frame(g)[18, 32]) == _col(want(g)), (opts, g)
        r.close()


@needs_ffmpeg
def test_video_alpha_composites(tmp_path):
    _solid(tmp_path / "bg.png", (255, 0, 0))
    _clip(tmp_path / "c.mkv", alpha=True)
    r = Renderer(_video_tl(tmp_path, {}, bg=True), CPUBackend())
    assert r._reader(r.tl.shots[0].layers[1]).channels == 4
    got = r.frame(0)[18, 32].astype(int)
    a = 128 / 255
    want = np.array(_col(0)) * a + np.array([255, 0, 0]) * (1 - a)
    assert np.abs(got - want).max() <= 2
    r.close()


@needs_ffmpeg
@pytest.mark.parametrize("name,args", [("a.mov", ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]),
                                       ("a.webm", ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p"])])
def test_video_alpha_codecs(tmp_path, name, args):
    """ProRes 4444 and VP9 WebM keep their alpha (VP9 alpha needs the libvpx decoder)."""
    from gcframer.video import VideoReader
    if subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x3080C0@0.5:s=64x36:r=30:d=1,format=rgba",
                       *args, str(tmp_path / name)]).returncode != 0:
        pytest.skip(f"ffmpeg cannot encode {name}")
    r = VideoReader(str(tmp_path / name))
    px = r.frame(5)[18, 32].astype(int)
    assert r.channels == 4 and abs(px[3] - 128) <= 3 and np.abs(px[:3] - [48, 128, 192]).max() <= 4
    r.close()


@needs_ffmpeg
def test_sequence_speed_and_loop(tmp_path):
    import cv2
    (tmp_path / "s").mkdir()
    for i in range(10):
        cv2.imwrite(str(tmp_path / "s" / f"{i:03d}.png"), np.full((36, 64, 3), _col(i)[::-1], np.uint8))
    d = {"width": 64, "height": 36, "fps": 10, "grade": {"grain": 0}, "shots": [{"id": "a", "duration": 3, "layers": [
        {"type": "image", "src": "s/*.png", "loop": True, "speed": 2, "interp": "linear"}]}]}
    r = Renderer(Timeline(d, str(tmp_path)), CPUBackend())
    for g in range(30):
        assert tuple(r.frame(g)[18, 32]) == _col((2 * g) % 10), g


@needs_gpu
@needs_ffmpeg
def test_gpu_video_matches_cpu(tmp_path):
    _clip(tmp_path / "c.mkv", size=(320, 180))
    d = {"width": 640, "height": 360, "fps": 24, "grade": {"grain": 0.02}, "shots": [{"id": "a", "duration": 2,
         "move": {"zoom": [1.0, 1.2], "pan": [[-0.5, 0], [0.5, 0]]}, "layers": [{"type": "image", "src": "c.mkv"}]}]}
    rc, rg = Renderer(Timeline(d, str(tmp_path)), CPUBackend()), Renderer(Timeline(d, str(tmp_path)), GPU)
    for g in (0, 11, 30, 47):
        assert psnr(rc.frame(g), rg.frame(g)) > 45, g
    rc.close(); rg.close()


@needs_ffmpeg
def test_check_reports_unreadable_video(tmp_path, capsys):
    from gcframer.cli import main
    import yaml
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump({"shots": [{"id": "a", "duration": 1, "layers": [{"type": "image", "src": "bad.mp4"}]}]}))
    with pytest.raises(SystemExit):
        main(["check", str(p)])
    assert "unreadable" in capsys.readouterr().out


# ---------------------------------------------------------------- output
def _decode_rgb(path, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=in_color_matrix=bt709:in_range=tv,format=rgb24",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def _tags(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=color_space,color_primaries,color_transfer,color_range", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout.strip()
    return out.split(",")


@needs_ffmpeg
def test_ffmpeg_output_is_bt709(tmp_path, demo_timeline):
    from gcframer.encode import Encoder
    r = Renderer(demo_timeline, CPUBackend())
    tl = demo_timeline
    e = Encoder(str(tmp_path / "o.mp4"), tl.width, tl.height, tl.fps, "x264")
    frames = [r.frame(g) for g in (30, 31, 32)]
    for f in frames:
        e.write(f)
    e.close()
    assert set(_tags(tmp_path / "o.mp4")) == {"tv", "bt709"}
    dec = _decode_rgb(tmp_path / "o.mp4", tl.width, tl.height)
    assert len(dec) == 3 and psnr(dec[1], frames[1]) > 35


@needs_gpu
def test_gpu_frame_copies_are_safe(demo_timeline):
    r = Renderer(demo_timeline, GPU)
    first = r.frame(10)
    keep = first.copy()
    for g in range(11, 40):                      # more frames than the GPU backend's buffer ring (16)
        r.frame(g)
    assert np.array_equal(first, keep)


def _has_pynvvc():
    from gcframer.encode import gpu_encoder_available
    return GPU is not None and gpu_encoder_available()


@needs_gpu
@needs_ffmpeg
def test_gpu_encoder_frames_and_quality(tmp_path, demo_timeline):
    """Encoding straight from GPU memory: every frame, in order (incl. a crossfade), BT.709-tagged, close to the renderer."""
    if not _has_pynvvc():
        pytest.skip("PyNvVideoCodec / NVENC not available")
    from gcframer.encode import GPUEncoder
    tl = demo_timeline
    f0, _ = tl.frames_of(1)
    frames = range(f0 - 20, f0 + 20)              # across the first crossfade
    r = Renderer(tl, GPU)
    e = GPUEncoder(str(tmp_path / "g.mp4"), tl.width, tl.height, tl.fps)
    for g in frames:
        e.write_gpu(r.frame_gpu(g))
    e.close()
    assert set(_tags(tmp_path / "g.mp4")) == {"tv", "bt709"}
    dec = _decode_rgb(tmp_path / "g.mp4", tl.width, tl.height)
    assert len(dec) == len(frames)
    for i, g in enumerate(frames):
        if i % 7 == 0:
            assert psnr(dec[i], r.frame(g)) > 35, g


@needs_gpu
@needs_ffmpeg
def test_cli_render_uses_gpu_encoder(tmp_path, capsys):
    if not _has_pynvvc():
        pytest.skip("PyNvVideoCodec / NVENC not available")
    from gcframer.cli import main
    main(["render", os.path.join(DEMO, "timeline.yaml"), "-o", str(tmp_path / "c.mp4"), "--frames", "0:24", "--backend", "gpu", "-q"])
    out = capsys.readouterr().out
    assert "from GPU memory" in out and "24 frames" in out


# ------------------------------------------------------------------------------------------------ audio

def _tone(path, freq, seconds):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000",
                    "-t", str(seconds), "-ac", "2", str(path)], check=True)


def _pcm(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "48000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def _band(x, freq, t0, t1, rate=48000):
    """Amplitude of one frequency in [t0, t1) seconds."""
    seg = x[int(t0 * rate):int(t1 * rate)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    k = int(round(freq * len(seg) / rate))
    return spec[k - 2:k + 3].max() / (len(seg) / 4)


def _audio_tl(tmp_path, audio, shots=None):
    from gcframer.timeline import Timeline
    _solid(tmp_path / "grey.png", (100, 100, 100))
    shots = shots or [{"id": "a", "duration": 4, "layers": [{"type": "image", "src": "grey.png"}]}]
    return Timeline({"fps": 24, "width": 64, "height": 36, "audio": audio, "shots": shots}, str(tmp_path))


def test_audio_tracks_parse(tmp_path):
    _tone(tmp_path / "a.wav", 440, 2)
    shots = [{"id": "a", "duration": 2, "layers": [{"type": "image", "src": "grey.png"}]},
             {"id": "b", "duration": 2, "audio": [{"src": "a.wav", "start": 0.5, "volume": 0.5}],
              "layers": [{"type": "image", "src": "grey.png"}]}]
    tl = _audio_tl(tmp_path, [{"src": "a.wav", "voice": True}, {"src": "a.wav", "duck": True, "loop": True}], shots)
    assert [round(t.start, 3) for t in tl.audio_tracks] == [0, 0, 2.5]
    assert tl.audio_tracks[1].duck["ratio"] == 8 and tl.audio_tracks[2].volume == 0.5
    assert _audio_tl(tmp_path, "a.wav").audio_tracks[0].plain
    for bad in ({"src": "a.wav", "gain": 2}, {"src": "a.wav", "voice": True, "duck": True}, {"volume": 1}):
        with pytest.raises(ValueError):
            _audio_tl(tmp_path, [bad])
    with pytest.raises(ValueError, match="only for video"):
        _audio_tl(tmp_path, None, [{"id": "a", "duration": 1, "layers": [{"type": "image", "src": "grey.png", "audio": True}]}])


def test_audio_mix_delay_volume_and_ducking(tmp_path):
    from gcframer.audio import prepare
    _tone(tmp_path / "music.wav", 300, 6)
    _tone(tmp_path / "voice.wav", 1000, 1)
    tl = _audio_tl(tmp_path, [{"src": "music.wav", "duck": True, "volume": [[0, 0.0], [1, 1.0]]},
                              {"src": "voice.wav", "start": 2.0, "voice": True}])
    path, off = prepare(tl, [(0, tl.frame_count)], str(tmp_path))
    x = _pcm(path)
    assert off == 0 and abs(len(x) / 48000 - 4.0) < 0.01                # padded/trimmed to the timeline
    m = [_band(x, 300, t, t + 0.25) for t in (0.0, 1.5, 2.4, 3.6)]       # music: ramps up, ducks under the voice
    v = [_band(x, 1000, t, t + 0.25) for t in (1.5, 2.4)]
    assert m[0] < 0.3 * m[1], m
    # the voice tone is 0.088 per channel (a mono sine upmixed): 20*log10(0.0625 rms / 0.03) * (1 - 1/8) = 5.6 dB
    assert 0.45 * m[1] < m[2] < 0.6 * m[1] and m[3] > 0.8 * m[1], m
    assert v[0] < 0.002 and v[1] > 0.1, v                                 # the voice starts at 2 s (tone peak 0.125)


def test_audio_mix_is_deterministic(tmp_path):
    """ffmpeg's sidechaincompress + amix graph dropped the ducked track after the voice ended in ~1 run in 15."""
    from gcframer.audio import AudioTrack, mix
    _tone(tmp_path / "music.wav", 300, 3)
    _tone(tmp_path / "voice.wav", 1000, 0.5)
    tracks = [AudioTrack.parse({"src": "music.wav", "duck": True, "fade_out": 0.5}, str(tmp_path)),
              AudioTrack.parse({"src": "voice.wav", "start": 1.0, "voice": True}, str(tmp_path))]
    digests = set()
    for k in range(15):
        mix(tracks, 3.0, str(tmp_path / f"m{k}.wav"))
        x = _pcm(tmp_path / f"m{k}.wav")
        assert _band(x, 300, 2.0, 2.4) > 0.05                 # the music is back after the voice
        digests.add(x.tobytes())
    assert len(digests) == 1


def test_audio_ranges_joined(tmp_path):
    from gcframer.audio import prepare
    _tone(tmp_path / "a.wav", 440, 1)
    _tone(tmp_path / "b.wav", 880, 1)
    shots = [{"id": s, "duration": 1, "layers": [{"type": "image", "src": "grey.png"}]} for s in "abc"]
    tl = _audio_tl(tmp_path, [{"src": "a.wav"}, {"src": "b.wav", "start": 2}], shots)
    path, _ = prepare(tl, [tl.frames_of(0), tl.frames_of(2)], str(tmp_path))    # shots a and c only
    x = _pcm(path)
    assert abs(len(x) / 48000 - 2.0) < 0.01
    assert _band(x, 440, 0.2, 0.8) > 0.1 and _band(x, 880, 1.2, 1.8) > 0.1 and _band(x, 440, 1.2, 1.8) < 0.002


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_render_keeps_audio_for_several_shots(tmp_path, backend):
    if backend == "gpu" and GPU is None:
        pytest.skip("no GPU")
    import yaml
    from gcframer.cli import main
    _tone(tmp_path / "a.wav", 440, 1)          # shorter than the video: must not cut it
    _solid(tmp_path / "grey.png", (100, 100, 100))
    shots = [{"id": s, "duration": 1, "layers": [{"type": "image", "src": "grey.png"}]} for s in "abc"]
    p = tmp_path / "t.yaml"
    size = (64, 36) if backend == "cpu" else (320, 180)                   # NVENC refuses very small frames
    p.write_text(yaml.safe_dump({"fps": 24, "width": size[0], "height": size[1], "audio": "a.wav", "shots": shots}))
    out = tmp_path / "o.mp4"
    main(["render", str(p), "-o", str(out), "--shots", "a,c", "--backend", backend, "-q"]
         + (["--codec", "x264"] if backend == "cpu" else []))        # gpu: NVENC straight from GPU memory
    info = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0",
                           str(out)], capture_output=True, text=True).stdout.split()
    kinds = {k.split(",")[0]: float(k.split(",")[1]) for k in info}
    assert set(kinds) == {"video", "audio"} and abs(kinds["video"] - 2.0) < 0.05 and abs(kinds["audio"] - 2.0) < 0.1, kinds


def test_video_layer_audio(tmp_path):
    from gcframer.audio import prepare
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=24:duration=3",
                    "-f", "lavfi", "-i", "sine=frequency=600:sample_rate=48000:duration=3", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(tmp_path / "clip.mp4")], check=True)
    shots = [{"id": "a", "duration": 1, "layers": [{"type": "image", "src": "grey.png"}]},
             {"id": "b", "duration": 1.5, "layers": [{"type": "image", "src": "clip.mp4", "video_start": 1.0,
                                                      "audio": {"volume": 0.5, "fade_out": 0.1}}]}]
    tl = _audio_tl(tmp_path, None, shots)
    t = tl.audio_tracks[0]
    assert (t.start, t.offset, t.duration, t.volume) == (1.0, 1.0, 1.5, 0.5)
    x = _pcm(prepare(tl, [(0, tl.frame_count)], str(tmp_path))[0])
    assert _band(x, 600, 0.2, 0.8) < 0.002 and _band(x, 600, 1.3, 2.0) > 0.03   # the clip's sound from shot b on


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_move_offset_and_transparent_border(tmp_path, backend):
    if backend == "gpu" and GPU is None:
        pytest.skip("no GPU")
    from gcframer.timeline import Timeline
    _solid(tmp_path / "red.png", (255, 0, 0), (64, 36))
    _solid(tmp_path / "blue.png", (0, 0, 255), (64, 36))
    tl = Timeline({"fps": 24, "width": 64, "height": 36, "shots": [{"id": "a", "duration": 1, "layers": [
        {"type": "image", "src": "blue.png"},
        {"type": "image", "src": "red.png", "border": "constant", "interp": "linear",
         "move": {"offset": [[0.5, 0], [0.5, 0]]}}]}]}, str(tmp_path))
    f = Renderer(tl, get_backend(backend)).frame(0)
    assert (f[18, 8] == [0, 0, 255]).all() and (f[18, 56] == [255, 0, 0]).all()   # shifted right; blue shows left


def test_cli_lut_from_ocio(tmp_path):
    """gcframer lut bakes a view LUT from an OpenColorIO config (here OCIO's built-in CG config)."""
    pytest.importorskip("PyOpenColorIO")
    from gcframer.cli import main
    from gcframer.lut import load
    out = tmp_path / "v.npz"
    main(["lut", "-o", str(out), "--config", "ocio://cg-config-latest", "--display", "sRGB - Display",
          "--view", "Un-tone-mapped", "--source", "Linear Rec.709 (sRGB)"])
    lut = load(str(out))
    x = np.random.default_rng(3).uniform(0, 1, (32, 32, 3)).astype(np.float32) ** 2.2
    err = np.abs(lut.apply(x) - _srgb(x)).max()            # un-tone-mapped sRGB from linear Rec.709: the sRGB curve
    assert err < 2 / 255, err


def test_parallel_frames_match_single_process(demo_timeline):
    """Worker processes render the same frames, in order, as one Renderer does (crossing a shot boundary)."""
    from gcframer.parallel import ParallelFrames
    tl = demo_timeline
    r = Renderer(tl, CPUBackend())
    cut = tl.frames_of(1)[0]
    ranges = [(cut - 7, cut + 6), (2, 5)]
    want = [r.frame(g) for a, b in ranges for g in range(a, b)]
    with ParallelFrames(tl, 3, chunk=4) as pf:
        got = list(pf.frames(ranges))
    assert len(got) == len(want)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)
