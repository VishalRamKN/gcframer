"""3D camera moves (camera3d): exact geometry on synthetic scenes, path interpolation, and a render end to end."""
import math
import os

import cv2
import numpy as np
import pytest

from gcframer.backends import CPUBackend
from gcframer.camera3d import (FILL, NONE, NORMAL, Camera, CameraPath, CameraRig, anchor_point, mesh_from_depth,
                               rasterize)
from gcframer.render import Renderer
from gcframer.timeline import Timeline

W, H, F = 160, 96, 100.0


def cam(pos=(0, 0, 0), yaw=0.0, pitch=0.0, f=F, center=None, size=(W, H)):
    """Camera at pos looking down -Z (world), turned by yaw (about +Y) then pitch (about +X), in degrees."""
    a, b = math.radians(yaw), math.radians(pitch)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = Ry @ Rx, pos
    c = center or (size[0] / 2, size[1] / 2)
    return Camera(M, (f, f), c)


def grid(w=W, h=H):
    v, u = np.mgrid[0:h, 0:w] + 0.5
    return u, v


def test_plane_shift_is_f_t_over_z():
    for z, tx, ty in ((4.0, 0.1, 0.0), (2.5, -0.07, 0.05), (10.0, 0.3, -0.2)):
        mesh = mesh_from_depth(np.full((H, W), z))
        mx, my, cov = rasterize(mesh, cam(), cam((tx, ty, 0)), (W, H))
        u, v = grid()
        inner = cov & (u > 8) & (u < W - 8) & (v > 8) & (v < H - 8)
        assert inner.sum() > 0.7 * W * H
        # camera right by tx: the scene moves left by f*tx/z px, so output x samples the still at x + f*tx/z
        assert np.abs(mx - (u + F * tx / z))[inner].max() < 1e-3
        assert np.abs(my - (v - F * ty / z))[inner].max() < 1e-3


def test_dolly_scales_about_the_centre():
    z, dz = 5.0, 1.0                                           # forward by dz: a plane at z grows by z / (z - dz)
    mesh = mesh_from_depth(np.full((H, W), z))
    mx, my, cov = rasterize(mesh, cam(), cam((0, 0, -dz)), (W, H))
    u, v = grid()
    k = (z - dz) / z
    assert cov.all()
    assert np.abs(mx - (W / 2 + (u - W / 2) * k)).max() < 1e-3
    assert np.abs(my - (H / 2 + (v - H / 2) * k)).max() < 1e-3


def homography(ref, tgt):
    K = lambda c: np.array([[c.focal[0], 0, -c.center[0]], [0, -c.focal[1], -c.center[1]], [0, 0, -1.0]])
    R0, R1 = ref.matrix[:3, :3], tgt.matrix[:3, :3]
    return K(ref) @ R0.T @ R1 @ np.linalg.inv(K(tgt))          # target pixel -> reference pixel


@pytest.mark.parametrize("yaw,pitch,f1", [(3.0, 0.0, F), (-2.0, 1.5, F), (0.0, 0.0, 130.0), (2.0, -1.0, 80.0)])
def test_rotation_and_zoom_are_a_homography_at_any_depth(yaw, pitch, f1):
    rng = np.random.default_rng(1)
    Z = np.where(np.arange(W)[None, :] < W // 2, 3.0, 9.0) * np.ones((H, 1))     # two planes: depth is irrelevant
    Z[:10] = 1e10                                                                # and some sky
    Z = Z + rng.uniform(0, 1e-3, Z.shape) * (Z < 1e9)
    ref, tgt = cam(), cam(yaw=yaw, pitch=pitch, f=f1)
    mesh = mesh_from_depth(Z, fill=True)
    mx, my, cov = rasterize(mesh, ref, tgt, (W, H))
    u, v = grid()
    Hm = homography(ref, tgt)
    p = np.stack([u, v, np.ones_like(u)], -1) @ Hm.T
    ex, ey = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    inside = cov & (ex > 1) & (ex < W - 1) & (ey > 1) & (ey < H - 1)
    assert inside.mean() > 0.5
    assert np.abs(mx - ex)[inside].max() < 2e-3 and np.abs(my - ey)[inside].max() < 2e-3


def test_sky_ignores_translation():
    mesh = mesh_from_depth(np.full((H, W), 1e10))
    mx, my, cov = rasterize(mesh, cam(), cam((5.0, 2.0, -3.0)), (W, H))
    u, v = grid()
    assert cov.all() and np.abs(mx - u).max() < 1e-3 and np.abs(my - v).max() < 1e-3


def test_parallax_near_over_far_and_fill():
    Z = np.full((H, W), 10.0)
    Z[30:60, 60:100] = 2.0                                     # a near box in front of a far wall
    mesh = mesh_from_depth(Z)                                  # opaque: fill on
    assert (mesh.flags == FILL).any() and not (mesh.flags == NONE).any()
    t = 0.1
    mx, my, cov = rasterize(mesh, cam(), cam((t, 0, 0)), (W, H))
    assert cov[:, :W - 2].all()                                # the gap left behind the box is filled
    near_shift, far_shift = F * t / 2.0, F * t / 10.0          # 5 px and 1 px
    u, v = grid()
    assert abs(mx[45, 80] - (u[45, 80] + near_shift)) < 1e-3   # inside the box (it moved left by 5 px)
    assert abs(mx[10, 20] - (u[10, 20] + far_shift)) < 1e-3    # the wall
    # just right of the box's new right edge, the wall shows (disocclusion filled from the wall side)
    assert 99.5 <= mx[45, 97] <= 100.5                         # stretched between the box edge and the wall
    # without fill the gap is a hole
    m2 = mesh_from_depth(Z, fill=False)
    _, _, cov2 = rasterize(m2, cam(), cam((t, 0, 0)), (W, H))
    assert not cov2[45, 95:99].all() and cov2[10, 20]


def test_edges_take_depth_from_covered_pixels():
    Z = np.full((H, W), 1e10)
    Z[20:40, 20:40] = 3.0
    alpha = np.zeros((H, W), np.float32)
    alpha[20:40, 20:40] = 1.0
    alpha[19, 20:40] = alpha[40, 20:40] = 0.4                  # anti-aliased rows with wrong (sky) depth
    mesh = mesh_from_depth(Z, alpha)
    assert np.all(mesh.depth[19, 22:38] == 3.0) and np.all(mesh.depth[40, 22:38] == 3.0)
    assert np.isinf(mesh.depth[60, 60]) and (mesh.flags[60, 60] == NONE).all()   # far from the object: nothing
    assert (mesh.flags[25, 25] == NORMAL).all()


def test_behind_the_camera_is_dropped():
    Z = np.full((H, W), 1.0)
    mesh = mesh_from_depth(Z)
    mx, my, cov = rasterize(mesh, cam(), cam((0, 0, -1.5)), (W, H))   # the camera went through the plane
    assert not cov.any()


def test_camera_path_interpolation():
    a, b = cam(f=100.0), cam(pos=(2, 0, -4), yaw=90.0, f=400.0)
    p = CameraPath([(0.0, a), (2.0, b)])
    m = p.at(1.0)
    assert np.allclose(m.matrix[:3, 3], [1, 0, -2])
    assert np.allclose(m.matrix[:3, :3], cam(yaw=45.0).matrix[:3, :3], atol=1e-9)    # slerp
    assert m.focal[0] == pytest.approx(200.0)                                          # log space
    assert np.allclose(p.at(-1).matrix, a.matrix) and np.allclose(p.at(9).matrix, b.matrix)
    e = CameraPath([(0.0, a), (2.0, b)], ease=1.0)
    assert e.at(0.5).matrix[0, 3] == pytest.approx(2 * (0.25 ** 2 * (3 - 0.5)))       # smoothstep(0.25)


def test_rig_parse_and_proxy_scaling():
    M = cam(pos=(0, 1, 2)).matrix
    rig = CameraRig({"reference": {"matrix": M.ravel().tolist(), "focal": 200, "size": [320, 180]},
                     "path": [[0, M.tolist(), 150], {"t": 2, "matrix": M.ravel().tolist(), "focal": [160, 160]}]},
                    (240, 135))
    assert rig.reference.center == (160.0, 90.0)
    assert rig.path.at(0).center == (120.0, 67.5) and rig.path.at(0).focal == (150.0, 150.0)
    half = rig.reference_for(160, 90)
    assert half.focal == (100.0, 100.0) and half.center == (80.0, 45.0)
    with pytest.raises(ValueError, match="aspect"):
        rig.reference_for(160, 160)
    with pytest.raises(ValueError, match="size"):
        CameraRig({"reference": {"matrix": M.ravel().tolist(), "focal": 200}}, (240, 135))


def test_anchor_point_unprojects():
    Z = np.full((H, W), 4.0)
    p, z = anchor_point(mesh_from_depth(Z), cam(), W / 2, H / 2)
    assert np.allclose(p, [0, 0, -4]) and z == 4.0


def _scene(tmp_path, move_x=0.1, embers=False):
    """A textured still with a near box over a far wall, as PNG + .npy depth, and a truck move."""
    rng = np.random.default_rng(3)
    tex = cv2.resize(rng.uniform(0, 1, (H // 4, W // 4, 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    Z = np.full((H, W), 10.0, np.float32)
    Z[30:60, 60:100] = 2.0
    tex[30:60, 60:100] = tex[30:60, 60:100] * 0.3 + 0.6
    img = np.clip(tex * 255 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "still.png"), img[..., ::-1])
    np.save(tmp_path / "still_z.npy", Z)
    M0, M1 = cam().matrix, cam((move_x, 0, 0)).matrix
    d = {"width": W, "height": H, "fps": 10, "shots": [{
        "id": "a", "duration": 1.0,
        "camera": {"reference": {"matrix": M0.ravel().tolist(), "focal": F, "size": [W, H]},
                   "path": [[0, M0.ravel().tolist(), F], [1, M1.ravel().tolist(), F]]},
        "layers": [{"src": "still.png", "depth": "still_z.npy", "interp": "cubic"}] +
                  ([{"type": "particles", "point": [0.0, 0.0, -10.0], "scale": 0.5, "count": 5}] if embers else [])}]}
    return d, img, Z


def test_render_truck_matches_exact_reprojection(tmp_path):
    d, img, Z = _scene(tmp_path)
    tl = Timeline(d, str(tmp_path))
    r = Renderer(tl, CPUBackend())
    f0 = r.frame(0)
    assert np.abs(f0[4:-4, 4:-4].astype(int) - img[4:-4, 4:-4]).max() <= 2      # frame 0: the still itself
    f = r.frame(9)                                                                 # t = 0.9: truck 0.09
    t = 0.09
    u, v = grid()
    far = cv2.remap(img.astype(np.float32), (u + F * t / 10 - 0.5).astype(np.float32),
                    (v - 0.5).astype(np.float32), cv2.INTER_CUBIC)
    m = np.zeros((H, W), bool)
    m[5:25, 10:50] = True                                                           # a wall patch
    err = np.abs(f[m].astype(float) - far[m])               # OpenCV's remap snaps positions to 1/32 px
    assert err.mean() < 0.5 and err.max() < 4.0
    near = cv2.remap(img.astype(np.float32), (u + F * t / 2 - 0.5).astype(np.float32),
                     (v - 0.5).astype(np.float32), cv2.INTER_CUBIC)
    m = np.zeros((H, W), bool)
    m[35:55, 62:90] = True                                                          # the box, moved left 4.5 px
    err = np.abs(f[m].astype(float) - near[m])
    assert err.mean() < 0.5 and err.max() < 4.0


def test_3d_point_projection_follows_the_camera(tmp_path):
    d, _, _ = _scene(tmp_path, embers=True)
    tl = Timeline(d, str(tmp_path))
    r = Renderer(tl, CPUBackend())
    s, L = tl.shots[0], tl.shots[0].layers[1]
    x, y, unit = r._place(L, {}, s, 0.5)                    # camera at x = 0.05: the point (on axis) moves left
    assert x == pytest.approx(W / 2 - F * 0.05 / 10) and y == pytest.approx(H / 2) and unit == pytest.approx(F / 10)


def test_3d_needs_a_camera(tmp_path):
    d, _, _ = _scene(tmp_path, embers=True)
    del d["shots"][0]["camera"]
    with pytest.raises(ValueError, match="no camera"):
        Timeline(d, str(tmp_path))
    d, _, _ = _scene(tmp_path)
    d["shots"][0]["layers"][0]["depth"] = True
    with pytest.raises(ValueError, match="EXR"):
        Timeline(d, str(tmp_path))


def _gpu():
    try:
        from gcframer.backends import get_backend
        be = get_backend("gpu")
        return be if be.name == "gpu" else None
    except Exception:
        return None


GPU = _gpu()
needs_gpu = pytest.mark.skipif(GPU is None, reason="no CUDA GPU / CuPy")


def _layered_scene(w=320, h=192):
    """An opaque plate (wall, floor, far box, sky) and a foreground layer with a soft-edged ball."""
    rng = np.random.default_rng(5)
    tex = cv2.resize(rng.uniform(0, 1, (h // 6, w // 6, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    tex[..., 3] = 1
    v, u = np.mgrid[0:h, 0:w] + 0.5
    Z = np.where(v < h * 0.55, 12.0, 1.6 * F * 2 / np.maximum(v - h * 0.5, 1))      # wall, then a floor
    Z[: h // 8] = 1e10                                                               # sky
    Z[h // 3:h // 2, w // 6:w // 3] = 7.0                                            # a far box
    r = np.hypot(u - w * 0.6, v - h * 0.5)
    a = np.clip((h * 0.2 - r) / 1.5, 0, 1).astype(np.float32)                        # ball, anti-aliased
    fg = tex.copy()
    fg[..., :3] = np.clip(fg[..., :3] * 0.5 + 0.4, 0, 1)
    fg[..., 3] = a
    Zf = np.where(a > 0.99, 3.0 + 0.002 * r, 1e10)
    Zf[(a > 0) & (a <= 0.99)] = 1e10                                                 # edge pixels: wrong depth
    return tex, Z.astype(np.float32), fg, Zf.astype(np.float32)


@needs_gpu
@pytest.mark.parametrize("move", ["truck", "orbit", "dolly_zoom", "crane"])
def test_gpu_matches_reference(move):
    from gcframer.backends import CPUBackend
    w, h = 320, 192
    plate, Zp, fg, Zf = _layered_scene(w, h)
    ref = cam(f=F * 2, size=(w, h))
    tgt = {"truck": cam((0.25, 0, 0), f=F * 1.6, size=(256, 144)),
           "orbit": cam((0.3, 0.05, 0.1), yaw=2.0, f=F * 1.6, size=(256, 144)),
           "dolly_zoom": cam((0, 0, 0.4), f=F * 1.8, size=(256, 144)),
           "crane": cam((0, 0.3, 0), pitch=-1.5, f=F * 1.6, size=(256, 144))}[move]
    cpu = CPUBackend()
    outs = {}
    for be in (cpu, GPU):
        B = be.asarray(np.zeros((144, 256, 3), np.float32))
        for img, Z in ((plate, Zp), (fg, Zf)):
            mesh = mesh_from_depth(Z, img[..., 3])
            m = be.mesh(mesh)
            mx, my, cov = be.reproject(m, ref, tgt, (256, 144))
            src = be.image((img * 65535).round().astype(np.uint16), premultiply=True)
            G = be.remap(src, mx, my, cov if be is cpu else cov, "cubic")
            B = be.over(B, G, None, 1.0, 1.0)
            if be is not cpu:
                mx, my, cov = (GPU.cp.asnumpy(a) for a in (mx, my, cov))
            outs.setdefault(be.name, []).append((mx, my, cov.astype(bool)))
        outs[be.name + "_img"] = np.asarray(be.to_host(B))
    for (mxc, myc, cc), (mxg, myg, cg) in zip(outs["cpu"], outs["gpu"]):
        assert (cc != cg).mean() < 2e-3                         # coverage: same pixels, up to float32 edge ties
        both = cc & cg
        dx = np.hypot(mxc - mxg, myc - myg)[both]
        assert np.mean(dx < 1e-2) > 0.995                       # sample positions agree (other ties: < 0.5 %)
    e = (outs["cpu_img"] - outs["gpu_img"]) ** 2
    assert 10 * np.log10(1 / max(e.mean(), 1e-12)) > 45


def test_uncovered_frame_is_reported(tmp_path):
    d, _, _ = _scene(tmp_path, move_x=3.0)                  # far beyond the still's edge
    r = Renderer(Timeline(d, str(tmp_path)), CPUBackend())
    r.frame(0)
    assert r.gaps == {}
    r.frame(9)
    gap, f0, f1 = r.gaps["a"]
    assert 0.1 < gap < 0.5 and f0 == f1 == 9
