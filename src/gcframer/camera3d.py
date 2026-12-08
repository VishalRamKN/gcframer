"""3D camera moves on stills with depth: cameras, camera paths, depth meshes and the reference rasterizer.

A shot with a `camera` block was rendered (by Blender, say) as stills from one reference camera, each with a
planar depth pass (distance along the view axis, as Cycles and EEVEE write it). Every frame, each depth layer is
reprojected to the shot's current camera: its pixels become a triangle mesh in 3D, the mesh is rasterized through
the current camera with a visibility buffer (nearest surface wins), and the still is sampled where each output pixel
lands. Near things move against far ones with true parallax.

Conventions (Blender's): a camera's matrix is camera-to-world; the camera looks down its -Z axis with +Y up.
Image coordinates are pixels, x right, y down, pixel centres at +0.5. Depth >= SKY (Blender writes 1e10 where
nothing was hit) is the sky: a direction, moved only by rotation and zoom.

The mesh: one vertex per still pixel centre, two triangles per square of four pixels. A triangle across a depth
jump (a silhouette) is cut, so near objects tear away from the background instead of stretching over it; on the
bottom layer (`fill`) it is kept as a fill triangle drawn behind everything else, which covers small disocclusions
with stretched neighbouring colour instead of a hole. Depth is only trusted where a pixel is fully covered: at
anti-aliased edges the depth pass holds one surface or the other, so partly transparent pixels take the depth of
the nearest fully covered neighbour.

This module is the reference implementation (numpy): exact, deterministic, slow-ish. The GPU backend runs the same
algorithm in CUDA.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SKY = 1e9            # depth at or beyond this is the sky (Blender: 1e10)
NONE, NORMAL, FILL = 0, 1, 2     # triangle flags


# ---------------------------------------------------------------------------------------------------------- cameras
def _matrix(m) -> np.ndarray:
    a = np.asarray(m, np.float64)
    if a.shape == (16,):
        a = a.reshape(4, 4)
    if a.shape == (3, 4):
        a = np.vstack([a, [0, 0, 0, 1]])
    if a.shape != (4, 4):
        raise ValueError("camera matrix must be 16 numbers or a 4x4 list (camera-to-world)")
    R = a[:3, :3]
    u, _, vt = np.linalg.svd(R)                 # drop scale and shear: a camera is a rotation and a position
    R = u @ vt
    if np.linalg.det(R) < 0:
        raise ValueError("camera matrix is mirrored")
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, a[:3, 3]
    return out


def _pair(v, what) -> tuple:
    if np.isscalar(v):
        return (float(v), float(v))
    v = tuple(float(x) for x in v)
    if len(v) != 2:
        raise ValueError(f"{what} must be a number or [x, y]")
    return v


@dataclass
class Camera:
    """A pinhole camera: pose (camera-to-world 4x4), focal lengths and principal point in pixels."""
    matrix: np.ndarray
    focal: tuple
    center: tuple

    @classmethod
    def parse(cls, d: dict, default_center) -> "Camera":
        if "matrix" not in d or "focal" not in d:
            raise ValueError("a camera needs `matrix` (camera-to-world, 16 numbers) and `focal` (pixels)")
        c = _pair(d["center"], "camera center") if "center" in d else tuple(map(float, default_center))
        f = _pair(d["focal"], "camera focal")
        if min(f) <= 0:
            raise ValueError("camera focal must be > 0")
        return cls(_matrix(d["matrix"]), f, c)

    def scaled(self, s: float) -> "Camera":
        """The same camera for an image s times as large."""
        return Camera(self.matrix, (self.focal[0] * s, self.focal[1] * s), (self.center[0] * s, self.center[1] * s))

    def project(self, P) -> tuple:
        """World points (N, 3) -> image positions (N, 2) and depth along the view axis (N,) (<= 0: behind)."""
        P = np.atleast_2d(np.asarray(P, np.float64))
        R, t = self.matrix[:3, :3], self.matrix[:3, 3]
        c = (P - t) @ R
        z = -c[:, 2]
        zs = np.where(np.abs(z) > 1e-12, z, 1e-12)
        x = self.center[0] + self.focal[0] * c[:, 0] / zs
        y = self.center[1] - self.focal[1] * c[:, 1] / zs
        return np.stack([x, y], 1), z

    def unproject(self, x, y, depth) -> np.ndarray:
        """Image position + planar depth -> world point (3,)."""
        d = np.array([(x - self.center[0]) / self.focal[0], -(y - self.center[1]) / self.focal[1], -1.0])
        return self.matrix[:3, :3] @ (d * depth) + self.matrix[:3, 3]


def _quat(R):
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def _rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _slerp(q0, q1, u):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + (q1 - q0) * u
    else:
        a = np.arccos(d)
        q = (np.sin((1 - u) * a) * q0 + np.sin(u * a) * q1) / np.sin(a)
    return q / np.linalg.norm(q)


class CameraPath:
    """Camera keys at times in seconds from the shot's start. Between keys: position linear, rotation by slerp,
    focal length in log space (an even zoom), principal point linear; `ease` (0..1) blends each segment's
    timing towards smoothstep. Held at the first and last key outside them."""

    def __init__(self, keys: list, ease: float = 0.0):
        if not keys:
            raise ValueError("a camera path needs at least one key")
        self.keys = sorted(keys, key=lambda k: k[0])
        self.ease = float(ease)
        self._q = [_quat(c.matrix[:3, :3]) for _, c in self.keys]

    def at(self, t: float) -> Camera:
        ks = self.keys
        if len(ks) == 1 or t <= ks[0][0]:
            return ks[0][1]
        if t >= ks[-1][0]:
            return ks[-1][1]
        i = next(i for i in range(1, len(ks)) if t < ks[i][0])
        (t0, a), (t1, b) = ks[i - 1], ks[i]
        u = (t - t0) / (t1 - t0)
        u = (1 - self.ease) * u + self.ease * u * u * (3 - 2 * u)
        M = np.eye(4)
        M[:3, :3] = _rot(_slerp(self._q[i - 1], self._q[i], u))
        M[:3, 3] = a.matrix[:3, 3] + (b.matrix[:3, 3] - a.matrix[:3, 3]) * u
        f = tuple(float(np.exp(np.log(fa) + (np.log(fb) - np.log(fa)) * u)) for fa, fb in zip(a.focal, b.focal))
        c = tuple(ca + (cb - ca) * u for ca, cb in zip(a.center, b.center))
        return Camera(M, f, c)


class CameraRig:
    """A shot's `camera` block: the reference camera the stills were rendered from, and the moving camera.

        camera:
          reference: {matrix: [16 numbers], focal: f or [fx, fy], center: [cx, cy], size: [W, H]}   # still pixels
          path:                                         # output pixels; center defaults to the frame's centre
            - {t: 0, matrix: [...], focal: 1400}
            - [6, [16 numbers], 1500]                   # short form: [t, matrix, focal]
          ease: 0.8
    """

    def __init__(self, d: dict, out_size):
        if "reference" not in d:
            raise ValueError("camera needs `reference` (the camera the stills were rendered from)")
        r = d["reference"]
        if "size" not in r:
            raise ValueError("camera reference needs `size` ([W, H] of the stills it describes)")
        self.ref_size = tuple(int(v) for v in r["size"])
        self.reference = Camera.parse(r, (self.ref_size[0] / 2, self.ref_size[1] / 2))
        W, H = out_size
        keys = []
        for k in d.get("path") or []:
            if isinstance(k, dict):
                kd, t = k, k.get("t", 0.0)
            else:
                if len(k) != 3:
                    raise ValueError("camera path keys are {t, matrix, focal[, center]} or [t, matrix, focal]")
                t, kd = k[0], {"matrix": k[1], "focal": k[2]}
            keys.append((float(t), Camera.parse(kd, (W / 2, H / 2))))
        if not keys:            # no path: the reference camera, framed for the output (same field of view per pixel)
            keys = [(0.0, Camera(self.reference.matrix, self.reference.focal, (W / 2, H / 2)))]
        self.path = CameraPath(keys, float(d.get("ease", 0.0)))

    def reference_for(self, w: int, h: int) -> Camera:
        """The reference camera for a still of w x h pixels (a proxy at another resolution scales with it)."""
        sx, sy = w / self.ref_size[0], h / self.ref_size[1]
        if abs(sx - sy) > 1e-3 * max(sx, sy):
            raise ValueError(f"still is {w}x{h} but the camera reference is {self.ref_size[0]}x{self.ref_size[1]} "
                             "(a different aspect ratio)")
        return self.reference.scaled(sx)


# ---------------------------------------------------------------------------------------------------------- meshes
@dataclass
class Mesh:
    """A depth layer's triangles: depth per still pixel (inf = sky), flags (h-1, w-1, 2) per triangle; opaque: the
    still has no transparency (a plate: anything it leaves uncovered shows the shot's background)."""
    depth: np.ndarray
    flags: np.ndarray
    opaque: bool = False

    @property
    def nbytes(self):
        return self.depth.nbytes + self.flags.nbytes


def mesh_from_depth(Z, alpha=None, cut: float = 0.03, fill=None, dilate: int = 2) -> Mesh:
    """Build a mesh from planar depth Z (h, w) and the still's alpha (h, w, or None = opaque).
    cut: relative depth jump that splits triangles; fill: keep split triangles as fill (default: opaque stills);
    dilate: pixels of depth carried from fully covered pixels into partly or fully transparent ones."""
    Z = np.asarray(Z, np.float64)
    if Z.ndim != 2:
        raise ValueError("depth must be one channel")
    if np.isnan(Z).any() or (Z <= 0).any():
        raise ValueError("depth must be positive (planar distance along the camera's view axis)")
    Z = np.where(Z >= SKY, np.inf, Z)
    opaque = alpha is None or bool((alpha > 0.999).all())
    if fill is None:
        fill = opaque
    if not opaque:
        Z = _dilate_depth(Z, alpha, dilate)
    h, w = Z.shape
    q = [Z[:-1, :-1], Z[:-1, 1:], Z[1:, :-1], Z[1:, 1:]]
    flags = np.zeros((h - 1, w - 1, 2), np.uint8)
    for k, (a, b, c) in enumerate(((0, 1, 2), (1, 3, 2))):
        z = np.stack([q[a], q[b], q[c]])
        sky = np.isinf(z)
        nan_ok = np.isnan(z).any(0)
        zmin, zmax = z.min(0), z.max(0)
        with np.errstate(invalid="ignore"):
            broken = (sky.any(0) & ~sky.all(0)) | (~sky.any(0) & (zmax > zmin * (1 + cut)))
        f = np.where(broken, FILL if fill else NONE, NORMAL).astype(np.uint8)
        f[nan_ok] = NONE
        if not opaque:                                       # fully transparent triangles draw nothing
            al = [alpha[:-1, :-1], alpha[:-1, 1:], alpha[1:, :-1], alpha[1:, 1:]]
            f[np.maximum.reduce([al[a], al[b], al[c]]) <= 1e-4] = NONE
        flags[..., k] = f
    return Mesh(np.where(np.isnan(Z), np.inf, Z).astype(np.float32), flags, opaque)


def _dilate_depth(Z, alpha, n):
    """Depth of partly/fully transparent pixels := the nearest (smallest) depth among fully covered neighbours,
    grown n pixels deep; beyond that NaN (no triangle)."""
    Z = Z.copy()
    have = alpha > 0.99
    Z[~have] = np.inf
    h, w = Z.shape
    for _ in range(n):
        P = np.pad(Z, 1, constant_values=np.inf)
        best = np.minimum.reduce([P[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                                  for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
        new = ~have & np.isfinite(best)
        Z[new] = best[new]
        have |= new
    sky_ok = alpha > 0.99
    Z[~have & ~sky_ok] = np.nan
    return Z


# ---------------------------------------------------------------------------------------------------------- raster
def project_mesh(mesh: Mesh, ref: Camera, cam: Camera):
    """Vertices (still pixel centres) -> target image positions (h, w, 2), target depth (h, w; inf for sky),
    and whether each is in front of the camera."""
    Z = mesh.depth.astype(np.float64)
    h, w = Z.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    d = np.stack([(u - ref.center[0]) / ref.focal[0], -(v - ref.center[1]) / ref.focal[1], -np.ones_like(u)], -1)
    sky = np.isinf(Z)
    R0, t0 = ref.matrix[:3, :3], ref.matrix[:3, 3]
    R1, t1 = cam.matrix[:3, :3], cam.matrix[:3, 3]
    Rr, tr = R1.T @ R0, R1.T @ (t0 - t1)                     # reference camera space -> target camera space
    P = d * np.where(sky, 1.0, Z)[..., None]
    c = P @ Rr.T + np.where(sky[..., None], 0.0, tr)
    z = -c[..., 2]
    front = z > 1e-6
    zs = np.where(front, z, 1.0)
    xy = np.stack([cam.center[0] + cam.focal[0] * c[..., 0] / zs, cam.center[1] - cam.focal[1] * c[..., 1] / zs], -1)
    return xy, np.where(sky, np.inf, z), front


def rp_params(ref: Camera, cam: Camera) -> np.ndarray:
    """The GPU vertex kernel's parameters: reference-to-target rotation (9) and translation (3), reference
    fx fy cx cy, target fx fy cx cy."""
    R0, t0 = ref.matrix[:3, :3], ref.matrix[:3, 3]
    R1, t1 = cam.matrix[:3, :3], cam.matrix[:3, 3]
    return np.concatenate([(R1.T @ R0).ravel(), R1.T @ (t0 - t1), [*ref.focal, *ref.center, *cam.focal, *cam.center]]
                          ).astype(np.float32)


def _bary(p, x, y, area):
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    w0 = ((b[:, 0] - x) * (c[:, 1] - y) - (b[:, 1] - y) * (c[:, 0] - x)) / area
    w1 = ((c[:, 0] - x) * (a[:, 1] - y) - (c[:, 1] - y) * (a[:, 0] - x)) / area
    return np.stack([w0, w1, 1.0 - w0 - w1], 1)


SKY_KEY = np.float32(np.finfo(np.float32).max)     # sky sorts behind every surface; fill over sky sorts behind it


def rasterize(mesh: Mesh, ref: Camera, cam: Camera, size, max_box: int = 8, fill_box: int = 64,
              fill_push: float = 1.02, chunk: int = 1 << 22):
    """The reference rasterizer. Returns (map_x, map_y): where each output pixel samples the still (pixel
    coordinates, centres at +0.5), and covered (H, W) bool. Normal triangles wider or taller than max_box px (a
    rubber sheet the cut missed) and fill triangles beyond fill_box px are dropped; so are triangles that turned
    away from the camera."""
    W, H = size
    xy, z, front = project_mesh(mesh, ref, cam)
    h, w = mesh.depth.shape
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    tri = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
    fl = np.concatenate([mesh.flags[..., 0].ravel(), mesh.flags[..., 1].ravel()])
    keep = fl != NONE
    tri, fl = tri[keep], fl[keep]
    ids = np.nonzero(keep)[0].astype(np.uint64)            # k * nq + q: the same ids (and tie-breaks) as the GPU
    xy, z, front = xy.reshape(-1, 2), z.ravel(), front.ravel()
    ok = front[tri].all(1)
    tri, fl, ids = tri[ok], fl[ok], ids[ok]
    p = xy[tri]
    e0, e1 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    lo_f, hi_f = np.ceil(p.min(1) - 0.5), np.floor(p.max(1) - 0.5)
    full = (hi_f - lo_f + 1).max(1)
    is_fill = fl == FILL
    keep = (area > 1e-12) & (full <= np.where(is_fill, fill_box, max_box))
    lo = np.maximum(lo_f, 0).astype(np.int64)
    hi = np.minimum(hi_f, [W - 1, H - 1]).astype(np.int64)
    span = hi - lo + 1
    keep &= (span > 0).all(1)
    tri, is_fill, p, area, lo, span, ids = (a[keep] for a in (tri, is_fill, p, area, lo, span, ids))
    zt = z[tri]
    sky = np.isinf(zt).all(1)
    flat = np.where(is_fill, np.max(zt, 1) * fill_push, 0.0)
    EMPTY = np.uint64(0xFFFFFFFFFFFFFFFF)
    buf = np.full(W * H, EMPTY)
    cnt = span[:, 0] * span[:, 1]
    csum = np.cumsum(cnt)
    s = 0
    while s < len(tri):
        base = int(csum[s - 1]) if s else 0
        e = max(int(np.searchsorted(csum, base + chunk, side="right")), s + 1)
        k = np.repeat(np.arange(s, e), cnt[s:e])
        local = np.arange(len(k)) - np.repeat(csum[s:e] - cnt[s:e] - base, cnt[s:e])
        px = lo[k, 0] + local % span[k, 0]
        py = lo[k, 1] + local // span[k, 0]
        bc = _bary(p[k], px + 0.5, py + 0.5, area[k])
        inside = (bc >= -1e-9).all(1)
        k, px, py, bc = k[inside], px[inside], py[inside], bc[inside]
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = (bc / zt[k]).sum(1)                          # perspective-correct depth: 1 / sum(b / z)
            dep = np.where(inv > 0, 1.0 / inv, np.inf)
        dep = np.where(is_fill[k], flat[k], np.where(sky[k], SKY_KEY, dep)).astype(np.float32)
        key = (dep.view(np.uint32).astype(np.uint64) << np.uint64(32)) | ids[k]
        np.minimum.at(buf, py * W + px, key)
        s = e
    covered = buf != EMPTY
    pix = np.nonzero(covered)[0]
    map_x = np.zeros(W * H, np.float32)
    map_y = np.zeros(W * H, np.float32)
    if len(pix):
        k = np.searchsorted(ids, buf[pix] & np.uint64(0xFFFFFFFF))     # id -> row (ids are sorted)
        bc = _bary(p[k], pix % W + 0.5, pix // W + 0.5, area[k])
        zk = zt[k]
        persp = np.isfinite(zk).all(1) & ~is_fill[k]       # fill triangles (no true surface) and sky: screen-linear
        wt = np.where(persp[:, None], bc / np.where(np.isfinite(zk), zk, 1.0), bc)
        wt /= wt.sum(1, keepdims=True)
        vi = tri[k]
        map_x[pix] = ((vi % w + 0.5) * wt).sum(1)
        map_y[pix] = ((vi // w + 0.5) * wt).sum(1)
    return map_x.reshape(H, W), map_y.reshape(H, W), covered.reshape(H, W)


def anchor_point(mesh: Mesh, ref: Camera, x: float, y: float, radius: int = 3):
    """The world point under still pixel position (x, y): its depth, or the nearest valid depth within radius
    pixels. None if there is only sky there."""
    h, w = mesh.depth.shape
    i, j = int(np.clip(np.floor(y), 0, h - 1)), int(np.clip(np.floor(x), 0, w - 1))
    win = mesh.depth[max(i - radius, 0):i + radius + 1, max(j - radius, 0):j + radius + 1]
    fin = win[np.isfinite(win)]
    if not fin.size:
        return None
    z = float(mesh.depth[i, j]) if np.isfinite(mesh.depth[i, j]) else float(fin.min())
    return ref.unproject(x, y, z), z
