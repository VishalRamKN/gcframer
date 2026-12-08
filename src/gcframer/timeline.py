"""Timeline model: shots, layers, camera moves and animated values, loaded from JSON or YAML.

Every time inside a shot (keyframes, moves) is in seconds relative to the shot's start.
Coordinates for anchors are fractions (0..1) of the shot's plate image, so attached
sprites and particles follow the camera move.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


class Anim:
    """A value that may change over time.

    Constant: a number or a list of numbers.
    Animated: {"keys": [[t0, v0], [t1, v1], ...], "ease": "smooth" | "linear"};
    held at the first/last value outside the keys.
    """

    def __init__(self, spec: Any):
        if isinstance(spec, Anim):
            self.keys, self.ease = spec.keys, spec.ease
        elif isinstance(spec, dict):
            ks = sorted(spec["keys"], key=lambda k: k[0])
            if not ks:
                raise ValueError("Anim needs at least one key")
            self.keys = [(float(t), np.asarray(v, np.float64)) for t, v in ks]
            self.ease = spec.get("ease", "smooth")
            if self.ease not in ("smooth", "linear"):
                raise ValueError(f"unknown ease {self.ease!r}")
        else:
            self.keys = [(0.0, np.asarray(spec, np.float64))]
            self.ease = "linear"

    @property
    def constant(self) -> bool:
        return len(self.keys) == 1

    def __call__(self, t: float):
        ks = self.keys
        if t <= ks[0][0] or len(ks) == 1:
            v = ks[0][1]
        elif t >= ks[-1][0]:
            v = ks[-1][1]
        else:
            i = next(i for i in range(1, len(ks)) if t < ks[i][0])
            (t0, v0), (t1, v1) = ks[i - 1], ks[i]
            u = (t - t0) / (t1 - t0)
            if self.ease == "smooth":
                u = smoothstep(u)
            v = v0 + (v1 - v0) * u
        return float(v) if v.ndim == 0 else v.copy()


def _anim(d: dict, key: str, default):
    return Anim(d.get(key, default))


@dataclass
class Move:
    zoom: tuple = (1.0, 1.0)
    pan: tuple = ((0.0, 0.0), (0.0, 0.0))   # fractions of the spare room, -1..1
    ease: float = 0.0                        # 0 = linear, 1 = full smoothstep
    offset: tuple = ((0.0, 0.0), (0.0, 0.0))  # screen-space shift, fractions of the frame width / height (y down)

    @classmethod
    def parse(cls, d: dict | None):
        if not d:
            return cls()

        def pair(v, what):
            v = np.asarray(v, float)
            if v.shape == (2,):
                v = np.stack([v, v])
            if v.shape != (2, 2):
                raise ValueError(f"move {what} must be [x, y] or [[x0, y0], [x1, y1]]")
            return (tuple(v[0]), tuple(v[1]))
        z = d.get("zoom", 1.0)
        z = (float(z), float(z)) if np.isscalar(z) else (float(z[0]), float(z[1]))
        return cls(z, pair(d.get("pan", [0, 0]), "pan"), float(d.get("ease", 0.0)),
                   pair(d.get("offset", [0, 0]), "offset"))

    def _u(self, u):
        u = float(np.clip(u, 0, 1))
        return (1 - self.ease) * u + self.ease * float(smoothstep(u))

    def at(self, u: float):
        u = self._u(u)
        z = self.zoom[0] + (self.zoom[1] - self.zoom[0]) * u
        px = self.pan[0][0] + (self.pan[1][0] - self.pan[0][0]) * u
        py = self.pan[0][1] + (self.pan[1][1] - self.pan[0][1]) * u
        return z, px, py

    def offset_at(self, u: float):
        u = self._u(u)
        o0, o1 = self.offset
        return o0[0] + (o1[0] - o0[0]) * u, o0[1] + (o1[1] - o0[1]) * u

    @property
    def shifted(self):
        return any(v != 0 for p in self.offset for v in p)


@dataclass
class Flicker:
    depth: float = 0.0
    waves: list = field(default_factory=list)   # [[amplitude, frequency (rad/s), phase], ...]

    more: list = field(default_factory=list)       # further flickers, multiplied in (e.g. two fires)

    @classmethod
    def parse(cls, d):
        """One {"depth", "waves"} dict, or a list of them (their gains multiply)."""
        if not d:
            return cls()
        if isinstance(d, list):
            first = cls.parse(d[0])
            first.more = [cls.parse(x) for x in d[1:]]
            return first
        return cls(float(d.get("depth", 0.0)), [tuple(map(float, w)) for w in d.get("waves", [])])

    def gain(self, t: float) -> float:
        g = 1.0
        if self.depth:
            fl = 1.0 + sum(a * np.sin(t * f + p) for a, f, p in self.waves)
            g = 1 - self.depth + self.depth * fl
        for m in self.more:
            g *= m.gain(t)
        return float(g)


INTERP = ("linear", "cubic", "lanczos")
BORDER = ("constant", "replicate", "reflect")


def _check(v, allowed, what):
    if v not in allowed:
        raise ValueError(f"{what} must be one of {allowed}, got {v!r}")
    return v


class Layer:
    type = "?"

    def __init__(self, d: dict, base: str):
        self.name = d.get("name")
        self.opacity = _anim(d, "opacity", 1.0)


class ImageLayer(Layer):
    type = "image"

    def __init__(self, d, base):
        super().__init__(d, base)
        src = d["src"]
        if any(c in src for c in "*?["):              # an image sequence: one file per frame, held at the ends
            import glob
            self.sequence = sorted(glob.glob(os.path.join(base, src)))
            if not self.sequence:
                raise FileNotFoundError(f"image sequence {src!r} matched nothing")
            self.src = self.sequence[0]
        else:
            self.sequence = None
            self.src = os.path.join(base, src)
        from .video import is_video
        self.video = self.sequence is None and is_video(self.src)
        self.video_start = float(d.get("video_start", 0.0))   # seconds into the clip at the shot's start
        self.speed = float(d.get("speed", 1.0))               # playback speed of a video or image sequence
        self.loop = bool(d.get("loop", False))                # loop a video or sequence instead of holding the last frame
        if self.speed <= 0:
            raise ValueError("speed must be > 0")
        self.sequence_fps = d.get("sequence_fps")    # None = timeline fps
        self.fit = _check(d.get("fit", "cover"), ("cover", "contain"), "fit")
        self.move = Move.parse(d["move"]) if "move" in d else None   # None = the shot's move
        self.interp = _check(d.get("interp", "lanczos"), INTERP, "interp")
        self.border = _check(d.get("border", "reflect"), BORDER, "border")
        lf = d.get("lift")
        self.lift_k = _anim(lf or {}, "k", 1.0)
        self.lift_tint = _anim(lf or {}, "tint", [1.0, 1.0, 1.0])
        self.has_lift = lf is not None
        self.gain = _anim(d, "gain", 1.0)
        self.flicker = Flicker.parse(d.get("flicker"))
        first = (self.sequence or [self.src])[0]
        self.is_exr = first.lower().endswith(".exr")
        self.lut = os.path.join(base, d["lut"]) if d.get("lut") else None     # view LUT (EXR) or a grade (others)
        self.exposure = float(d.get("exposure", 0.0))                         # stops, before the LUT (EXR only)
        self.exr_layer = d.get("layer")                                       # EXR render layer / channel group
        if (self.exposure or self.exr_layer) and not self.is_exr:
            raise ValueError(f"layer {self.name or src!r}: exposure and layer are for EXR images")
        if self.video and self.lut:
            raise ValueError(f"layer {self.name or src!r}: lut is not supported on video layers")
        dp = d.get("depth", False)              # 3D: true (the EXR's own Z pass) or a depth file (.exr Z, .npy)
        if dp is True:
            if not self.is_exr:
                raise ValueError(f"layer {self.name or src!r}: depth: true reads the Z pass of an EXR; give a depth "
                                 "file (.exr or .npy) for other images")
            self.depth = True
        elif dp:
            self.depth = os.path.join(base, dp)
            if self.sequence:
                raise ValueError(f"layer {self.name or src!r}: an image sequence takes depth: true (per-frame EXR Z)")
        else:
            self.depth = None
        if self.depth is not None and self.video:
            raise ValueError(f"layer {self.name or src!r}: depth is not supported on video layers")
        self.cut = float(d.get("cut", 0.03))           # relative depth jump that tears the mesh (a silhouette)
        self.fill = d.get("fill")                      # stretch over gaps (default: opaque layers)
        a = d.get("audio", False)               # a video's own sound: true, a volume, or a track dict without src
        if a is not False and a is not None:
            if not self.video:
                raise ValueError(f"layer {self.name or src!r}: audio is only for video layers")
            if self.speed != 1.0:
                raise ValueError(f"layer {self.name or src!r}: audio needs speed 1")
            a = {} if a is True else {"volume": a} if isinstance(a, (int, float, list)) else dict(a)
            if "src" in a:
                raise ValueError(f"layer {self.name or src!r}: audio takes the video's own sound (no src)")
            self.audio = a
        else:
            self.audio = None


    @property
    def conv(self):
        """How the file is turned into display pixels when loaded (None: as it is)."""
        if self.lut is None and not self.is_exr:
            return None
        return (self.lut, self.exposure, self.exr_layer)


class SpriteLayer(Layer):
    """An animated image sequence (fire, smoke, ...) placed at an anchor on the plate, screen-blended."""
    type = "sprite"

    def __init__(self, d, base):
        super().__init__(d, base)
        fr = d["frames"]
        if isinstance(fr, str):
            import glob
            fr = sorted(glob.glob(os.path.join(base, fr)))
            if not fr:
                raise FileNotFoundError(f"sprite frames {d['frames']!r} matched nothing")
        else:
            fr = [os.path.join(base, f) for f in fr]
        self.frames = fr
        self.fps = d.get("fps")                       # None = timeline fps
        self.offset = int(d.get("offset", 0))         # frames
        self.loop_start = int(d.get("loop_start", 0))
        self.loop_blend = int(d.get("loop_blend", 0))
        if self.loop_blend > self.loop_start:
            raise ValueError("sprite loop_blend must be <= loop_start (the blend uses the frames before the loop)")
        if self.loop_start >= len(self.frames):
            raise ValueError("sprite loop_start is past the last frame")
        self.mask = os.path.join(base, d["mask"]) if d.get("mask") else None
        self.anchor = _anim(d, "anchor", [0.5, 0.5])   # on the plate
        self.point = _anim(d, "point", None) if d.get("point") is not None else None   # 3D: world position
        self.pivot = tuple(map(float, d.get("pivot", [0.5, 1.0])))  # point of the sprite placed on the anchor
        self.height = _anim(d, "height", 0.3)          # sprite height / plate height (with point: world units)
        self.gamma = float(d.get("gamma", 1.0))
        self.color = _anim(d, "color", [1.0, 1.0, 1.0])
        self.clip = float(d.get("clip", 1.0))
        self.interp = _check(d.get("interp", "cubic"), INTERP, "interp")
        g = d.get("glow")
        self.glow = None if not g else dict(downscale=int(g.get("downscale", 8)), sigma=float(g.get("sigma", 9)),
                                            strength=Anim(g.get("strength", 0.4)), clip=float(g.get("clip", 1.0)))


class ParticlesLayer(Layer):
    """Rising sparks/embers emitted around an anchor on the plate, screen-blended."""
    type = "particles"

    def __init__(self, d, base):
        super().__init__(d, base)
        self.count = int(d.get("count", 150))
        self.seed = int(d.get("seed", 5))
        self.density = _anim(d, "density", 1.0)        # fraction of count alive
        self.anchor = _anim(d, "anchor", [0.5, 0.5])
        self.point = _anim(d, "point", None) if d.get("point") is not None else None   # 3D: world position
        self.scale = _anim(d, "scale", 0.2)            # emitter size / plate height (with point: world units)
        self.speed = tuple(map(float, d.get("speed", [0.16, 0.2])))   # lifetimes per second: base, random extra
        self.rise = float(d.get("rise", 2.0))          # travel, in emitter sizes
        self.spread = float(d.get("spread", 0.55))
        self.wobble = float(d.get("wobble", 0.36))
        self.twinkle = float(d.get("twinkle", 9.0))
        self.radius = float(d.get("radius", 0.0032))   # in emitter sizes
        self.min_radius = float(d.get("min_radius", 1.0))
        self.color = _anim(d, "color", [1.3, 0.5, 0.12])
        g = d.get("glow", {"sigma": 3, "strength": 0.8})
        self.glow = None if not g else dict(sigma=float(g.get("sigma", 3)), strength=float(g.get("strength", 0.8)))


class GroupLayer(Layer):
    """Layers composited together, then blended in as one: crossfade (opacity) and/or a soft wipe.

    wipe: {axis: x|y, position: Anim (0..1 of the frame), softness, wobble: [amplitude, rad/s], fill: Anim, invert}
    The group shows where the wipe mask is 1: past `position` along the axis (before it with invert),
    or everywhere as `fill` rises (mask = max(edge, fill)).
    """
    type = "group"

    def __init__(self, d, base, where="group"):
        super().__init__(d, base)
        self.layers = parse_layers(d.get("layers", []), base, where)
        w = d.get("wipe")
        self.wipe = None if not w else dict(axis=_check(w.get("axis", "x"), ("x", "y"), "wipe axis"),
                                            position=Anim(w.get("position", 0.5)), softness=float(w.get("softness", 0.2)),
                                            wobble=tuple(map(float, w.get("wobble", [0, 0]))), fill=Anim(w.get("fill", 0.0)),
                                            invert=bool(w.get("invert", False)))


class TextLayer(Layer):
    """Text drawn once per layer (fill, stroke, soft shadow, backing box), then blended each frame.

    Sizes and offsets are fractions of the frame height; `position` is a fraction of the frame and
    `anchor` the point of the text block placed there. At the top level of a shot, text goes on after the
    grade (no grain or saturation) unless `graded: true`; inside a group it is composited in place.
    """
    type = "text"

    def __init__(self, d, base):
        super().__init__(d, base)
        if "text" not in d:
            raise ValueError("text layer needs `text`")
        self.text = str(d["text"])
        f = d.get("font")
        self.font = None if not f else (os.path.join(base, f) if os.path.exists(os.path.join(base, f)) else f)
        self.size = float(d.get("size", 0.05))
        self.position = _anim(d, "position", [0.5, 0.85])
        self.anchor = tuple(map(float, d.get("anchor", [0.5, 0.5])))
        self.align = _check(d.get("align", "center"), ("left", "center", "right"), "align")
        self.line_spacing = float(d.get("line_spacing", 1.25))
        self.color = _anim(d, "color", [1.0, 1.0, 1.0])
        self.start = float(d.get("start", 0.0))
        self.end = float(d["end"]) if "end" in d else None
        fade = float(d.get("fade", 0.0))
        self.fade_in = float(d.get("fade_in", fade))
        self.fade_out = float(d.get("fade_out", fade))
        st = d.get("stroke")
        self.stroke = None if not st else dict(width=float(st.get("width", 0.002)), color=Anim(st.get("color", [0, 0, 0])))
        sh = d.get("shadow")
        self.shadow = None if not sh else dict(offset=tuple(map(float, sh.get("offset", [0.0, 0.003]))),
                                               blur=float(sh.get("blur", 0.006)), gain=float(sh.get("gain", 1.0)),
                                               color=Anim(sh.get("color", [0, 0, 0])), opacity=Anim(sh.get("opacity", 0.6)))
        bk = d.get("backing")
        self.backing = None if not bk else dict(padding=tuple(map(float, bk.get("padding", [0.03, 0.015]))),
                                                softness=float(bk.get("softness", 0.02)),
                                                color=Anim(bk.get("color", [0, 0, 0])), opacity=Anim(bk.get("opacity", 0.4)))
        self.graded = bool(d.get("graded", False))


LAYERS = {c.type: c for c in (ImageLayer, SpriteLayer, ParticlesLayer, GroupLayer, TextLayer)}


def parse_layers(lds: list, base: str, where: str) -> list:
    """Parse a layer list. Sprites and particles attach to an image layer of the same list: the one named
    by `attach`, else the first image layer."""
    layers = []
    for ld in lds:
        t = ld.get("type", "image")
        if t not in LAYERS:
            raise ValueError(f"{where}: unknown layer type {t!r}")
        layers.append(GroupLayer(ld, base, f"{where} group") if t == "group" else LAYERS[t](ld, base))
    imgs = [l for l in layers if isinstance(l, ImageLayer)]
    names = {l.name: l for l in imgs if l.name}
    for l, ld in zip(layers, lds):
        if not isinstance(l, (SpriteLayer, ParticlesLayer)):
            continue
        target = ld.get("attach")
        if target is not None and target not in names:
            raise ValueError(f"{where}: attach target {target!r} not found")
        l.plate = names[target] if target is not None else (imgs[0] if imgs else None)
        if l.plate is None:
            raise ValueError(f"{where}: {l.type} layer needs an image layer to attach to")
    return layers


@dataclass
class Grade:
    saturation: float = 1.0
    grain: float = 0.0
    grain_scale: int = 2       # grain cell size in pixels
    seed: int = 0

    @classmethod
    def parse(cls, d, base=None):
        g = Grade() if base is None else Grade(**base.__dict__)
        for k, v in (d or {}).items():
            if k not in g.__dict__:
                raise ValueError(f"unknown grade key {k!r}")
            setattr(g, k, type(getattr(g, k))(v))
        return g


class Shot:
    def __init__(self, d: dict, base: str, start: float, fps: int, grade: Grade, size=(1920, 1080)):
        self.id = str(d.get("id", ""))
        self.start = float(d.get("start", start))
        if "end" in d:
            self.end = float(d["end"])
        elif "duration" in d:
            self.end = self.start + float(d["duration"])
        else:
            raise ValueError(f"shot {self.id!r} needs end or duration")
        if self.end <= self.start:
            raise ValueError(f"shot {self.id!r} ends before it starts")
        self.move = Move.parse(d.get("move"))
        self.layers = parse_layers(d.get("layers", []), base, f"shot {self.id!r}")
        tr = d.get("transition", 0.0)
        self.transition = float(tr["duration"] if isinstance(tr, dict) else tr)   # crossfade from the previous shot
        self.fade_in = float(d.get("fade_in", 0.0))
        self.fade_out = float(d.get("fade_out", 0.0))
        self.fade_color = tuple(map(float, d.get("fade_color", [0, 0, 0])))
        self.background = tuple(map(float, d.get("background", [0, 0, 0])))
        w = d.get("wash")
        self.wash = None if not w else (np.asarray(w.get("color", [1, 1, 1]), np.float32), Anim(w["amount"]))
        self.grade = Grade.parse(d.get("grade"), grade)
        cam = d.get("camera")
        if cam is not None:
            from .camera3d import CameraRig
            try:
                self.camera = CameraRig(cam, size)
            except ValueError as e:
                raise ValueError(f"shot {self.id!r}: {e}") from e
        else:
            self.camera = None

        def walk(layers):
            for L in layers:
                if isinstance(L, GroupLayer):
                    walk(L.layers)
                elif self.camera is None and (getattr(L, "depth", None) is not None or getattr(L, "point", None) is not None):
                    raise ValueError(f"shot {self.id!r}: layer {L.name or L.type!r} is 3D (depth or point) but the "
                                     "shot has no camera")
        walk(self.layers)

    @property
    def duration(self):
        return self.end - self.start


class Timeline:
    def __init__(self, d: dict, base: str = "."):
        self.width = int(d.get("width", 1920))
        self.height = int(d.get("height", 1080))
        self.fps = int(d.get("fps", 24))
        a = d.get("audio")
        self.audio = os.path.join(base, a) if isinstance(a, str) else None      # a single soundtrack file
        grade = Grade.parse(d.get("grade"))
        self.shots: list[Shot] = []
        t = 0.0
        for sd in d["shots"]:
            s = Shot(sd, base, t, self.fps, grade, (self.width, self.height))
            self.shots.append(s)
            t = s.end
        for a, b in zip(self.shots, self.shots[1:]):
            if b.start < a.end - 1e-6:
                raise ValueError(f"shots {a.id!r} and {b.id!r} overlap")
        self.audio_tracks = self._audio(d, base)
        self.view_lut = os.path.join(base, d["view_lut"]) if d.get("view_lut") else None
        for L in self._image_layers():
            if L.is_exr and L.lut is None:
                L.lut = self.view_lut
                if L.lut is None:
                    raise ValueError(f"layer {L.name or L.src!r}: an EXR is scene-linear and needs a view LUT: set "
                                     "`lut` on the layer or `view_lut` on the timeline (the Blender add-on writes "
                                     "one; or bake one with `gcframer lut`)")

    def _image_layers(self):
        out = []

        def walk(layers):
            for L in layers:
                if isinstance(L, GroupLayer):
                    walk(L.layers)
                elif isinstance(L, ImageLayer):
                    out.append(L)
        for s in self.shots:
            walk(s.layers)
        return out

    def _audio(self, d, base):
        from .audio import AudioTrack
        a = d.get("audio")
        tracks = [AudioTrack.parse(x, base, 0.0, "audio") for x in (a if isinstance(a, list) else [a] if a else [])]
        for s, sd in zip(self.shots, d["shots"]):
            sa = sd.get("audio") or []
            if not isinstance(sa, list):
                raise ValueError(f"shot {s.id!r}: audio must be a list of tracks")
            tracks += [AudioTrack.parse(x, base, s.start, f"shot {s.id!r} audio") for x in sa]

            def walk(layers):
                for L in layers:
                    if isinstance(L, GroupLayer):
                        walk(L.layers)
                    elif isinstance(L, ImageLayer) and L.audio is not None:
                        spec = {"offset": L.video_start, "loop": L.loop, **L.audio, "src": L.src}
                        spec.setdefault("duration", s.duration)      # the clip's sound stops with its shot
                        tracks.append(AudioTrack.parse(spec, "", s.start, f"shot {s.id!r} layer audio"))
            walk(s.layers)
        return tracks

    @classmethod
    def load(cls, path: str) -> "Timeline":
        with open(path) as f:
            if path.endswith((".yaml", ".yml")):
                import yaml
                d = yaml.safe_load(f)
            else:
                d = json.load(f)
        return cls(d, os.path.dirname(os.path.abspath(path)))

    @property
    def duration(self):
        return self.shots[-1].end if self.shots else 0.0

    @property
    def frame_count(self):
        return int(round(self.duration * self.fps))

    def shot_at(self, t: float) -> int:
        """The shot that owns time t (the one whose rounded frame range contains frame t*fps)."""
        return self.shot_at_frame(int(np.floor(t * self.fps + 1e-6)))

    def shot_at_frame(self, g: int) -> int:
        for i in range(len(self.shots)):
            if g < self.frames_of(i)[1]:
                return i
        return len(self.shots) - 1

    def frames_of(self, i: int):
        s = self.shots[i]
        return int(round(s.start * self.fps)), int(round(s.end * self.fps))
