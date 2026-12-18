# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's Video Sequence Editor -> a gcframer timeline.

The edit is cut into shots wherever a picture strip (image, image sequence, movie, colour, scene) starts or ends;
each shot holds the strips visible over its whole range as layers, bottom channel first. A crossfade (Cross or
Gamma Cross effect; Wipe is approximated by one) becomes the shot's transition, centred on the middle of the
effect. Strip transforms become camera moves (scale -> zoom, position -> offset, sampled at the shot's ends with
the easing estimated), opacity keyframes become opacity keys, text strips become text layers and sound strips
become audio tracks (volume keyframes included; a strip can be marked as voice or to duck under the voice).
Scene strips show a still of their scene, rendered by Render Stills. What gcframer can't do (rotation, crop,
flips, blend modes other than alpha over and replace, modifiers, most effects) is reported and left out.
"""
import glob
import math
import os
import re

import bpy

PICTURE = {"IMAGE", "MOVIE", "COLOR", "SCENE"}
CROSSES = {"CROSS", "GAMMA_CROSS", "WIPE"}


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "strip"


def strips_all(scene):
    ed = scene.sequence_editor
    if ed is None:
        return []
    return list(ed.strips_all if hasattr(ed, "strips_all") else ed.sequences_all)


def scene_still_path(out, strip):
    return os.path.join(out, "stills", f"scene__{_safe(strip.name)}.png")


class Sampler:
    """Values of strip properties at any frame, from the scene's animation (both action APIs)."""

    def __init__(self, scene):
        self.fc = {}
        ad = scene.animation_data
        act = ad.action if ad else None
        if act is None:
            return
        fcs = None
        if getattr(act, "layers", None) is not None and len(act.layers):          # Blender 4.4+: slotted actions
            try:
                from bpy_extras.anim_utils import action_get_channelbag_for_slot
                cb = action_get_channelbag_for_slot(act, ad.action_slot)
                fcs = list(cb.fcurves) if cb else []
            except ImportError:
                pass
        if fcs is None:
            fcs = list(getattr(act, "fcurves", []))
        self.fc = {(f.data_path, f.array_index): f for f in fcs}

    def _f(self, owner, prop, index):
        return self.fc.get((owner.path_from_id(prop), max(index, 0)))

    def value(self, owner, prop, frame, index=-1):
        f = self._f(owner, prop, index)
        if f is not None:
            return f.evaluate(frame)
        v = getattr(owner, prop)
        return v[index] if index >= 0 else v

    def animated(self, owner, prop, index=-1):
        return self._f(owner, prop, index) is not None

    def anim(self, owner, prop, f0, f1, base, fps, scale=1.0):
        """A gcframer value: constant, or {keys} sampled every frame over [f0, f1] (times in seconds from frame
        `base`), with the straight runs merged."""
        if not self.animated(owner, prop):
            return self.value(owner, prop, f0) * scale
        pts = [(f, self.value(owner, prop, f) * scale) for f in range(int(f0), int(f1) + 1)]
        keep = [pts[0]]
        for i in range(1, len(pts) - 1):
            (fa, va), (fb, vb), (fc, vc) = keep[-1], pts[i], pts[i + 1]
            if abs(va + (vc - va) * (fb - fa) / (fc - fa) - vb) > 1e-4:
                keep.append(pts[i])
        keep.append(pts[-1])
        if all(abs(v - keep[0][1]) < 1e-6 for _, v in keep):
            return keep[0][1]
        return {"keys": [[round((f - base) / fps, 6), round(v, 6)] for f, v in keep], "ease": "linear"}


def _parents(strip):
    m = strip.parent_meta() if hasattr(strip, "parent_meta") else None
    out = []
    while m is not None:
        out.append(m)
        m = m.parent_meta() if hasattr(m, "parent_meta") else None
    return out


def _muted(ed, strip):
    for s in [strip] + _parents(strip):
        if s.mute:
            return True
        try:
            if ed.channels[s.channel].mute:
                return True
        except (IndexError, AttributeError, KeyError):
            pass
    return False


def _range(strip, F0, F1):
    a, b = max(strip.frame_final_start, F0), min(strip.frame_final_end, F1)
    for m in _parents(strip):
        a, b = max(a, m.frame_final_start), min(b, m.frame_final_end)
    return [a, b]


def external_inputs(scene):
    """Files consumed by the edit, excluding stills that Render Stills will produce."""
    ed = scene.sequence_editor
    for strip in strips_all(scene):
        a, b = _range(strip, scene.frame_start, scene.frame_end + 1)
        if a >= b or _muted(ed, strip):
            continue
        if strip.type == "SOUND":
            snd = getattr(strip, "sound", None)
            if snd is not None and snd.packed_file is None:
                yield strip.name, bpy.path.abspath(snd.filepath, library=snd.library)
        elif strip.type == "MOVIE":
            yield strip.name, _source(strip)
        elif strip.type == "IMAGE":
            directory = bpy.path.abspath(strip.directory)
            for element in strip.elements:
                yield strip.name, os.path.join(directory, element.filename)
        elif strip.type == "TEXT":
            font = getattr(strip, "font", None)
            if font is not None and font.filepath and font.filepath != "<builtin>":
                yield strip.name, bpy.path.abspath(font.filepath)


def _order(strip):
    return tuple(m.channel for m in reversed(_parents(strip))) + (strip.channel,)


def _size(strip):
    """Pixel size of an image or movie strip's source."""
    e = strip.elements[0] if len(getattr(strip, "elements", [])) else None
    if e is not None and e.orig_width and e.orig_height:
        return e.orig_width, e.orig_height
    path = _source(strip)
    if strip.type == "MOVIE":
        clip = bpy.data.movieclips.load(path, check_existing=True)
        w, h = clip.size
    else:
        img = bpy.data.images.load(path, check_existing=True)
        w, h = img.size
    return int(w), int(h)


def _source(strip):
    if strip.type == "MOVIE":
        return os.path.abspath(bpy.path.abspath(strip.filepath))
    d = bpy.path.abspath(strip.directory)
    return os.path.abspath(os.path.join(d, strip.elements[0].filename))


def _sequence_glob(strip, warn):
    d = os.path.abspath(bpy.path.abspath(strip.directory))
    names = [e.filename for e in strip.elements]
    ext = os.path.splitext(names[0])[1]
    pattern = os.path.join(d, "*" + ext)
    if sorted(os.path.basename(p) for p in glob.glob(pattern)) != sorted(names):
        warn(f"{strip.name}: the image sequence isn't every {ext} file in its folder; all of them are used")
    return pattern


class Converter:
    def __init__(self, scene, out, report=print):
        self.scene, self.out, self.report = scene, out, report
        self.ed = scene.sequence_editor
        r = scene.render
        self.W, self.H = r.resolution_x, r.resolution_y
        fps = r.fps / r.fps_base
        self.fps = round(fps)
        self.F0, self.F1 = scene.frame_start, scene.frame_end + 1
        self.S = Sampler(scene)
        self.warnings = []
        if abs(fps - self.fps) > 1e-3:
            self.warn(f"the frame rate {fps:.3f} is rounded to {self.fps}")

    def warn(self, msg):
        if msg not in self.warnings:
            self.warnings.append(msg)

    # ------------------------------------------------------------------ the edit
    def build(self, width, height, grade):
        live = [s for s in strips_all(self.scene) if s.type != "META" and not _muted(self.ed, s)]
        if not any(s.type in PICTURE | {"SOUND", "TEXT"} for s in live):
            raise RuntimeError(f"Scene {self.scene.name!r} has no sequencer strips to render (the sequencer may be "
                               "showing another scene: gcframer uses the scene of the Properties editor)")
        F0, F1 = self.F0, self.F1
        rng = {s.name: _range(s, F0, F1) for s in live}
        pictures = [s for s in live if s.type in PICTURE and rng[s.name][0] < rng[s.name][1]]
        cuts = {}
        for c in live:
            if c.type in CROSSES:
                a, b = getattr(c, "input_1", None), getattr(c, "input_2", None)
                if a is None or b is None or a.type not in PICTURE or b.type not in PICTURE:
                    self.warn(f"{c.name}: a {c.type.lower()} between non-picture strips is left out")
                    continue
                if c.type == "WIPE":
                    self.warn(f"{c.name}: wipe approximated by a crossfade")
                first, second = sorted((a, b), key=lambda s: s.frame_final_end)
                s0, e0 = rng[c.name]
                mid = (s0 + e0) // 2
                rng[first.name][1] = min(rng[first.name][1], mid)
                rng[second.name][0] = max(rng[second.name][0], mid)
                cuts[mid] = (e0 - s0) / self.fps
            elif c.type not in PICTURE | {"TEXT", "SOUND"}:
                self.warn(f"{c.type.lower().replace('_', ' ')} strips are left out ({c.name})")
        edges = sorted({F0, F1} | {f for s in pictures for f in rng[s.name] if F0 < f < F1})
        spans = []
        for f0, f1 in zip(edges, edges[1:]):
            active = tuple(sorted((s for s in pictures if rng[s.name][0] <= f0 and rng[s.name][1] >= f1), key=_order))
            names = tuple(s.name for s in active)
            if spans and spans[-1][2] == names and f0 not in cuts:
                spans[-1][1] = f1
            else:
                spans.append([f0, f1, names, active])
        texts = sorted((s for s in live if s.type == "TEXT" and rng[s.name][0] < rng[s.name][1]), key=_order)
        shots = []
        for k, (f0, f1, _, active) in enumerate(spans):
            d = {"id": f"{k + 1:03d}", "duration": (f1 - f0) / self.fps, "layers": self.layers(active, f0, f1)}
            if d["layers"] and d["layers"][0].get("_background") is not None:
                d["background"] = d["layers"].pop(0)["_background"]
            for L in d["layers"]:
                if "_wash" in L:
                    d["wash"] = L.pop("_wash")
            d["layers"] = [L for L in d["layers"] if L]
            if f0 in cuts and k > 0:
                d["transition"] = cuts[f0]
            for t in texts:
                a, b = max(rng[t.name][0], f0), min(rng[t.name][1], f1)
                if a < b:
                    d["layers"].append(self.text(t, a, b, f0))
            shots.append(d)
        tl = {"width": width, "height": height, "fps": self.fps, "grade": grade, "shots": shots}
        audio = [self.sound(s, rng[s.name]) for s in live if s.type == "SOUND" and rng[s.name][0] < rng[s.name][1]]
        audio = [a for a in audio if a]
        if audio:
            tl["audio"] = audio
        if abs(width / height - self.W / self.H) > 0.01:
            self.warn(f"the video is {width}x{height} but the sequencer is {self.W}x{self.H}: shapes will differ")
        return tl

    # ------------------------------------------------------------------ pictures
    def layers(self, active, f0, f1):
        out = []
        for i, s in enumerate(active):
            if getattr(s, "blend_type", "ALPHA_OVER") == "REPLACE" and i > 0:
                out = []
            elif s.blend_type not in ("ALPHA_OVER", "REPLACE", "CROSS"):
                self.warn(f"{s.name}: blend mode {s.blend_type.lower()} composited as alpha over")
            if s.type == "COLOR":
                col = [round(c, 6) for c in s.color[:3]]
                op = self.S.anim(s, "blend_alpha", f0, f1, f0, self.fps)
                if not out and op == 1.0:
                    out.append({"_background": col})
                else:
                    if i != len(active) - 1:
                        self.warn(f"{s.name}: a colour strip below other strips is applied over them")
                    out.append({"_wash": {"color": col, "amount": op}})
                continue
            out.append(self.picture(s, f0, f1))
        return out

    def picture(self, s, f0, f1):
        if s.type == "SCENE":
            src = scene_still_path(self.out, s)
            sc = s.scene
            w = round(sc.render.resolution_x * sc.render.resolution_percentage / 100)
            h = round(sc.render.resolution_y * sc.render.resolution_percentage / 100)
        else:
            src = _source(s)
            w, h = _size(s)
        L = {"type": "image", "name": s.name, "src": src, "border": "constant"}
        if s.type == "IMAGE" and len(s.elements) > 1:
            L["src"] = _sequence_glob(s, self.warn)
        if s.type == "MOVIE" or (s.type == "IMAGE" and len(s.elements) > 1):
            L["video_start"] = round((f0 - s.frame_start) / self.fps, 6)
            if s.type == "MOVIE" and abs(getattr(s, "fps", self.fps) - self.fps) > 0.01:
                self.warn(f"{s.name}: the movie is {s.fps:g} fps; it plays in real time")
        tr = s.transform
        for prop, what in (("rotation", "rotation"),):
            if self.S.animated(tr, prop) or abs(getattr(tr, prop)) > 1e-6:
                self.warn(f"{s.name}: {what} is left out")
        if any(abs(v - 0.5) > 1e-6 for v in tr.origin):
            self.warn(f"{s.name}: the transform origin is taken as the centre")
        if getattr(s, "use_flip_x", False) or getattr(s, "use_flip_y", False):
            self.warn(f"{s.name}: flips are left out")
        cr = s.crop
        if any((cr.min_x, cr.max_x, cr.min_y, cr.max_y)):
            self.warn(f"{s.name}: crop is left out")
        if len(getattr(s, "modifiers", [])):
            self.warn(f"{s.name}: strip modifiers are left out")
        if abs(getattr(s, "color_saturation", 1.0) - 1) > 1e-6:
            self.warn(f"{s.name}: saturation is left out")

        def at(f):
            sx, sy = self.S.value(tr, "scale_x", f), self.S.value(tr, "scale_y", f)
            if abs(sx - sy) > 0.01 * max(abs(sx), 1e-6):
                self.warn(f"{s.name}: unequal x/y scale averaged")
            return math.sqrt(abs(sx * sy)), self.S.value(tr, "offset_x", f), self.S.value(tr, "offset_y", f)
        (s0, x0, y0), (s1, x1, y1) = at(f0), at(f1)
        cover = max(self.W / w, self.H / h)
        if min(s0, s1) >= cover * (1 - 1e-6):
            ref = cover
        else:
            L["fit"], ref = "contain", min(self.W / w, self.H / h)
        move = {"zoom": [round(s0 / ref, 6), round(s1 / ref, 6)],
                "offset": [[round(x0 / self.W, 6), round(-y0 / self.H, 6)], [round(x1 / self.W, 6), round(-y1 / self.H, 6)]]}
        e = self._ease(tr, f0, f1)
        if e:
            move["ease"] = e
        L["move"] = move
        op = self.S.anim(s, "blend_alpha", f0, f1, f0, self.fps)
        if op != 1.0:
            L["opacity"] = op
        gain = getattr(s, "color_multiply", 1.0)
        if abs(gain - 1) > 1e-6:
            L["gain"] = gain
        return L

    def _ease(self, tr, f0, f1):
        """How far the move is from constant speed (0) towards smoothstep (1), from the channel that changes most."""
        best, e = 0.0, 0.0
        for prop, norm in (("scale_x", 1.0), ("offset_x", self.W), ("offset_y", self.H)):
            if not self.S.animated(tr, prop):
                continue
            v0, v1 = self.S.value(tr, prop, f0), self.S.value(tr, prop, f1)
            span = abs(v1 - v0) / norm
            if span > best and span > 1e-4:
                q = self.S.value(tr, prop, f0 + 0.25 * (f1 - f0))
                lin, smooth = v0 + 0.25 * (v1 - v0), v0 + 0.15625 * (v1 - v0)
                best, e = span, min(max((lin - q) / (lin - smooth), 0.0), 1.0)
        return round(e, 3)

    # ------------------------------------------------------------------ text and sound
    def text(self, t, a, b, f0):
        H = self.H
        size = t.font_size / H
        ax = getattr(t, "anchor_x", None) or getattr(t, "align_x", "CENTER")
        ay = getattr(t, "anchor_y", None) or getattr(t, "align_y", "BOTTOM")
        L = {"type": "text", "name": t.name, "text": t.text, "size": round(size, 6),
             "position": [round(t.location[0], 6), round(1 - t.location[1], 6)],
             "anchor": [{"LEFT": 0.0, "CENTER": 0.5, "RIGHT": 1.0}.get(ax, 0.5),
                        {"TOP": 0.0, "CENTER": 0.5, "BOTTOM": 1.0}.get(ay, 1.0)],
             "align": {"LEFT": "left", "CENTER": "center", "RIGHT": "right"}.get(
                 getattr(t, "alignment_x", None) or ax, "center"),
             "color": [round(c, 6) for c in t.color[:3]], "start": round((a - f0) / self.fps, 6),
             "end": round((b - f0) / self.fps, 6)}
        font = getattr(t, "font", None)
        if font is not None and font.filepath and font.filepath != "<builtin>":
            L["font"] = os.path.abspath(bpy.path.abspath(font.filepath))
        else:                                             # Blender's own default for text strips
            d = bpy.utils.system_resource("DATAFILES", path="fonts")
            if d and os.path.exists(os.path.join(d, "DejaVuSansMono.woff2")):
                L["font"] = os.path.join(d, "DejaVuSansMono.woff2")
        if getattr(t, "use_bold", False) or getattr(t, "use_italic", False):
            self.warn(f"{t.name}: bold/italic need a bold or italic font file")
        alpha = t.color[3] if len(t.color) > 3 else 1.0
        op = self.S.anim(t, "blend_alpha", a, b, f0, self.fps, scale=alpha)
        if op != 1.0:
            L["opacity"] = op
        if getattr(t, "use_outline", False):
            L["stroke"] = {"width": round(max(t.outline_width, 0.01) * size * 0.25, 6),
                           "color": [round(c, 6) for c in t.outline_color[:3]]}
        if getattr(t, "use_shadow", False):
            L["shadow"] = {"offset": [0, round(size * 0.06, 6)], "blur": round(size * 0.15, 6),
                           "color": [round(c, 6) for c in t.shadow_color[:3]],
                           "opacity": round(t.shadow_color[3], 6) if len(t.shadow_color) > 3 else 1.0}
        if getattr(t, "use_box", False):
            m = getattr(t, "box_margin", 0.01)
            L["backing"] = {"color": [round(c, 6) for c in t.box_color[:3]],
                            "opacity": round(t.box_color[3], 6) if len(t.box_color) > 3 else 1.0,
                            "padding": [round(m, 6), round(m, 6)], "softness": 0.0}
        return L

    def sound(self, s, r):
        snd = getattr(s, "sound", None)
        if snd is None:
            return None
        if snd.packed_file is not None:
            self.warn(f"{s.name}: packed sounds can't be used; unpack them (File > External Data > Unpack)")
            return None
        a, b = r
        tr = {"name": s.name, "src": os.path.abspath(bpy.path.abspath(snd.filepath, library=snd.library)),
              "start": round((a - self.F0) / self.fps, 6), "offset": round((a - s.frame_start) / self.fps, 6),
              "duration": round((b - a) / self.fps, 6)}
        vol = self.S.anim(s, "volume", a, b, a, self.fps)
        if vol != 1.0:
            tr["volume"] = vol["keys"] if isinstance(vol, dict) else vol
        role = s.gcframer.role if hasattr(s, "gcframer") else "NONE"
        if role == "VOICE":
            tr["voice"] = True
        elif role == "DUCK":
            tr["duck"] = True
        if abs(getattr(s, "pan", 0.0)) > 1e-6:
            self.warn(f"{s.name}: pan is left out")
        if abs(getattr(s, "speed_factor", 1.0) - 1) > 1e-6:
            self.warn(f"{s.name}: sound speed is left out")
        return tr


def scene_strips(scene):
    ed = scene.sequence_editor
    return [s for s in strips_all(scene) if s.type == "SCENE" and s.scene is not None and not _muted(ed, s)]
