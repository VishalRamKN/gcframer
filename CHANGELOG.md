# Changelog

## Unreleased (0.7.0)

**Added**
- Parallel CPU rendering: `--workers N` on `render` and `bench` (default: half the cores, fewer if free memory is short). Worker processes render runs of frames and the encoder gets them in order, identical to a single-process render. The demo timeline's compositing goes from about 188 to 61–67 ms per frame on a 12-core laptop CPU. See the hardware note in [docs/cli.md](docs/cli.md).

## 0.6.1

- The CUDA kernels are now `.cu` files in `src/gcframer/kernels/` (warp, compositing, 3D reprojection, NV12 encoding) instead of strings inside the Python modules. No change to what they compute.

## 0.6.0

**Added**
- 3D camera moves on stills with depth: a shot's `camera` block (the camera the stills were rendered from and a camera path) and `depth` on image layers reproject each still to the moving camera every frame, so near objects move against far ones with true parallax. A plate plus a foreground layer into 1080p renders at about 110 fps on an RTX 3050 Laptop GPU; the CPU backend runs the same algorithm. Matches Blender's renders of the moved camera to 37–39 dB on test scenes (a 2D move of the same still: 17–21 dB). See [docs/3d.md](docs/3d.md).
- Sprites and particles take a world `point` (sizes then in world units); anchors on a depth layer follow it in 3D.
- `gcframer render` warns when a 3D move goes past the edge of the still.
- Blender add-on: *3D Move* on markers: the camera's own animation, or dolly, truck, crane and orbit presets centred on the still. 3D shots render EXR stills with depth and automatic overscan, and the plate with the foreground's objects hidden from the camera only (their shadows stay), so the background behind them is real. Fire and ember empties are exported as 3D points.

## 0.5.1

No changes to rendering. Project and packaging only:

- Contributing guide, Code of Conduct, security policy (private reporting through GitHub), and issue and pull request templates.
- The README lists the licences of both parts: gcframer is MIT, the Blender add-on GPL-3.0-or-later.
- Package metadata: supported Python versions (3.10–3.15), operating system, audience and topics, and links to the documentation and this changelog on PyPI.

## 0.5.0

**Fixed**
- Ducked music could drop out for the rest of the video once the voice track ended (about 1 render in 15 with `duck`, since 0.4.0): ffmpeg's sidechaincompress + amix graph lost the ducked track at random. Mixing is now done in numpy after ffmpeg decodes each track, and gives the same result on every run. The ducking compressor is gcframer's own: threshold, ratio, attack and release mean the same, but the amount of ducking for a given voice level differs a little from 0.4.0.

**Added**
- OpenEXR layers (`pip install "gcframer[exr]"`, Python 3.11+): scene-linear renders shown exactly as Blender shows them through a view LUT (`lut` on the layer or `view_lut` on the timeline), `exposure` in stops, `layer` for multilayer files; the depth pass is read too. Transparency is kept.
- View LUTs: baked by the Blender add-on from the scene's colour management, or by `gcframer lut` from any OpenColorIO config (`pip install "gcframer[ocio]"`). Matches Blender's own output to 61–71 dB for AgX, Filmic and Standard.
- Creative `.cube` LUTs on any image layer (`lut`).
- Blender add-on: *Still Format: EXR* renders linear multilayer stills with the depth pass; the view transform, look and exposure can then change without rendering the stills again.

## 0.4.0

**Fixed**
- With the GPU backend and NVENC (the default on NVIDIA), videos had no sound since 0.2.0: encoding straight from GPU memory lost the audio stream when the file was written (ffmpeg's `-shortest` drops it for a raw H.264 input). The sound is now padded and cut to the video's exact length on every path. Re-render videos made with 0.2.0–0.3.1 on the GPU if they should have sound.
- `--shots` with several shots now keeps the sound, joined in sync (it was left out).
- A soundtrack shorter than the video no longer cuts the video short.
- Outside an image with `border: constant`, the layers below now show through (an RGB image left black there).
- If NVENC can't start for a frame size, the render falls back to ffmpeg's encoder instead of failing.

**Added**
- Multi-track audio: `audio` can be a list of tracks with `start`, `offset`, `duration`, `volume` (constant or keyed), `fade_in` / `fade_out`, `loop`, `voice` and `duck` (music dips under the voice, by sidechain compression). Shots can have their own `audio` tracks, and video layers can keep their clip's own sound with `audio: true`.
- Camera moves take an `offset`: a screen-space shift in fractions of the frame, which works at zoom 1.
- Blender add-on: *Source: Sequencer* turns the Video Sequence Editor's edit into a timeline (picture, text, colour, scene and sound strips, transforms, opacity and volume keyframes, crossfades). Sound strips get a *Voice* / *Duck* role in the sequencer's sidebar.
- `gcframer check` lists missing audio files.

## 0.3.1

Blender add-on fixes from testing in the live interface: `//` paths are no longer shown in red in Blender 5; the contact sheet opens in a new window when no Image Editor is open; a cancelled or failed render keeps the last good video; cancelling says so.

## 0.3.0

- Blender add-on (Blender 4.2+): shots from timeline markers and their cameras, layers from view layers, fire and embers placed by empties projected into each shot; Render Stills, Contact Sheet, Render Video (in the background, with a progress bar) and Write Timeline.
- `gcframer render --progress-json`, and `python -m gcframer`.

## 0.2.1

- Linear and HDR images (`.exr`, `.hdr`, `.pfm`, float pixels) are refused with a clear error; `gcframer check` lists them.
- README: Blender workflow, and building a timeline from a Python dict.

## 0.2.0

- With the GPU backend, frames are converted to NV12 on the GPU and encoded by NVENC straight from GPU memory (PyNvVideoCodec): 111 fps instead of 75 on the demo.
- Output is BT.709, limited range, and tagged as such on every path.
- `Renderer.frame()` returns a copy (a later frame could overwrite it).

## 0.1.0

First release: timeline (YAML/JSON) with shots, camera moves, image / sprite / particles / text / group layers, keyframed values, crossfades, wipes, washes, grading and grain; video clips and image sequences as layers; CUDA backend (CuPy) with a numpy/OpenCV CPU reference; NVENC or x264 encoding; `render`, `sheet`, `bench` and `check` commands.
