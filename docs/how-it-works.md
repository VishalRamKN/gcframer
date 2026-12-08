[README](../README.md) · [Timeline](timeline.md) · [Audio](audio.md) · [Colour and EXR](colour.md) · [3D camera moves](3d.md) · [Command line and Python](cli.md) · [Blender add-on](blender.md) · **How it works**

# How it works

- **Warp kernel.** Affine resampling with OpenCV's Lanczos4, cubic and linear weights, and its border modes. Camera moves are axis-aligned, so the warp runs as two 1-D passes (8 + 8 taps instead of 64). Premultiplication happens per tap, so RGBA edges stay clean. Images stay in GPU memory in their file's 8/16-bit type, which takes a quarter of the space of float, and an LRU cache drops the least recently used.
- **Fused per-pixel kernels.** Layer-over (clip, lift, gain, opacity, blend), grade (saturation and grain) and quantisation each run in one pass.
- **Bounded effects.** Sprites, glow and particles are computed only inside their on-screen box. The glow box is aligned to the downscale grid, so the result is identical to a full-frame computation.
- **Deterministic grain.** Grain comes from a counter-based hash, not RNG state, so the CPU and GPU produce the same noise and any frame can be rendered on its own.
- **Text drawn once.** Each text layer is rasterised once with Pillow into four masks (backing, shadow, stroke, fill). The shadow blur and soft backing are part of that step, so each frame is one kernel pass over the text's box (about 0.2 ms for a two-line caption with all four masks). Moving text is shifted with sub-pixel accuracy.
- **Video and sequences decoded ahead.** Video clips are decoded by ffmpeg in a background process, a few frames ahead of the renderer, so decoding overlaps with compositing (`--video-decode nvdec` uses the GPU's decoder instead). Image sequences are read by a small thread pool the same way. Frames are exact: a clip's frame *i* is shown from *i / fps*, with accurate seeks when the renderer jumps.
- **3D reprojection.** A depth layer's still becomes a mesh once (a vertex per pixel, two triangles per square of four, torn where the depth jumps, edge depths taken from fully covered pixels) and stays in GPU memory: 5 bytes per pixel. Every frame, one CUDA thread per vertex projects it into the current camera, one thread per triangle writes the nearest surface into a visibility buffer (a 64-bit `atomicMin` of depth and triangle number, so ties break the same way every run), and one thread per pixel works out where it lands in the still and samples it with the layer's filter. On a plate, torn triangles are kept as fill behind everything else, which closes the small gaps a moving object opens.
- **Hidden layers skipped.** Layers fully covered by an opaque layer above them aren't composited.
- **Sound mixed once, deterministically.** ffmpeg only decodes each audio track (trimmed, looped); the trims, delays, volume curves, fades, the sidechain compressor that ducks music under the voice (10 ms windows, attack and release) and the sum are computed in numpy a second at a time, so the mix is identical on every run. It is written to a temporary WAV, cut to the rendered shots, then encoded to AAC with the video. A single plain soundtrack is used as it is.
- **EXR converted on load.** A scene-linear EXR is read with OpenEXR, its alpha divided out, exposure applied, and passed through the view LUT (trilinear, a band of rows at a time) into 16-bit display values when it is loaded; after that it is cached and composited like a 16-bit PNG, so it costs nothing per frame.
- **Encoding from GPU memory.** With the GPU backend, each finished frame is converted to NV12 (BT.709) by a CUDA kernel and handed to NVENC through [PyNvVideoCodec](https://pypi.org/project/PyNvVideoCodec/) while the next frame composites; only the compressed stream leaves the GPU, and ffmpeg just writes the container and audio. Without it (CPU backend, `--no-gpu-encode`, or PyNvVideoCodec missing), frames are copied to pinned host buffers and piped to ffmpeg from a writer thread. Either way the output is BT.709, limited range, and tagged as such.

The CPU backend is the reference implementation. The test suite checks the GPU kernels against it: warps against OpenCV and against an exact float64 Lanczos, plus noise, splats, blur, 3D reprojection, and whole frames, which must reach PSNR above 45 dB. The 3D geometry is checked exactly on synthetic scenes (a camera move of *t* shifts a plane at depth *z* by *f·t/z* pixels; turning and zooming give the matching homography at any depth), and against Blender's own renders of moved cameras.

## Development and tests

```bash
pip install -e ".[gpu,dev]"   # dev includes OpenEXR (Python 3.11+); the gcframer lut tests need ".[ocio]"
python examples/make_demo_assets.py
pytest -q                 # GPU tests are skipped when CuPy or a GPU is missing
GCFRAMER_BLENDER=/path/to/blender pytest -q tests/test_blender_addon.py   # the add-on, run inside Blender
```
