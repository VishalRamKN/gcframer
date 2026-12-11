[README](../README.md) · [Timeline](timeline.md) · [Audio](audio.md) · [Colour and EXR](colour.md) · [3D camera moves](3d.md) · **Command line and Python** · [Blender add-on](blender.md) · [How it works](how-it-works.md)

# Command line and Python

| Command | What it does |
|---|---|
| `gcframer render TIMELINE -o out.mp4` | Render to H.264 (MP4) with AAC sound, mixed from the timeline's audio tracks |
| `gcframer sheet TIMELINE -o sheet.png` | Contact sheet: start, middle and end frame of every shot |
| `gcframer bench TIMELINE [--frames N]` | Compositing speed, without encoding |
| `gcframer check TIMELINE` | Parse the timeline and list missing, unreadable or unsupported files (e.g. an EXR without a view LUT) |
| `gcframer lut -o view.npz --config config.ocio --view AgX` | Bake a view LUT for EXR layers from an OpenColorIO config (see [Colour and EXR](colour.md)) |

Options for `render` (and, where they apply, `sheet` and `bench`):

| Option | Meaning |
|---|---|
| `--backend auto\|cpu\|gpu` | Compositing backend (`auto`: the GPU when CuPy and an NVIDIA GPU are present) |
| `--codec auto\|nvenc\|x264` | Encoder (`auto`: NVENC when available, else x264) |
| `--quality N` | NVENC `cq` or x264 `crf` (default 18 / 16; lower is better and bigger) |
| `--no-gpu-encode` | With NVENC, copy frames to the host and encode through ffmpeg instead of straight from GPU memory |
| `--video-decode cpu\|nvdec` | Decoder for video layers |
| `--workers N` | CPU backend: worker processes rendering frames in parallel (default: half the cores, fewer if free memory is short; `1`: render in this process). See the note below |
| `--frames A:B` / `--shots ID,ID` | Render part of the timeline. The audio follows, in sync, joined across several shots |
| `--no-audio` | Leave out all sound |
| `-q` | No progress output |
| `--progress-json` | Progress as JSON lines (`{"done", "total", "fps"}`), for tools that drive gcframer |

### Parallel CPU rendering and hardware

With `--backend cpu`, `render` and `bench` use several worker processes, each rendering a run of frames. The frames are identical to a single-process render. Each worker holds its own copy of the stills, so memory grows with `--workers`.

This keeps every core busy for the whole render, which is also when a laptop draws the most power. Use a healthy charger, cable and ports, and keep the vents clear. If a machine shuts down, sparks or overheats under load, stop and have the hardware checked before rendering again. During development, a laptop switched off with a spark from a USB port side while rendering on all cores (see [#4](https://github.com/VishalRamKN/gcframer/issues/4)). `--workers 2` keeps the load lower.

## From Python

```python
from gcframer import Timeline, Renderer, get_backend

tl = Timeline.load("timeline.yaml")
r = Renderer(tl, get_backend("auto"))      # "gpu", "cpu" or "auto"
frame = r.frame(120)                        # (H, W, 3) uint8 RGB numpy array
gpu = r.frame_gpu(120)                      # the same frame as float32 0..1, still in GPU memory (CuPy)
```

A timeline doesn't have to be a file. `Timeline` takes the same structure as a Python dict, so code can build one directly; relative paths are resolved against `base`:

```python
shots = [{"id": f"s{i}", "duration": 5, "transition": 1.0,
          "move": {"zoom": [1.0, 1.15]},
          "layers": [{"type": "image", "src": f"stills/{i:03d}.png"}]} for i in range(12)]
tl = Timeline({"width": 1920, "height": 1080, "fps": 24, "audio": "narration.wav", "shots": shots}, base="project/")
```

`Renderer(..., overlay=fn)` calls `fn(shot, frame_index, rgb)` on every finished frame, for anything the layers don't cover. It runs on the host, so for text prefer the `text` layer, which is drawn once and blended on the GPU.
