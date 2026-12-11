# gcframer

[![CI](https://github.com/VishalRamKN/gcframer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/VishalRamKN/gcframer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/gcframer)](https://pypi.org/project/gcframer/)
[![Python](https://img.shields.io/pypi/pyversions/gcframer)](https://pypi.org/project/gcframer/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](https://github.com/VishalRamKN/gcframer/blob/main/LICENSE)

**GPU compositing framer: turns stills, image sequences and video clips into finished video.**

![A painting gains layers one at a time: camera move, firelight, animated fire, embers, caption and grain. Then the same shot renders live on the CPU and the GPU side by side: the GPU finishes all 144 frames in 1.3 s, the CPU takes 26.8 s, and the result card shows 19.9x faster](https://raw.githubusercontent.com/VishalRamKN/gcframer/main/docs/demo.webp)

<sub>Made by [examples/paintings/showcase.py](https://github.com/VishalRamKN/gcframer/blob/main/examples/paintings/showcase.py): the build-up, then a replay of real per-frame timings from both backends. Painting: Aert van der Neer, *The Farrier* (1650s), The Metropolitan Museum of Art, [Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access) (CC0).</sub>

gcframer takes rendered or painted stills, image sequences or video clips, plus a timeline file (YAML or JSON), and produces a finished video. It handles camera moves (zoom, pan and offset, or [3D moves](https://github.com/VishalRamKN/gcframer/blob/main/docs/3d.md) through Blender stills with depth, with true parallax), animated fire and smoke sprites, rising embers, light flicker, titles and captions, crossfades, wipes, colour washes, grading, film grain and a multi-track sound mix (music ducked under narration, sound effects, the clips' own sound). A [Blender add-on](https://github.com/VishalRamKN/gcframer/blob/main/docs/blender.md) turns a scene's shots, or the Video Sequence Editor's edit, into a gcframer timeline. The compositing runs in custom CUDA kernels through [CuPy](https://cupy.dev), and the video is encoded with NVENC. Without an NVIDIA GPU, it falls back to a numpy/OpenCV CPU path that gives the same picture.

It was built to composite a long-form narrated history series from Blender stills, where a CPU compositor took about an hour per episode.

## Speed

Measured on a laptop: Intel Core i5-12450H (12 threads) and an RTX 3050 Laptop GPU (4 GB, PCIe 4.0 x8), 1920×1080 frames at 24 fps.

| | CPU (numpy + OpenCV) | GPU (CUDA) | Speedup |
|---|---|---|---|
| Demo timeline, compositing | 184 ms/frame | **8.4 ms/frame** | 22× |
| Fire shot of the paintings example, compositing | 166 ms/frame | **7.7 ms/frame** | 22× |
| 1080p H.264 video as the plate, with a camera move and caption | 87 ms/frame | **7.1 ms/frame** | 12× |
| Demo timeline, full render to H.264 (x264 on the CPU, NVENC on the GPU) | 4.8 fps | **111 fps** | 23× |

*Compositing* means building each finished frame into host memory, without encoding (`gcframer bench`). At the full-render rate, an hour of 24 fps video takes about 13 minutes on the GPU and 5 hours on the CPU. On the GPU, frames are encoded straight from GPU memory; copying each frame to the host and piping it to ffmpeg instead (`--no-gpu-encode`) gives 75 fps.

## Install

```bash
pip install gcframer            # CPU only
pip install "gcframer[gpu]"     # + CuPy, the CUDA runtime/NVRTC wheels and PyNvVideoCodec (no CUDA toolkit install needed)
pip install "gcframer[gpu,exr]" # + OpenEXR, for scene-linear EXR renders (Python 3.11+)
```

You also need `ffmpeg` 5.1 or newer on the PATH. NVENC is used when your ffmpeg build and driver support it. A recent NVIDIA driver is the only system requirement for the GPU path. The first GPU render after installing is slower: CuPy compiles the CUDA kernels once and caches them.

## Quick start

The examples live in the repository:

```bash
git clone https://github.com/VishalRamKN/gcframer && cd gcframer
python examples/make_demo_assets.py                    # procedural demo images (no downloads)
gcframer render examples/demo/timeline.yaml -o demo.mp4
gcframer sheet  examples/demo/timeline.yaml -o sheet.png   # start / middle / end of every shot
gcframer bench  examples/demo/timeline.yaml --backend cpu  # compare with --backend gpu

python examples/paintings/fetch.py                     # three public-domain paintings (8 MB)
gcframer render examples/paintings/timeline.yaml -o paintings.mp4
python examples/paintings/showcase.py -o showcase.mp4  # the README animation, with your own CPU vs GPU timings
```

From Python:

```python
from gcframer import Timeline, Renderer, get_backend

tl = Timeline.load("timeline.yaml")
r = Renderer(tl, get_backend("auto"))      # "gpu", "cpu" or "auto"
frame = r.frame(120)                        # (H, W, 3) uint8 RGB numpy array
```

A minimal timeline:

```yaml
width: 1920
height: 1080
fps: 24
audio: narration.wav
shots:
  - id: dawn
    duration: 6
    move: {zoom: [1.0, 1.15], ease: 0.85}          # a slow push in
    layers:
      - {type: image, src: dawn.png}
      - {type: text, text: "Chapter one", size: 0.06, position: [0.5, 0.85], fade: 0.5}
  - id: camp
    duration: 5
    transition: 1.0                                 # crossfade
    layers: [{type: image, src: camp.png}]
```

## Documentation

| | |
|---|---|
| [Colour and EXR](https://github.com/VishalRamKN/gcframer/blob/main/docs/colour.md) | Scene-linear EXR renders shown exactly as Blender shows them (view LUTs), exposure, creative `.cube` LUTs |
| [3D camera moves](https://github.com/VishalRamKN/gcframer/blob/main/docs/3d.md) | Dolly, truck, crane and orbit through Blender stills with depth: true parallax at about 110 fps |
| [Timeline format](https://github.com/VishalRamKN/gcframer/blob/main/docs/timeline.md) | Shots, layers (image, video, sprite, particles, text, group), camera moves, keyed values, grading |
| [Audio](https://github.com/VishalRamKN/gcframer/blob/main/docs/audio.md) | Several tracks, music ducked under narration, shot sound effects, clips' own sound |
| [Command line and Python](https://github.com/VishalRamKN/gcframer/blob/main/docs/cli.md) | `render`, `sheet`, `bench`, `check` and their options; the Python API |
| [Blender add-on](https://github.com/VishalRamKN/gcframer/blob/main/docs/blender.md) | Shots from markers and cameras, or the Video Sequence Editor's edit; the Blender workflow |
| [How it works](https://github.com/VishalRamKN/gcframer/blob/main/docs/how-it-works.md) | The CUDA kernels, encoding from GPU memory, the sound mix; development and tests |
| [Changelog](https://github.com/VishalRamKN/gcframer/blob/main/CHANGELOG.md) | What changed in each release |
| [Roadmap](https://github.com/VishalRamKN/gcframer/blob/main/ROADMAP.md) | What's planned next, and the [project board](https://github.com/users/VishalRamKN/projects/2) |

## Contributing

Bug reports, fixes and features are welcome. The [roadmap](https://github.com/VishalRamKN/gcframer/blob/main/ROADMAP.md) lists what's planned, and [good first issues](https://github.com/VishalRamKN/gcframer/labels/good%20first%20issue) are a way in. Questions and ideas go to [Discussions](https://github.com/VishalRamKN/gcframer/discussions). See [CONTRIBUTING.md](https://github.com/VishalRamKN/gcframer/blob/main/CONTRIBUTING.md) for setting up and running the tests, and the [Code of Conduct](https://github.com/VishalRamKN/gcframer/blob/main/CODE_OF_CONDUCT.md). Report security problems privately, as [SECURITY.md](https://github.com/VishalRamKN/gcframer/blob/main/SECURITY.md) describes.

## Licence

gcframer is MIT-licensed: see [LICENSE](https://github.com/VishalRamKN/gcframer/blob/main/LICENSE). The Blender add-on in [`blender/`](https://github.com/VishalRamKN/gcframer/tree/main/blender) is GPL-3.0-or-later, as all Blender add-ons must be: see [blender/LICENSE](https://github.com/VishalRamKN/gcframer/blob/main/blender/LICENSE). The add-on runs gcframer as a separate program, so gcframer itself stays MIT.
