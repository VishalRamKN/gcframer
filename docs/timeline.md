[README](../README.md) · **Timeline** · [Audio](audio.md) · [Colour and EXR](colour.md) · [3D camera moves](3d.md) · [Command line and Python](cli.md) · [Blender add-on](blender.md) · [How it works](how-it-works.md)

# Timeline format

A timeline is a YAML or JSON file (or a Python dict, see [Command line and Python](cli.md)) describing the video shot by shot. Every time inside a shot is in seconds from the shot's start.

Shots can also move a camera through stills that have depth (a `camera` block on the shot, `depth` on image layers, `point` on sprites and particles): see [3D camera moves](3d.md).

```yaml
width: 1920
height: 1080
fps: 24
audio: narration.wav                 # optional: one file, or a list of tracks (see [Audio](audio.md))
grade: {saturation: 1.06, grain: 0.012, grain_scale: 2}    # default for every shot

shots:
  - id: camp
    duration: 6                      # or start/end in seconds
    transition: 1.0                  # crossfade from the previous shot, centred on the cut
    fade_in: 0.5                     # also fade_out, fade_color
    move: {zoom: [1.05, 1.18], pan: [[0.2, 0.3], [-0.2, -0.1]], ease: 0.85}   # also offset: [[x0, y0], [x1, y1]]
    wash: {color: [1, 1, 1], amount: {keys: [[4, 0], [6, 0.8]]}}
    layers:
      - type: image                  # plate: cover-fitted, follows the move
        name: plate
        src: night.png               # or a glob for an image sequence: "render/shot12/*.png"
        lift: {k: 1.6, tint: [1.04, 1.0, 0.95]}
        flicker: {depth: 0.18, waves: [[0.07, 11, 0], [0.05, 17.3, 1]]}
        gain: {keys: [[0, 0.4], [1.5, 1.0]]}
      - type: sprite                 # animated sequence anchored on the plate, screen-blended
        frames: flame/*.png
        mask: flame_mask.png
        loop_start: 24
        loop_blend: 24
        anchor: [0.55, 0.93]         # fractions of the plate: moves with the camera
        pivot: [0.5, 0.96]           # the sprite's point that sits on the anchor
        height: 0.3                  # sprite height / plate height
        color: [1.95, 1.5, 1.2]
        glow: {downscale: 8, sigma: 9, strength: 0.38}
      - type: particles              # embers / sparks
        count: 170
        anchor: [0.55, 0.9]
        scale: 0.22
        density: 0.7
      - type: image                  # RGBA layer (people, foreground), composited over
        src: people.png
      - type: image                  # a video clip works like any image layer (ProRes 4444 / VP9 alpha kept)
        src: smoke.mov
        video_start: 2.0             # seconds into the clip at the shot's start
        speed: 0.5                   # playback speed (also for image sequences)
        loop: true                   # loop instead of holding the last frame
      - type: text                   # title or caption: drawn once, blended on the GPU
        text: "The first fire\nwas the first story"
        font: fonts/Serif.ttf        # optional; Pillow's built-in font otherwise
        size: 0.05                   # font size / frame height
        position: [0.5, 0.85]        # fractions of the frame (animatable)
        anchor: [0.5, 1.0]           # the point of the text block placed at position
        start: 1.0                   # seconds from the shot's start; also end
        fade: 0.5                    # or fade_in / fade_out
        stroke: {width: 0.0015, color: [0, 0, 0]}
        shadow: {offset: [0, 0.003], blur: 0.01, opacity: 0.6}
        backing: {opacity: 0.4, padding: [0.03, 0.015], softness: 0.02}
      - type: group                  # composite several layers, then crossfade or wipe them in as one
        opacity: {keys: [[2.5, 0], [3.5, 1]]}
        wipe: {axis: x, position: 0.5, softness: 0.24}
        layers: [...]
```

**Shot reference.** `id`, `duration` (or `start` / `end`), `transition` (crossfade seconds), `fade_in` / `fade_out` / `fade_color`, `background` (colour under the layers), `move` {`zoom`, `pan`, `offset`, `ease`}, `wash` {`color`, `amount`}, `grade` (overrides the timeline's), `audio` (the shot's own tracks) and `layers`. Top level: `width`, `height`, `fps`, `grade` {`saturation`, `grain`, `grain_scale`, `seed`}, `audio`, `view_lut` (for every EXR layer without its own `lut`) and `shots`.

**Animated values.** Any numeric setting marked as animatable (`opacity`, `gain`, `height`, `anchor`, `density`, `color`, lift `k` and `tint`, wash `amount`, ...) can be a constant or `{keys: [[t, value], ...], ease: smooth|linear}`. Times are seconds from the shot's start.

**Layer reference**

| Layer | Key settings |
|---|---|
| `image` | `src` (image, glob for a sequence, or video file), `video_start`, `speed`, `loop`, `audio` (a video's own sound), `lut` (a view LUT for an EXR, or a `.cube` grade), `exposure` and `layer` (EXR only, see [Colour and EXR](colour.md)), `fit` cover/contain, `move` (overrides the shot's move), `interp` lanczos/cubic/linear, `border` reflect/replicate/constant, `lift`, `gain`, `flicker`, `opacity`, `sequence_fps` |
| `sprite` | `frames`, `mask`, `fps`, `offset`, `loop_start`, `loop_blend`, `anchor`, `pivot`, `height`, `gamma`, `color`, `clip`, `glow`, `interp`, `attach` |
| `particles` | `count`, `seed`, `density`, `anchor`, `scale`, `speed`, `rise`, `spread`, `wobble`, `twinkle`, `radius`, `min_radius`, `color`, `glow`, `attach` |
| `group` | `layers`, `opacity`, `wipe` {`axis`, `position`, `softness`, `wobble`, `fill`, `invert`} |
| `text` | `text` (`\n` for new lines), `font`, `size`, `position`, `anchor`, `align` left/center/right, `line_spacing`, `color`, `opacity`, `start`, `end`, `fade` / `fade_in` / `fade_out`, `stroke`, `shadow` {`offset`, `blur`, `gain`, `color`, `opacity`}, `backing` {`padding`, `softness`, `color`, `opacity`}, `graded` |

Sprites and particles attach to the first image layer of their list, or to the one named in `attach`.

**Video clips.** An image layer whose `src` is a video file (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`, `.mxf`) plays the clip from the shot's start at the clip's own frame rate, then holds its last frame unless `loop` is set. Clips with an alpha channel (ProRes 4444, VP9 WebM) are composited with their transparency. Set `audio: true` (or a volume, or `{volume, fade_in, fade_out}`) to keep the clip's own sound, in sync with its picture. Limit: clips with a variable frame rate, such as phone recordings, are timed by their average rate, so convert them to a constant rate first (`ffmpeg -i in.mp4 -fps_mode cfr -r 30 out.mp4`) if exact timing matters.

**Camera moves.** `zoom` scales the image from its fitted size, `pan` moves it within the room the zoom leaves (-1..1 per axis), and `offset` shifts it on screen by fractions of the frame width and height (y down), which also works at zoom 1; each goes from its start value to its end value over the shot, with `ease` from 0 (constant speed) to 1 (smooth start and stop). Outside an image with `border: constant` the layers below show through.

Text sizes and offsets are fractions of the frame height. At the top level of a shot, text is composited after the grade, so grain and saturation don't touch it; set `graded: true` to put it under the grade, in list order. Inside a group, text is composited in place. Text crossfades and fades with its shot.
