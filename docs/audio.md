[README](../README.md) · [Timeline](timeline.md) · **Audio** · [Colour and EXR](colour.md) · [3D camera moves](3d.md) · [Command line and Python](cli.md) · [Blender add-on](blender.md) · [How it works](how-it-works.md)

# Audio

`audio` is one file, or a list of tracks mixed together (ffmpeg does the mixing before encoding):

```yaml
audio:
  - {src: narration.wav, voice: true}                 # narration or dialogue
  - {src: music.wav, volume: 0.6, loop: true, duck: true, fade_out: 2}   # dips while a voice track sounds
  - {src: wind.wav, start: 12.0, offset: 3.5, duration: 8, volume: [[0, 0], [2, 0.8]]}
shots:
  - id: fire
    audio: [{src: crackle.wav, start: 0.5, volume: 0.7}]   # a shot's own sounds: start is from the shot's start
```

A track takes `src`, `start` (seconds on the timeline), `offset` (seconds into the file), `duration`, `volume` (a gain, or `[[t, gain], ...]` keyed in seconds from the track's start), `fade` / `fade_in` / `fade_out`, `loop`, `voice` and `duck` (`true`, or `{threshold, ratio, attack, release}`). Tracks are added together without normalising, so keep the volumes low enough not to clip. The mix is padded or cut to the video's length.

A video layer keeps its clip's own sound with `audio: true` (or a volume, or `{volume, fade_in, fade_out}`), in sync with its picture (see [Timeline](timeline.md#timeline-format)). When rendering part of the timeline (`--shots`, `--frames`), the sound follows the rendered shots, joined in sync. `--no-audio` leaves all sound out.
