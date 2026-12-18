[README](../README.md) · [Timeline](timeline.md) · [Audio](audio.md) · [Colour and EXR](colour.md) · [3D camera moves](3d.md) · [Command line and Python](cli.md) · **Blender add-on** · [How it works](how-it-works.md)

# Blender add-on

The add-on in [`blender/`](https://github.com/VishalRamKN/gcframer/tree/main/blender) turns a Blender scene into a gcframer timeline and renders it, from one of two sources: shots set up with timeline markers (Blender renders one still per shot, gcframer adds the motion and effects), or the Video Sequence Editor's edit. It needs Blender 4.2 or newer.

**Install.** gcframer runs as a separate program, so install it outside Blender (`pip install "gcframer[gpu]"`). Install the add-on from the release's `gcframer-blender-X.Y.Z.zip` (Edit > Preferences > Get Extensions > Install from Disk). If Blender doesn't find `gcframer` on the PATH, set its path in the add-on's preferences: the `gcframer` program, or a Python interpreter that has it (*Check gcframer* tests it). The add-on is GPL-3.0-or-later, like all Blender add-ons; gcframer itself stays MIT.

*Still Format* (PNG or EXR) sets how the Markers source renders stills; see the Blender workflow below.

**Buttons** (Properties > Output > gcframer):

| Button | What it does |
|---|---|
| *Render Stills* (*Render Scene Strips* with the Sequencer source) | 16-bit PNG stills with the scene's view transform, into the output folder. *Keep Existing* skips stills already there, to resume |
| *Contact Sheet* | Start, middle and end of each shot, shown in an Image Editor (or a new window) |
| *Render Video* | Writes the timeline and runs gcframer in the background with a progress bar; Esc or the X button cancels, and the last good video is kept |
| *Write Timeline* | Saves `timeline.json` in the output folder, to edit or render by hand |

Before rendering stills, the add-on checks the output folder and any source files that the selected mode uses,
such as a soundtrack, fire frames and their masks, or media on active Sequencer strips. A folder in Frames
still selects PNG files; an explicit glob can match other image formats. Fire objects with Frames unset
are reported as missing inputs. If an input is missing or the output is not writable, the add-on lists the
problems together without rendering any stills.

## Source: Markers

- **Shots are timeline markers.** A shot runs from its marker to the next one (the last to the scene's end frame) and is seen through the camera bound to its marker (Ctrl+B in the timeline), or the scene camera. Each marker carries its own camera move (push in, pull out, pan, rise, sink or custom zoom and pan), crossfade and caption, in the *Shots* list.
- **3D moves.** A marker's *3D Move* (the camera's own animation, or a dolly, truck, crane or orbit preset) renders the shot as EXR stills with depth, with as much overscan as the move needs, and gcframer moves the camera through them with true parallax. Camera depth of field is turned off for each 3D still and restored after rendering. To bake the blur into a particular still, enable *Keep Depth of Field* for that marker in *Shots*; the panel warns that the blur won't follow the camera move. See [3D camera moves](3d.md).
- **View layers become layers.** The first enabled view layer is the plate. Any other is rendered with a transparent background and composited over the fire and embers: put the people in one, with the rest of the set as a holdout, and they stand in front of the fire. A view layer's role can be set in *Layers and Grade*.
- **Empties place the effects.** Mark an empty as a fire and/or embers (Add > gcframer Fire, or Object Properties > gcframer Effect). The add-on projects it into every shot's still: the empty marks the base, its size sets the height, and it is skipped in shots where it is behind the camera. Fire also makes the plate's light flicker.

Example scene, built by a script:

```bash
python examples/make_demo_assets.py                          # the flame frames
blender -b --python examples/blender/campfire.py -- campfire.blend
blender -b campfire.blend --python-expr "import bpy; bpy.ops.gcframer.render_stills(); bpy.ops.gcframer.render_video()"   # with the add-on installed; or open it and use the buttons
```

## Source: Sequencer

The edit in the Video Sequence Editor becomes the timeline. The video is cut into shots wherever a picture strip starts or ends, and the strips visible over that range become the shot's layers, bottom channel first. The scene's frame range is rendered, and the test suite renders an edit both ways and compares the frames with Blender's own render.

| In the sequencer | In gcframer |
|---|---|
| Image, image sequence and movie strips | Image layers (movies play in real time from their trim point) |
| Strip transform: scale and position, keyframed or not | Camera moves (`zoom` and `offset`), with the easing estimated from the curve |
| Opacity, and its keyframes | Layer opacity (fades) |
| Cross and Gamma Cross effects | Crossfades, centred on the middle of the effect (Wipe: approximated by a crossfade) |
| Colour strips | The background, or a colour wash (a fade to black) |
| Text strips | Text layers: position, size, colour, outline, shadow, box and fades (Blender's own font unless the strip has one) |
| Sound strips, with volume keyframes | Audio tracks. Mark them *Voice* or *Duck* in the sequencer's sidebar (Strip > gcframer) to dip the music under the narration |
| Scene strips | A still of that scene (from the strip's camera, at its first frame), rendered by *Render Scene Strips* |
| Muted strips and channels, meta strips | Left out / opened up |

Not carried over, with a warning in the status bar and the console: rotation, crop, flips, blend modes other than alpha over and replace, saturation, strip modifiers, sound pan and speed, packed sounds (unpack them first) and other effects. The scene's frame rate is rounded to a whole number. In Blender 5 the sequencer can show a different scene from the Properties editor's; gcframer uses the Properties editor's scene.

## Blender workflow

gcframer composites finished 2D images. It doesn't replace Blender's compositor or a 3D camera move, so plan the split like this:

- **Stills: PNG or EXR.** With *Still Format: PNG*, Blender bakes its view transform (Standard, AgX, Filmic, ...) into 16-bit PNGs. With *EXR*, the stills stay scene-linear (with the depth pass), and the add-on bakes the scene's view transform, look, exposure and gamma into a view LUT every time it writes the timeline: change the look or exposure in Blender and re-render the video in seconds, without rendering the stills again. EXR needs `pip install "gcframer[exr]"`. Either way gcframer outputs BT.709 video; see [Colour and EXR](colour.md).
- **Camera moves: 2D or 3D.** A 2D move (zoom, pan) scales and crops a flat image. A *3D Move* reprojects stills with depth, so near objects shift against far ones, as long as the move is small enough not to reveal what the still never saw ([3D camera moves](3d.md)). For larger moves, render the shot in Blender.
- **Render passes: depth only.** gcframer reads the Z pass for 3D moves, but not Mist, Cryptomatte or Light Groups. Do other pass-based work in Blender's compositor and export the result; use gcframer for what comes after: timing, camera moves on stills, fire, embers, text, grading and encoding.
- **Where it pays off.** Blender's GPU compositor speeds up node trees, but its Video Sequence Editor and encoding are slow at stacking 2D layers over hundreds of shots. That stage is what gcframer is for.
