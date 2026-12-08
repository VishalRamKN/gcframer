[README](../README.md) · [Timeline](timeline.md) · [Audio](audio.md) · **Colour and EXR** · [3D camera moves](3d.md) · [Command line and Python](cli.md) · [Blender add-on](blender.md) · [How it works](how-it-works.md)

# Colour and EXR

gcframer composites display-referred images (what you see on screen) and writes BT.709 video. A PNG or JPEG rendered with a view transform baked in is already display-referred. A scene-linear OpenEXR render is not: it holds light values, often above 1.0, and only looks right through a *view transform* such as AgX, Filmic or Standard. gcframer applies that transform with a **view LUT** when it loads the EXR, and from then on treats it like any other image.

## EXR layers

```yaml
view_lut: view_lut.npz                 # for every EXR layer without its own lut
shots:
  - id: hall
    duration: 5
    layers:
      - type: image
        src: renders/hall.exr          # or a sequence: "renders/hall_*.exr"
        exposure: -0.5                 # stops, in linear light, before the view transform
      - type: image
        src: renders/people.exr        # transparency (premultiplied in the file) is kept
        layer: Foreground              # which render layer, when the file has several
```

- `lut`: a view LUT for this layer (overrides the timeline's `view_lut`). An EXR without one is refused, because shown as it is, its colours would be wrong.
- `exposure`: brighten or darken in stops before the view transform, the way Blender's exposure works. Highlights roll off through the transform instead of clipping.
- `layer`: a render layer of a multilayer file (Blender's *ViewLayer*, or *ViewLayer.Combined*). Files with one render layer, and plain RGB(A) EXRs, need none.

Reading EXR files needs the OpenEXR package: `pip install "gcframer[exr]"` (Python 3.11 or newer). Single-layer and multilayer files are both read, as Blender 4.x and 5.x write them, with any compression. The depth pass is read too (`gcframer.exr.depth`), for the 3D camera moves planned next.

## View LUTs

A view LUT is a 65 × 65 × 65 table over a log scale of linear light, from 2⁻¹⁴ to about 340, with an entry on exactly 1.0. It is applied with trilinear interpolation when the image loads, so it costs nothing per frame. There are two ways to make one:

- **The Blender add-on** bakes the scene's own colour management (display, view transform, look, exposure, gamma) with Blender's OpenColorIO configuration, each time it writes the timeline. Choose *Still Format: EXR* (see [Blender add-on](blender.md)).
- **`gcframer lut`** bakes one from any OpenColorIO configuration (needs `pip install "gcframer[ocio]"`):

  ```bash
  gcframer lut -o agx.npz --config /path/to/blender/5.3/datafiles/colormanagement/config.ocio \
               --view AgX --look "AgX - Punchy" --exposure 0.5
  ```

**How exact.** Against Blender's own PNG of the same render, the view LUT matches to 61–71 dB (at most about a quarter of an 8-bit level) for AgX (with its looks), Filmic and Standard, with exposure and gamma. The test suite checks this on Blender 4.2, 4.5 and 5.3. *Khronos PBR Neutral* matches to about 44 dB (up to a few levels in bright, saturated colours): its hue-preserving highlight compression has corners a table can't follow exactly. If that matters, render PNG stills instead. Blender's curve mapping (*Use Curves* in Color Management) isn't carried into the LUT.

## Creative LUTs

`lut` on a PNG, JPEG or 16-bit image applies a standard 3D `.cube` LUT (Adobe / Resolve format, `LUT_3D_SIZE`, optional `DOMAIN_MIN` / `DOMAIN_MAX`) as a grade when the image loads, display values in and out:

```yaml
- type: image
  src: plate.png
  lut: grades/warm.cube
```

## Alpha

EXR stores colour premultiplied by alpha, in linear light. gcframer divides it out, applies the view LUT to the colour and keeps the alpha, so a transparent EXR layer composites like a transparent PNG. Edges are blended in display space, as with PNGs, which can differ slightly from compositing in linear light at soft edges.
