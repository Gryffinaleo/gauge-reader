# Imported gauge assets (optional)

The generators in `gauge/synth/gauges/` are fully procedural, so the synthetic
dataset builds without any downloaded model. This directory is the integration
point for imported `.blend` assets when a specific real-world appearance
matters (for example a Fluke-style handheld meter or a clinical thermometer).

## Licence policy

Only **CC0** or **CC-BY** assets may be used. Reject CC-BY-NC (no commercial
use), CC-BY-SA (share-alike on derived assets) and CC-BY-ND (no adaptation — and
we always replace the display/scale geometry).

Every used asset needs an entry in `CREDITS.md` with title, author, source URL,
licence and the list of modifications.

## Candidate assets (researched 2026-11, not downloaded yet)

| Asset | Author | Licence | Faces | Planned role |
| --- | --- | --- | --- | --- |
| [Retro Multimeter](https://polyhaven.com/a/retro_multimeter) | elli moeller | CC0 | — | handheld meter variant (direct `.blend` download) |
| [Digital Panel Meter](https://sketchfab.com/models/8d53265feff14becbcbb035ad90c5e3c) | Luna_Store | CC-BY | 59,676 | panel-meter body |
| [MultiMeter - FREE](https://sketchfab.com/models/79ac684e66b34554ba869bd2fc3c2653) | Mathieu.Godard | CC-BY | 2,066 | handheld meter body |
| [Thermometer](https://sketchfab.com/models/5ef4251b270c4997aca6931a094f9621) | scootsmalone | CC-BY | 2,996 | glass thermometer body (has a printed scale) |
| [Digital thermometer](https://sketchfab.com/models/5b8642731d324582ab75251f01cddf10) | 7634hosi | CC-BY | 29,936 | electronic thermometer body |

Sketchfab downloads require a logged-in account; the licence must be re-checked
on the model page at download time.

## Why a model cannot be used as-is

The displayed digits and the liquid column are the ground truth we need to
control. Artist models usually bake both into a texture, so they must be
stripped and replaced:

- delete or hide the baked screen / liquid / printed scale;
- keep only the body, bezel, glass tube and bulb;
- the existing procedural parts (seven-segment group, liquid column, printed
  scale) are then placed on the anchors declared in `assets.json`.

That is also why the annotation stays analytic: the value comes from the
generator parameters, never from the rendered texture.

## Manifest contract

`assets.json` in this directory maps an asset name to its spec; see
`gauge/synth/assets.py` for validation. Required keys:

```jsonc
{
  "digital_panel_meter": {
    "kind": "digital_display",              // digital_display | mercury_thermometer | analog_dial
    "blend": "dataset/blender_project/types/digital_panel_meter.blend",
    "objects": ["Body", "Bezel"],           // appended by name
    "footprint_m": [[-0.65, -0.65], [0.65, -0.65], [0.65, 0.65], [-0.65, 0.65]],
    "unit_scale": 1.0,
    "screen_quad_m": [[-0.34, -0.12], [0.34, -0.12], [0.34, 0.24], [-0.34, 0.24]],
    "screen_z_m": 0.0,
    "license": "CC-BY",
    "author": "…",
    "source_url": "https://…"
  }
}
```

Mercury assets declare `tube_axis_m`, `tube_radius_m` and `scale_quad_m`
instead of the screen keys. An asset with a missing key fails at load time, so a
half-adapted model can never produce wrong labels.
