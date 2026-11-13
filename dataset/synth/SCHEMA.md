# dataset/synth — synthetic multi-type gauge data

Output location for `gauge.synth.generate()`. Images and annotations are
gitignored; only this schema stays in the repository.

## Layout

```text
dataset/synth/
├── images/          # gitignored
├── annotations/     # gitignored
├── manifest.jsonl   # gitignored
└── progress.json    # gitignored
```

## Scene composition

A regular scene contains at least one gauge of **each** supported type; the
default composition is one `analog_dial`, one `digital_display` and one
`mercury_thermometer`. `require_all_types` in the generation config enforces
this, and the generator retries until all three are present and visible.

## Annotation schema

Required fields: `scene_id`, `split`, `source`, `variant`, `seed`, `git_commit`,
`gauge_types`.

`split ∈ {train, val, ood}`; `ood` scenes are generated with stronger degradation and
larger view angles and are used only for evaluation. `source = "synth-negative"`
marks gauge-free background scenes (empty `gauges`) used as hard negatives for S0.

Every gauge carries the common fields below; `gauge_type` selects the
type-specific payload:

```jsonc
{
  "scene_id": "main_000123",
  "split": "train",
  "source": "synth",
  "variant": "main",
  "seed": 123,
  "git_commit": "<sha>",
  "gauge_types": ["analog_dial", "digital_display", "mercury_thermometer"],
  "degradation": {"noise": 6.2, "glare": true, "jpeg": 71},
  "gauges": [{
    "gauge_id": 0,
    "gauge_type": "analog_dial",          // analog_dial | digital_display | mercury_thermometer
    "unit": "MPa",
    "unit_text": {"content": "MPa", "bbox": [x1, y1, x2, y2], "role": "unit"},
    "bbox_2d": [x, y, w, h],
    "footprint": [[x, y], ...],           // projected outline, >= 4 points
    "viewport": {
      "view_angle_deg": 12.3, "camera_view_angle_deg": 12.3,
      "azimuth_deg": 40.0, "roll_deg": 3.1,
      "visibility": 1.0, "truncation": 0.0, "occlusion": 0.0
    }
  }]
}
```

### `analog_dial`

```jsonc
{
  "case_mm": 100, "accuracy_class": "1.6",
  "range": {"min": 0.0, "max": 1.6}, "division": 0.05, "divisions": 32,
  "label_step": 0.2,
  "dial_center": [x, y], "dial_radius": px,
  "keypoints": {
    "center": [x, y], "pointer_tip": [x, y], "pointer_tail": [x, y],
    "arc_start": [x, y], "arc_end": [x, y], "dial_top": [x, y], "dial_right": [x, y],
    "visibility": [1, 1, 1, 1, 1, 1, 1]
  },
  "ellipse": {"a": ax, "b": bx, "theta_deg": deg},
  "homo_dial": [[...], [...], [...]],
  "arcs": [{
    "arc_id": 0, "value_start": 0.0, "value_end": 1.6, "unit": "MPa",
    "angle_start_deg": 225.0, "angle_end_deg": -45.0, "span_deg": 270.0,
    "ticks": [{"obb8": [...], "value": 0.4}],
    "labels": [{"bbox": [...], "content": "0.4", "role": "value", "conf": 1.0}]
  }],
  "pointers": [{
    "obb8": [...], "tip_kp": [x, y], "tail_kp": [x, y],
    "style": "blade", "color_rgb": [200, 30, 30],
    "bound_arc": 0, "angle_deg": 213.4, "value": 0.87
  }],
  "uncertainty": {"reading_fs": 0.01, "angle_deg": 0.3}
}
```

### `digital_display`

`display_text` is the exact on-screen string (leading blanks included when the
meter blanks leading zeros). `value` is `null` for an overload (`OL`) or a
blank screen; `char_boxes` spells `display_text` without the blanks, one entry
per visible character (the decimal point is its own entry).

```jsonc
{
  "display_quad": [[x, y] x4],
  "display_text": " 23.6",
  "value": 23.6,
  "unit": "V",
  "screen_mode": "lcd",                 // lcd | led
  "overload": false,
  "char_boxes": [{"ch": "2", "bbox": [x1, y1, x2, y2]}, ...]
}
```

### `mercury_thermometer`

The liquid column is linear in the value between `scale_min_pt` and
`scale_max_pt`; `column_top` is the projected meniscus position.

```jsonc
{
  "range": {"min": -30.0, "max": 110.0},
  "division": 1.0, "label_step": 10.0,
  "value": 23.0,
  "column_top": [x, y],
  "tube_axis": [[x, y], [x, y]],
  "scale_min_pt": [x, y],
  "scale_max_pt": [x, y]
}
```

`role ∈ {value, unit, serial, brand, class}`. The unit is also rendered as its own
annotated text object (`unit_text`), so S3 can OCR `MPa` / `kPa` separately from the
scale labels. Training labels are derived from this schema; exported YOLO labels
must not be edited by hand. `python main.py export-labels --out router` produces
the three-class detection set used by the gauge-type router.
