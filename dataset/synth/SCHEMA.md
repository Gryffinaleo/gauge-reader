# dataset/synth — synthetic data output (reserved)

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

## Annotation schema

Required fields: `scene_id`, `split`, `source`, `variant`, `seed`, `git_commit`.

`split ∈ {train, val, ood}`; `ood` scenes are generated with stronger degradation and
larger view angles and are used only for evaluation. `source = "synth-negative"`
marks gauge-free background scenes (empty `gauges`) used as hard negatives for S0.

```jsonc
{
  "scene_id": "syn_000123",
  "split": "train",
  "source": "synth",
  "variant": "main",
  "seed": 123,
  "git_commit": "<sha>",
  "degradation": {"noise": 6.2, "glare": true, "jpeg": 71},
  "gauges": [{
    "bbox_2d": [x, y, w, h],
    "dial_center": [x, y], "dial_radius": px,
    "unit": "MPa",
    "unit_text": {"content": "MPa", "bbox": [x1, y1, x2, y2], "role": "unit"},
    "keypoints": {
      "center": [x, y], "pointer_tip": [x, y], "pointer_tail": [x, y],
      "arc_start": [x, y], "arc_end": [x, y], "dial_top": [x, y], "dial_right": [x, y],
      "visibility": [1, 1, 1, 1, 1, 1, 1]
    },
    "ellipse": {"a": ax, "b": bx, "theta_deg": deg},
    "homo_dial": [[...], [...], [...]],
    "arcs": [{
      "arc_id": 0,
      "value_start": 0.0, "value_end": 1.6, "unit": "MPa",
      "angle_start_deg": 225.0, "angle_end_deg": -45.0,
      "ticks": [{"obb8": [...], "value": 0.4}],
      "labels": [{"bbox": [...], "content": "0.4", "role": "value", "conf": 1.0}]
    }],
    "pointers": [{
      "obb8": [...], "tip_kp": [x, y], "tail_kp": [x, y],
      "style": "blade", "color_rgb": [200, 30, 30],
      "bound_arc": 0, "angle_deg": 213.4, "value": 0.87
    }],
    "uncertainty": {"reading_fs": 0.01, "angle_deg": 0.3}
  }]
}
```

`role ∈ {value, unit, serial, brand, class}`. The unit is also rendered as its own
annotated text object (`unit_text`), so S3 can OCR `MPa` / `kPa` separately from the
scale labels. Training labels are derived from this schema; exported YOLO labels
must not be edited by hand.
