# configs/synth — synthetic generation configs

`synth.json` is the default config used by `scripts/build_dataset.sh`.

Keys (all optional, defaults in `gauge/synth/config.py`):

- `asset_root`: Blender assets (`.blend`, fonts, HDRI) — `references/SyncG`
- `catalog`: scale catalogue — `configs/gauge_catalog.json`
- `width`, `height`, `samples`, `denoise`, `max_bounces`, `threads`, `jpeg_quality`
- `view_angle`: bucket probabilities + degree ranges (frontal / small / medium)
- `n_gauges`, `dial_ratio`, `min_gauge_gap_px`, `wall_prob`
- `text_size`, `font_pool`, `start_seed`, `count`
- `splits`: `{"train": 0.9, "val": 0.1}` (deterministic per-seed assignment)
- `variant` (CLI): `main` (mixed scales) or `decimal` (scales that need decimal labels)
