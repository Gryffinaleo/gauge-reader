"""Dataset validation for ``dataset/synth`` (standard library only).

Checks every annotation against the documented schema, verifies the paired JPEG
exists with matching dimensions, and reports per-file errors. Runs in the host
Python environment (no Blender, no numpy, no third-party packages)::

    python gauge/synth/validate.py --dataset dataset/synth

Exit code is 0 only when every annotation passes.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path

NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
ROLES = {"value", "unit", "serial", "brand", "class"}
GAUGE_TYPES = ("analog_dial", "digital_display", "mercury_thermometer")
KEYPOINT_NAMES = (
    "center",
    "pointer_tip",
    "pointer_tail",
    "arc_start",
    "arc_end",
    "dial_top",
    "dial_right",
)


def jpeg_size(path: Path) -> tuple[int, int] | None:
    data = path.read_bytes()
    if data[:2] != b"\xff\xd8":
        return None
    offset = 2
    while offset + 9 < len(data):
        if data[offset] != 0xFF:
            offset += 1
            continue
        marker = data[offset + 1]
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            offset += 2
            continue
        segment_length = int.from_bytes(data[offset + 2:offset + 4], "big")
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            height, width = struct.unpack(">HH", data[offset + 5:offset + 9])
            return int(width), int(height)
        offset += 2 + segment_length
    return None


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _check_point(value, label: str, errors: list[str]) -> None:
    if not (isinstance(value, list) and len(value) == 2 and all(_is_number(v) for v in value)):
        errors.append(f"{label} must be [x, y]")


def _check_obb8(value, label: str, errors: list[str]) -> None:
    if not (isinstance(value, list) and len(value) == 8 and all(_is_number(v) for v in value)):
        errors.append(f"{label} must be 8 numbers")


def _matrix_inverse(matrix) -> list[list[float]] | None:
    """Inverse of a 3x3 homography, or None when the matrix is not usable."""
    if not (isinstance(matrix, list) and len(matrix) == 3
            and all(isinstance(row, list) and len(row) == 3 for row in matrix)):
        return None
    (a, b, c), (d, e, f), (g, h, i) = matrix
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(float(det)) < 1e-12:
        return None
    return [
        [(e * i - f * h) / det, -(b * i - c * h) / det, (b * f - c * e) / det],
        [-(d * i - f * g) / det, (a * i - c * g) / det, -(a * f - c * d) / det],
        [(d * h - e * g) / det, -(a * h - b * g) / det, (a * e - b * d) / det],
    ]


def _unproject(matrix, point) -> tuple[float, float] | None:
    """Map an image point back to the dial plane with an inverse homography."""
    if matrix is None or not (isinstance(point, list) and len(point) == 2
                              and all(_is_number(v) for v in point)):
        return None
    x, y = float(point[0]), float(point[1])
    w = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if abs(w) < 1e-12:
        return None
    return ((matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / w,
            (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / w)


def _dial_angle(point) -> float:
    return math.degrees(math.atan2(float(point[1]), float(point[0]))) % 360.0


def _check_footprint(value, label: str, errors: list[str]) -> None:
    if not isinstance(value, list) or len(value) < 4:
        errors.append(f"{label} must be a list of at least 4 [x, y] points")
        return
    for index, point in enumerate(value):
        _check_point(point, f"{label}[{index}]", errors)


def _point_in_quad(point, quad) -> bool:
    """Convex quad containment (quad is expected in order)."""
    if not (isinstance(quad, list) and len(quad) >= 3):
        return True
    x, y = float(point[0]), float(point[1])
    sign = 0
    for index in range(len(quad)):
        ax, ay = float(quad[index][0]), float(quad[index][1])
        bx, by = float(quad[(index + 1) % len(quad)][0]), float(quad[(index + 1) % len(quad)][1])
        cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if abs(cross) < 1e-6:
            continue
        direction = 1 if cross > 0 else -1
        if sign == 0:
            sign = direction
        elif sign != direction:
            return False
    return True


def _validate_digital(gauge: dict, prefix: str, errors: list[str]) -> None:
    quad = gauge.get("display_quad")
    if not (isinstance(quad, list) and len(quad) == 4 and all(
            isinstance(point, list) and len(point) == 2 and all(_is_number(v) for v in point)
            for point in quad)):
        errors.append(f"{prefix}.display_quad must be four [x, y] points")
        quad = None
    text = gauge.get("display_text")
    if not (isinstance(text, str) and 0 < len(text) <= 8):
        errors.append(f"{prefix}.display_text must be a string of 1..8 characters")
        text = ""
    if gauge.get("screen_mode") not in {"lcd", "led"}:
        errors.append(f"{prefix}.screen_mode must be 'lcd' or 'led'")
    overload = bool(gauge.get("overload"))
    blank = isinstance(text, str) and text.strip() == ""
    value = gauge.get("value")
    if blank:
        if value is not None:
            errors.append(f"{prefix}.value must be null when the screen is blank")
    elif overload:
        if value is not None:
            errors.append(f"{prefix}.value must be null on an overload")
        if text.replace(" ", "") != "OL":
            errors.append(f"{prefix}.display_text must be 'OL' on an overload")
    else:
        if not _is_number(value):
            errors.append(f"{prefix}.value must be numeric")
        elif text:
            try:
                parsed = float(text.replace(" ", ""))
            except ValueError:
                errors.append(f"{prefix}.display_text is not numeric")
            else:
                if abs(parsed - float(value)) > 1e-6 * max(1.0, abs(float(value))):
                    errors.append(f"{prefix}.value {value} disagrees with display_text {text!r}")
    chars = gauge.get("char_boxes")
    if not isinstance(chars, list):
        errors.append(f"{prefix}.char_boxes must be a list")
        return
    joined = []
    for index, item in enumerate(chars):
        item_prefix = f"{prefix}.char_boxes[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{item_prefix} must be an object")
            continue
        ch = item.get("ch")
        if not (isinstance(ch, str) and len(ch) == 1):
            errors.append(f"{item_prefix}.ch must be one character")
        else:
            joined.append(ch)
        box = item.get("bbox")
        if not (isinstance(box, list) and len(box) == 4 and all(_is_number(v) for v in box)):
            errors.append(f"{item_prefix}.bbox must be four numbers")
            continue
        if box[2] <= box[0] or box[3] <= box[1]:
            errors.append(f"{item_prefix}.bbox has non-positive size")
        if quad is not None:
            center = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
            if not _point_in_quad(center, quad):
                errors.append(f"{item_prefix}.bbox centre is outside display_quad")
    if text and "".join(joined) != text.replace(" ", ""):
        errors.append(f"{prefix}.char_boxes do not spell display_text")


def _validate_mercury(gauge: dict, prefix: str, errors: list[str]) -> None:
    span = gauge.get("range") or {}
    vmin, vmax = span.get("min"), span.get("max")
    if not (_is_number(vmin) and _is_number(vmax) and float(vmax) > float(vmin)):
        errors.append(f"{prefix}.range needs max > min")
    division = gauge.get("division")
    if not (_is_number(division) and float(division) > 0):
        errors.append(f"{prefix}.division must be positive")
    label_step = gauge.get("label_step")
    if not (_is_number(label_step) and float(label_step) > 0):
        errors.append(f"{prefix}.label_step must be positive")
    value = gauge.get("value")
    if not _is_number(value):
        errors.append(f"{prefix}.value must be numeric")
    elif _is_number(vmin) and _is_number(vmax):
        margin = 0.02 * (float(vmax) - float(vmin))
        if not (float(vmin) - margin <= float(value) <= float(vmax) + margin):
            errors.append(f"{prefix}.value lies outside range")
    _check_point(gauge.get("column_top"), f"{prefix}.column_top", errors)
    axis = gauge.get("tube_axis")
    if not (isinstance(axis, list) and len(axis) == 2):
        errors.append(f"{prefix}.tube_axis must be two [x, y] points")
        return
    for index, point in enumerate(axis):
        _check_point(point, f"{prefix}.tube_axis[{index}]", errors)
    _check_point(gauge.get("scale_min_pt"), f"{prefix}.scale_min_pt", errors)
    _check_point(gauge.get("scale_max_pt"), f"{prefix}.scale_max_pt", errors)
    top = gauge.get("column_top")
    axis_ok = all(
        isinstance(point, list) and len(point) == 2 and all(_is_number(v) for v in point)
        for point in axis
    )
    top_ok = isinstance(top, list) and len(top) == 2 and all(_is_number(v) for v in top)
    if axis_ok and top_ok:
        xs = [float(point[0]) for point in axis]
        ys = [float(point[1]) for point in axis]
        margin = 12.0
        if not (min(xs) - margin <= float(top[0]) <= max(xs) + margin
                and min(ys) - margin <= float(top[1]) <= max(ys) + margin):
            errors.append(f"{prefix}.column_top is not near tube_axis")


def validate_annotation(record: dict, image_path: Path) -> list[str]:
    errors: list[str] = []
    for field in ("scene_id", "split", "source", "variant", "seed", "git_commit"):
        if field not in record:
            errors.append(f"missing scene field {field!r}")
    if record.get("split") not in {"train", "val", "ood"}:
        errors.append(f"split must be train|val|ood, got {record.get('split')!r}")
    width = record.get("width")
    height = record.get("height")
    if not (_is_number(width) and _is_number(height) and width > 0 and height > 0):
        errors.append("width/height must be positive numbers")
    gauges = record.get("gauges")
    if not isinstance(gauges, list):
        errors.append("gauges must be a list")
        return errors
    if not gauges and record.get("source") != "synth-negative":
        errors.append("gauges must be a non-empty list (except synth-negative scenes)")
        return errors
    if not gauges:
        if not image_path.exists():
            errors.append(f"image missing: {image_path}")
        else:
            size = jpeg_size(image_path)
            if size is None:
                errors.append(f"image is not a readable JPEG: {image_path}")
            elif _is_number(width) and _is_number(height) and size != (int(width), int(height)):
                errors.append(f"image size {size} != annotation size {(int(width), int(height))}")
        return errors

    for gauge_index, gauge in enumerate(gauges):
        prefix = f"gauges[{gauge_index}]"
        if not isinstance(gauge, dict):
            errors.append(f"{prefix} must be an object")
            continue
        unit = gauge.get("unit")
        if not (isinstance(unit, str) and unit):
            errors.append(f"{prefix}.unit must be a non-empty string")
        unit_text = gauge.get("unit_text")
        if unit_text is not None:
            if not isinstance(unit_text, dict):
                errors.append(f"{prefix}.unit_text must be an object")
            else:
                if unit_text.get("content") != unit:
                    errors.append(f"{prefix}.unit_text.content must equal gauge unit")
                if unit_text.get("role") != "unit":
                    errors.append(f"{prefix}.unit_text.role must be 'unit'")
                bbox = unit_text.get("bbox")
                if not (isinstance(bbox, list) and len(bbox) == 4 and all(_is_number(v) for v in bbox)):
                    errors.append(f"{prefix}.unit_text.bbox must be four numbers")
        bbox = gauge.get("bbox_2d")
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(_is_number(v) for v in bbox)):
            errors.append(f"{prefix}.bbox_2d must be [x, y, w, h]")
        elif bbox[2] <= 0 or bbox[3] <= 0:
            errors.append(f"{prefix}.bbox_2d has non-positive size")
        kind = gauge.get("gauge_type", "analog_dial")
        if kind not in GAUGE_TYPES:
            errors.append(f"{prefix}.gauge_type must be one of {list(GAUGE_TYPES)}")
            continue
        _check_footprint(gauge.get("footprint"), f"{prefix}.footprint", errors)
        if kind == "digital_display":
            _validate_digital(gauge, prefix, errors)
            continue
        if kind == "mercury_thermometer":
            _validate_mercury(gauge, prefix, errors)
            continue
        _check_point(gauge.get("dial_center"), f"{prefix}.dial_center", errors)
        radius = gauge.get("dial_radius")
        if not (_is_number(radius) and radius > 0):
            errors.append(f"{prefix}.dial_radius must be positive")

        keypoints = gauge.get("keypoints") or {}
        for name in KEYPOINT_NAMES:
            _check_point(keypoints.get(name), f"{prefix}.keypoints.{name}", errors)
        visibility = keypoints.get("visibility")
        if not (isinstance(visibility, list) and len(visibility) == len(KEYPOINT_NAMES)):
            errors.append(f"{prefix}.keypoints.visibility must have {len(KEYPOINT_NAMES)} entries")

        ellipse = gauge.get("ellipse") or {}
        major, minor = ellipse.get("a"), ellipse.get("b")
        if not (_is_number(major) and _is_number(minor) and major >= minor > 0):
            errors.append(f"{prefix}.ellipse needs a >= b > 0")
        if not _is_number(ellipse.get("theta_deg")):
            errors.append(f"{prefix}.ellipse.theta_deg must be numeric")

        homo = gauge.get("homo_dial")
        if not (
            isinstance(homo, list)
            and len(homo) == 3
            and all(isinstance(row, list) and len(row) == 3 and all(_is_number(v) for v in row) for row in homo)
        ):
            errors.append(f"{prefix}.homo_dial must be 3x3 numbers")
        else:
            det = (
                homo[0][0] * (homo[1][1] * homo[2][2] - homo[1][2] * homo[2][1])
                - homo[0][1] * (homo[1][0] * homo[2][2] - homo[1][2] * homo[2][0])
                + homo[0][2] * (homo[1][0] * homo[2][1] - homo[1][1] * homo[2][0])
            )
            if abs(det) < 1e-9:
                errors.append(f"{prefix}.homo_dial is singular")

        arcs = gauge.get("arcs")
        if not (isinstance(arcs, list) and arcs):
            errors.append(f"{prefix}.arcs must be a non-empty list")
            continue
        value_span = None
        for arc_index, arc in enumerate(arcs):
            arc_prefix = f"{prefix}.arcs[{arc_index}]"
            vmin, vmax = arc.get("value_start"), arc.get("value_end")
            if not (_is_number(vmin) and _is_number(vmax) and vmax > vmin):
                errors.append(f"{arc_prefix} needs value_end > value_start")
            else:
                value_span = vmax - vmin
            if not (isinstance(arc.get("unit"), str) and arc["unit"]):
                errors.append(f"{arc_prefix}.unit must be a non-empty string")
            span = arc.get("span_deg")
            start, end = arc.get("angle_start_deg"), arc.get("angle_end_deg")
            ticks = arc.get("ticks") if isinstance(arc.get("ticks"), list) else None
            if not (_is_number(span) and 60.0 <= span <= 360.0):
                errors.append(f"{arc_prefix}.span_deg out of range")
            if not (_is_number(start) and _is_number(end)):
                errors.append(f"{arc_prefix} angles must be numeric")
            elif _is_number(span):
                measured = (float(start) - float(end)) % 360.0
                tolerance = 4.0
                # Projected image angles are foreshortened under perspective; measure
                # the span in dial-plane coordinates instead of relaxing the check.
                inverse = _matrix_inverse(gauge.get("homo_dial"))
                if inverse is not None and ticks and len(ticks) >= 2:
                    first = _unproject(inverse, (ticks[0].get("kp") or []))
                    last = _unproject(inverse, (ticks[-1].get("kp") or []))
                    if first is not None and last is not None:
                        measured = (_dial_angle(first) - _dial_angle(last)) % 360.0
                        tolerance = 2.0
                if abs(measured - span) > tolerance:
                    errors.append(
                        f"{arc_prefix} measured span {measured:.2f} differs from {span:.2f} "
                        f"by >{tolerance:.1f} deg"
                    )
            if not (isinstance(ticks, list) and len(ticks) >= 3):
                errors.append(f"{arc_prefix}.ticks needs at least 3 entries")
            else:
                major_values = [t.get("value") for t in ticks if t.get("value") is not None]
                if len(major_values) < 2:
                    errors.append(f"{arc_prefix}.ticks needs at least 2 labelled ticks")
                for tick_index, tick in enumerate(ticks):
                    _check_obb8(tick.get("obb8"), f"{arc_prefix}.ticks[{tick_index}].obb8", errors)
                    angle = tick.get("angle_deg")
                    if not (_is_number(angle) and 0.0 <= float(angle) < 360.0):
                        errors.append(f"{arc_prefix}.ticks[{tick_index}].angle_deg out of [0, 360)")
                    if tick.get("value") is not None and not _is_number(tick["value"]):
                        errors.append(f"{arc_prefix}.ticks[{tick_index}].value must be numeric")
            labels = arc.get("labels")
            if not (isinstance(labels, list) and labels):
                errors.append(f"{arc_prefix}.labels must be a non-empty list")
            else:
                for label_index, label in enumerate(labels):
                    label_prefix = f"{arc_prefix}.labels[{label_index}]"
                    content = label.get("content")
                    if not (isinstance(content, str) and NUMBER_RE.match(content)):
                        errors.append(f"{label_prefix}.content must be a numeric string")
                    elif content.startswith("0") and len(content) > 1 and content[1].isdigit():
                        errors.append(f"{label_prefix}.content has a leading zero")
                    if label.get("role") not in ROLES:
                        errors.append(f"{label_prefix}.role invalid")
                    if not (_is_number(label.get("conf")) and 0.0 <= float(label["conf"]) <= 1.0):
                        errors.append(f"{label_prefix}.conf must be within [0, 1]")
                if record.get("variant") == "decimal" and any(
                    "." not in str(label.get("content", "")) for label in labels
                ):
                    errors.append(f"{arc_prefix} is decimal variant but a label has no decimal point")

        pointers = gauge.get("pointers")
        if not (isinstance(pointers, list) and pointers):
            errors.append(f"{prefix}.pointers must be non-empty")
            continue
        for pointer_index, pointer in enumerate(pointers):
            pointer_prefix = f"{prefix}.pointers[{pointer_index}]"
            _check_obb8(pointer.get("obb8"), f"{pointer_prefix}.obb8", errors)
            _check_point(pointer.get("tip_kp"), f"{pointer_prefix}.tip_kp", errors)
            _check_point(pointer.get("tail_kp"), f"{pointer_prefix}.tail_kp", errors)
            angle = pointer.get("angle_deg")
            if not (_is_number(angle) and 0.0 <= float(angle) < 360.0):
                errors.append(f"{pointer_prefix}.angle_deg out of [0, 360)")
            value = pointer.get("value")
            if not _is_number(value):
                errors.append(f"{pointer_prefix}.value must be numeric")
            elif value_span is not None:
                lo = arcs[0].get("value_start", 0.0)
                hi = arcs[0].get("value_end", 0.0)
                margin = 0.02 * float(value_span)
                if not (lo - margin <= float(value) <= hi + margin):
                    errors.append(f"{pointer_prefix}.value outside the arc range")
            color = pointer.get("color_rgb")
            if not (
                isinstance(color, list)
                and len(color) == 3
                and all(isinstance(c, int) and 0 <= c <= 255 for c in color)
            ):
                errors.append(f"{pointer_prefix}.color_rgb must be three ints in [0, 255]")

        uncertainty = gauge.get("uncertainty") or {}
        if not (_is_number(uncertainty.get("reading_fs")) and 0 < float(uncertainty["reading_fs"]) < 1):
            errors.append(f"{prefix}.uncertainty.reading_fs must be within (0, 1)")
        if not (_is_number(uncertainty.get("angle_deg")) and 0 < float(uncertainty["angle_deg"]) < 90):
            errors.append(f"{prefix}.uncertainty.angle_deg must be within (0, 90)")

    declared = record.get("gauge_types")
    kinds = sorted({
        gauge.get("gauge_type")
        for gauge in gauges
        if isinstance(gauge, dict) and gauge.get("gauge_type") in GAUGE_TYPES
    })
    if declared is not None and sorted(declared) != kinds:
        errors.append(f"gauge_types {declared} disagrees with the gauges present {kinds}")

    if not image_path.exists():
        errors.append(f"image missing: {image_path}")
    else:
        size = jpeg_size(image_path)
        if size is None:
            errors.append(f"image is not a readable JPEG: {image_path}")
        elif _is_number(width) and _is_number(height) and size != (int(width), int(height)):
            errors.append(f"image size {size} != annotation size {(int(width), int(height))}")
    return errors


def validate_dataset(dataset_dir: Path, *, report: Path | None = None, every: int = 25) -> dict:
    annotations_dir = dataset_dir / "annotations"
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"annotations dir not found: {annotations_dir}")
    files = sorted(annotations_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no annotation JSON under {annotations_dir}")

    failures: list[dict] = []
    total_gauges = 0
    for index, path in enumerate(files, start=1):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures.append({"file": path.name, "errors": [f"invalid JSON: {exc!r}"]})
            continue
        image_path = dataset_dir / "images" / f"{path.stem}.jpg"
        errors = validate_annotation(record, image_path)
        total_gauges += len(record.get("gauges") or [])
        if errors:
            failures.append({"file": path.name, "errors": errors})
        if index % every == 0 or index == len(files):
            print(f"  validating [{index}/{len(files)}] ok={index - len(failures)} failed={len(failures)}", flush=True)

    summary = {
        "dataset": str(dataset_dir),
        "files": len(files),
        "ok": len(files) - len(failures),
        "failed": len(failures),
        "gauges": total_gauges,
        "failures": failures,
    }
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a synthetic gauge dataset")
    parser.add_argument("--dataset", default="dataset/synth", help="dataset root (images/ + annotations/)")
    parser.add_argument("--annotations", default=None, help="override annotations directory")
    parser.add_argument("--report", default=None, help="write a JSON report to this path")
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset)
    if args.annotations:
        dataset_dir = Path(args.annotations).parent
    report = Path(args.report) if args.report else (dataset_dir / "validation_report.json")
    summary = validate_dataset(dataset_dir, report=report)
    print(
        f"files={summary['files']} ok={summary['ok']} failed={summary['failed']} gauges={summary['gauges']}"
    )
    for failure in summary["failures"][:10]:
        print(f"  - {failure['file']}: {failure['errors'][0]}")
    if summary["failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
